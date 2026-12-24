"""Few-step diffusion engine (SD-Turbo by default): weighted prompts, seeded noise, img2img, hires refine and latent morphing.

SD-Turbo is an adversarially-distilled SD 2.1: it is trained for 1-4 steps with
guidance_scale=0 (so negative prompts have no effect at that setting), native 512px.
img2img needs steps * strength >= 1.
"""

import logging
import math
import re
import threading
from contextlib import contextmanager
from collections import OrderedDict

import torch
import torch.nn.functional as F
from PIL import Image

from . import models

log = logging.getLogger("studio.engine")

SCHEDULERS = {
    "euler_a": "Euler Ancestral (default)",
    "euler": "Euler",
    "lcm": "LCM",
    "dpmpp": "DPM++ SDE",
}

_TOKEN_RE = re.compile(r"\(([^()]+?)(?::\s*(-?[0-9.]+))?\)|\[([^\[\]]+?)\]|([^()\[\]]+)")


def parse_weights(text: str) -> list[tuple[str, float]]:
    """'a (red:1.3) [dull] (bold)' -> [('a ',1),('red',1.3),('dull',.9),('bold',1.1)]"""
    out = []
    for m in _TOKEN_RE.finditer(text):
        if m.group(1) is not None:
            try:
                w = float(m.group(2)) if m.group(2) else 1.1
            except ValueError:
                w = 1.1
            out.append((m.group(1), w))
        elif m.group(3) is not None:
            out.append((m.group(3), 0.9))
        elif m.group(4):
            out.append((m.group(4), 1.0))
    return out


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    af, bf = a.flatten().double(), b.flatten().double()
    dot = torch.clamp(torch.dot(af / af.norm(), bf / bf.norm()), -1 + 1e-7, 1 - 1e-7)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    if so.abs() < 1e-6:
        return a
    r = (torch.sin((1 - t) * omega) / so) * af + (torch.sin(t * omega) / so) * bf
    return r.reshape(a.shape).to(a.dtype)


def ease(t: float, mode: str) -> float:
    if mode == "in_out":
        return t * t * (3 - 2 * t)
    if mode == "in":
        return t * t
    if mode == "out":
        return 1 - (1 - t) ** 2
    return t


def snap(v: int, lo=256, hi=1024) -> int:
    return int(max(lo, min(hi, round(v / 64) * 64)))


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------
# Inference dtype
# --------------------------------------------------------------------------
# CUDA runs fp16. On CPU a full SD 1.5 pipeline in float32 peaks near 5.5 GB and OOM-kills
# under a 6 GB limit; bfloat16 halves the weights and, where the CPU has AVX512-BF16 or AMX,
# runs at full speed (measured peak 3.65 GB for DreamShaper 8 + Hyper-SD at 512px). Without
# hardware bf16 it would be emulated and slower than float32, so fall back there.

def cpu_bf16_supported() -> bool:
    for probe in ("_is_avx512_bf16_supported", "_is_amx_tile_supported"):
        fn = getattr(torch.cpu, probe, None)
        try:
            if fn is not None and fn():
                return True
        except Exception:  # noqa: BLE001 - a probe that errors means "not supported"
            pass
    return False


def pick_dtype(device: str, bf16_supported: bool | None = None) -> torch.dtype:
    if device == "cuda":
        return torch.float16
    if bf16_supported is None:
        bf16_supported = cpu_bf16_supported()
    return torch.bfloat16 if bf16_supported else torch.float32


def vae_fp32_on_cpu(vae):
    """Keep the VAE in float32 while the rest of the pipeline runs bf16 on CPU.

    The SD VAE is precision-fragile at decode time, and the proven CPU recipe decodes in
    fp32. The pipeline hands the VAE bf16 tensors, and conv layers refuse mixed dtypes, so
    wrap encode/decode to cast in and out: encode computes in fp32 and returns latents in
    the caller's dtype (the UNet's), decode computes in fp32 and returns the fp32 image
    the pipeline post-processes anyway."""
    vae.to(torch.float32)
    orig_encode, orig_decode = vae.encode, vae.decode

    def encode(x, *a, **kw):
        out = orig_encode(x.float(), *a, **kw)
        dist = getattr(out, "latent_dist", None)
        if dist is not None:
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
            return type(out)(latent_dist=DiagonalGaussianDistribution(dist.parameters.to(x.dtype)))
        lat = getattr(out, "latents", None)
        if lat is not None:
            return type(out)(latents=lat.to(x.dtype))
        return out

    def decode(z, *a, **kw):
        return orig_decode(z.float(), *a, **kw)

    vae.encode, vae.decode = encode, decode
    return vae


# --------------------------------------------------------------------------
# Reference attention ("reference-only" continuity)
# --------------------------------------------------------------------------
# Every reference image is pushed through the UNet at each denoising step; the inputs of its
# self-attention layers are captured. While the target image denoises, each self-attention layer
# also attends to every reference's captured features and the outputs are blended by weight.
# Identity, outfit, palette and props carry over without freezing the composition (unlike img2img).

class RefState:
    def __init__(self):
        self.mode = "off"      # off | armed | write | read
        self.items: list[dict] = []
        self.emb = None
        self.strength = 1.0
        self.cur: dict = {}
        self.ref_h: list = []


class RefAttnProcessor:
    def __init__(self, name: str, state: RefState):
        self.name, self.st = name, state

    @staticmethod
    def _attend(attn, q, ctx):
        b, heads = q.shape[0], attn.heads
        d = q.shape[-1] // heads
        k, v = attn.to_k(ctx), attn.to_v(ctx)
        qh = q.view(b, -1, heads, d).transpose(1, 2)
        kh = k.view(b, -1, heads, d).transpose(1, 2)
        vh = v.view(b, -1, heads, d).transpose(1, 2)
        o = F.scaled_dot_product_attention(qh, kh, vh)
        return o.transpose(1, 2).reshape(b, -1, heads * d).to(q.dtype)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *a, **kw):
        st = self.st
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        q = attn.to_q(hidden_states)
        out = self._attend(attn, q, ctx)
        if encoder_hidden_states is None:
            if st.mode == "write":
                st.cur[self.name] = hidden_states.detach()
            elif st.mode == "read" and st.ref_h:
                total = sum(w for w, _ in st.ref_h) or 1.0
                norm = max(1.0, total)
                base = out
                for w, feats in st.ref_h:
                    ref = feats.get(self.name)
                    if ref is None:
                        continue
                    ref = ref.to(hidden_states.dtype).expand(hidden_states.shape[0], -1, -1)
                    o = self._attend(attn, q, torch.cat([hidden_states, ref], dim=1))
                    out = out + (st.strength * w / norm) * (o - base)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


class Engine:
    def __init__(self):
        self.t2i = None
        self.i2i = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = pick_dtype(self.device)
        self.state = "idle"  # idle | loading | ready | error
        self.message = "Not loaded"
        self.lock = threading.RLock()
        self.cancel_flag = threading.Event()
        self._cache: OrderedDict = OrderedDict()
        self._sched_name = None
        self.tokenizer = None
        self.text_encoder = None
        self.ref = RefState()
        self.model: dict | None = None
        self.notice: str | None = None
        self._pending = 0

    # ------------------------------------------------------------ loading
    def load(self, model_id: str | None = None, own: bool = False):
        """Load the selected model (default: the remembered one). Anything that fails falls back to SD-Turbo."""
        if self.state in ("loading", "ready") and model_id is None:
            return
        with self.lock:
            mid = model_id or models.selected_id()
            if model_id is None and models.LOADING_MARK.exists():      # the previous start died while loading a model: play safe
                log.warning("last model load did not finish; starting with %s", models.FALLBACK_ID)
                mid = models.FALLBACK_ID
            try:
                self._load_model(models.get(mid) or models.get(models.FALLBACK_ID), own)
            except Exception as e:  # noqa: BLE001
                bad = models.get(mid)
                log.exception("model %s failed to load", mid)
                if mid == models.FALLBACK_ID:
                    self.state, self.message = "error", f"{type(e).__name__}: {e}"
                    return
                self._unload()
                try:
                    self._load_model(models.get(models.FALLBACK_ID), own)
                    models.remember(models.FALLBACK_ID)
                    self.notice = f"{(bad or {}).get('name', mid)} could not be loaded ({type(e).__name__}: {str(e)[:160]}). Switched back to SD-Turbo."
                    self.message = self.notice
                except Exception as e2:  # noqa: BLE001
                    self.state, self.message = "error", f"{type(e2).__name__}: {e2}"

    def _unload(self):
        self.t2i = self.i2i = self.tokenizer = self.text_encoder = None
        self._cache.clear()
        self._sched_name = None
        self._disarm()
        import gc
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _load_model(self, m: dict, own: bool = False):
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
        self._unload()
        self.state = "loading"
        installed = models.installed(m)
        self.message = f"Loading {m['name']}…" if installed else f"Downloading {m['name']} from Hugging Face" + (f" (~{m['download_gb']} GB)…" if m.get("download_gb") else "…")
        models.LIB.mkdir(parents=True, exist_ok=True)
        models.LOADING_MARK.write_text(m["id"], encoding="utf-8")
        kw = dict(torch_dtype=self.dtype, safety_checker=None, requires_safety_checker=False)
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(m["repo"], variant="fp16", **kw)
        except Exception:
            pipe = AutoPipelineForText2Image.from_pretrained(m["repo"], **kw)
        if m.get("lora"):
            self.message = f"Fusing {m['lora']['weight']}…"
            pipe.load_lora_weights(m["lora"]["repo"], weight_name=m["lora"]["weight"])
            pipe.fuse_lora(lora_scale=float(m["lora"].get("scale", 1.0)))
            pipe.unload_lora_weights()
        pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        if self.device == "cpu" and self.dtype == torch.bfloat16:
            vae_fp32_on_cpu(pipe.vae)
        pipe.vae.enable_slicing()
        self.t2i = pipe
        self.i2i = AutoPipelineForImage2Image.from_pipe(pipe)
        self.i2i.set_progress_bar_config(disable=True)
        self.tokenizer, self.text_encoder = pipe.tokenizer, pipe.text_encoder
        self.model = m
        self._install_ref(pipe.unet)
        self.set_scheduler(m.get("scheduler", "euler_a"))
        self.message = "Warming up…"
        self.generate({"prompt": "warm up", "width": 512, "height": 512, "steps": max(1, int(m.get("steps", 1))), "guidance": float(m.get("guidance", 0.0)),
                       "scheduler": m.get("scheduler", "euler_a"), "seed": 1})
        models.remember(m["id"])
        models.LOADING_MARK.unlink(missing_ok=True)
        self.state, self.message = ("loading" if self._pending - (1 if own else 0) > 0 else "ready"), f"{m['name']} ready on {self.device}"

    @contextmanager
    def parked(self):
        """Move the image pipeline to the CPU while something else (the video model) needs the GPU, then bring it back."""
        pipe = self.t2i
        if pipe is None or self.device != "cuda":
            yield
            return
        pipe.to("cpu")
        torch.cuda.empty_cache()
        try:
            yield
        finally:
            torch.cuda.empty_cache()
            pipe.to(self.device)

    def switch(self, model_id: str) -> dict:
        """Swap models (blocks until in-flight work finishes, then loads; SD-Turbo is the fallback). Returns the active model."""
        m = models.get(model_id)
        if not m:
            raise ValueError(f"unknown model '{model_id}'")
        self.notice = None
        self._pending += 1
        try:
            self.load(m["id"], own=True)
        finally:
            self._pending -= 1
        return self.model or {}

    # ------------------------------------------------------------ reference attention
    def _install_ref(self, unet):
        from diffusers.models.attention_processor import AttnProcessor2_0
        procs = {n: (RefAttnProcessor(n, self.ref) if n.endswith("attn1.processor") else AttnProcessor2_0())
                 for n in unet.attn_processors}
        unet.set_attn_processor(procs)
        unet.register_forward_pre_hook(self._ref_pre, with_kwargs=True)
        unet.register_forward_hook(self._ref_post)

    def _ref_pre(self, module, args, kwargs):
        st = self.ref
        if st.mode != "armed":
            return None
        t = args[1] if len(args) > 1 else kwargs["timestep"]
        sch = self.t2i.scheduler
        sigma = sch.sigmas[sch.step_index].to(self.device, torch.float32)
        st.mode = "write"
        feats = []
        try:
            for it in st.items:
                x = (it["lat"] + it["eps"] * sigma) / (sigma ** 2 + 1) ** 0.5
                st.cur = {}
                module(x.to(self.dtype), t, encoder_hidden_states=st.emb)
                feats.append((it["w"], st.cur))
        finally:
            st.ref_h, st.mode = feats, "read"
        return None

    def _ref_post(self, module, args, output):
        if self.ref.mode == "read":
            self.ref.mode = "armed"
        return None

    @torch.no_grad()
    def _arm(self, refs, emb, w, h, strength, seed):
        """refs: [(PIL image, weight)]. Reference attention needs an Euler-family scheduler."""
        refs = [(im, wt) for im, wt in (refs or []) if im is not None and wt > 0.01][:5]
        if not refs or strength <= 0.01 or (self.model and not self.model.get("ref", True)):
            return False
        if self._sched_name not in ("euler_a", "euler"):
            self.set_scheduler("euler_a")
        st = self.ref
        st.items = []
        for k, (im, wt) in enumerate(refs):
            im = im.convert("RGB")
            r = min(1.0, max(w, h) / max(im.size))
            im = im.resize((max(64, int(im.width * r) // 8 * 8), max(64, int(im.height * r) // 8 * 8)), Image.LANCZOS)
            x = torch.from_numpy(__import__("numpy").asarray(im).copy()).permute(2, 0, 1)[None].to(self.device, self.dtype)
            lat = self.vae_encode(x / 127.5 - 1)
            g = torch.Generator("cpu").manual_seed((int(seed) * 7 + k) & 0x7FFFFFFF)
            eps = torch.randn(lat.shape, generator=g, dtype=torch.float32).to(self.device)
            st.items.append({"lat": lat.float(), "eps": eps, "w": float(wt)})
        st.emb, st.strength, st.mode = emb[:1], float(strength), "armed"
        return True

    def vae_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Image -> scaled latents for both AutoencoderKL and the tiny VAE some distilled models ship (SDXS)."""
        vae = self.t2i.vae
        out = vae.encode(x)
        lat = out.latent_dist.mean if hasattr(out, "latent_dist") else out.latents
        return lat * vae.config.scaling_factor

    def _disarm(self):
        st = self.ref
        st.mode, st.items, st.ref_h, st.cur, st.emb = "off", [], [], {}, None

    def set_scheduler(self, name: str):
        if name == self._sched_name or self.t2i is None:
            return
        from diffusers import (DPMSolverSinglestepScheduler, EulerAncestralDiscreteScheduler,
                               EulerDiscreteScheduler, LCMScheduler)
        cfg = self.t2i.scheduler.config
        if name == "euler":
            s = EulerDiscreteScheduler.from_config(cfg, timestep_spacing="trailing")
        elif name == "lcm":
            s = LCMScheduler.from_config(cfg, timestep_spacing="trailing")
        elif name == "dpmpp":
            s = DPMSolverSinglestepScheduler.from_config(cfg, timestep_spacing="trailing", algorithm_type="sde-dpmsolver++")
        else:
            s = EulerAncestralDiscreteScheduler.from_config(cfg, timestep_spacing="trailing")
        self.t2i.scheduler = s
        self.i2i.scheduler = s
        self._sched_name = name

    def vram(self) -> dict:
        if self.device != "cuda":
            return {}
        free, total = torch.cuda.mem_get_info()
        return {"free": free, "total": total, "used_by_us": torch.cuda.memory_allocated()}

    # ------------------------------------------------------------ prompts
    def token_info(self, text: str) -> dict:
        tok = self.tokenizer
        if tok is None:
            return {"tokens": len(text.split()), "limit": 75}
        n = sum(len(tok(s, add_special_tokens=False).input_ids) for s, _ in parse_weights(text))
        return {"tokens": n, "limit": 75}

    @torch.no_grad()
    def encode(self, text: str, clip_skip: int = 1) -> torch.Tensor:
        key = (text, clip_skip)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        tok, enc = self.tokenizer, self.text_encoder
        ids, ws = [], []
        for seg, w in parse_weights(text):
            t = tok(seg, add_special_tokens=False).input_ids
            ids += t
            ws += [w] * len(t)
        ids, ws = ids[:75], ws[:75]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        full = [tok.bos_token_id] + ids + [tok.eos_token_id]
        full += [pad] * (77 - len(full))
        weights = torch.ones(77)
        if ws:
            weights[1:1 + len(ws)] = torch.tensor(ws)
        out = enc(torch.tensor([full], device=self.device), output_hidden_states=True)
        hidden = out.hidden_states[-max(1, clip_skip)]
        hidden = enc.text_model.final_layer_norm(hidden).float()
        mean = hidden.mean()
        hidden = hidden * weights.to(self.device)[None, :, None]
        hidden = hidden * (mean / hidden.mean())
        hidden = hidden.to(self.dtype)
        self._cache[key] = hidden
        if len(self._cache) > 256:
            self._cache.popitem(last=False)
        return hidden

    # ------------------------------------------------------------ noise
    def noise(self, seed: int, w: int, h: int) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        return torch.randn((1, 4, h // 8, w // 8), generator=g, dtype=torch.float32)

    # ------------------------------------------------------------ core runs
    def eff_steps(self, n=None) -> int:
        """Keep a distilled model at the step count it was trained for. Below it, a 4-step LoRA at 2 steps has half the
        sharpness and smeared detail; above it, a 1-step model (SDXS, max_steps=1) dissolves into fog at 2 steps.
        No count given means the active model's own default. This covers every caller: Create, game recipes,
        storyboards, repairs, upscales, transitions."""
        m = self.model or {}
        steps = int(n) if n else int(m.get("steps", 2))
        steps = max(steps, int(m.get("min_steps", 1)))
        if m.get("max_steps"):
            steps = min(steps, int(m["max_steps"]))
        return steps

    def _check(self):
        if self.cancel_flag.is_set():
            raise Cancelled()

    def _cb(self, on_step, total):
        def cb(pipe, i, t, kw):
            if self.cancel_flag.is_set():
                pipe._interrupt = True
            if on_step:
                on_step(i + 1, total)
            return kw
        return cb

    def _txt2img(self, emb, neg, noise, w, h, steps, guidance, seed, on_step=None):
        self._check()
        use_neg = guidance > 1.0
        res = self.t2i(
            prompt_embeds=emb,
            negative_prompt_embeds=neg if use_neg else None,
            width=w, height=h, num_inference_steps=steps, guidance_scale=guidance,
            latents=noise.to(self.device, self.dtype),
            generator=torch.Generator("cpu").manual_seed((int(seed) + 1) & 0x7FFFFFFF),
            callback_on_step_end=self._cb(on_step, steps),
        )
        self._check()
        return res.images[0]

    def _img2img(self, emb, neg, image, strength, steps, guidance, seed, on_step=None):
        self._check()
        steps, strength = self.fit_steps(steps, strength)
        res = self.i2i(
            prompt_embeds=emb,
            negative_prompt_embeds=neg if guidance > 1.0 else None,
            image=image, strength=strength, num_inference_steps=steps, guidance_scale=guidance,
            generator=torch.Generator("cpu").manual_seed((int(seed) + 1) & 0x7FFFFFFF),
            callback_on_step_end=self._cb(on_step, max(1, int(steps * strength))),
        )
        self._check()
        return res.images[0]

    @staticmethod
    def fit_steps(steps: int, strength: float) -> tuple[int, float]:
        """SD-Turbo img2img runs int(steps*strength) steps and needs at least one."""
        strength = max(0.05, min(1.0, strength))
        if int(steps * strength + 1e-6) < 1:
            steps = math.ceil(1.0 / strength - 1e-6)
        return steps, strength

    # ------------------------------------------------------------ public API
    def generate(self, p: dict, on_step=None) -> Image.Image:
        """p: prompt, negative, width, height, steps, guidance, seed, scheduler, clip_skip,
        init (PIL) + strength, hires {scale, strength}."""
        with self.lock:
            self.set_scheduler(p.get("scheduler", "euler_a"))
            cs = int(p.get("clip_skip", 1))
            emb = self.encode(p["prompt"], cs)
            guidance = float(p.get("guidance", 0.0))
            neg = self.encode(p.get("negative", ""), cs) if guidance > 1.0 else None
            w, h = snap(p["width"]), snap(p["height"])
            steps, seed = self.eff_steps(p.get("steps")), int(p["seed"])
            try:
                self._arm(p.get("refs"), emb, w, h, float(p.get("ref_strength", 1.0)), seed)
                try:
                    if p.get("init") is not None:
                        init = p["init"].convert("RGB").resize((w, h), Image.LANCZOS)
                        img = self._img2img(emb, neg, init, float(p.get("strength", 0.6)), steps, guidance, seed, on_step)
                    else:
                        img = self._txt2img(emb, neg, self.noise(seed, w, h), w, h, steps, guidance, seed, on_step)
                finally:
                    self._disarm()
                hr = p.get("hires")
                if hr and hr.get("enabled"):
                    s = float(hr.get("scale", 1.5))
                    nw, nh = snap(w * s, hi=1536), snap(h * s, hi=1536)
                    self.t2i.vae.enable_tiling()
                    up = img.resize((nw, nh), Image.LANCZOS)
                    img = self._img2img(emb, neg, up, float(hr.get("strength", 0.45)), max(steps, 2), guidance, seed, on_step)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise RuntimeError("GPU out of memory — lower the resolution or hires scale.")
            return img

    @torch.no_grad()
    def inpaint(self, img: Image.Image, mask: Image.Image, prompt: str, steps: int = 4, seed: int = 0,
                clip_skip: int = 1, on_step=None) -> Image.Image:
        """Generate new content where mask is white while the model sees the real surroundings.

        SD-Turbo is not an inpainting model, so this is RePaint-style latent blending: at every step the
        known region is overwritten with the original latents noised to the current level. The new content
        therefore grows coherently out of what is already there. Euler-family samplers only."""
        steps = self.eff_steps(steps)
        with self.lock:
            self.set_scheduler("euler_a")
            w, h = snap(img.width, 64, 1024), snap(img.height, 64, 1024)
            img = img.convert("RGB").resize((w, h), Image.LANCZOS)
            m = mask.convert("L").resize((w // 8, h // 8), Image.BILINEAR)
            m = torch.from_numpy(__import__("numpy").asarray(m).copy()).float().div(255)[None, None].to(self.device)
            m = (m > 0.02).float()
            x = torch.from_numpy(__import__("numpy").asarray(img).copy()).permute(2, 0, 1)[None].to(self.device, self.dtype)
            orig = self.vae_encode(x / 127.5 - 1).float()
            eps = self.noise(seed + 13, w, h).to(self.device)
            emb = self.encode(prompt, clip_skip)

            def cb(pipe, i, t, kw):
                if self.cancel_flag.is_set():
                    pipe._interrupt = True
                sig = pipe.scheduler.sigmas[min(i + 1, len(pipe.scheduler.sigmas) - 1)].float().to(self.device)
                known = orig + eps * sig
                lat = kw["latents"]
                kw["latents"] = (m * lat.float() + (1 - m) * known).to(lat.dtype)
                if on_step:
                    on_step(i + 1, steps)
                return kw

            self._check()
            out = self.t2i(
                prompt_embeds=emb, width=w, height=h, num_inference_steps=steps, guidance_scale=0.0,
                latents=self.noise(seed, w, h).to(self.device, self.dtype),
                generator=torch.Generator("cpu").manual_seed((int(seed) + 1) & 0x7FFFFFFF),
                callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"])
            self._check()
            return out.images[0]

    def morph(self, a: dict, b: dict, t: float, p: dict, on_step=None) -> Image.Image:
        """Frame between two prompts/seeds: slerped noise + lerped prompt embeddings."""
        with self.lock:
            self.set_scheduler(p.get("scheduler", "euler_a"))
            cs = int(p.get("clip_skip", 1))
            ea, eb = self.encode(a["prompt"], cs), self.encode(b["prompt"], cs)
            emb = torch.lerp(ea, eb, t)
            w, h = snap(p["width"]), snap(p["height"])
            noise = slerp(self.noise(a["seed"], w, h), self.noise(b["seed"], w, h), t)
            seed = int(a["seed"]) if t < 0.5 else int(b["seed"])
            self._arm(p.get("refs"), emb, w, h, float(p.get("ref_strength", 1.0)), seed)
            try:
                return self._txt2img(emb, None, noise, w, h, self.eff_steps(p.get("steps")), 0.0, seed, on_step)
            finally:
                self._disarm()

    def blend_refine(self, img_a: Image.Image, img_b: Image.Image, a: dict, b: dict, t: float,
                     p: dict, strength: float, on_step=None, mix: Image.Image | None = None, seed: int | None = None) -> Image.Image:
        """A composed in-between (pixel crossfade, or `mix` from the flow engine) cleaned up by img2img so it is a coherent picture.
        A fixed `seed` across the frames of one transition keeps the refine noise identical, so texture does not flicker."""
        with self.lock:
            self.set_scheduler(p.get("scheduler", "euler_a"))
            cs = int(p.get("clip_skip", 1))
            w, h = snap(p["width"]), snap(p["height"])
            if mix is None:
                mix = Image.blend(img_a.convert("RGB").resize((w, h), Image.LANCZOS),
                                  img_b.convert("RGB").resize((w, h), Image.LANCZOS), t)
            else:
                mix = mix.convert("RGB").resize((w, h), Image.LANCZOS)
            emb = torch.lerp(self.encode(a["prompt"], cs), self.encode(b["prompt"], cs), t)
            if seed is None:
                seed = int(a["seed"]) if t < 0.5 else int(b["seed"])
            self._arm(p.get("refs"), emb, w, h, float(p.get("ref_strength", 1.0)), seed)
            try:
                return self._img2img(emb, None, mix, strength, self.eff_steps(p.get("steps")), float(p.get("guidance", 0.0)) if float(p.get("guidance", 0.0)) <= 1.0 else 0.0, seed, on_step)
            finally:
                self._disarm()
