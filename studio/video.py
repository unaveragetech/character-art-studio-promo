"""Lightweight video model: AnimateDiff-Lightning motion adapter on a clean SD 1.5 base.

What it adds on top of the flow/camera engine (studio/flowtrans.py):
  * animate()  - bring a still to life (hair, cloth, water, clouds, light move) by running the motion model as video-to-video over copies of the picture
  * refine()   - clean a clip of composed frames (flow transitions) with temporal attention, so texture and detail stay consistent from frame to frame
                 (the per-frame img2img repaint cannot do that: every frame is denoised on its own)
  * text_to_clip() - a short clip straight from a prompt

Memory: the motion pipeline is ~3.1 GB in fp16. It lives on the CPU and is moved onto the GPU only while a video job runs; the image engine is parked
on the CPU for that time (`Engine.parked()`), so the two models never compete for VRAM on an 8 GB card.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from PIL import Image

from . import models

log = logging.getLogger("studio.video")

NEG = "bad quality, worse quality, blurry, deformed, disfigured, extra limbs, watermark, text"


class VideoEngine:
    def __init__(self, engine):
        self.e = engine
        self.pipe = None            # AnimateDiffVideoToVideoPipeline (CPU between jobs)
        self.t2v = None
        self.model: dict | None = None
        self.lock = threading.RLock()
        self.state = "idle"
        self.message = ""
        self._depth = 0
        self._stack = None

    # ------------------------------------------------------------------ loading
    def loaded(self) -> bool:
        return self.pipe is not None

    def load(self, vid: str | None = None):
        """Build the pipeline on the CPU (download on first use)."""
        m = models.get_video(vid or models.selected_video_id())
        with self.lock:
            if self.pipe is not None and self.model and self.model["id"] == m["id"]:
                return m
            self.unload()
            from diffusers import AnimateDiffPipeline, AnimateDiffVideoToVideoPipeline, EulerDiscreteScheduler, MotionAdapter
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            self.state = "loading"
            self.message = f"Loading {m['name']}…" if models.video_installed(m) else f"Downloading {m['name']} (~{m['download_gb']} GB)…"
            ckpt = hf_hub_download(m["repo"], m["weight"])
            adapter = MotionAdapter().to(torch.float16)
            adapter.load_state_dict(load_file(ckpt))
            try:
                pipe = AnimateDiffVideoToVideoPipeline.from_pretrained(m["base"], motion_adapter=adapter, torch_dtype=torch.float16, variant="fp16")
            except Exception:
                pipe = AnimateDiffVideoToVideoPipeline.from_pretrained(m["base"], motion_adapter=adapter, torch_dtype=torch.float16)
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
            pipe.set_progress_bar_config(disable=True)
            pipe.vae.enable_slicing()
            self.pipe, self.model = pipe, m
            self.t2v = AnimateDiffPipeline(**{k: v for k, v in pipe.components.items() if k in AnimateDiffPipeline._get_signature_keys(AnimateDiffPipeline)[0]})
            self.t2v.set_progress_bar_config(disable=True)
            models.remember_video(m["id"])
            self.state, self.message = "ready", f"{m['name']} ready"
            return m

    def unload(self):
        self.pipe = self.t2v = self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @contextmanager
    def session(self):
        """Hold the image engine, park it on the CPU and put the motion pipeline on the GPU; undo it all when the outermost session ends.
        Re-entrant, so a storyboard can wrap many clips in one swap instead of paying for it every time."""
        self.load()
        with self.e.lock, self.lock:
            if self._depth == 0:
                self._stack = ExitStack()
                self._stack.enter_context(self.e.parked())
                try:
                    self._check_vram()
                    self.pipe.to(self.e.device)
                except BaseException:
                    self._stack.close()                              # put the image model back before reporting the problem
                    raise
            self._depth += 1
            try:
                yield self.pipe
            finally:
                self._depth -= 1
                if self._depth == 0:
                    self.pipe.to("cpu")
                    self._stack.close()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    on_gpu = session

    # ------------------------------------------------------------------ helpers
    NEED_GB = 5.4        # the pipeline is ~4 GB resident and peaks at ~5.1 GB at 512 px with 16 frames

    def _check_vram(self):
        """Other programs may be holding GPU memory. Starting anyway risks a driver reset that takes the whole studio down, so fail with a clear message."""
        if self.e.device != "cuda":
            return
        free, total = torch.cuda.mem_get_info()
        if free / 1e9 < self.NEED_GB:
            raise RuntimeError(f"Not enough free GPU memory for the video model: {free / 1e9:.1f} GB free, about {self.NEED_GB} GB needed (of {total / 1e9:.1f} GB). "
                               "Close other programs that use the GPU and try again.")

    @staticmethod
    def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
        return img.convert("RGB").resize((w // 8 * 8, h // 8 * 8), Image.LANCZOS)

    def _gen(self, seed: int):
        return torch.Generator("cpu").manual_seed(int(seed) & 0x7FFFFFFF)

    def _run(self, pipe, frames, prompt, strength, steps, seed, guidance=1.0, negative=NEG, on_step=None):
        steps = max(1, int(steps))
        # v2v runs int(steps * strength) denoise steps: keep at least 2 so the motion module has something to do
        while int(steps * strength + 1e-6) < 2 and steps < 8:
            steps += 1
        kw = dict(video=frames, width=frames[0].width, height=frames[0].height, prompt=prompt, negative_prompt=negative if guidance > 1.0 else None, num_inference_steps=steps, guidance_scale=guidance,
                  strength=float(strength), generator=self._gen(seed))
        if on_step:
            def cb(p, i, t, k):
                on_step(i + 1, max(1, int(steps * strength)))
                return k
            kw["callback_on_step_end"] = cb
        return pipe(**kw).frames[0]

    # ------------------------------------------------------------------ public API
    def animate(self, image: Image.Image, prompt: str, frames: int = 16, strength: float = 0.6, seed: int = 0, size: tuple | None = None,
                steps: int | None = None, pin_ends: bool = True, on_step=None) -> list[Image.Image]:
        """A still brought to life: `frames` frames in which the picture's own details move. Lower strength = closer to the still."""
        w, h = size or image.size
        base = self._fit(image, w, h)
        n = max(8, min(int(frames), 32))
        out: list[Image.Image] = []
        with self.on_gpu() as pipe:
            for s0 in range(0, n, 16):                                   # 16 frames is the motion module's native length
                m = min(16, n - s0)
                chunk = self._run(pipe, [base] * max(m, 8), prompt, strength, steps or self.model["steps"], seed + s0, on_step=on_step)[:m]
                out += chunk
        if pin_ends:
            out = self.pin(out, base)
        return out

    def refine(self, frames: list[Image.Image], prompt: str, strength: float = 0.4, seed: int = 0, steps: int | None = None, on_step=None) -> list[Image.Image]:
        """Temporal clean-up of an existing clip (the motion module sees all frames at once, so detail and texture stay consistent)."""
        if not frames:
            return []
        w, h = frames[0].size
        src = [self._fit(f, w, h) for f in frames]
        pad = max(0, 8 - len(src))                                        # the motion module wants at least 8 frames
        seq = src + [src[-1]] * pad
        with self.on_gpu() as pipe:
            if len(seq) <= 16:
                out = self._run(pipe, seq, prompt, strength, steps or self.model["steps"], seed, on_step=on_step)
            else:                                                         # overlapping windows, cross-faded
                out = []
                step = 12
                starts = list(range(0, max(1, len(seq) - 16 + step), step))
                parts = []
                for s0 in starts:
                    s0 = min(s0, len(seq) - 16)
                    parts.append((s0, self._run(pipe, seq[s0:s0 + 16], prompt, strength, steps or self.model["steps"], seed, on_step=on_step)))
                acc = [np.zeros((h // 8 * 8, w // 8 * 8, 3), np.float32) for _ in seq]
                wsum = [0.0] * len(seq)
                for s0, chunk in parts:
                    for k, f in enumerate(chunk):
                        wt = 1.0 - abs(k - 7.5) / 9.0
                        acc[s0 + k] += np.asarray(f, np.float32) * wt
                        wsum[s0 + k] += wt
                out = [Image.fromarray(np.clip(a / max(s, 1e-6), 0, 255).astype(np.uint8)) for a, s in zip(acc, wsum)]
        out = out[:len(frames)]
        return [o.resize((w, h), Image.LANCZOS) for o in out]

    def text_to_clip(self, prompt: str, frames: int = 16, seed: int = 0, size: tuple = (512, 512), steps: int | None = None, on_step=None) -> list[Image.Image]:
        with self.on_gpu():
            w, h = size[0] // 8 * 8, size[1] // 8 * 8
            kw = dict(prompt=prompt, negative_prompt=None, num_frames=max(8, min(int(frames), 16)), width=w, height=h,
                      num_inference_steps=int(steps or self.model["steps"]), guidance_scale=1.0, generator=self._gen(seed))
            return self.t2v(**kw).frames[0]

    @staticmethod
    def pin(frames: list[Image.Image], keyframe: Image.Image, k: int = 3) -> list[Image.Image]:
        """Blend the first and last frames back toward the exact keyframe so the clip joins its neighbours without a jump."""
        out = list(frames)
        key = np.asarray(keyframe.convert("RGB").resize(frames[0].size, Image.LANCZOS), np.float32)
        n = len(out)
        for i in range(min(k, n)):
            wt = 1.0 - i / k
            for j in (i, n - 1 - i):
                a = np.asarray(out[j], np.float32)
                out[j] = Image.fromarray(np.clip(a * (1 - wt) + key * wt, 0, 255).astype(np.uint8))
        return out
