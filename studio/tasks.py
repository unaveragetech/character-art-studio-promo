"""Job bodies: batch generation, storyboard (stitch) runs and exports."""

import itertools
import logging
import math
import json
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from . import facefix, gamekit, motion, stitch, tools, flowtrans
from .refine import Inspector, merge_opts, pick_best, refine_image
from .engine import Cancelled, Engine, ease
from .store import IMG_DIR, THUMB_DIR, LIB, Store, new_id
from .styles import STYLES

UPLOAD_DIR = LIB / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

_BR = re.compile(r"\{([^{}]+)\}")
_STYLE_TEXT = {st["id"]: st["text"] for st in STYLES}


def expand_random(text: str, rng: random.Random) -> str:
    return _BR.sub(lambda m: rng.choice(m.group(1).split("|")).strip(), text)


def expand_matrix(text: str, cap=256) -> list[str]:
    parts = _BR.split(text)
    if len(parts) == 1:
        return [text]
    lits, groups = parts[0::2], [g.split("|") for g in parts[1::2]]
    out = []
    for combo in itertools.product(*groups):
        s = lits[0]
        for g, lit in zip(combo, lits[1:]):
            s += g.strip() + lit
        out.append(s)
        if len(out) >= cap:
            break
    return out


def compose_prompt(base: str, styles: list[dict]) -> str:
    parts = [base.strip().rstrip(",")]
    for s in styles or []:
        # styles arrive either with their text (Create) or as a library id (Storyboard settings)
        t = (s.get("text") or _STYLE_TEXT.get(s.get("id"), "")).strip().rstrip(",")
        if not t:
            continue
        w = float(s.get("weight", 1.0))
        parts.append(t if abs(w - 1.0) < 0.01 else f"({t}:{w:.2f})")
    return ", ".join(p for p in parts if p)


CAST_FRAMING = {
    "character": "full body, standing, neutral pose, centered, plain light grey background",
    "prop": "single object, centered, product shot, plain light grey background",
    "setting": "wide establishing shot, empty scene, no people",
}


# How strongly each kind of element pulls on a shot relative to the others (characters dominate).
KIND_WEIGHT = {"character": 1.0, "prop": 0.6, "setting": 0.45}


def shot_prompt(d: dict, i: int) -> str:
    """Final prompt for shot i: action first, then each present element's canonical wording (identical
    every time), then the scene anchor and styles. '@Name' inside a shot prompt expands in place."""
    shot, cast = d["shots"][i], d.get("cast") or []
    text, used = shot["prompt"], set()
    for c in cast:
        tag = "@" + c["name"]
        if tag in text:
            text = text.replace(tag, f"({c['desc']}:1.1)")
            used.add(c["id"])
    descs = [f"({c['desc']}:1.1)" for c in cast if c["id"] in (shot.get("cast") or []) and c["id"] not in used and c["desc"]]
    return compose_prompt(", ".join(p for p in [text, *descs, d.get("anchor", "")] if p.strip()),
                          d["settings"].get("styles"))


log = logging.getLogger("studio.tasks")


def style_hint(rec: dict) -> str:
    """The look of an existing picture in a few words: only the style tags it was made with (never the tail of its prompt, which names scenery
    and pulls the old scene back into the area being repainted)."""
    texts = [str(x.get("text") or "").strip() for x in ((rec.get("params") or {}).get("styles") or []) if isinstance(x, dict)]
    texts = [t for t in texts if t]
    return (", ".join(texts)[:200] + ", " if texts else "") + "matching style and lighting"


class Studio:
    def __init__(self, engine: Engine, store: Store):
        self.engine, self.store = engine, store
        self.inspector = Inspector()
        self.video = None                 # studio.video.VideoEngine, attached by the server

    # ------------------------------------------------------------ quality loop
    def finalize(self, job, img, q, rprompt, rseed, gen_params, **meta):
        """Run the quality loop (if enabled) and save. When regions were repaired the untouched render is kept
        as a 'raw' image and the repaired one points at it via `parent` (before/after in the lightbox)."""
        o = merge_opts(q)
        report, final = None, img
        if o["enabled"]:
            final, report = refine_image(
                self.engine, self.inspector, img, rprompt, o, gen_params, rseed,
                progress=lambda m: job.update(message=m), cancelled=lambda: job.cancelled)
        params = dict(meta.pop("params", {}) or {})
        if report:
            params["refine"] = report
        if report and report["fixed"] > 0:
            raw_meta = {k: v for k, v in meta.items() if k not in ("kind", "parent")}
            raw = self.save_image(img, kind="raw", params={k: v for k, v in params.items() if k != "refine"}, **raw_meta)
            params["init_parent"] = meta.get("parent")
            return self.save_image(final, parent=raw["id"], params=params, **{k: v for k, v in meta.items() if k != "parent"})
        return self.save_image(final, params=params, **meta)

    # ------------------------------------------------------------ modification tools
    def _derive(self, rec: dict, img, tool: str, extra: dict | None = None, **kw):
        params = {k: v for k, v in rec["params"].items() if k not in ("refine", "best_of", "init_parent")}
        params.update(tool=tool, **(extra or {}))
        return self.save_image(img, kind="image", prompt=kw.pop("prompt", rec["prompt"]), negative=rec["negative"],
                               seed=kw.pop("seed", rec["seed"]), params=params, project=rec["project"],
                               tags=rec["tags"], parent=rec["id"], **kw)

    def _source(self, spec: dict):
        rec = self.store.get_image(spec["id"])
        img = self.load_image(spec["id"])
        if not rec or img is None:
            raise ValueError("Source image not found")
        return rec, img

    def run_upscale(self, job, spec: dict):
        rec, img = self._source(spec)
        src = self.load_keep_alpha(spec["id"])
        alpha = src.split()[-1] if src is not None and src.mode == "RGBA" else None
        scale = float(spec.get("scale", 2))
        job.update(total=1, message=f"Upscaling ×{scale:g}")
        t0 = time.time()
        out = tools.upscale(
            self.engine, img, scale, rec["prompt"] or "", strength=float(spec.get("strength", 0.3)),
            seed=int(rec["seed"] or 0), sharpen=float(spec.get("sharpen", 0.0)),
            progress=lambda d, t: job.update(message=f"Refining tile {d}/{t}", done=0, total=1), cancelled=lambda: job.cancelled,
            steps=spec.get("steps"))
        if alpha is not None:                                   # transparent sprite: upscale the colour, resample the alpha
            out = out.convert("RGBA")
            out.putalpha(alpha.resize(out.size, Image.LANCZOS))
        new = self._derive(rec, out, "upscale", {"scale": scale, "refine_strength": spec.get("strength", 0.3)},
                           gen_ms=int((time.time() - t0) * 1000))
        job.image(new)
        job.update(done=1)

    def run_facefix(self, job, spec: dict):
        """Face detail pass on a library image (Edit > Faces)."""
        from . import facefix
        rec, img = self._source(spec)
        job.update(total=1, message="Finding faces")
        t0 = time.time()
        out, found = facefix.fix_faces(self.engine, img, rec["prompt"] or "", strength=float(spec.get("strength", 0.5)), seed=int(spec.get("seed") or rec["seed"] or 0),
                                       max_faces=int(spec.get("max_faces", 4)), progress=lambda m: job.update(message=m), cancelled=lambda: job.cancelled)
        if not found:
            raise ValueError("No small faces found to improve (faces that are already large are left alone).")
        new = self._derive(rec, out, "facefix", {"faces": found, "face_strength": float(spec.get("strength", 0.5))}, gen_ms=int((time.time() - t0) * 1000))
        job.image(new)
        job.update(done=1)

    def run_edit(self, job, spec: dict):
        import base64
        import io
        rec, img = self._source(spec)
        raw = spec["mask"].split(",", 1)[-1]
        alpha = Image.open(io.BytesIO(base64.b64decode(raw))).convert("L")   # painted = white on black
        user = (spec.get("prompt") or "").strip()
        base = rec["prompt"] or ""
        strength = float(spec.get("strength", 0.8))
        if not user:
            prompt = base
        elif strength >= 0.9:
            # painting NEW content: the old picture's whole prompt would drown the request (the model repaints "more park"), so keep only its look
            prompt = f"({user}:1.4), {style_hint(rec)}" if spec.get("blend_original", True) else f"({user}:1.4)"
        else:
            prompt = f"({user}:1.4), {base}" if spec.get("blend_original", True) else user
        count = max(1, min(int(spec.get("count", 1)), 8))
        rng = random.Random(spec.get("seed") or None)
        job.update(total=count, message="Editing")
        for n in range(count):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            t0 = time.time()
            out = tools.edit_region(self.engine, img, alpha, prompt, strength=strength, seed=seed, context=float(spec.get("context", 0.25)),
                                    seamless=bool(spec.get("seamless", True)))
            new = self._derive(rec, out, "edit", {"edit_prompt": user, "edit_strength": spec.get("strength", 0.8)},
                               seed=seed, gen_ms=int((time.time() - t0) * 1000))
            job.image(new)
            job.update(done=n + 1)

    def run_sticker(self, job, spec: dict):
        """Add something to a picture as a sticker: generate it separately (or take any library image), cut it out, fit it into the painted area."""
        import base64
        import io
        from . import gamekit
        rec, img = self._source(spec)
        raw = spec["mask"].split(",", 1)[-1]
        alpha = Image.open(io.BytesIO(base64.b64decode(raw))).convert("L").resize(img.size, Image.BILINEAR)
        bbox = alpha.point(lambda v: 255 if v > 24 else 0).getbbox()
        if not bbox:
            raise ValueError("The mask is empty - paint the area where the sticker should go.")
        user = (spec.get("prompt") or "").strip()
        sid = spec.get("sticker_id")
        if not sid and not user:
            raise ValueError("Describe what to add, or choose an existing image to use as the sticker.")
        count = max(1, min(int(spec.get("count", 1)), 4))
        rng = random.Random(spec.get("seed") or None)
        job.update(total=count, message="Making the sticker")
        given = None
        if sid:
            src = self.load_keep_alpha(sid)
            if src is None:
                raise ValueError("sticker image not found")
            opaque = src.mode == "RGB" or int(np.asarray(src.convert("RGBA"))[..., 3].min()) > 250
            given = gamekit.remove_background(src, "auto")[0] if opaque else src.convert("RGBA")
            given, _ = tools._autocrop(given)
        for n in range(count):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            t0 = time.time()
            info = {}
            if given is not None:
                sticker = given
            else:
                sticker, info = tools.make_sticker(self.engine, user, bbox[2] - bbox[0], bbox[3] - bbox[1], seed, self.engine.model,
                                                   progress=lambda m: job.update(message=m), cancelled=lambda: job.cancelled)
            job.update(message="Placing it in the picture")
            out = tools.add_sticker(self.engine, img, alpha, sticker, user, rotate=float(spec.get("rotate", 0)), flip=bool(spec.get("flip", False)),
                                    scale=float(spec.get("scale", 1.0)), anchor=spec.get("anchor", "center"), shadow=float(spec.get("shadow", 0.35)),
                                    match=float(spec.get("match", 0.35)), harmonize=float(spec.get("harmonize", 0.3)), seed=seed)
            new = self._derive(rec, out, "sticker", {"sticker_prompt": user, "sticker_id": sid, "sticker": info}, seed=seed, gen_ms=int((time.time() - t0) * 1000))
            job.image(new)
            if given is None:
                srec = self.save_image(sticker, kind="asset", prompt=user, seed=seed, params={"tool": "sticker", "cutout": info}, project=rec["project"],
                                       tags=["sticker"], parent=rec["id"])
                job.image(srec)
            job.update(done=n + 1)

    def run_extend(self, job, spec: dict):
        rec, img = self._source(spec)
        user = (spec.get("prompt") or "").strip()
        prompt = f"({user}:1.3), {rec['prompt'] or ''}" if user else (rec["prompt"] or "")
        grow = [int(spec.get(k, 0)) for k in ("left", "top", "right", "bottom")]
        if not any(grow):
            raise ValueError("Choose how far to extend at least one side")
        job.update(total=1, message="Extending canvas")
        t0 = time.time()
        out = tools.extend(self.engine, img, *grow, prompt, strength=float(spec.get("strength", 0.92)), seed=int(rec["seed"] or 0),
                           progress=lambda d, t: job.update(message=f"Painting border tile {d}/{t}"), cancelled=lambda: job.cancelled)
        new = self._derive(rec, out, "extend", {"extend": grow}, gen_ms=int((time.time() - t0) * 1000))
        job.image(new)
        job.update(done=1)

    def run_variations(self, job, spec: dict):
        rec, img = self._source(spec)
        count = max(1, min(int(spec.get("count", 4)), 12))
        center, spread = float(spec.get("strength", 0.5)), float(spec.get("spread", 0.2))
        job.update(total=count, message="Making variations")
        rng = random.Random()
        w, h = img.size
        w, h = max(256, min(768, round(w / 64) * 64)), max(256, min(768, round(h / 64) * 64))
        for n in range(count):
            if job.cancelled:
                raise Cancelled()
            st = min(0.95, max(0.15, center + spread * ((n / max(1, count - 1)) * 2 - 1)))
            seed = rng.randint(0, 2**31 - 1)
            t0 = time.time()
            out = self.engine.generate(dict(prompt=rec["prompt"] or "", width=w, height=h, steps=4, seed=seed, init=img,
                                            strength=st, scheduler=rec["params"].get("scheduler", "euler_a")),
                                       on_step=lambda a, b: job.step(a, b))
            new = self._derive(rec, out, "variation", {"variation_strength": round(st, 2)}, seed=seed,
                               gen_ms=int((time.time() - t0) * 1000))
            job.image(new)
            job.update(done=n + 1)

    def run_refine(self, job, spec: dict):
        """Manual repair of existing images: results are new images whose parent is the original."""
        ids = spec.get("ids") or []
        q = dict(spec.get("quality") or {}, enabled=True)
        job.update(total=len(ids), message="Repairing")
        for n, iid in enumerate(ids):
            if job.cancelled:
                raise Cancelled()
            rec = self.store.get_image(iid)
            img = self.load_image(iid)
            if not rec or img is None:
                continue
            job.update(message=f"Inspecting image {n + 1}/{len(ids)}")
            out, report = refine_image(
                self.engine, self.inspector, img, rec["prompt"] or "", merge_opts(q), rec["params"], rec["seed"] or 0,
                progress=lambda m: job.update(message=m), cancelled=lambda: job.cancelled)
            if report["fixed"] > 0:
                params = dict(rec["params"], refine=report, init_parent=None)
                new = self.save_image(out, kind=rec["kind"] if rec["kind"] in ("image", "keyframe") else "image",
                                      prompt=rec["prompt"], negative=rec["negative"], seed=rec["seed"], params=params,
                                      project=rec["project"], tags=rec["tags"], parent=iid, gen_ms=report["ms"])
                job.image(new)
            else:
                job.update(message="Nothing needed repair")
            job.update(done=n + 1)

    # ------------------------------------------------------------ saving
    def save_image(self, img: Image.Image, **meta) -> dict:
        iid = new_id()
        fmt = meta.pop("fmt", "png")
        fname = f"{time.strftime('%Y%m%d_%H%M%S')}_{iid}.{fmt}"
        info = PngInfo()
        info.add_text("parameters", json.dumps({k: meta.get(k) for k in ("prompt", "negative", "seed", "params")}))
        img.save(IMG_DIR / fname, pnginfo=info)
        thumb = gamekit.on_checker(img) if img.mode == "RGBA" else img.convert("RGB")   # transparency shown on a checkerboard
        thumb.thumbnail((420, 420))
        tname = f"{iid}.webp"
        thumb.save(THUMB_DIR / tname, quality=84)
        return self.store.add_image(id=iid, file=fname, thumb=tname, w=img.width, h=img.height, **meta)

    def load_keep_alpha(self, ref: str) -> Image.Image | None:
        """Like load_image but keeps transparency (RGBA) for sprites and cut-outs."""
        rec = self.store.get_image(ref) if ref else None
        if not rec:
            return None
        im = Image.open(IMG_DIR / rec["file"])
        has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
        return im.convert("RGBA") if has_alpha else im.convert("RGB")

    def load_image(self, ref: dict | str) -> Image.Image | None:
        if isinstance(ref, dict):
            if ref.get("upload_id"):
                p = UPLOAD_DIR / f"{Path(ref['upload_id']).name}"
                return Image.open(p).convert("RGB") if p.exists() else None
            ref = ref.get("image_id")
        rec = self.store.get_image(ref) if ref else None
        return Image.open(IMG_DIR / rec["file"]).convert("RGB") if rec else None

    # ------------------------------------------------------------ generate
    def run_generate(self, job, spec: dict):
        eng = self.engine
        rng = random.Random()
        count = max(1, min(int(spec.get("count", 1)), 500))
        base = spec.get("prompt", "").strip()
        if not base:
            raise ValueError("Prompt is empty")
        variants = expand_matrix(base) if spec.get("matrix") else [None]
        total = len(variants) * count
        init = self.load_image(spec["init"]) if spec.get("init") else None
        seed0 = int(spec.get("seed") or rng.randint(0, 2**31 - 1))
        mode = spec.get("seed_mode", "random")
        job.update(total=total, message="Generating")
        n = 0
        for variant in variants:
            for _ in range(count):
                if job.cancelled:
                    raise Cancelled()
                text = variant if variant is not None else expand_random(base, rng)
                seed = {"fixed": seed0, "increment": seed0 + n}.get(mode) or rng.randint(0, 2**31 - 1)
                final = compose_prompt(text, spec.get("styles"))
                p = {
                    "prompt": final, "negative": spec.get("negative", ""),
                    "width": spec["width"], "height": spec["height"],
                    "steps": spec.get("steps", 2), "guidance": spec.get("guidance", 0.0),
                    "seed": seed, "scheduler": spec.get("scheduler", "euler_a"),
                    "clip_skip": spec.get("clip_skip", 1),
                    "init": init, "strength": spec.get("strength", 0.6),
                    "hires": spec.get("hires"),
                }
                q = merge_opts(spec.get("quality"))
                t0 = time.time()
                tries = max(1, int(q["best_of"])) if q["enabled"] else 1
                cands = []
                for ci in range(tries):
                    if job.cancelled:
                        raise Cancelled()
                    if tries > 1:
                        job.update(message=f"Candidate {ci + 1}/{tries}")
                    pc = dict(p, seed=seed + ci * 7919)
                    cands.append((eng.generate(pc, on_step=lambda s, t: job.step(s, t)), pc["seed"]))
                best_log = None
                if tries > 1 and self.inspector.available():
                    bi, best_log = pick_best(self.inspector, [c[0] for c in cands], final, progress=lambda m: job.update(message=m))
                else:
                    bi = 0
                img, seed = cands[bi]
                if spec.get("face_detail"):
                    try:
                        job.update(message="Face detail")
                        img, _faces = facefix.fix_faces(self.engine, img, p["prompt"], strength=float(spec.get("face_strength", 0.5)), seed=int(seed or 0),
                                                        progress=lambda m_: job.update(message=m_), cancelled=lambda: job.cancelled)
                    except Cancelled:
                        raise
                    except Exception:   # noqa: BLE001
                        log.exception("face detail pass failed")
                ms = int((time.time() - t0) * 1000)
                params = {k: v for k, v in p.items() if k not in ("init", "prompt", "negative")}
                params.update(base_prompt=text, styles=spec.get("styles"), has_init=init is not None, seed=seed)
                if best_log:
                    params["best_of"] = {"n": tries, "picked": bi + 1, "log": best_log}
                rec = self.finalize(
                    job, img, q, final, seed, p, kind="image", prompt=final, negative=p["negative"], seed=seed,
                    params=params, gen_ms=ms, project=spec.get("project"), tags=spec.get("tags") or [],
                    parent=(spec.get("init") or {}).get("image_id"))
                n += 1
                job.image(rec)
                job.update(done=n)

    # ------------------------------------------------------------ clips (video model)
    def save_clip(self, frames, fps: int, prompt: str, parent: dict | None = None, tags=None, project=None, params=None, loop: str = "loop") -> dict:
        """Save a frame list as a GIF and an MP4 library asset (kind 'anim'); returns {"gif": rec, "mp4": rec or None}."""
        frames = [f.convert("RGB") for f in frames]
        if loop == "pingpong" and len(frames) > 2:
            frames = frames + frames[-2:0:-1]
        ms = max(20, int(1000 / max(1, fps)))
        base = dict(prompt=prompt, project=project or (parent or {}).get("project"), parent=(parent or {}).get("id"), tags=sorted(set(tags or [])))
        gid = new_id()
        gname = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        stitch.save_gif(frames, [ms] * len(frames), IMG_DIR / gname, loop=loop != "once")
        th = frames[0].copy()
        th.thumbnail((420, 420))
        th.save(THUMB_DIR / f"{gid}.webp", quality=84)
        out = {"gif": self.store.add_image(id=gid, file=gname, thumb=f"{gid}.webp", w=frames[0].width, h=frames[0].height, kind="anim",
                                          params={"format": "gif", "frames": len(frames), "fps": fps, "tool": "animate", **(params or {})}, **base), "mp4": None}
        mid = new_id()
        mname = f"{time.strftime('%Y%m%d_%H%M%S')}_{mid}.mp4"
        if stitch.save_mp4(frames, [1] * len(frames), fps, IMG_DIR / mname):
            th.save(THUMB_DIR / f"{mid}.webp", quality=84)
            out["mp4"] = self.store.add_image(id=mid, file=mname, thumb=f"{mid}.webp", w=frames[0].width, h=frames[0].height, kind="anim",
                                              params={"format": "mp4", "frames": len(frames), "fps": fps, "tool": "animate", **(params or {})}, **base)
        return out

    def run_animate(self, job, spec: dict):
        """Bring a library image to life with the video model (AnimateDiff-Lightning)."""
        if self.video is None:
            raise RuntimeError("video model not available")
        rec = self.store.get_image(spec["asset_id"])
        if not rec:
            raise ValueError("image not found")
        img = self.load_image(rec["id"])
        frames = int(spec.get("frames", 16))
        fps = int(spec.get("fps", 12))
        strength = float(spec.get("strength", 0.65))
        prompt = (spec.get("prompt") or "").strip() or (rec.get("prompt") or "")
        motion_words = (spec.get("motion") or "gentle natural motion, wind in hair and clothes, drifting light, cinematic").strip()
        job.update(total=1, message="Bringing the picture to life")
        clip = self.video.animate(img, f"{motion_words}, {prompt}", frames=frames, strength=strength, seed=int(spec.get("seed") or rec.get("seed") or 0),
                                  size=img.size, steps=spec.get("steps"), on_step=lambda s, t: job.step(s, t))
        out = self.save_clip(clip, fps, prompt, parent=rec, tags=["clip"], params={"strength": strength, "model": (self.video.model or {}).get("id")},
                             loop=spec.get("loop", "loop"))
        job.image(out["gif"])
        if out["mp4"]:
            job.image(out["mp4"])
        job.update(done=1)

    # ------------------------------------------------------------ storyboard
    def run_stitch(self, job, spec: dict):
        eng = self.engine
        pid = spec["project_id"]
        proj = self.store.get_project(pid)
        if not proj:
            raise ValueError("Storyboard not found")
        d = proj["data"]
        S, shots = d["settings"], d["shots"]
        n = len(shots)
        stage = spec.get("stage", "all")
        only = spec.get("indices")
        reseed = bool(spec.get("reseed"))
        rng = random.Random()
        cast = d.setdefault("cast", [])
        cast_by_id = {c["id"]: c for c in cast}
        continuity = bool(S.get("continuity", True))
        styles = S.get("styles") or []

        def prompt_of(i):
            return shot_prompt(d, i)

        def cast_refs(i, weight=1.0):
            out = []
            for cid in shots[i].get("cast") or []:
                el = cast_by_id.get(cid)
                img = self.load_image(el["ref_image_id"]) if el and el.get("ref_image_id") else None
                if img is not None:
                    out.append((img, weight * KIND_WEIGHT.get(el.get("kind", "character"), 1.0)))
            return out

        common = {
            "width": S["width"], "height": S["height"], "steps": S.get("steps", 2),
            "scheduler": S.get("scheduler", "euler_a"), "clip_skip": S.get("clip_skip", 1), "guidance": float(S.get("guidance", 0.0)),
        }
        cast_todo = []
        if stage in ("cast",) or (stage in ("all", "keyframes") and continuity):
            wanted = spec.get("cast_ids")
            cast_todo = [c for c in cast if (c["id"] in wanted if wanted else not c.get("ref_image_id"))]
        kf_targets = [i for i in range(n) if only is None or i in only] if stage in ("all", "keyframes") else []
        def pair_cfg(i):
            ov = (d.get("pair_overrides") or {}).get(str(i), {})
            return {"method": ov.get("method", S.get("trans_method", "morph")),
                    "frames": int(ov.get("frames", S.get("trans_frames", 4))),
                    "effect": ov.get("effect", S.get("trans_effect", "fade"))}

        pairs = []
        if stage in ("all", "transitions"):
            pairs = [i for i in range(n - 1) if only is None or i in only or (i + 1) in only]
        alive = S.get("motion") == "alive" or stage == "animate"
        animate_wanted = (stage == "animate" or (stage == "all" and alive)) and self.video is not None
        n_animate = len([i for i in range(n) if only is None or i in only]) if animate_wanted else 0
        total = (len(cast_todo) * 3 + len(kf_targets) + n_animate + sum(pair_cfg(i)["frames"] for i in pairs)
                 + (1 if stage != "cast" else 0))
        job.update(total=total, done=0, message="Storyboard")
        done = 0

        def get_img(i):
            return self.load_image(shots[i]["image_id"]) if shots[i].get("image_id") else None

        # ---- cast looks: candidates for each element's canonical reference
        for el in cast_todo:
            el["candidates"] = []
            for k in range(3):
                if job.cancelled:
                    raise Cancelled()
                job.update(message=f"Designing look: {el['name']} ({k + 1}/3)")
                seed = rng.randint(0, 2**31 - 1)
                framing = CAST_FRAMING.get(el.get("kind", "character"), CAST_FRAMING["character"])
                pr = compose_prompt(f"{el['desc']}, {framing}", styles)
                t0 = time.time()
                img = eng.generate(dict(common, prompt=pr, negative="", guidance=0.0, seed=seed),
                                   on_step=lambda s_, t_: job.step(s_, t_))
                rec = self.save_image(img, kind="cast", prompt=pr, seed=seed, project=pid,
                                      params=dict(common, cast=el["id"], name=el["name"]),
                                      gen_ms=int((time.time() - t0) * 1000))
                el["candidates"].append(rec["id"])
                job.image(rec)
                done += 1
                job.update(done=done)
            el["ref_image_id"] = el["candidates"][0]
            self.store.save_project(pid, proj["name"], d)

        # ---- keyframes
        mode = S.get("kf_mode", "shared")
        if not d.get("base_seed") or (spec.get("stage") == "all" and only is None and reseed):
            d["base_seed"] = int(S["seed"]) if S.get("seed_mode") == "fixed" and S.get("seed") else rng.randint(0, 2**31 - 1)
        for i in kf_targets:
            if job.cancelled:
                raise Cancelled()
            job.update(message=f"Keyframe {i + 1}/{n}: {shots[i].get('caption', '')}")
            if reseed or not shots[i].get("seed"):
                shots[i]["seed"] = rng.randint(0, 2**31 - 1) if mode == "independent" or (reseed and only) else d["base_seed"]
            p = dict(common, prompt=prompt_of(i), negative="", guidance=0.0, seed=shots[i]["seed"])
            ref = None
            if mode == "chained" and i > 0:
                ref = get_img(0 if S.get("chain_ref", "first") == "first" else i - 1)
            if ref is not None:
                p.update(init=ref, strength=float(S.get("kf_strength", 0.75)))
            if continuity:
                refs = cast_refs(i)
                prev = get_img(i - 1) if i > 0 and float(S.get("prev_strength", 0.35)) > 0.01 else None
                if prev is not None:
                    refs.append((prev, float(S.get("prev_strength", 0.35))))
                if refs:
                    p.update(refs=refs, ref_strength=float(S.get("cast_strength", 1.0)))
            t0 = time.time()
            img = eng.generate(p, on_step=lambda s, t: job.step(s, t))
            if S.get("face_detail", True):
                try:
                    job.update(message=f"Face detail: shot {i + 1}")
                    img, _faces = facefix.fix_faces(eng, img, p["prompt"], strength=float(S.get("face_strength", 0.5)), seed=int(p["seed"] or 0),
                                                    progress=lambda m_: job.update(message=m_), cancelled=lambda: job.cancelled)
                except Cancelled:
                    raise
                except Exception:       # noqa: BLE001  (offline first run, detector problem ...): the keyframe is still fine without it
                    log.exception("face detail pass failed for shot %s", i)
            old = shots[i].get("image_id")
            rec = self.finalize(
                job, img, S.get("quality"), p["prompt"], p["seed"], common, kind="keyframe", prompt=p["prompt"],
                seed=p["seed"], project=pid,
                params=dict(common, shot=i, caption=shots[i].get("caption"), refs=len(p.get("refs") or [])),
                gen_ms=int((time.time() - t0) * 1000))
            if old:
                self.store.delete_image(old)
            shots[i]["image_id"] = rec["id"]
            job.image(rec)
            done += 1
            job.update(done=done)
            self.store.save_project(pid, proj["name"], d)

        # ---- living shots: the video model animates each keyframe into a short clip that starts and ends on the keyframe
        # (decided here, after the keyframes exist: on a fresh storyboard they were only just generated)
        animate_idx = [i for i in range(n) if shots[i].get("image_id") and (only is None or i in only)] if animate_wanted else []
        if animate_idx:
            d.setdefault("clips", {})
            fps_ = max(1, int(S.get("fps", 12)))
            nfr = max(8, min(32, round(int(S.get("hold_ms", 700)) / (1000 / fps_))))
            lead = (S.get("alive_prompt") or "gentle natural motion, wind in hair and clothes, drifting light, cinematic").strip()
            sess = self.video.session()
            sess.__enter__()
            for i in animate_idx:
                if job.cancelled:
                    sess.__exit__(None, None, None)
                    raise Cancelled()
                job.update(message=f"Bringing shot {i + 1} to life")
                img = get_img(i)
                clip = self.video.animate(img, f"{lead}, {prompt_of(i)}", frames=nfr, strength=float(S.get("alive_strength", 0.65)), seed=int(shots[i]["seed"] or 0),
                                          size=img.size, on_step=lambda s_, t_: job.step(s_, t_))
                if S.get("face_detail", True):
                    clip = facefix.restore_faces(clip, [img] * len(clip))     # everything moves except the face, which stays as sharp as the keyframe
                for old in d["clips"].get(str(i), []):
                    self.store.delete_image(old)
                d["clips"][str(i)] = [self.save_image(f, kind="clip", prompt=prompt_of(i), seed=shots[i]["seed"], project=pid,
                                                      params={"shot": i, "clip": True})["id"] for f in clip]
                done += 1
                job.update(done=done)
                self.store.save_project(pid, proj["name"], d)
            sess.__exit__(None, None, None)

        # ---- transitions
        d.setdefault("trans", {})
        # flow transitions that use the video model are refined together in ONE swap of image engine <-> video model
        vmap = {}
        vpairs = [i for i in pairs if pair_cfg(i)["method"] == "flow" and pair_cfg(i)["frames"] >= 1 and S.get("trans_video", True)
                  and self.video is not None and get_img(i) is not None and get_img(i + 1) is not None]
        if vpairs:
            sess = self.video.session()
            sess.__enter__()
            try:
                for i in vpairs:
                    ia_, ib_, m_ = get_img(i), get_img(i + 1), pair_cfg(i)["frames"]
                    job.update(message=f"Transition {i + 1}→{i + 2}: tracking camera, then temporal repaint with the video model")
                    plan_ = flowtrans.analyze(ia_, ib_)
                    ease_ = S.get("ease", "in_out")
                    if plan_.mode == "dissolve":
                        # Nothing to track: a gentle repaint would leave a ghosted dissolve and a cut. Let the video model GENERATE the in-between instead:
                        # a full crossfade repainted at high strength with a "A becoming B" prompt evolves continuously from one shot into the other.
                        comps_ = [Image.blend(ia_, ib_.resize(ia_.size, Image.LANCZOS), ease(kk / (m_ + 1), ease_)) for kk in range(1, m_ + 1)]
                        words = lambda t, n=12: " ".join(re.sub(r"\s+", " ", str(t or "")).split()[:n])
                        prompt_i = f"{words(shots[i]['prompt'])} becoming {words(shots[i + 1]['prompt'])}"
                        strength_i = float(S.get("trans_morph_strength", 0.75))
                    else:
                        comps_ = [flowtrans.render(plan_, ease(kk / (m_ + 1), ease_), ia_.size) for kk in range(1, m_ + 1)]
                        prompt_i, strength_i = prompt_of(i + 1), float(S.get("trans_video_strength", 0.35))
                    ctxn = 4                          # a few frames of each keyframe around the move give the motion module context
                    seq_in = [ia_] * ctxn + comps_ + [ib_.resize(ia_.size, Image.LANCZOS)] * ctxn
                    try:
                        out_ = self.video.refine(seq_in, prompt_i, strength=strength_i, seed=int(shots[i]["seed"] or 0), on_step=lambda s_, t_: job.step(s_, t_))
                        if S.get("face_detail", True) and plan_.mode != "dissolve":
                            out_ = facefix.restore_faces(out_, seq_in)        # the repaint must not soften the faces the keyframes already have
                        vmap[i] = (plan_, out_[ctxn:ctxn + m_])
                    except Exception:       # noqa: BLE001  (out of memory ...): fall back to the per-frame repaint for this pair
                        log.exception("video refine failed; using per-frame repaint")
            finally:
                sess.__exit__(None, None, None)
        for i in pairs:
            cfg = pair_cfg(i)
            m, method = cfg["frames"], cfg["method"]
            ia, ib = get_img(i), get_img(i + 1)
            for old in d["trans"].get(str(i), []):
                self.store.delete_image(old)
            d["trans"][str(i)] = []
            if ia is None or ib is None or m <= 0:
                done += m
                continue
            A = {"prompt": prompt_of(i), "seed": shots[i]["seed"]}
            B = {"prompt": prompt_of(i + 1), "seed": shots[i + 1]["seed"]}
            plan = None
            if method == "flow":
                job.update(message=f"Transition {i + 1}→{i + 2}: tracking camera and motion")
                plan = vmap[i][0] if i in vmap else flowtrans.analyze(ia, ib)
                d.setdefault("trans_info", {})[str(i)] = {"mode": plan.mode, "align_err": round(plan.align_err, 3), "inliers": plan.inliers,
                                                          "repaint": ("video-morph" if (i in vmap and plan.mode == "dissolve") else "video" if i in vmap else "frame")}
            refined = vmap[i][1] if i in vmap else None
            for k in range(1, m + 1):
                if job.cancelled:
                    raise Cancelled()
                job.update(message=f"Transition {i + 1}→{i + 2}  frame {k}/{m}")
                t = ease(k / (m + 1), S.get("ease", "in_out"))
                t0 = time.time()
                tc = dict(common)
                if continuity and method not in ("fade", "effect"):
                    tc.update(refs=[(ia, max(.05, 1 - t)), (ib, max(.05, t))] + cast_refs(i, .8) + cast_refs(i + 1, .8),
                              ref_strength=float(S.get("trans_ref", 1.0)))
                if method == "fade":
                    img = Image.blend(ia, ib.resize(ia.size, Image.LANCZOS), t)
                elif method == "effect":
                    img = motion.effect(cfg["effect"], ia, ib, k / (m + 1))
                elif method == "flow" and refined is not None:
                    img = refined[k - 1]
                elif method == "flow":
                    comp = flowtrans.render(plan, t, ia.size)
                    img = eng.blend_refine(ia, ib, A, B, t, tc, float(S.get("trans_strength", 0.35)), on_step=lambda s, tt: job.step(s, tt),
                                           mix=comp, seed=int(A["seed"]))
                elif method == "blend":
                    img = eng.blend_refine(ia, ib, A, B, t, tc, float(S.get("trans_strength", 0.5)),
                                           on_step=lambda s, tt: job.step(s, tt))
                else:
                    img = eng.morph(A, B, t, tc, on_step=lambda s, tt: job.step(s, tt))
                rec = self.save_image(
                    img, kind="frame", prompt=f"{A['prompt']}  →  {B['prompt']}", seed=A["seed"], project=pid,
                    params=dict(common, pair=i, t=round(t, 4), method=method, effect=cfg["effect"] if method == "effect" else None), gen_ms=int((time.time() - t0) * 1000))
                d["trans"][str(i)].append(rec["id"])
                job.image(rec)
                done += 1
                job.update(done=done)
            self.store.save_project(pid, proj["name"], d)

        self.store.save_project(pid, proj["name"], d)       # also persists cleared (hard-cut) pairs

        # ---- assemble
        if stage != "cast" and stage in ("all", "transitions", "assemble") and spec.get("assemble", True):
            job.update(message="Assembling exports")
            self.assemble(pid, job=job)
        job.update(done=total)

    def sequence(self, d: dict):
        """Ordered [(image_id, is_keyframe, caption)] for the storyboard."""
        seq = []
        for i, s in enumerate(d["shots"]):
            if s.get("image_id"):
                seq.append((s["image_id"], True, s.get("caption") or f"Shot {i + 1}", i))
            if i < len(d["shots"]) - 1:
                for fid in d.get("trans", {}).get(str(i), []):
                    seq.append((fid, False, None, i))
        return seq

    def assemble(self, pid: str, job=None, opts: dict | None = None) -> dict:
        proj = self.store.get_project(pid)
        d = proj["data"]
        S = dict(d["settings"], **(opts or {}))
        seq = self.sequence(d)
        if len(seq) < 1:
            raise ValueError("Nothing to assemble — generate keyframes first.")
        imgs = []
        for iid, _, _, _ in seq:
            rec = self.store.get_image(iid)
            imgs.append(Image.open(IMG_DIR / rec["file"]).convert("RGB"))
        fps = max(1, int(S.get("fps", 12)))
        frame_ms = int(1000 / fps)
        hold_ms = int(S.get("hold_ms", 700))
        loop = S.get("loop", "loop")
        smooth = max(1, min(4, int(S.get("smooth", 1))))
        frames, durs, roles = [], [], []
        for img, (_, is_key, _, si) in zip(imgs, seq):
            if is_key:
                mot = d["shots"][si].get("motion") or S.get("motion", "none")
                if mot == "alive" and (d.get("clips") or {}).get(str(si)):
                    for cid in d["clips"][str(si)]:
                        frames.append(self.load_image(cid).convert("RGB")), durs.append(frame_ms), roles.append("alive")
                elif mot not in ("none", "alive") and hold_ms >= 3 * frame_ms:
                    nkb = min(60, max(3, round(hold_ms / frame_ms)))
                    for f in motion.ken_burns(img, mot, float(S.get("motion_amount", 0.12)), nkb, si):
                        frames.append(f), durs.append(frame_ms), roles.append("kb")
                else:
                    frames.append(img), durs.append(hold_ms), roles.append("hold")
            else:
                frames.append(img), durs.append(frame_ms), roles.append("trans")
        # Carry the camera through transitions: a shot's slow move ends zoomed/panned, the next one starts at its own beginning, and the
        # transition frames are built from the plain keyframes. Without this every junction pops. Blend the two camera states over the transition.
        if hold_ms >= 3 * frame_ms:
            def cam_of(si, end):
                mot = d["shots"][si].get("motion") or S.get("motion", "none")
                if mot in ("none", "alive"):
                    return None
                return motion.kb_edge_state(mot, float(S.get("motion_amount", 0.12)), end, si, *frames[0].size)
            counts, seen = {}, {}
            for (_, is_key, _, si) in seq:
                if not is_key:
                    counts[si] = counts.get(si, 0) + 1
            for n_i, (img, (_, is_key, _, si)) in enumerate(zip(imgs, seq)):
                if is_key:
                    continue
                k = seen[si] = seen.get(si, 0) + 1
                c0, c1 = cam_of(si, True), cam_of(si + 1, False)
                if c0 is None and c1 is None:
                    continue
                c0, c1 = c0 or (1.0, frames[0].width / 2, frames[0].height / 2), c1 or (1.0, frames[0].width / 2, frames[0].height / 2)
                tt = k / (counts[si] + 1)
                z = math.exp((1 - tt) * math.log(c0[0]) + tt * math.log(c1[0]))
                cx, cy = (1 - tt) * c0[1] + tt * c1[1], (1 - tt) * c0[2] + tt * c1[2]
                idx = [j for j, r in enumerate(roles) if r == "trans"][sum(counts[x] for x in counts if x < si) + k - 1]
                frames[idx] = Image.fromarray(motion.apply_camera(np.asarray(frames[idx].convert("RGB")), z, cx, cy))
        if loop == "pingpong" and len(frames) > 2:
            order = list(range(len(frames))) + list(range(len(frames) - 2, 0, -1))
            frames, durs, roles = [frames[i] for i in order], [durs[i] for i in order], [roles[i] for i in order]
        out_fps = fps
        if smooth > 1:
            if job:
                job.update(message=f"Smoothing ×{smooth} with optical flow")
            nf, nd, nr = [], [], []
            for i, f in enumerate(frames):
                nf.append(f), nd.append(durs[i] if roles[i] == "hold" else max(1, frame_ms // smooth)), nr.append(roles[i])
                if i + 1 < len(frames) and "trans" in (roles[i], roles[i + 1]):
                    for g in flowtrans.interpolate_frames(f, frames[i + 1], smooth - 1):
                        nf.append(g), nd.append(max(1, frame_ms // smooth)), nr.append("trans")
            frames, durs, roles = nf, nd, nr
            out_fps = fps * smooth
        frame_ms_out = 1000 / out_fps
        outs = {}
        for old in (d.get("outputs") or {}).values():
            self.store.delete_image(old)

        def sheet(kind_name: str, img: Image.Image) -> str:
            rec = self.save_image(img, kind="sheet", project=pid, prompt=d.get("scene", ""), params={"export": kind_name})
            return rec["id"]

        # GIF + MP4 are saved straight into the library and registered as 'anim' records
        gid = new_id()
        gif_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        stitch.save_gif(frames, durs, IMG_DIR / gif_name, loop=loop != "once")
        thumb = frames[0].copy()
        thumb.thumbnail((420, 420))
        thumb.save(THUMB_DIR / f"{gid}.webp", quality=84)
        outs["gif"] = self.store.add_image(
            id=gid, file=gif_name, thumb=f"{gid}.webp", w=frames[0].width, h=frames[0].height, kind="anim",
            prompt=d.get("scene", ""), project=pid, params={"format": "gif", "frames": len(frames), "fps": out_fps})["id"]
        mid = new_id()
        mp4_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{mid}.mp4"
        reps = [max(1, round(ms / frame_ms_out)) for ms in durs]
        scale_x = float(S.get("export_scale", 2))
        sr = None
        if scale_x > 1.01:
            if job:
                job.update(message=f"HD export x{scale_x:g}: sharpening every frame")
            def sr(fr, _k=scale_x):
                try:
                    from . import superres
                    return superres.upscale(fr, _k, self.engine.device)
                except Exception:       # noqa: BLE001  (offline first run, GPU busy ...): export at the original size instead
                    log.exception("super-resolution failed; exporting without it")
                    return fr
        if stitch.save_mp4(frames, reps, out_fps, IMG_DIR / mp4_name, transform=sr):
            thumb.save(THUMB_DIR / f"{mid}.webp", quality=84)
            outs["mp4"] = self.store.add_image(
                id=mid, file=mp4_name, thumb=f"{mid}.webp", w=int(frames[0].width * max(1.0, scale_x)), h=int(frames[0].height * max(1.0, scale_x)), kind="anim",
                prompt=d.get("scene", ""), project=pid, params={"format": "mp4", "frames": len(frames), "fps": out_fps, "export_scale": scale_x})["id"]

        key_imgs = [im for im, (_, k, _, _) in zip(imgs, seq) if k]
        key_caps = [c for _, k, c, _ in seq if k]
        outs["sheet"] = sheet("storyboard", stitch.compose_sheet(
            key_imgs, key_caps, layout=S.get("sheet_layout", "grid"), cols=int(S.get("sheet_cols", 3)),
            cell=int(S.get("sheet_cell", 384)), gutter=int(S.get("sheet_gutter", 16)),
            border=int(S.get("sheet_border", 0)), radius=int(S.get("sheet_radius", 0)), title=d.get("name")))
        outs["strip"] = sheet("filmstrip", stitch.compose_sheet(
            imgs, None, layout="filmstrip", cell=256, gutter=6, caption_band=False))
        d["outputs"] = outs
        self.store.save_project(pid, proj["name"], d)
        if job:
            for o in outs.values():
                job.image(self.store.get_image(o))
        return outs
