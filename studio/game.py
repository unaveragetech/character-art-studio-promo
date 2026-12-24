"""Game-asset API: characters, sprites, icons, textures, VFX, cropping, animation, atlases, export.

CPU operations are synchronous endpoints; anything that renders is a job. Every result is a library image of
kind 'asset' (RGBA PNG) linked to its source through `parent`, so it shows up in the Gallery like anything else.
"""

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Body, HTTPException
from PIL import Image, ImageChops, ImageFilter

from . import autofix
from . import gamekit as gk
from . import vork as vk
from . import tools
from . import refine as refine_mod
from . import schema
from .config import LIB
from .engine import Cancelled
from .store import IMG_DIR, new_id
from .tasks import compose_prompt

EXPORT_ROOT = Path(os.environ.get("STUDIO_EXPORT_DIR", LIB / "exports")).resolve()
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

STYLES = {
    "pixel": "pixel art, 16-bit game sprite, crisp edges, limited palette",
    "flat": "flat vector illustration, clean shapes, solid colors, minimal shading",
    "cartoon": "cartoon style, bold outlines, vibrant colors, cel shaded",
    "painted": "hand painted digital illustration, soft shading, rich colors",
    "chibi": "chibi style, cute, big head, kawaii, clean outlines",
    "realistic": "realistic concept art, detailed, natural lighting",
    "anime": "anime style, cel shaded, crisp line art",
    "lowpoly": "low-poly 3d render, flat shading, geometric",
    "dark": "dark fantasy illustration, gritty, moody lighting",
}
VIEWS = {
    "front": "front view, facing the camera",
    "side": "side view, profile facing right",
    "back": "back view, seen from behind",
    "3q": "three-quarter view",
    "topdown": "top-down view",
    "isometric": "isometric view, 3/4 from above",
}
BG = "isolated on a plain flat light grey background, no shadow, no ground, centered, full body"

EFFECTS = {
    "fire": "stylized fire flames, game vfx, bright {c} flames, billowing, glowing",
    "explosion": "stylized explosion burst, game vfx, {c} fireball with sparks and smoke, radial",
    "smoke": "billowing smoke puff, game vfx, soft {c} smoke cloud",
    "magic_burst": "magic energy burst, game vfx, glowing {c} arcane particles, radial swirl",
    "lightning": "lightning bolt electric arc, game vfx, branching {c} electricity, glowing",
    "energy_orb": "glowing energy orb, game vfx, {c} plasma sphere with swirling light",
    "slash": "sword slash arc, game vfx, crescent {c} energy trail, motion streak",
    "water_splash": "water splash, game vfx, {c} droplets and ripple crown, stylized",
    "ice": "ice crystal burst, game vfx, shards of {c} frost, sparkling",
    "sparkles": "magical sparkles, game vfx, twinkling {c} stars and glints",
    "poison_cloud": "toxic poison cloud, game vfx, bubbling {c} gas",
    "heal": "healing aura, game vfx, rising {c} light rings and sparkles",
    "shield": "energy shield bubble, game vfx, translucent {c} hexagon barrier, glowing rim",
    "dust": "dust puff, game vfx, {c} dust cloud kicked up, soft",
    "impact": "impact hit spark, game vfx, {c} starburst flash with sparks",
    "portal": "swirling portal vortex, game vfx, {c} glowing ring with energy",
    "aura": "power aura, game vfx, {c} flames of energy surrounding, glowing",
}
EFFECT_TAIL = "isolated on pure black background, high contrast, no ground, no text"
# natural canvas per effect (w, h) so flames are tall, slashes wide and nothing is forced into a round blob; prompt hints add silhouette
EFFECT_SHAPE = {
    "fire": (384, 640, "tall licking flame tongues, jagged tips, wisps rising, detailed embers"),
    "aura": (384, 640, "tall wavering flames rising from the base, jagged tips"),
    "lightning": (384, 640, "single vertical forked bolt, jagged zigzag, thin branches, no sphere"),
    "slash": (640, 384, "long curved diagonal slash streak, tapered ends, wide"),
    "smoke": (512, 576, "rising irregular plume, wispy edges"),
    "water_splash": (576, 448, "irregular splash crown with flying droplets, asymmetrical"),
    "ice": (512, 512, "sharp irregular crystal shards of different sizes, asymmetrical"),
    "heal": (384, 640, "rising light streams and drifting sparkles, vertical"),
    "impact": (512, 512, "jagged starburst with uneven spikes and sparks, asymmetrical"),
    "dust": (640, 384, "low wide drifting puff, irregular edges"),
    "poison_cloud": (576, 448, "irregular drifting gas wisps"),
    "explosion": (576, 512, "irregular fiery blast with uneven flame lobes, flying debris and sparks"),
}


def style_text(style: str | None) -> str:
    s = (style or "").strip()
    return STYLES.get(s.lower(), s)


def asset_view(rec: dict) -> dict:
    return {"id": rec["id"], "file": str((IMG_DIR / rec["file"]).resolve()), "w": rec["w"], "h": rec["h"], "kind": rec["kind"],
            "tool": rec["params"].get("tool"), "parent": rec["parent"], "tags": rec["tags"], "prompt": rec["prompt"]}


def build_router(studio, store, jobs, Job, engine) -> APIRouter:
    r = APIRouter(prefix="/api/game", tags=["game"])
    inspector = studio.inspector

    # ------------------------------------------------------------------ plumbing
    def need(iid: str):
        rec = store.get_image(iid)
        if not rec:
            raise HTTPException(404, f"asset '{iid}' not found")
        return rec, gk.rgba(Image.open(IMG_DIR / rec["file"]))

    def save(img: Image.Image, parent: dict | None, tool: str, extra: dict | None = None, kind="asset", tags=None, prompt=None, seed=None, atlas=None):
        params = {"tool": tool, **(extra or {})}
        if atlas:
            params["atlas"] = atlas
        rec = studio.save_image(
            img, kind=kind, prompt=prompt if prompt is not None else (parent["prompt"] if parent else ""),
            negative="", seed=seed if seed is not None else (parent["seed"] if parent else None), params=params,
            project=parent["project"] if parent else None, tags=sorted(set((parent["tags"] if parent else []) + (tags or []))),
            parent=parent["id"] if parent else None)
        if atlas:
            (IMG_DIR / (Path(rec["file"]).stem + ".json")).write_text(json.dumps({**atlas, "meta": {**atlas["meta"], "image": rec["file"]}}, indent=2), encoding="utf-8")
        return rec

    def auto_fix(spec, img, prompt, seed, job):
        """Set-and-forget face/hand rework on a freshly generated recipe image, before any
        cut-out, so the alpha comes from the fixed picture. Texture/effect recipes skip this:
        they render patterns and VFX frames, not people, and a face pass would only cost time
        and risk the tile seam / frame coherence."""
        return autofix.apply_auto_fix(engine, inspector, img, prompt, spec, seed=int(seed or 0),
                                      progress=lambda m: job.update(message=m), cancelled=lambda: job.cancelled)

    def locate(img: Image.Image, kinds):
        regs, src = None, "vision"
        if inspector.available():
            regs = inspector.ground(img.convert("RGB"), tuple(kinds))
        if regs is None or (not regs and "face" in kinds):
            from .refine import haar_faces
            hf = haar_faces(img.convert("RGB")) if "face" in kinds else []
            if hf:
                regs, src = hf, "opencv"
        return regs or [], src

    # ------------------------------------------------------------------ discovery
    @r.get("/catalog")
    def catalog():
        return {"styles": STYLES, "views": VIEWS, "effects": sorted(EFFECTS), "animations": gk.ANIMATIONS, "export_root": str(EXPORT_ROOT),
                "crop_modes": ["head", "face", "bust", "waist", "body", "subject", "box"], "shapes": ["square", "circle", "rounded", "hex", "diamond", "shield"],
                "ops": sorted(OPS),
                # every web-UI control, described: ranges, choices, defaults
                "specs": {"create": schema.CREATE_SPEC, "quality": schema.QUALITY_SPEC, "criteria_presets": schema.CRITERIA_PRESETS, "adjust": schema.ADJUST_SPEC,
                          "adjust_looks": tools.LOOKS, "transform": schema.TRANSFORM_SPEC, "edit": schema.EDIT_SPEC, "storyboard_settings": schema.STORY_SETTINGS_SPEC,
                          "shot_fields": schema.SHOT_FIELDS, "pair_override_fields": schema.PAIR_OVERRIDE_FIELDS, "compose": schema.COMPOSE_SPEC,
                          "sizes": schema.SIZES, "aspects": schema.ASPECTS, "seed_modes": schema.SEED_MODES, "quality_defaults": refine_mod.DEFAULTS}}

    # ------------------------------------------------------------------ simple CPU operations
    def op_remove_bg(im, p):
        out, info = gk.remove_background(im, p.get("method", "auto"), float(p.get("tolerance", 18)), float(p.get("feather", 1.0)), p.get("color"))
        if p.get("trim", False):
            out, _ = gk.autocrop(out, int(p.get("padding", 2)))
        return out, info

    def op_trim(im, p):
        out, box = gk.autocrop(im, int(p.get("padding", 0)), int(p.get("threshold", 8)))
        return out, {"box": box}

    def op_resize(im, p):
        w, h = int(p.get("width") or 0), int(p.get("height") or 0)
        if not w and not h:
            raise HTTPException(400, "give width and/or height")
        if not h:
            h = round(im.height * w / im.width)
        if not w:
            w = round(im.width * h / im.height)
        return gk.fit_to(im, w, h, p.get("fit", "contain"), "nearest" if p.get("pixel_perfect") else "lanczos"), {}

    def op_pad(im, p):
        m = int(p.get("margin", 16))
        c = Image.new("RGBA", (im.width + 2 * m, im.height + 2 * m), (0, 0, 0, 0))
        c.alpha_composite(im, (m, m))
        return c, {}

    OPS = {
        "remove_background": op_remove_bg, "trim": op_trim, "resize": op_resize, "pad": op_pad,
        "pixelate": lambda im, p: (gk.pixelate(im, int(p.get("pixel_size", 0)), int(p.get("target_width", 0)), int(p.get("colors", 16)), bool(p.get("dither")), p.get("palette")), {}),
        "outline": lambda im, p: (gk.outline(im, p.get("color", "#000000"), int(p.get("width", 2)), p.get("mode", "outer")), {}),
        "shadow": lambda im, p: (gk.drop_shadow(im, (int(p.get("dx", 6)), int(p.get("dy", 8))), float(p.get("blur", 6)), float(p.get("opacity", .55)), p.get("color", "#000000")), {}),
        "glow": lambda im, p: (gk.glow(im, p.get("color", "#ffd966"), float(p.get("radius", 10)), float(p.get("strength", 1.0))), {}),
        "colors": lambda im, p: (gk.adjust_colors(im, float(p.get("hue", 0)), float(p.get("saturation", 0)), float(p.get("brightness", 0)), float(p.get("contrast", 0)), p.get("tint"), float(p.get("tint_strength", .5)), bool(p.get("grayscale"))), {}),
        "quantize": lambda im, p: (gk.quantize_palette(im, int(p.get("colors", 8)), bool(p.get("dither"))), {}),
        "normal_map": lambda im, p: (gk.normal_map(im, float(p.get("strength", 2.0)), float(p.get("blur", 1.0))), {}),
        "scanlines": lambda im, p: (gk.scanlines(im, int(p.get("spacing", 3)), float(p.get("darkness", .35))), {}),
        "chromatic_aberration": lambda im, p: (gk.chromatic_aberration(im, int(p.get("shift", 3))), {}),
        "tileable_blend": lambda im, p: (gk.make_tileable(im, p.get("axes", "both"), float(p.get("blend", .3))).convert("RGBA"), {}),
        "flip": lambda im, p: (im.transpose(Image.FLIP_LEFT_RIGHT if p.get("axis", "x") == "x" else Image.FLIP_TOP_BOTTOM), {}),
        "rotate": lambda im, p: (im.rotate(-float(p.get("degrees", 90)), expand=True, resample=Image.BICUBIC), {}),
    }

    @r.post("/op")
    def run_op(body: dict = Body(...)):
        op = body.get("op")
        if op not in OPS:
            raise HTTPException(400, f"unknown op '{op}'. Choose from {sorted(OPS)}")
        rec, im = need(body["id"])
        out, info = OPS[op](im, body.get("params") or {})
        saved = save(out, rec, op, {**(body.get("params") or {}), **info})
        return {"asset": asset_view(saved), "info": info}

    # ------------------------------------------------------------------ smart crop
    @r.post("/crop")
    def crop(body: dict = Body(...)):
        rec, im = need(body["id"])
        mode = body.get("mode", "head")
        W, H = im.size
        info = {"mode": mode}
        aspect = body.get("aspect")
        shape = body.get("shape", "square")
        out_size = int(body["size"]) if body.get("size") else None
        pad = float(body.get("padding", 0.0))
        has_alpha = im.split()[-1].getextrema()[0] < 250
        boxes = []
        if mode == "box":
            x1, y1, x2, y2 = body["box"]
            boxes = [(x1 * W, y1 * H, x2 * W, y2 * H)]
            info["method"] = "given"
        elif mode in ("body", "subject"):
            if has_alpha:
                _, (l, t, rr, b) = gk.autocrop(im, 0)
                boxes, info["method"] = [(l, t, rr, b)], "alpha"
            else:
                persons, info["method"] = locate(im, ["person"]) if inspector.available() else ([], "none")
                if persons:
                    p = max(persons, key=lambda g: (g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1]))["box"]
                    boxes = [tuple(p)]
                else:
                    cut, _ = gk.remove_background(im)
                    _, (l, t, rr, b) = gk.autocrop(cut, 0)
                    boxes, info["method"] = [(l, t, rr, b)], "background-removal"
            boxes = [(b[0] - (b[2] - b[0]) * pad / 2, b[1] - (b[3] - b[1]) * pad / 2, b[2] + (b[2] - b[0]) * pad / 2, b[3] + (b[3] - b[1]) * pad / 2) for b in boxes]
        else:                                           # head / face / bust / waist: derive from a detected face
            faces, src = locate(im, ["face"])
            info["method"] = src
            faces = sorted(faces, key=lambda g: -(g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1]))
            if faces:
                sel = faces if body.get("index") == "all" else [faces[min(int(body.get("index") or 0), len(faces) - 1)]]
                boxes = [gk.head_box(g["box"], mode, W, H, pad) for g in sel]
                info["faces"] = len(faces)
            else:
                # no detector hit: assume an upright character - the head is the top ~28% of the subject
                src_im = im if has_alpha else gk.remove_background(im)[0]
                _, (l, t, rr, b) = gk.autocrop(src_im, 0)
                hh = (b - t) * (0.28 if mode in ("head", "face") else 0.5 if mode == "bust" else 0.7)
                side = max(rr - l, hh)
                cx = (l + rr) / 2
                boxes = [(cx - side / 2, t - hh * 0.04, cx + side / 2, t + hh)]
                info["method"] = "heuristic"
        outs = []
        for b in boxes:
            c = gk.crop_box(im, b, aspect or ("1:1" if mode in ("head", "face") else None), out_size, shape, int(body.get("border", 0)), body.get("border_color", "#ffffff"))
            if body.get("remove_background") and not has_alpha:
                c, _ = gk.remove_background(c)
            outs.append(asset_view(save(c, rec, f"crop_{mode}", {"shape": shape, **{k: info[k] for k in ('method',) if k in info}})))
        return {"assets": outs, "info": info}

    # ------------------------------------------------------------------ animation, atlas, layers, icon
    @r.post("/animate")
    def animate(body: dict = Body(...)):
        rec, im = need(body["id"])
        name = body.get("animation", "idle_bob")
        n = max(2, min(int(body.get("frames", 8)), 48))
        sprite, _ = gk.autocrop(im, 0)
        margin = int(body.get("pad", max(sprite.size) * 0.14))
        canvas = Image.new("RGBA", (sprite.width + 2 * margin, sprite.height + 2 * margin), (0, 0, 0, 0))
        canvas.alpha_composite(sprite, (margin, margin))
        try:
            frames = gk.animate(canvas, name, n, float(body.get("amplitude", 1.0)), body.get("color", "#ffffff"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        names = [f"{name}_{i:02d}" for i in range(n)]
        sheet, atlas = gk.pack_atlas(frames, names, int(body.get("columns") or (n if n <= 8 else 8)), int(body.get("padding", 2)))
        atlas["animation"] = {"name": name, "fps": int(body.get("fps", 12)), "frames": names}
        out = {"sheet": asset_view(save(sheet, rec, "animate", {"animation": name, "frames": n, "fps": body.get("fps", 12)}, atlas=atlas))}
        gif = [solid(f, "#23232b") for f in frames]
        gid = new_id()
        gname = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        dur = int(1000 / max(1, int(body.get("fps", 12))))
        gif[0].save(IMG_DIR / gname, save_all=True, append_images=gif[1:], duration=dur, loop=0, disposal=2)
        th = gif[0].copy()
        th.thumbnail((420, 420))
        th.save(Path(IMG_DIR.parent / "thumbs" / f"{gid}.webp"), quality=84)
        grec = store.add_image(id=gid, file=gname, thumb=f"{gid}.webp", w=gif[0].width, h=gif[0].height, kind="anim", prompt=rec["prompt"], parent=rec["id"],
                               params={"format": "gif", "tool": "animate", "animation": name, "frames": n, "preview_background": "#23232b"})
        out["gif"] = asset_view(grec)
        out["atlas"] = atlas
        return out

    def solid(frame: Image.Image, color: str) -> Image.Image:
        bgc = Image.new("RGBA", frame.size, (*gk.hex_color(color), 255))
        bgc.alpha_composite(gk.rgba(frame))
        return bgc.convert("RGB")

    @r.post("/spritesheet")
    def spritesheet(body: dict = Body(...)):
        ids = body.get("ids") or []
        if not ids:
            raise HTTPException(400, "give asset ids")
        recs, ims = zip(*[need(i) for i in ids])
        names = body.get("names") or [f"sprite_{k:03d}" for k in range(len(ids))]
        sheet, atlas = gk.pack_atlas(list(ims), names, int(body.get("columns") or 0), int(body.get("padding", 2)), bool(body.get("trim", False)),
                                     bool(body.get("pow2", False)), bool(body.get("uniform", True)))
        return {"sheet": asset_view(save(sheet, recs[0], "spritesheet", {"count": len(ids)}, atlas=atlas, prompt="sprite sheet")), "atlas": atlas}

    @r.post("/layers")
    def layers(body: dict = Body(...)):
        items = []
        parent = None
        for L in body.get("layers") or []:
            rec, im = need(L["id"])
            parent = parent or rec
            items.append((im, int(L.get("x", 0)), int(L.get("y", 0)), float(L.get("scale", 1))))
        if not items:
            raise HTTPException(400, "give layers [{id,x,y,scale}]")
        canvas = gk.compose_layers(items, int(body.get("width", 512)), int(body.get("height", 512)), body.get("background"))
        return {"asset": asset_view(save(canvas, parent, "layers", {"layers": len(items)}, prompt="composition"))}

    @r.post("/icon_frame")
    def icon_frame(body: dict = Body(...)):
        rec, im = need(body["id"])
        out = gk.frame_icon(im, body.get("shape", "rounded"), int(body.get("size", 128)), int(body.get("border", 4)), body.get("border_color", "#f5d76e"),
                            body.get("background", "#2b2f4a"), body.get("background2"), float(body.get("padding", .12)))
        return {"asset": asset_view(save(out, rec, "icon_frame", {"shape": body.get("shape", "rounded")}))}

    # ------------------------------------------------------------------ export
    @r.post("/export")
    def export(body: dict = Body(...)):
        folder = re.sub(r"[^\w\-./ ]", "_", str(body.get("folder", "assets"))).strip("/ .")
        dest = (EXPORT_ROOT / folder).resolve()
        if EXPORT_ROOT not in dest.parents and dest != EXPORT_ROOT:
            raise HTTPException(400, "folder must stay inside the export directory")
        dest.mkdir(parents=True, exist_ok=True)
        fmt = (body.get("format") or "png").lower()
        names = body.get("names") or []
        written = []
        for k, iid in enumerate(body.get("ids") or []):
            rec, im = need(iid)
            base = re.sub(r"[^\w\-]+", "_", (names[k] if k < len(names) else f"{(rec['tags'] or ['asset'])[0]}_{rec['id']}"))
            scale = float(body.get("scale", 1))
            if scale != 1:
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.NEAREST if body.get("pixel_perfect") else Image.LANCZOS)
            path = dest / f"{base}.{fmt}"
            if fmt in ("jpg", "jpeg"):
                im.convert("RGB").save(path, quality=95)
            elif fmt == "webp":
                im.save(path, quality=95, lossless=bool(body.get("lossless", True)))
            else:
                im.save(path)
            written.append(str(path))
            atlas_src = IMG_DIR / (Path(rec["file"]).stem + ".json")
            if atlas_src.exists() and body.get("include_atlas", True):
                data = json.loads(atlas_src.read_text(encoding="utf-8"))
                data["meta"]["image"] = path.name
                (dest / f"{base}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
                written.append(str(dest / f"{base}.json"))
        return {"folder": str(dest), "files": written}

    # ------------------------------------------------------------------ characters
    @r.get("/characters")
    def characters():
        return [{"id": c["id"], "name": c["name"], "description": c["data"]["description"], "canonical": c["data"].get("canonical_id"),
                 "views": len(c["data"].get("views", []))} for c in store.list_characters()]

    @r.get("/characters/{cid}")
    def character(cid: str):
        c = store.get_character(cid)
        if not c:
            raise HTTPException(404)
        return c

    @r.delete("/characters/{cid}")
    def delete_character(cid: str):
        if not store.get_character(cid):
            raise HTTPException(404)
        store.delete_character(cid)
        return {"ok": True}

    @r.post("/characters/{cid}/choose")
    def choose(cid: str, body: dict = Body(...)):
        c = store.get_character(cid)
        if not c:
            raise HTTPException(404)
        cand = c["data"].get("candidates", [])
        idx = int(body.get("index", 0))
        if not 0 <= idx < len(cand):
            raise HTTPException(400, f"index must be 0..{len(cand) - 1}")
        c["data"]["canonical_id"] = cand[idx]
        store.save_character(cid, c["name"], c["data"])
        return {"canonical": cand[idx]}

    def gen_params(spec, w, h, seed, **extra):
        # Defaults come from the active model, never a hardcoded count: SDXS is 1-step and 2 steps
        # dissolves it into fog, while the Hyper-SD default needs its 4. Spec values still win.
        m = engine.model or {}
        return dict(width=w, height=h, steps=int(spec.get("steps") or m.get("steps", 2)), seed=seed,
                    guidance=float(spec.get("guidance", m.get("guidance", 0.0))),
                    scheduler=spec.get("scheduler") or m.get("scheduler", "euler_a"), **extra)

    def run_character_create(job, spec):
        name = spec["name"]
        desc = spec["description"].strip()
        st = style_text(spec.get("style"))
        w, h = int(spec.get("width", 448)), int(spec.get("height", 640))
        n = max(1, min(int(spec.get("candidates", 3)), 6))
        rng = random.Random(spec.get("seed"))
        cid = new_id()
        cands = []
        job.update(total=n, message=f"Designing {name}")
        for k in range(n):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            prompt = compose_prompt(f"{desc}, {VIEWS['front']}, standing, neutral pose, {BG}", [{"text": st, "weight": 1.0}] if st else [])
            img = engine.generate(gen_params(spec, w, h, seed, prompt=prompt, negative=""), on_step=lambda a, b: job.step(a, b))
            img, auto_report = auto_fix(spec, img, prompt, seed, job)
            rec = save(img, None, "character_candidate", {"character": cid, "name": name, "auto_fix": auto_report}, tags=["character", f"char:{name}"], prompt=prompt, seed=seed)
            cands.append(rec["id"])
            job.image(rec)
            job.update(done=k + 1)
        store.save_character(cid, name, {"description": desc, "style": spec.get("style") or "", "canonical_id": cands[0], "candidates": cands,
                                         "width": w, "height": h, "views": [], "created": time.time()})
        job.extra["character_id"] = cid

    def run_character_view(job, spec):
        c = store.get_character(spec["character_id"])
        if not c:
            raise ValueError("character not found")
        d = c["data"]
        canon = need(d["canonical_id"])[1].convert("RGB")
        extra = [(need(i)[1].convert("RGB"), 0.4) for i in (spec.get("also_reference") or [])[:2]]
        st = style_text(d.get("style"))
        count = max(1, min(int(spec.get("count", 1)), 8))
        w, h = int(spec.get("width", d["width"])), int(spec.get("height", d["height"]))
        rng = random.Random(spec.get("seed"))
        job.update(total=count, message=f"{c['name']}: {spec['prompt'][:40]}")
        for k in range(count):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            tail = "" if spec.get("keep_background") else f", {BG}"
            prompt = compose_prompt(f"{spec['prompt']}, {d['description']}{tail}", [{"text": st, "weight": 1.0}] if st else [])
            img = engine.generate(gen_params(spec, w, h, seed, prompt=prompt, negative="", refs=[(canon, 1.0)] + extra, ref_strength=float(spec.get("consistency", 1.0))),
                                  on_step=lambda a, b: job.step(a, b))
            img, auto_report = auto_fix(spec, img, prompt, seed, job)
            raw = save(img, None, "character_view_raw", {"character": c["id"]}, kind="raw", tags=["character", f"char:{c['name']}"], prompt=prompt, seed=seed)
            final = img.convert("RGBA")
            info = {}
            if spec.get("remove_background", True):
                final, info = gk.remove_background(img)
                if spec.get("trim", True):
                    final, _ = gk.autocrop(final, 2)
            if spec.get("max_size"):
                kk = int(spec["max_size"]) / max(final.size)
                final = final.resize((max(1, round(final.width * kk)), max(1, round(final.height * kk))), Image.LANCZOS)
            rec = save(final, raw, "character_view", {"character": c["id"], "view": spec["prompt"], "auto_fix": auto_report, **info}, tags=["character", f"char:{c['name']}"], prompt=prompt, seed=seed)
            d.setdefault("views", []).append({"id": rec["id"], "prompt": spec["prompt"]})
            job.image(rec)
            job.update(done=k + 1)
        store.save_character(c["id"], c["name"], d)

    class _Sub:
        """Lets a composite job reuse another job body without it resetting the parent's progress."""
        def __init__(self, job):
            self.job = job

        @property
        def cancelled(self):
            return self.job.cancelled

        def update(self, **kw):
            if "message" in kw:
                self.job.update(message=kw["message"])

        def step(self, a, b):
            self.job.step(a, b)

        def image(self, rec):
            self.job.image(rec)

    def run_character_sheet(job, spec):
        c = store.get_character(spec["character_id"])
        views = spec.get("views") or ["front view", "three-quarter view", "side view, profile", "back view"]
        exprs = spec.get("expressions") or []
        total = len(views) + len(exprs)
        job.update(total=total + 1, message="Character sheet")
        ids, names = [], []
        for k, v in enumerate(views + [f"head and shoulders portrait, {e} expression" for e in exprs]):
            if job.cancelled:
                raise Cancelled()
            before = set(i["id"] for i in store.list_images(kinds=["asset"], limit=500)["items"])
            run_character_view(_Sub(job), {"character_id": c["id"], "prompt": f"{v}, standing, neutral pose" if k < len(views) else v, "count": 1,
                                     "seed": (spec.get("seed") or 0) + k, "max_size": spec.get("max_size", 512), "keep_background": False,
                                     **{k2: spec[k2] for k2 in ("auto_fix_faces", "auto_fix_hands", "face_strength", "hand_strength") if spec.get(k2) is not None}})
            fresh = [i for i in store.list_images(kinds=["asset"], limit=20)["items"] if i["id"] not in before]
            if fresh:
                ids.append(fresh[0]["id"])
                names.append(re.sub(r"\W+", "_", v)[:24])
            job.update(done=k + 1)
        ims = [gk.autocrop(need(i)[1], 0)[0] for i in ids]
        sheet, atlas = gk.pack_atlas(ims, names, columns=min(4, len(ims)), padding=8, uniform=True)
        rec = save(sheet, None, "character_sheet", {"character": c["id"]}, tags=["character", "sheet", f"char:{c['name']}"], prompt=f"{c['name']} character sheet", atlas=atlas)
        job.image(rec)
        job.update(done=total + 1)

    @r.post("/character")
    def api_character(body: dict = Body(...)):
        return jobs.submit(Job("game", f"Character: {body.get('name', '?')}", run_character_create, body)).view()

    @r.post("/character_view")
    def api_character_view(body: dict = Body(...)):
        return jobs.submit(Job("game", f"View: {body.get('prompt', '')[:40]}", run_character_view, body)).view()

    @r.post("/character_sheet")
    def api_character_sheet(body: dict = Body(...)):
        return jobs.submit(Job("game", "Character sheet", run_character_sheet, body)).view()

    # ------------------------------------------------------------------ recipes: sprite / icon / texture
    def isolated_subject(spec, w, h, seed, prompt, job, tries=4):
        """Generate an object on a plain background and cut it out. Retries (new seed, 'zoomed out' wording) when the frame crops the object or the
        cut-out is empty or fills the whole frame; returns (raw image, RGBA cut-out, info) of the best attempt."""
        best = None
        for k in range(tries):
            if job.cancelled:
                raise Cancelled()
            extra = "" if k == 0 else ", whole object fully visible, small in the frame, wide empty margin around it, zoomed out"
            img = engine.generate(gen_params(spec, w, h, seed + k * 17, prompt=prompt + extra, negative=""), on_step=lambda a, b: job.step(a, b))
            if not spec.get("remove_background", True):
                return img, img.convert("RGBA"), {}
            cut, info = gk.remove_background(img)
            a = np.asarray(cut)[..., 3]
            touch = sum(bool((a[e] > 20).any()) for e in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]))
            cover = float((a > 20).mean())
            ok = touch == 0 and 0.02 < cover < 0.78               # the whole object is inside the frame
            score = (0 if ok else 10) + touch * 2 + abs(cover - 0.3)
            if best is None or score < best[0]:
                best = (score, img, cut, {**info, "attempt": k + 1, "cropped_edges": touch})
            if ok:
                break
        return best[1], best[2], best[3]

    def run_sprite(job, spec):
        st = style_text(spec.get("style", "cartoon"))
        view = VIEWS.get(spec.get("view", "front"), spec.get("view", "front view"))
        size = int(spec.get("size", 256))
        count = max(1, min(int(spec.get("count", 1)), 8))
        rng = random.Random(spec.get("seed"))
        job.update(total=count, message="Making sprite")
        for k in range(count):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            prompt = compose_prompt(f"{spec['description']}, game sprite, {view}, {BG}", [{"text": st, "weight": 1.0}] if st else [])
            img, cut, info = isolated_subject(spec, int(spec.get("width", 512)), int(spec.get("height", 512)), seed, prompt, job)
            img, auto_report = auto_fix(spec, img, prompt, seed, job)
            if spec.get("remove_background", True):
                cut, info = gk.remove_background(img)   # cut out the fixed picture, not the pre-fix one
            else:
                cut = img.convert("RGBA")
            raw = save(img, None, "sprite_raw", {}, kind="raw", tags=["sprite"], prompt=prompt, seed=seed)
            cut, _ = gk.autocrop(cut, 2)
            kk = size / max(cut.size)
            cut = cut.resize((max(1, round(cut.width * kk)), max(1, round(cut.height * kk))), Image.LANCZOS)
            if spec.get("pixelate"):
                cut = gk.pixelate(cut, int(spec["pixelate"]), colors=int(spec.get("colors", 16)))
            if spec.get("outline"):
                cut = gk.outline(cut, spec.get("outline_color", "#101018"), int(spec["outline"]))
            rec = save(cut, raw, "sprite", {"style": spec.get("style"), "view": spec.get("view", "front"), "auto_fix": auto_report, **info}, tags=["sprite"], prompt=prompt, seed=seed)
            job.image(rec)
            job.update(done=k + 1)

    def run_icon(job, spec):
        st = style_text(spec.get("style", "cartoon"))
        size = int(spec.get("size", 128))
        count = max(1, min(int(spec.get("count", 1)), 8))
        rng = random.Random(spec.get("seed"))
        job.update(total=count, message="Making icon")
        for k in range(count):
            if job.cancelled:
                raise Cancelled()
            seed = rng.randint(0, 2**31 - 1)
            prompt = compose_prompt(f"{spec['description']}, single game item icon, centered, isolated on plain flat light grey background, no shadow", [{"text": st, "weight": 1.0}] if st else [])
            img, cut, _ = isolated_subject({**spec, "remove_background": True}, 512, 512, seed, prompt, job)
            img, auto_report = auto_fix(spec, img, prompt, seed, job)
            cut, _ = gk.remove_background(img)
            raw = save(img, None, "icon_raw", {}, kind="raw", tags=["icon"], prompt=prompt, seed=seed)
            frame = spec.get("frame", "rounded")
            out = gk.frame_icon(cut, frame, size, int(spec.get("border", 4)), spec.get("border_color", "#f5d76e"), spec.get("background", "#2b2f4a"), spec.get("background2", "#171a2e"), 0.12) \
                if frame != "none" else gk.autocrop(cut, 2)[0].resize((size, size), Image.LANCZOS)
            if spec.get("pixelate"):
                out = gk.pixelate(out, int(spec["pixelate"]), colors=int(spec.get("colors", 16)))
            rec = save(out, raw, "icon", {"frame": frame, "auto_fix": auto_report}, tags=["icon"], prompt=prompt, seed=seed)
            job.image(rec)
            job.update(done=k + 1)

    def seam_fix(img: Image.Image, prompt: str, axes: str, seed: int, band: float = 0.14) -> Image.Image:
        """Roll by half so the wrap seam sits in the middle, repaint a band across it with latent inpainting (the
        model sees the real texture on both sides), roll back."""
        im = img.convert("RGB")
        w, h = im.size
        rolled = Image.fromarray(np.roll(np.roll(np.asarray(im), h // 2 if axes in ("both", "y") else 0, axis=0), w // 2 if axes in ("both", "x") else 0, axis=1))
        mask = Image.new("L", (w, h), 0)
        bw, bh = int(w * band), int(h * band)
        if axes in ("both", "x"):
            mask.paste(255, (w // 2 - bw // 2, 0, w // 2 + bw // 2, h))
        if axes in ("both", "y"):
            mask.paste(255, (0, h // 2 - bh // 2, w, h // 2 + bh // 2))
        T = min(512, w, h)
        canvas = rolled
        xs, ys = tools._tile_positions(w, T, T // 2), tools._tile_positions(h, T, T // 2)
        for y in ys:
            for x in xs:
                mt = mask.crop((x, y, x + T, y + T))
                if not mt.getbbox():
                    continue
                gen = mt.filter(ImageFilter.MaxFilter(9))
                canvas = tools._render_tile(engine, canvas, (x, y, x + T, y + T), gen.filter(ImageFilter.GaussianBlur(T * 0.02)), prompt, 1.0, seed + x + y, gen_mask=gen)
        a = np.asarray(canvas)
        return Image.fromarray(np.roll(np.roll(a, -(h // 2) if axes in ("both", "y") else 0, axis=0), -(w // 2) if axes in ("both", "x") else 0, axis=1))

    def run_texture(job, spec):
        st = style_text(spec.get("style", "painted"))
        size = int(spec.get("size", 512))
        axes = spec.get("axes", "both")
        seed = random.Random(spec.get("seed")).randint(0, 2**31 - 1)
        job.update(total=2, message="Generating texture")
        prompt = compose_prompt(f"{spec['description']}, seamless tileable texture, flat top-down view, even lighting, no perspective, no objects, full frame pattern", [{"text": st, "weight": 1.0}] if st else [])
        img = engine.generate(gen_params(spec, size, size, seed, prompt=prompt, negative=""), on_step=lambda a, b: job.step(a, b))
        raw = save(img, None, "texture_raw", {}, kind="raw", tags=["texture"], prompt=prompt, seed=seed)
        job.update(done=1, message="Fixing seams")
        method = spec.get("method", "inpaint")
        out = seam_fix(img, prompt, axes, seed) if method == "inpaint" else gk.make_tileable(img, axes)
        rec = save(out.convert("RGBA"), raw, "texture", {"axes": axes, "method": method}, tags=["texture", "tileable"], prompt=prompt, seed=seed)
        prev = save(gk.tile_preview(out, 2).convert("RGBA"), rec, "tile_preview", {}, kind="sheet", tags=["texture"], prompt="2x2 tiling preview")
        job.image(rec)
        job.image(prev)
        job.update(done=2)

    @r.post("/sprite")
    def api_sprite(body: dict = Body(...)):
        return jobs.submit(Job("game", f"Sprite: {body.get('description', '')[:40]}", run_sprite, body)).view()

    @r.post("/icon")
    def api_icon(body: dict = Body(...)):
        return jobs.submit(Job("game", f"Icon: {body.get('description', '')[:40]}", run_icon, body)).view()

    @r.post("/texture")
    def api_texture(body: dict = Body(...)):
        return jobs.submit(Job("game", f"Texture: {body.get('description', '')[:40]}", run_texture, body)).view()

    @r.post("/tileable")
    def api_tileable(body: dict = Body(...)):
        def run(job, spec):
            rec, im = need(spec["id"])
            axes = spec.get("axes", "both")
            job.update(total=1, message="Fixing seams")
            seed = int(rec["seed"] or 0)
            out = seam_fix(im, spec.get("prompt") or rec["prompt"] or "seamless texture", axes, seed) if spec.get("method", "inpaint") == "inpaint" else gk.make_tileable(im, axes)
            out_rec = save(out.convert("RGBA"), rec, "tileable", {"axes": axes, "method": spec.get("method", "inpaint")}, tags=["tileable"])
            job.image(out_rec)
            job.image(save(gk.tile_preview(out, 2).convert("RGBA"), out_rec, "tile_preview", {}, kind="sheet", prompt="2x2 tiling preview"))
            job.update(done=1)
        need(body["id"])
        return jobs.submit(Job("game", "Make tileable", run, body)).view()

    # ------------------------------------------------------------------ VFX
    def run_effect(job, spec):
        kind = spec.get("kind", "fire")
        if kind not in EFFECTS and not spec.get("description"):
            raise ValueError(f"unknown effect '{kind}'. Choose from {sorted(EFFECTS)} or give a description")
        color = spec.get("color") or "orange"
        base = spec.get("description") or EFFECTS[kind].format(c=color)
        if spec.get("description") and "{c}" in base:
            base = base.format(c=color)
        shape = EFFECT_SHAPE.get(kind) if not spec.get("description") else None
        hint = f", {shape[2]}" if shape else ""
        prompt = compose_prompt(f"{base}{hint}, {EFFECT_TAIL}", [])
        gw, gh = (int(spec["width"]), int(spec["height"])) if spec.get("width") and spec.get("height") else ((shape[0], shape[1]) if shape else (512, 512))
        bound = spec.get("bound") or ("box" if shape or kind not in ("shield", "energy_orb", "portal", "magic_burst") else "circle")
        detail = float(spec.get("detail", 0.6))
        procedural = spec.get("procedural", kind == "lightning") and kind == "lightning"
        n = max(4, min(int(spec.get("frames", 12)), 48))
        K = max(2, min(int(spec.get("keyframes", 3)), 5))
        loop = bool(spec.get("loop", True))
        size = int(spec.get("size", 256))
        rng = random.Random(spec.get("seed"))
        seeds = [rng.randint(0, 2**31 - 1) for _ in range(K)]
        keys = [{"prompt": prompt, "seed": s} for s in seeds]
        m = engine.model or {}
        common = dict(width=gw, height=gh, steps=int(spec.get("steps") or m.get("steps", 2)),
                      scheduler=spec.get("scheduler") or m.get("scheduler", "euler_a"), clip_skip=1)
        segs = K if loop else K - 1
        counts = [n // segs + (1 if i < n % segs else 0) for i in range(segs)]
        job.update(total=n, message=f"Rendering {kind}")
        frames, done = [], 0
        for s_i, cnt in enumerate(counts):
            A, B = keys[s_i], keys[(s_i + 1) % K]
            for j in range(cnt):
                if job.cancelled:
                    raise Cancelled()
                t = j / cnt
                t = t * t * (3 - 2 * t)
                img = engine.morph(A, B, t, common, on_step=lambda a, b: job.step(a, b))
                frames.append(img)
                done += 1
                job.update(done=done)
        if procedural:
            bolts = gk.procedural_bolts(gw, gh, n, seeds[0], color, loop)
            frames = [ImageChops.add(b, Image.eval(f, lambda v: int(v * 0.2))) for b, f in zip(bolts, frames)]
        fw, fh = (size, max(8, round(size * gh / gw))) if gw >= gh else (max(8, round(size * gw / gh)), size)
        rgba_frames = [gk.luma_to_alpha(f, float(spec.get("threshold", .05)), float(spec.get("softness", .9)), 0.85, float(spec.get("edge_fade", .12)), bound, detail).resize((fw, fh), Image.LANCZOS) for f in frames]
        if spec.get("silhouette", kind in ("fire", "aura")):
            sil_seed = seeds[0] % 10007
            out = []
            for i, f in enumerate(rgba_frames):
                a = np.asarray(f, np.uint8).copy()
                env = gk.flame_envelope(f.width, f.height, sil_seed, i / len(rgba_frames))
                a[..., 3] = (a[..., 3] * env).astype(np.uint8)
                out.append(Image.fromarray(a, "RGBA"))
            rgba_frames = out
        names = [f"{kind}_{i:02d}" for i in range(len(rgba_frames))]
        cols = int(spec.get("columns") or (len(rgba_frames) if len(rgba_frames) <= 8 else 8))
        sheet, atlas = gk.pack_atlas(rgba_frames, names, cols, 0)
        atlas["animation"] = {"name": kind, "fps": int(spec.get("fps", 16)), "frames": names, "loop": loop, "blend": "additive-friendly (brightness drives alpha)"}
        rec = save(sheet, None, "effect", {"effect": kind, "frames": len(rgba_frames), "color": color, "loop": loop}, tags=["vfx", kind], prompt=prompt, atlas=atlas)
        job.image(rec)
        gif_frames = [solid(f, "#000000") for f in rgba_frames]
        gid = new_id()
        gname = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        gif_frames[0].save(IMG_DIR / gname, save_all=True, append_images=gif_frames[1:], duration=int(1000 / int(spec.get("fps", 16))), loop=0, disposal=2)
        th = gif_frames[0].copy()
        th.thumbnail((420, 420))
        th.save(IMG_DIR.parent / "thumbs" / f"{gid}.webp", quality=84)
        job.image(store.add_image(id=gid, file=gname, thumb=f"{gid}.webp", w=fw, h=fh, kind="anim", prompt=prompt, parent=rec["id"], tags=["vfx", kind],
                                  params={"format": "gif", "tool": "effect", "frames": len(rgba_frames), "preview_background": "#000000"}))
        if spec.get("additive"):
            sheet_rgb, atlas2 = gk.pack_atlas([f.resize((fw, fh), Image.LANCZOS).convert("RGBA") for f in frames], names, cols, 0)
            job.image(save(sheet_rgb.convert("RGB").convert("RGBA"), rec, "effect_additive", {"effect": kind}, tags=["vfx", kind, "additive"], atlas=atlas2))

    @r.post("/effect")
    def api_effect(body: dict = Body(...)):
        return jobs.submit(Job("game", f"Effect: {body.get('kind', 'custom')}", run_effect, body)).view()

    # ------------------------------------------------------------------ vork (GPU-rendered 3D VFX)
    @r.get("/vork/status")
    def api_vork_status(probe: bool = False):
        return vk.status(probe)

    @r.get("/vork/help")
    def api_vork_help(topic: str = "", all: bool = False):
        try:
            return {"topic": topic or "index", "text": vk.help_topic(topic, all)}
        except vk.VorkError as e:
            raise HTTPException(400, str(e))

    def run_vork(job, spec):
        """Render with vork (preset or full scene JSON) -> RGBA frames -> sprite sheet + GIF (several frames) or a PNG (one frame)."""
        try:
            scene, sims, render = vk.prepare_scene(spec)
            name = spec.get("preset") or spec.get("kind") or spec.get("name") or "vork"
            color = spec.get("color")
            job.update(total=render["frames"], message="vork: starting")
            frames, info = vk.render_frames(scene, sims, render, job, keep=bool(spec.get("keep_files")))
            if spec.get("scene") is not None and spec.get("preset") is None and len(frames) == 1 and not spec.get("crop"):
                size = None
            else:
                size = int(spec.get("size", 256))
            frames = vk.finish_frames(frames, size or max(frames[0].size), color, crop=bool(spec.get("crop", spec.get("scene") is None))) if size else vk.tint(frames, color)
        except vk.VorkError as e:
            raise ValueError(str(e))
        fps, loop = int(render["fps"]), bool(spec.get("loop", False))
        prompt = spec.get("description") or f"vork {name}"
        tags = ["vfx", "vork", str(name)]
        if len(frames) == 1:
            job.image(save(frames[0], None, "vork", {"vork": info, "preset": name}, tags=tags, prompt=prompt))
            return
        names = [f"{name}_{i:02d}" for i in range(len(frames))]
        cols = int(spec.get("columns") or (len(frames) if len(frames) <= 8 else 8))
        sheet, atlas = gk.pack_atlas(frames, names, cols, 0)
        atlas["animation"] = {"name": str(name), "fps": fps, "frames": names, "loop": loop, "blend": "alpha"}
        rec = save(sheet, None, "vork", {"vork": info, "preset": name, "frames": len(frames), "loop": loop, "fps": fps}, tags=tags, prompt=prompt, atlas=atlas)
        job.image(rec)
        gif_frames = [solid(f, spec.get("preview_background", "#000000")) for f in frames]
        gid = new_id()
        gname = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        gif_frames[0].save(IMG_DIR / gname, save_all=True, append_images=gif_frames[1:], duration=int(1000 / fps), loop=0, disposal=2)
        th = gif_frames[0].copy()
        th.thumbnail((420, 420))
        th.save(IMG_DIR.parent / "thumbs" / f"{gid}.webp", quality=84)
        job.image(store.add_image(id=gid, file=gname, thumb=f"{gid}.webp", w=frames[0].width, h=frames[0].height, kind="anim", prompt=prompt, parent=rec["id"],
                                  tags=tags, params={"format": "gif", "tool": "vork", "frames": len(frames), "preview_background": "#000000"}))

    @r.post("/vork/render")
    def api_vork_render(body: dict = Body(...)):
        if not vk.find_vork():
            raise HTTPException(400, "vork is not installed. Run: npm install -g @voyager-so/vork  (then `vork setup`), or set VORK_BIN")
        if body.get("scene") is None and (body.get("preset") or body.get("kind") or "fire") not in vk.PRESETS:
            raise HTTPException(400, f"unknown preset. Choose from {sorted(vk.PRESETS)} or pass a scene")
        job = Job("game", f"vork: {body.get('preset') or body.get('kind') or 'scene'}", run_vork, body)
        job.needs_engine = False          # vork renders on its own; no need to wait for the diffusion model
        return jobs.submit(job).view()

    return r
