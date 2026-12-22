"""Image modification tools: tiled upscale, masked edit, canvas extension, colour grading, transforms.

Everything that renders goes through the SD-Turbo engine at its native 512 px by working on crops/tiles,
so any image size can be edited without more VRAM.
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .engine import Cancelled
from .refine import _match_color

MAX_SIDE = 4096


def _prompt_tail(prompt: str, extra: str) -> str:
    return f"{extra}, {prompt}" if prompt else extra


def _tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile, stride))
    pos.append(length - tile)
    return pos


def _ramp(n: int, overlap: int, lo: bool, hi: bool) -> np.ndarray:
    w = np.ones(n, np.float32)
    k = min(overlap, n // 2)
    if k > 0:
        r = (np.arange(k, dtype=np.float32) + 1) / (k + 1)
        if lo:
            w[:k] = r
        if hi:
            w[-k:] = r[::-1]
    return w


# --------------------------------------------------------------------------- upscale
def upscale(engine, img: Image.Image, scale: float, prompt: str, strength=0.4, seed=0, sharpen=0.0,
            progress=lambda d, t: None, cancelled=lambda: False, steps: int | None = None) -> Image.Image:
    """Lanczos upscale, then refine overlapping 512 px tiles with img2img and blend them with feathered weights.
    Low strength adds real detail while keeping every pixel of structure; high strength repaints.
    img2img runs int(steps x strength) denoise steps, so the step count is chosen to always give at least 3 real ones (4 steps at strength 0.4
    would be a single step and add almost no detail)."""
    steps = int(steps) if steps else min(10, max(4, math.ceil(3.0 / max(strength, 0.15))))
    W, H = img.size
    k = min(scale, MAX_SIDE / max(W, H))
    nw, nh = max(64, int(round(W * k / 8) * 8)), max(64, int(round(H * k / 8) * 8))
    big = img.convert("RGB").resize((nw, nh), Image.LANCZOS)
    T, ov = 512, 128
    xs, ys = _tile_positions(nw, min(T, nw), T - ov), _tile_positions(nh, min(T, nh), T - ov)
    tw, th = min(T, nw), min(T, nh)
    acc = np.zeros((nh, nw, 3), np.float32)
    wsum = np.zeros((nh, nw, 1), np.float32)
    total, done = len(xs) * len(ys), 0
    engine.t2i.vae.enable_tiling()
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            if cancelled():
                raise Cancelled()
            crop = big.crop((x, y, x + tw, y + th))
            out = engine.generate(dict(
                prompt=_prompt_tail(prompt, "highly detailed, sharp focus, fine texture"), width=tw, height=th,
                steps=steps, seed=seed + yi * 997 + xi, init=crop, strength=strength))
            out = _match_color(out.resize(crop.size, Image.LANCZOS), crop)
            wy = _ramp(th, ov, yi > 0, yi < len(ys) - 1)[:, None]
            wx = _ramp(tw, ov, xi > 0, xi < len(xs) - 1)[None, :]
            wgt = (wy * wx)[..., None]
            acc[y:y + th, x:x + tw] += np.asarray(out, np.float32) * wgt
            wsum[y:y + th, x:x + tw] += wgt
            done += 1
            progress(done, total)
    res = Image.fromarray(np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8))
    if sharpen > 0:
        res = res.filter(ImageFilter.UnsharpMask(radius=1.6, percent=int(60 + 140 * sharpen), threshold=2))
    return res


# --------------------------------------------------------------------------- masked edit
def _seamless(new: Image.Image, old: Image.Image, mask: Image.Image, mode=cv2.MIXED_CLONE) -> Image.Image:
    """Poisson-blend `new` into `old` over `mask`: gradients are kept, the colour offset at the border is solved away, so a freshly painted
    patch takes on the lighting of its surroundings instead of leaving a halo."""
    m = np.asarray(mask.convert("L").resize(old.size, Image.BILINEAR)) > 100
    m[:2, :] = m[-2:, :] = False
    m[:, :2] = m[:, -2:] = False
    if not m.any() or m.all():
        return new
    ys, xs = np.where(m)
    center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
    m8 = (cv2.erode(m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)))
    if not m8.any():
        return new
    try:
        out = cv2.seamlessClone(cv2.cvtColor(np.asarray(new), cv2.COLOR_RGB2BGR), cv2.cvtColor(np.asarray(old), cv2.COLOR_RGB2BGR), m8, center, mode)
    except cv2.error:
        return new
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def _render_tile(engine, canvas: Image.Image, box, mask_tile: Image.Image, prompt, strength, seed, steps=4,
                 match=False, gen_mask: Image.Image | None = None, seamless: bool = False) -> Image.Image:
    """strength >= 0.9 (or a gen_mask) paints NEW content with latent-blended inpainting that sees the real
    surroundings; lower strengths are a plain img2img re-render of the crop."""
    crop = canvas.crop(box)
    up = crop.resize((512, 512), Image.LANCZOS)
    if strength >= 0.9:
        gm = (gen_mask if gen_mask is not None else mask_tile).resize((512, 512), Image.BILINEAR)
        out = engine.inpaint(up, gm, prompt, steps=steps, seed=seed)
    else:
        out = engine.generate(dict(prompt=prompt, width=512, height=512, steps=steps, seed=seed, init=up, strength=strength))
    out = out.resize(crop.size, Image.LANCZOS)
    if match:
        out = _match_color(out, crop)
    if seamless:
        out = _seamless(out, crop, gen_mask if gen_mask is not None else mask_tile)
    res = canvas.copy()
    res.paste(out, box[:2], mask_tile)
    return res


def _square_box(bbox, W, H, context, floor=192):
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(min(max(max(x2 - x1, y2 - y1) * (1 + 2 * context), floor), min(W, H)))
    l = int(min(max(cx - side / 2, 0), W - side))
    t = int(min(max(cy - side / 2, 0), H - side))
    return l, t, l + side, t + side


def edit_region(engine, img: Image.Image, mask: Image.Image, prompt: str, strength=0.8, seed=0, context=0.25,
                feather=0.04, grow=4, seamless: bool = True) -> Image.Image:
    """Re-render only the painted area. The crop around it gets full 512 px resolution; the result is feathered
    back so the seam lies outside the mask."""
    img = img.convert("RGB")
    W, H = img.size
    m = mask.convert("L").resize((W, H), Image.BILINEAR).point(lambda v: 255 if v > 24 else 0)
    bbox = m.getbbox()
    if not bbox:
        raise ValueError("The mask is empty — paint the area you want to change.")
    box = _square_box(bbox, W, H, context)
    side = box[2] - box[0]
    mt = m.crop(box)
    if grow:
        mt = mt.filter(ImageFilter.MaxFilter(grow * 2 + 1))
    mt = mt.filter(ImageFilter.GaussianBlur(max(2, side * feather)))
    return _render_tile(engine, img, box, mt, prompt, strength, seed, match=strength < 0.6, seamless=seamless)



# --------------------------------------------------------------------------- stickers
def sticker_size(box_w: float, box_h: float) -> tuple[int, int]:
    """Canvas for generating the sticker: follows the shape of the area it will fill, so tall things are generated tall."""
    ar = box_w / max(1.0, box_h)
    if ar >= 1.45:
        return 640, 448
    if ar <= 0.69:
        return 448, 640
    return 512, 512


def make_sticker(engine, prompt: str, box_w: float, box_h: float, seed: int = 0, model: dict | None = None, tries: int = 3,
                 progress=lambda m: None, cancelled=lambda: False) -> tuple[Image.Image, dict]:
    """Generate `prompt` as a single object on a plain white background and cut it out (RGBA, trimmed). Retries with another seed when the
    cut-out is empty, fills the whole frame, or the object touches every edge."""
    from . import cutout
    m = model or {}
    w, h = sticker_size(box_w, box_h)
    full = (f"({prompt}:1.5), centered, single subject, whole object in frame, plain simple background, "
            "clean studio lighting, soft even light, no text, no frame")
    best, info = None, {}
    for k in range(max(1, tries)):
        if cancelled():
            raise Cancelled()
        progress(f"Making the sticker (try {k + 1})")
        img = engine.generate(dict(prompt=full, negative="background scenery, ground, floor, clutter, multiple objects, cropped, cut off, text, watermark",
                                   width=w, height=h, steps=int(m.get("steps", 4)), guidance=float(m.get("guidance", 0.0)),
                                   scheduler=m.get("scheduler", "euler_a"), seed=seed + k * 17))
        progress(f"Cutting it out (try {k + 1})")
        rgba, bi = cutout.cutout(img, keep="main", feather=0.8, pad=2)
        a = np.asarray(rgba)[..., 3]
        cover = float((a > 127).sum()) / max(1, a.size)
        if not (a > 40).any():
            continue
        full_cover = bi.get("cover", cover)
        ok = 0.04 < full_cover < 0.8                      # something real, and not "the whole frame"
        score = (1.0 if ok else 0.3) - abs(full_cover - 0.3)
        if best is None or score > best[0]:
            best, info = (score, rgba), {"cover": full_cover, "method": bi.get("method", "isnet"), "attempt": k + 1, "clean": ok}
        if ok:
            break
    if best is None:
        raise ValueError("Could not cut the sticker out of the generated image. Try describing a single, clearly outlined object.")
    sticker, _ = _autocrop(best[1])
    return sticker, info


def _autocrop(img: Image.Image, pad: int = 2):
    a = np.asarray(img)[..., 3]
    ys, xs = np.where(a > 12)
    if not len(xs):
        return img, (0, 0, img.width, img.height)
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(img.width, xs.max() + 1 + pad), min(img.height, ys.max() + 1 + pad))
    return img.crop(box), box


def place_sticker(base: Image.Image, sticker: Image.Image, area: tuple, rotate: float = 0.0, flip: bool = False, scale: float = 1.0,
                  anchor: str = "center", shadow: float = 0.35, match: float = 0.35) -> tuple[Image.Image, Image.Image, tuple]:
    """Fit the sticker into `area` (x1,y1,x2,y2), turn it, match its colours to the scene around it, add a soft contact shadow and composite.
    Returns (composite, placed-alpha mask, placed box)."""
    base = base.convert("RGB")
    W, H = base.size
    x1, y1, x2, y2 = area
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    st = sticker.convert("RGBA")
    if flip:
        st = ImageOps.mirror(st)
    if abs(rotate) > 0.1:
        st = st.rotate(rotate, resample=Image.BICUBIC, expand=True)
        st, _ = _autocrop(st, 1)
    k = min(bw / st.width, bh / st.height) * max(0.2, scale)
    nw, nh = max(4, int(round(st.width * k))), max(4, int(round(st.height * k)))
    st = st.resize((nw, nh), Image.LANCZOS)
    cx = (x1 + x2) / 2
    px = int(round(cx - nw / 2))
    py = int(round((y2 - nh) if anchor == "bottom" else ((y1 + y2) / 2 - nh / 2)))
    # keep it inside the picture
    px = min(max(px, 0), max(0, W - nw))
    py = min(max(py, 0), max(0, H - nh))
    # colour match to the scene around the spot
    if match > 0:
        ring = np.asarray(base.crop((max(0, px - 40), max(0, py - 40), min(W, px + nw + 40), min(H, py + nh + 40))).convert("RGB"))
        s_arr = np.asarray(st)
        sel = s_arr[..., 3] > 128
        if sel.sum() > 50 and ring.size:
            lab_s = cv2.cvtColor(s_arr[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            lab_r = cv2.cvtColor(ring, cv2.COLOR_RGB2LAB).astype(np.float32)
            ms, mr = lab_s[sel].mean(0), lab_r.reshape(-1, 3).mean(0)
            ss, sr = lab_s[sel].std(0) + 1e-3, lab_r.reshape(-1, 3).std(0) + 1e-3
            out = lab_s.copy()
            out[..., 0] += match * 0.6 * (mr[0] - ms[0])                           # brightness follows the scene, partly
            out[..., 1:] += match * 0.5 * (mr[1:] - ms[1:])                         # tint follows the scene, partly
            out[..., 0] = (out[..., 0] - out[..., 0][sel].mean()) * (1 + match * 0.3 * (min(sr[0] / ss[0], 1.6) - 1)) + out[..., 0][sel].mean()
            rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
            st = Image.fromarray(np.dstack([rgb, s_arr[..., 3]]), "RGBA")
    # soft alpha edge without a bright fringe
    a = np.asarray(st)[..., 3].astype(np.float32)
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((2, 2), np.uint8)), (0, 0), 0.8)
    st = Image.fromarray(np.dstack([np.asarray(st)[..., :3], np.clip(a, 0, 255).astype(np.uint8)]), "RGBA")
    comp = base.copy().convert("RGBA")
    if shadow > 0:
        sh_w, sh_h = int(nw * 0.9), max(6, int(nh * 0.10))
        sh = Image.new("L", (nw + 80, nh + 80), 0)
        ImageDraw.Draw(sh).ellipse((40 + (nw - sh_w) // 2, 40 + nh - sh_h // 2 - 2, 40 + (nw + sh_w) // 2, 40 + nh + sh_h // 2), fill=int(255 * shadow))
        drop = np.asarray(st)[..., 3].astype(np.float32) / 255.0
        drop = cv2.GaussianBlur(np.pad(drop, 40), (0, 0), max(3, nw * 0.03)) * 0.35 * shadow
        shadow_a = np.clip(np.asarray(sh.filter(ImageFilter.GaussianBlur(max(3, nw * 0.04)))).astype(np.float32) / 255.0 + np.roll(drop, (int(nh * 0.03), int(nw * 0.03)), (0, 1)), 0, 0.85)
        layer = Image.fromarray(np.dstack([np.zeros((nh + 80, nw + 80, 3), np.uint8), (shadow_a * 255).astype(np.uint8)]), "RGBA")
        comp.paste(layer, (px - 40, py - 40), layer)
    comp.alpha_composite(st, (px, py))
    placed = Image.new("L", (W, H), 0)
    placed.paste(st.split()[3], (px, py))
    return comp.convert("RGB"), placed, (px, py, px + nw, py + nh)


def add_sticker(engine, img: Image.Image, mask: Image.Image, sticker: Image.Image, prompt: str = "", rotate=0.0, flip=False, scale=1.0, anchor="center",
                shadow=0.35, match=0.35, harmonize=0.3, seed=0) -> Image.Image:
    """Composite a cut-out onto the picture inside the painted area, then (harmonize > 0) let the model re-render a thin band around it at low
    strength so lighting, edges and colour sit in the scene."""
    W, H = img.size
    m = mask.convert("L").resize((W, H), Image.BILINEAR).point(lambda v: 255 if v > 24 else 0)
    bbox = m.getbbox()
    if not bbox:
        raise ValueError("The mask is empty - paint the area where the sticker should go.")
    comp, placed, pbox = place_sticker(img, sticker, bbox, rotate, flip, scale, anchor, shadow, match)
    if harmonize <= 0.01 or engine is None:
        return comp
    box = _square_box(pbox, W, H, 0.35, floor=192)
    band = placed.crop(box).filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(max(3, (box[2] - box[0]) * 0.02)))
    tint = (prompt or "").strip()
    pr = (f"({tint}:1.2), " if tint else "") + "matching style and lighting, natural, seamless, cohesive scene"
    return _render_tile(engine, comp, box, band, pr, float(harmonize), seed, match=True)

# --------------------------------------------------------------------------- extend canvas
def extend(engine, img: Image.Image, left: int, top: int, right: int, bottom: int, prompt: str, strength=0.92,
           seed=0, progress=lambda d, t: None, cancelled=lambda: False) -> Image.Image:
    """Outpaint: grow the canvas in <=256 px passes; each pass fills the new border with blurred reflection and
    lets the model paint over it in overlapping 512 px tiles (original pixels are never touched)."""
    cur = img.convert("RGB")
    rem = [max(0, int(left)), max(0, int(top)), max(0, int(right)), max(0, int(bottom))]
    scale = min(1.0, MAX_SIDE / max(cur.width + rem[0] + rem[2], cur.height + rem[1] + rem[3]))
    if scale < 1:
        rem = [int(v * scale) for v in rem]
    passes = max(math.ceil(max(rem) / 192), 1) if any(rem) else 0
    total = passes * 4
    done = 0
    for _ in range(passes):
        step = [min(192, v) for v in rem]
        rem = [v - s for v, s in zip(rem, step)]
        l, t, r, b = step
        if not any(step):
            break
        W, H = cur.size
        nw, nh = W + l + r, H + t + b
        arr = cv2.copyMakeBorder(np.asarray(cur), t, b, l, r, cv2.BORDER_REFLECT)
        arr = np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(6)))
        canvas = Image.fromarray(arr)
        canvas.paste(cur, (l, t))                                  # sharp original on top
        known = Image.new("L", (nw, nh), 0)
        known.paste(255, (l, t, l + W, t + H))
        new_mask = ImageOps.invert(known)
        # tiles that touch the new area, along the border
        T = min(512, nw, nh)
        xs, ys = _tile_positions(nw, T, T // 2), _tile_positions(nh, T, T // 2)
        for y in ys:
            for x in xs:
                if cancelled():
                    raise Cancelled()
                mt = new_mask.crop((x, y, x + T, y + T))
                if not mt.getbbox():
                    continue
                gen = mt.filter(ImageFilter.MaxFilter(31))                      # grow 15 px into the known image
                mt = gen.filter(ImageFilter.GaussianBlur(T * 0.025))
                canvas = _render_tile(engine, canvas, (x, y, x + T, y + T), mt, prompt, max(strength, 0.95),
                                      seed + x + y * 31, gen_mask=gen)
                done += 1
                progress(min(done, total), max(total, done))
        cur = canvas
    return cur


# --------------------------------------------------------------------------- colour grading
LOOKS = {
    "Cinematic": dict(contrast=.25, saturation=.1, temperature=.15, tint=-.1, vignette=.35, shadows=-.2),
    "Warm film": dict(temperature=.35, contrast=.15, saturation=-.1, grain=.3, vignette=.25, highlights=-.1),
    "Punchy": dict(contrast=.35, saturation=.35, clarity=.4, sharpen=.3),
    "Faded": dict(contrast=-.25, saturation=-.25, brightness=.08, temperature=.1, grain=.2),
    "Mono": dict(saturation=-1, contrast=.3, vignette=.3, grain=.25),
    "Cool night": dict(temperature=-.4, exposure=-.3, contrast=.2, vignette=.4, saturation=.1),
}

ADJUST_DEFAULT = dict(exposure=0, brightness=0, contrast=0, highlights=0, shadows=0, saturation=0, hue=0,
                      temperature=0, tint=0, sharpen=0, clarity=0, vignette=0, grain=0)


def adjust(img: Image.Image, p: dict) -> Image.Image:
    p = {**ADJUST_DEFAULT, **{k: float(v) for k, v in (p or {}).items() if k in ADJUST_DEFAULT}}
    alpha = img.split()[-1] if img.mode == "RGBA" else None          # grading must not flatten transparent sprites
    x = np.asarray(img.convert("RGB"), np.float32) / 255.0
    if p["exposure"]:
        x = x * (2.0 ** p["exposure"])
    if p["brightness"]:
        x = x + p["brightness"] * 0.25
    if p["contrast"]:
        x = (x - 0.5) * (1 + p["contrast"]) + 0.5
    if p["highlights"] or p["shadows"]:
        lum = (x * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        x = x + p["highlights"] * 0.3 * np.clip(lum - 0.5, 0, 1) * 2 + p["shadows"] * 0.3 * np.clip(0.5 - lum, 0, 1) * 2
    if p["temperature"] or p["tint"]:
        x = x * np.array([1 + p["temperature"] * 0.18, 1 - p["tint"] * 0.12, 1 - p["temperature"] * 0.18], np.float32)
    x = np.clip(x, 0, 1)
    if p["saturation"]:
        g = (x * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        x = np.clip(g + (x - g) * (1 + p["saturation"]), 0, 1)
    if p["hue"]:
        hsv = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int32) + int(p["hue"] / 2)) % 180
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    if p["clarity"]:
        out = out.filter(ImageFilter.UnsharpMask(radius=max(out.size) / 60, percent=int(40 + 120 * abs(p["clarity"])), threshold=0))
    if p["sharpen"]:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.4, percent=int(50 + 200 * p["sharpen"]), threshold=2))
    x = np.asarray(out, np.float32) / 255.0
    if p["vignette"]:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 1.414
        x = x * (1 - p["vignette"] * np.clip(r, 0, 1) ** 2.2)[..., None]
    if p["grain"]:
        rng = np.random.default_rng(7)
        x = x + rng.normal(0, p["grain"] * 0.05, x.shape[:2])[..., None].astype(np.float32)
    res = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    if alpha is not None:
        res = res.convert("RGBA")
        res.putalpha(alpha)
    return res


# --------------------------------------------------------------------------- geometry
ASPECTS = {"1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 3 / 2, "2:3": 2 / 3, "21:9": 21 / 9}


def transform(img: Image.Image, ops: dict) -> Image.Image:
    im = img.convert("RGBA") if img.mode == "RGBA" else img.convert("RGB")      # keep transparency (sprites)
    rot = float(ops.get("rotate") or 0) % 360          # degrees clockwise
    if rot:
        if rot % 90 == 0:
            im = im.transpose({90: Image.ROTATE_270, 180: Image.ROTATE_180, 270: Image.ROTATE_90}[int(rot)])
        else:
            im = im.rotate(-rot, expand=True, resample=Image.BICUBIC)
    if ops.get("flip_h"):
        im = ImageOps.mirror(im)
    if ops.get("flip_v"):
        im = ImageOps.flip(im)
    if ops.get("crop_aspect") in ASPECTS:
        a = ASPECTS[ops["crop_aspect"]]
        w, h = im.size
        nw, nh = (int(h * a), h) if w / h > a else (w, int(w / a))
        l, t = (w - nw) // 2, (h - nh) // 2
        im = im.crop((l, t, l + nw, t + nh))
    if ops.get("crop_box"):
        x1, y1, x2, y2 = ops["crop_box"]
        W, H = im.size
        im = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
    if ops.get("resize_w") or ops.get("resize_h"):
        w, h = im.size
        rw, rh = int(ops.get("resize_w") or 0), int(ops.get("resize_h") or 0)
        if rw and not rh:
            rh = int(h * rw / w)
        if rh and not rw:
            rw = int(w * rh / h)
        im = im.resize((max(1, min(rw, MAX_SIDE)), max(1, min(rh, MAX_SIDE))), Image.LANCZOS)
    return im
