"""Game-asset kit: pure image operations on RGBA sprites (no GPU, no model).

Everything takes and returns PIL images; RGBA is the working format. Functions are small and composable so an
agent (or the Edit UI) can chain them: remove background -> trim -> outline -> animate -> pack an atlas.
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


# --------------------------------------------------------------------------- helpers
def rgba(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGBA" else img.convert("RGBA")


def hex_color(c, default=(255, 255, 255)):
    if isinstance(c, (tuple, list)):
        return tuple(int(v) for v in c[:3])
    try:
        c = str(c).lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def _np(img: Image.Image) -> np.ndarray:
    return np.asarray(rgba(img), np.float32)


def _from(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


def checker(size, cell=16, a=(200, 200, 205), b=(150, 150, 158)) -> Image.Image:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx // cell + yy // cell) % 2).astype(bool)
    arr = np.where(m[..., None], np.array(a, np.uint8), np.array(b, np.uint8)).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def on_checker(img: Image.Image) -> Image.Image:
    base = checker(img.size).convert("RGBA")
    base.alpha_composite(rgba(img))
    return base.convert("RGB")


# --------------------------------------------------------------------------- background removal
def estimate_background(rgb: np.ndarray, ring: int = 3):
    h, w = rgb.shape[:2]
    r = max(1, min(ring, h // 4, w // 4))
    border = np.concatenate([rgb[:r].reshape(-1, 3), rgb[-r:].reshape(-1, 3), rgb[:, :r].reshape(-1, 3), rgb[:, -r:].reshape(-1, 3)])
    return np.median(border, axis=0), float(border.std(axis=0).mean())


def bgmask_fg_limit(bgmask: np.ndarray) -> float:
    """The gradient flood may only shrink the subject, never grow it: it must leave less foreground than plain flooding did."""
    return float(1.0 - bgmask.mean()) + 1e-6


def remove_background(img: Image.Image, method: str = "auto", tolerance: float = 18.0, feather: float = 1.0,
                      color=None, defringe: bool = True) -> tuple[Image.Image, dict]:
    """-> (RGBA, info). 'auto' uses a flood fill from the borders when the background is plain (generate sprites on a
    flat background for best results) and GrabCut when it is busy. 'chroma' keys a given colour everywhere."""
    src = rgba(img)
    rgb = np.asarray(src.convert("RGB"))
    h, w = rgb.shape[:2]
    bg, spread = estimate_background(rgb.astype(np.float32))
    if method == "chroma" and color is not None:
        bg = np.array(hex_color(color), np.float32)
    info = {"background": [int(v) for v in bg], "border_spread": round(spread, 1)}
    use_grabcut = method == "grabcut" or (method == "auto" and spread > 26)
    from . import cutout as _cut
    if method in ("model", "auto"):
        # the segmentation network finds the main object on ANY background (colour fills eat pale subjects: a white face, a light platform).
        # auto uses it whenever it can (first use downloads ~170 MB) and falls back to the colour methods when it cannot (offline).
        try:
            cut, ci = _cut.cutout(src.convert("RGB"), keep="main", feather=max(0.0, feather - 0.2), pad=-1)
            info.update(method="isnet", **{k: v for k, v in ci.items() if k != "method"})
            return rgba(cut), info
        except Exception as e:  # noqa: BLE001
            if method == "model":
                raise
            info["model_unavailable"] = f"{type(e).__name__}"
    if use_grabcut:
        scale = min(1.0, 512 / max(h, w))
        small = cv2.resize(rgb, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
        m = max(2, int(min(sh, sw) * 0.04))
        mask[:m], mask[-m:], mask[:, :m], mask[:, -m:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
        mask[sh // 4: sh * 3 // 4, sw // 4: sw * 3 // 4] = cv2.GC_FGD
        bgm, fgm = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, bgm, fgm, 4, cv2.GC_INIT_WITH_MASK)
        alpha = cv2.resize(np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        info["method"] = "grabcut"
    else:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        bgl = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        dist = np.sqrt(((lab - bgl) ** 2).sum(-1))
        # never let the tolerance reach the subject: cap it at half the background<->centre colour distance
        ch, cw = max(2, h // 3), max(2, w // 3)
        centre = dist[h // 2 - ch // 2: h // 2 + ch // 2, w // 2 - cw // 2: w // 2 + cw // 2]
        d_center = float(np.median(centre))
        if method != "chroma" and d_center > 0:
            tolerance = min(tolerance, max(6.0, 0.5 * d_center))
        info["tolerance_used"] = round(float(tolerance), 1)
        near = (dist < tolerance).astype(np.uint8)
        n, labels = cv2.connectedComponents(near, connectivity=4)
        edge_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
        if method == "chroma":
            bgmask = near.astype(bool)
        else:
            bgmask = np.isin(labels, list(edge_labels))
            # AI backgrounds are rarely flat: they carry a soft vignette. Also flood along gentle neighbour-to-neighbour
            # gradients from the border (stops at real edges), then keep it only if a plausible subject remains.
            lab8 = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (0, 0), 1.2)
            ffm = np.zeros((h + 2, w + 2), np.uint8)
            step = (max(2.0, tolerance * 0.22),) * 3
            for x in range(0, w, 8):
                for y in (0, h - 1):
                    if not ffm[y + 1, x + 1]:
                        cv2.floodFill(lab8, ffm, (x, y), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
            for y in range(0, h, 8):
                for x in (0, w - 1):
                    if not ffm[y + 1, x + 1]:
                        cv2.floodFill(lab8, ffm, (x, y), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
            grad = ffm[1:-1, 1:-1] > 0
            combined = bgmask | grad
            if 0.02 < 1.0 - combined.mean() and 1.0 - combined.mean() < bgmask_fg_limit(bgmask):
                bgmask = combined
                info["gradient_flood"] = True
        alpha = np.where(bgmask, 0, 255).astype(np.uint8)
        # soft edge: pixels hugging the background get partial alpha from their colour distance
        band = cv2.dilate(bgmask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~bgmask
        soft = np.clip((dist - tolerance * 0.5) / (tolerance * 0.9 + 1e-3), 0, 1) * 255
        alpha = np.where(band, np.minimum(alpha, soft), alpha).astype(np.uint8)
        info["method"] = "flood" if method != "chroma" else "chroma"
    # clean: drop tiny specks of foreground, soften
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= max(24, 0.0008 * h * w):
            keep[i] = True
    alpha = np.where(keep[lab_cc] | ((alpha > 0) & (alpha < 255) & cv2.dilate(keep[lab_cc].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)), alpha, 0).astype(np.uint8)
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
    out = np.dstack([rgb.astype(np.float32), alpha.astype(np.float32)])
    if defringe:
        a = (alpha.astype(np.float32) / 255.0)[..., None]
        edge = (a > 0.02) & (a < 0.98)
        fg = (rgb.astype(np.float32) - (1 - a) * bg) / np.maximum(a, 0.05)
        out[..., :3] = np.where(edge, np.clip(fg, 0, 255), out[..., :3])
    res = _from(out)
    info["opaque_fraction"] = round(float((alpha > 127).mean()), 3)
    return res, info


def autocrop(img: Image.Image, padding: int = 0, threshold: int = 8) -> tuple[Image.Image, tuple]:
    """Trim transparent borders. -> (image, (left, top, right, bottom) of the original it was cut from)."""
    a = rgba(img).split()[-1].point(lambda v: 255 if v > threshold else 0)
    box = a.getbbox()
    if not box:
        return rgba(img), (0, 0, img.width, img.height)
    l, t, r, b = box
    l, t, r, b = max(0, l - padding), max(0, t - padding), min(img.width, r + padding), min(img.height, b + padding)
    return rgba(img).crop((l, t, r, b)), (l, t, r, b)


# --------------------------------------------------------------------------- resize / canvas
def fit_to(img: Image.Image, w: int, h: int, fit: str = "contain", resample: str = "lanczos",
           pad_color=(0, 0, 0, 0)) -> Image.Image:
    res = {"nearest": Image.NEAREST, "lanczos": Image.LANCZOS, "bilinear": Image.BILINEAR}.get(resample, Image.LANCZOS)
    im = rgba(img)
    if fit == "stretch":
        return im.resize((w, h), res)
    k = max(w / im.width, h / im.height) if fit == "cover" else min(w / im.width, h / im.height)
    nw, nh = max(1, round(im.width * k)), max(1, round(im.height * k))
    im = im.resize((nw, nh), res)
    canvas = Image.new("RGBA", (w, h), tuple(pad_color) if len(pad_color) == 4 else (*pad_color, 255))
    if fit == "contain":
        canvas.alpha_composite(im, ((w - nw) // 2, (h - nh) // 2))
    else:                                                  # cover: centre-crop the overflow
        left, top = (nw - w) // 2, (nh - h) // 2
        canvas.paste(im.crop((left, top, left + w, top + h)), (0, 0))
    return canvas


def next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


# --------------------------------------------------------------------------- shapes, crops, frames
def shape_mask(size, shape: str = "circle", radius: float = 0.18) -> Image.Image:
    w, h = size
    m = Image.new("L", (w * 4, h * 4), 0)
    d = ImageDraw.Draw(m)
    W, H = w * 4, h * 4
    if shape == "circle":
        d.ellipse((0, 0, W - 1, H - 1), fill=255)
    elif shape == "rounded":
        d.rounded_rectangle((0, 0, W - 1, H - 1), int(min(W, H) * radius), fill=255)
    elif shape == "hex":
        pts = [(W * (0.5 + 0.5 * math.cos(math.radians(a))), H * (0.5 + 0.5 * math.sin(math.radians(a)))) for a in range(0, 360, 60)]
        d.polygon(pts, fill=255)
    elif shape == "diamond":
        d.polygon([(W / 2, 0), (W, H / 2), (W / 2, H), (0, H / 2)], fill=255)
    elif shape == "shield":
        d.polygon([(0, 0), (W, 0), (W, H * 0.55), (W / 2, H), (0, H * 0.55)], fill=255)
    else:
        d.rectangle((0, 0, W, H), fill=255)
    return m.resize((w, h), Image.LANCZOS)


ASPECTS = {"1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 3 / 2, "2:3": 2 / 3}


def head_box(face, mode: str, W: int, H: int, padding: float = 0.0):
    """Derive a crop box from a face box. Faces from detectors are tight (brow to chin), so heads, busts and
    waist-up shots are proportional expansions of it."""
    x1, y1, x2, y2 = face
    fw, fh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if mode == "face":
        bw, bh, cy2 = fw * 1.25, fh * 1.25, cy
    elif mode == "head":
        bw, bh, cy2 = fw * 1.9, fh * 2.0, cy - fh * 0.12          # hair above, neck below
    elif mode == "bust":
        bw, bh, cy2 = fw * 3.0, fh * 3.2, cy + fh * 0.75
    elif mode == "waist":
        bw, bh, cy2 = fw * 4.2, fh * 5.0, cy + fh * 1.7
    else:
        bw, bh, cy2 = fw * 1.9, fh * 2.0, cy
    bw, bh = bw * (1 + padding), bh * (1 + padding)
    return cx - bw / 2, cy2 - bh / 2, cx + bw / 2, cy2 + bh / 2


def crop_box(img: Image.Image, box, aspect=None, out_size=None, shape: str = "square", border=0, border_color="#ffffff",
             resample=Image.LANCZOS) -> Image.Image:
    """Crop to box (pixels, may exceed the image: the missing area is transparent), optionally forcing an aspect
    ratio, resizing to out_size (longest side) and masking to a shape with an optional border ring."""
    im = rgba(img)
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    a = ASPECTS.get(aspect) if isinstance(aspect, str) else aspect
    if shape in ("circle", "hex", "diamond"):
        a = 1.0
    if a:
        if bw / bh > a:
            nh = bw / a
            y1 -= (nh - bh) / 2
            y2 = y1 + nh
        else:
            nw = bh * a
            x1 -= (nw - bw) / 2
            x2 = x1 + nw
    x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    canvas = Image.new("RGBA", (max(1, x2 - x1), max(1, y2 - y1)), (0, 0, 0, 0))
    canvas.paste(im, (-x1, -y1))
    if out_size:
        k = out_size / max(canvas.size)
        canvas = canvas.resize((max(1, round(canvas.width * k)), max(1, round(canvas.height * k))), resample)
    if shape != "square":
        m = shape_mask(canvas.size, shape)
        canvas.putalpha(ImageChops.multiply(canvas.split()[-1], m))
        if border:
            ring = ImageChops.subtract(m, m.filter(ImageFilter.MinFilter(max(3, border * 2 + 1))))
            ringimg = Image.new("RGBA", canvas.size, (*hex_color(border_color), 255))
            ringimg.putalpha(ring)
            canvas.alpha_composite(ringimg)
    elif border:
        canvas = ImageOps.expand(canvas, border=border, fill=(*hex_color(border_color), 255))
    return canvas


# --------------------------------------------------------------------------- stylise
def outline(img: Image.Image, color="#000000", width: int = 2, mode: str = "outer") -> Image.Image:
    im = rgba(img)
    a = np.asarray(im.split()[-1])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1))
    if mode == "inner":
        edge = cv2.subtract(a, cv2.erode(a, k))
        ring = Image.fromarray(edge)
        out = im.copy()
        col = Image.new("RGBA", im.size, (*hex_color(color), 255))
        col.putalpha(ring)
        out.alpha_composite(col)
        return out
    grown = cv2.dilate(a, k)
    pad = width + 1
    canvas = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    ring = Image.new("RGBA", canvas.size, (*hex_color(color), 255))
    g = Image.new("L", canvas.size, 0)
    g.paste(Image.fromarray(grown), (pad, pad))
    ring.putalpha(g)
    canvas.alpha_composite(ring)
    canvas.alpha_composite(im, (pad, pad))
    return canvas


def drop_shadow(img: Image.Image, offset=(6, 8), blur: float = 6, opacity: float = 0.55, color="#000000") -> Image.Image:
    im = rgba(img)
    pad = int(blur * 2 + max(abs(offset[0]), abs(offset[1])) + 2)
    canvas = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", canvas.size, (*hex_color(color), 255))
    a = Image.new("L", canvas.size, 0)
    a.paste(im.split()[-1], (pad + offset[0], pad + offset[1]))
    a = a.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * opacity))
    sh.putalpha(a)
    canvas.alpha_composite(sh)
    canvas.alpha_composite(im, (pad, pad))
    return canvas


def glow(img: Image.Image, color="#ffd966", radius: float = 10, strength: float = 1.0) -> Image.Image:
    im = rgba(img)
    pad = int(radius * 3)
    canvas = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    a = Image.new("L", canvas.size, 0)
    a.paste(im.split()[-1], (pad, pad))
    a = a.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: min(255, int(v * 2.2 * strength)))
    g = Image.new("RGBA", canvas.size, (*hex_color(color), 255))
    g.putalpha(a)
    canvas.alpha_composite(g)
    canvas.alpha_composite(im, (pad, pad))
    return canvas


def pixelate(img: Image.Image, pixel_size: int = 0, target_width: int = 0, colors: int = 16, dither: bool = False,
             palette=None, alpha_cut: int = 128, upscale: bool = True) -> Image.Image:
    """Chunky pixel art: downscale (box filter), quantise to a small palette, hard alpha, scale back up with
    nearest-neighbour so each art pixel is a clean block."""
    im = rgba(img)
    if target_width:
        pixel_size = max(1, round(im.width / target_width))
    pixel_size = max(1, int(pixel_size or 4))
    sw, sh = max(1, im.width // pixel_size), max(1, im.height // pixel_size)
    small = im.resize((sw, sh), Image.BOX)
    a = small.split()[-1].point(lambda v: 255 if v >= alpha_cut else 0)
    rgb = small.convert("RGB")
    if palette:
        pal = Image.new("P", (1, 1))
        flat = []
        for c in palette[:256]:
            flat += list(hex_color(c))
        pal.putpalette(flat + [0] * (768 - len(flat)))
        q = rgb.quantize(palette=pal, dither=Image.FLOYDSTEINBERG if dither else Image.NONE)
    else:
        q = rgb.quantize(colors=max(2, min(256, int(colors))), method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG if dither else Image.NONE)
    out = q.convert("RGBA")
    out.putalpha(a)
    return out.resize((sw * pixel_size, sh * pixel_size), Image.NEAREST) if upscale else out


def adjust_colors(img: Image.Image, hue: float = 0, saturation: float = 0, brightness: float = 0, contrast: float = 0,
                  tint=None, tint_strength: float = 0.5, grayscale: bool = False) -> Image.Image:
    im = rgba(img)
    a = im.split()[-1]
    x = np.asarray(im.convert("RGB"), np.float32) / 255.0
    if grayscale:
        g = (x * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        x = np.repeat(g, 3, -1)
    if hue:
        hsv = cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int32) + int(hue / 2)) % 180
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    if saturation:
        g = (x * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        x = g + (x - g) * (1 + saturation)
    if brightness:
        x = x + brightness * 0.3
    if contrast:
        x = (x - 0.5) * (1 + contrast) + 0.5
    if tint:
        t = np.array(hex_color(tint), np.float32) / 255.0
        lum = (x * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        x = x * (1 - tint_strength) + (lum * t * 1.6) * tint_strength
    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    out.putalpha(a)
    return out


def quantize_palette(img: Image.Image, colors: int = 8, dither: bool = False) -> Image.Image:
    im = rgba(img)
    q = im.convert("RGB").quantize(colors=max(2, int(colors)), method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG if dither else Image.NONE).convert("RGBA")
    q.putalpha(im.split()[-1])
    return q


def normal_map(img: Image.Image, strength: float = 2.0, blur: float = 1.0) -> Image.Image:
    g = np.asarray(rgba(img).convert("L"), np.float32) / 255.0
    if blur:
        g = cv2.GaussianBlur(g, (0, 0), blur)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * strength
    n = np.dstack([-dx, dy, np.ones_like(g)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
    res = Image.fromarray(out).convert("RGBA")
    res.putalpha(rgba(img).split()[-1])
    return res


def scanlines(img: Image.Image, spacing: int = 3, darkness: float = 0.35) -> Image.Image:
    a = _np(img)
    a[::max(2, spacing), :, :3] *= (1 - darkness)
    return _from(a)


def chromatic_aberration(img: Image.Image, shift: int = 3) -> Image.Image:
    a = _np(img)
    a[..., 0] = np.roll(a[..., 0], shift, axis=1)
    a[..., 2] = np.roll(a[..., 2], -shift, axis=1)
    return _from(a)


def make_tileable(img: Image.Image, axes: str = "both", blend: float = 0.3) -> Image.Image:
    """Seamless by offset cross-fade: blend the image with a half-shifted copy so the wrap edges meet. Good for
    noisy textures; use the AI seam fix (inpaint) for structured ones."""
    a = np.asarray(img.convert("RGB"), np.float32)
    h, w = a.shape[:2]
    out = a
    if axes in ("both", "x"):
        sh = np.roll(out, w // 2, axis=1)
        ramp = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / (w * blend), 0, 1)[None, :, None]
        out = out * ramp + sh * (1 - ramp)
    if axes in ("both", "y"):
        sh = np.roll(out, h // 2, axis=0)
        ramp = np.clip(np.minimum(np.arange(h), h - 1 - np.arange(h)) / (h * blend), 0, 1)[:, None, None]
        out = out * ramp + sh * (1 - ramp)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def tile_preview(img: Image.Image, n: int = 2) -> Image.Image:
    im = img.convert("RGB")
    out = Image.new("RGB", (im.width * n, im.height * n))
    for y in range(n):
        for x in range(n):
            out.paste(im, (x * im.width, y * im.height))
    return out


def luma_to_alpha(img: Image.Image, lo: float = 0.04, hi: float = 0.9, gamma: float = 0.85, edge_fade: float = 0.12,
                  bound: str = "box", detail: float = 0.0) -> Image.Image:
    """VFX on black -> RGBA: brightness becomes opacity and colour is un-premultiplied, so the effect composites
    correctly over any background. edge_fade softly zeroes the borders so nothing is cut off. bound: "box" fades each
    edge on its own (tall flames and wide slashes keep their shape), "circle" is the old radial fade, "none" leaves it.
    detail > 0 adds local contrast and sharpening so fine flame tongues and bolt branches survive."""
    x = np.asarray(img.convert("RGB"), np.float32) / 255.0
    if detail > 0:
        blur = cv2.GaussianBlur(x, (0, 0), 6)
        x = np.clip(x + (x - blur) * (0.9 * detail), 0, 1)
        fine = cv2.GaussianBlur(x, (0, 0), 1.2)
        x = np.clip(x + (x - fine) * (0.8 * detail), 0, 1)
    m = x.max(-1)
    a = np.clip((m - lo) / max(hi - lo, 1e-3), 0, 1) ** gamma
    col = np.where(m[..., None] > 1e-4, x / np.maximum(m[..., None], 1e-4), 0)
    col = np.clip(col * np.minimum(1.0, m[..., None] * 1.8 + 0.25), 0, 1)
    h, w = a.shape
    if edge_fade > 0 and bound != "none":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        if bound == "circle":
            r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
            a = a * np.clip((1.0 - r) / max(edge_fade * 2, 1e-3), 0, 1)
        else:
            d = np.minimum(np.minimum(xx, w - 1 - xx) / w, np.minimum(yy, h - 1 - yy) / h)
            a = a * np.clip(d / max(edge_fade * 0.5, 1e-3), 0, 1) ** 1.5
    out = np.dstack([col * 255, a * 255])
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def flame_envelope(w: int, h: int, seed: int, phase: float = 0.0, width: float = 0.44) -> np.ndarray:
    """Teardrop flame silhouette (wide at the base, tapering to a licking tip) with a noisy, slowly flickering edge.
    Multiply into alpha so a flame sheet reads as one flame instead of a full-canvas texture. Phase 0..1 loops."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y, x = 1.0 - yy / h, (xx / w - 0.5)   # y runs 0 at the base to 1 at the tip
    k = 2 * math.pi
    sway = sum(a * np.sin(k * (f * y * 0.8 + ph + phase * m)) for a, f, ph, m in
               ((0.05, 1.0, rng.random(), 1), (0.025, 2.3, rng.random(), 2), (0.012, 4.7, rng.random(), 3)))
    half = width * np.clip(1.0 - y ** 1.35 * 0.93, 0.0, 1.0) ** 0.9
    edge = (rng.normal(size=(h // 16 + 2, w // 16 + 2)).astype(np.float32))
    edge = cv2.resize(edge, (w, h), interpolation=cv2.INTER_CUBIC) * 0.035 * (0.3 + y)
    d = np.abs(x - sway * (y ** 0.8) + edge) / np.maximum(half, 1e-3)
    return np.clip((1.0 - d) / 0.35, 0, 1) * (y > 0.015)


COLOR_RGB = {"orange": (255, 150, 40), "red": (255, 60, 50), "blue": (80, 150, 255), "electric blue": (90, 170, 255), "cyan": (80, 240, 255),
             "green": (90, 255, 120), "toxic green": (140, 255, 60), "purple": (180, 90, 255), "violet": (160, 100, 255), "yellow": (255, 230, 90),
             "white": (255, 255, 255), "pink": (255, 110, 200), "gold": (255, 200, 70), "ice": (160, 220, 255)}


def _rgb_of(color: str) -> tuple:
    c = (color or "").lower()
    for k in sorted(COLOR_RGB, key=len, reverse=True):
        if k in c:
            return COLOR_RGB[k]
    return (150, 190, 255)


def procedural_bolts(w: int, h: int, n: int, seed: int, color: str = "electric blue", loop: bool = True, branches: int = 4) -> list:
    """Real forked lightning: jittered midpoint-displacement bolts with branches and a layered glow. Each frame re-strikes
    with new jitter around the same skeleton so it crackles. Returns black-background RGB images (feed to luma_to_alpha)."""
    rng = np.random.default_rng(seed)
    tint = np.array(_rgb_of(color), np.float32) / 255.0
    base_x = rng.uniform(0.35, 0.65)
    frames = []

    def bolt(p0, p1, jit, depth=0, level=1.0, out=None, rnd=None):
        pts = [np.array(p0, np.float32), np.array(p1, np.float32)]
        off = jit
        for _ in range(7 if depth == 0 else 5):
            new = []
            for a, b in zip(pts[:-1], pts[1:]):
                mid = (a + b) / 2
                d = b - a
                nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-3)
                new += [a, mid + nrm * rnd.normal() * off]
            new.append(pts[-1])
            pts = new
            off *= 0.55
        out.append((pts, level, depth))
        if depth < 2:
            k = branches if depth == 0 else 1
            for _ in range(rnd.integers(max(1, k - 2), k + 1)):
                i = int(rnd.integers(len(pts) // 6, len(pts) * 5 // 6))
                direction = pts[min(i + 6, len(pts) - 1)] - pts[i]
                ang = rnd.uniform(0.35, 0.9) * (1 if rnd.random() < 0.5 else -1)
                c, s_ = math.cos(ang), math.sin(ang)
                nd = np.array([direction[0] * c - direction[1] * s_, direction[0] * s_ + direction[1] * c])
                ln = (1.2 if depth == 0 else 0.6) * rnd.uniform(0.15, 0.32) * h / max(np.linalg.norm(nd), 1e-3)
                bolt(pts[i], pts[i] + nd * ln, jit * 0.35, depth + 1, level * 0.65, out, rnd)

    for f in range(n):
        phase = f / n
        strike = 0.55 + 0.45 * abs(math.sin(math.pi * (phase * 2 + 0.25))) if loop else 1.0
        rnd = np.random.default_rng(seed + f * 7919 % 100003)
        segs = []
        start = (w * (base_x + rnd.normal() * 0.02), h * 0.04)
        end = (w * (base_x + rnd.normal() * 0.08), h * 0.96)
        bolt(start, end, w * 0.11, 0, 1.0, segs, rnd)
        core = np.zeros((h, w), np.float32)
        for pts, level, depth in segs:
            arr = np.array([[int(q[0] * 4), int(q[1] * 4)] for q in pts], np.int32)
            cv2.polylines(core, [arr], False, float(level), max(1, int(w * (0.009 if depth == 0 else 0.0075 if depth == 1 else 0.005))), cv2.LINE_AA, shift=2)
        glow = sum(cv2.GaussianBlur(core, (0, 0), w * r) * k for r, k in ((0.010, 3.0), (0.03, 2.2), (0.08, 1.3)))
        lum = np.clip(core * 0.9 + glow * 0.55, 0, 1) * strike
        white = np.clip((core - 0.35) * 1.5, 0, 1)[..., None]
        img = np.clip(lum[..., None] * tint[None, None] * 1.15 + white * 0.8 * strike, 0, 1)
        frames.append(Image.fromarray((img * 255).astype(np.uint8), "RGB"))
    return frames


# --------------------------------------------------------------------------- animation
def _affine(a: np.ndarray, sx=1.0, sy=1.0, rot=0.0, tx=0.0, ty=0.0, anchor=(0.5, 0.5)) -> np.ndarray:
    """Warp a premultiplied RGBA array around an anchor (fractions of w/h) with scale, rotation (deg) and shift."""
    h, w = a.shape[:2]
    ax, ay = anchor[0] * w, anchor[1] * h
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    M = np.float32([[sx * c, -sx * s, 0], [sy * s, sy * c, 0]])
    M[0, 2] = ax - (M[0, 0] * ax + M[0, 1] * ay) + tx
    M[1, 2] = ay - (M[1, 0] * ax + M[1, 1] * ay) + ty
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _premul(im: Image.Image) -> np.ndarray:
    a = _np(im)
    a[..., :3] *= a[..., 3:4] / 255.0
    return a


def _unpremul(a: np.ndarray) -> Image.Image:
    a = a.copy()
    al = a[..., 3:4]
    a[..., :3] = np.where(al > 0.5, a[..., :3] * 255.0 / np.maximum(al, 1e-3), 0)
    return _from(a)


ANIMATIONS = {
    "idle_bob": "Gentle up/down bob (looping)",
    "breathe": "Squash-and-stretch breathing, feet planted (looping)",
    "pulse": "Scale pulse (looping)",
    "float": "Hover with slight sway (looping)",
    "wobble": "Rock side to side (looping)",
    "shake": "Decaying shake, for hits (one-shot)",
    "hit_flash": "Flash to a colour and back (one-shot)",
    "bounce": "Jump with squash on landing (looping)",
    "pop_in": "Scale up with overshoot (one-shot)",
    "fade_in": "Fade from transparent (one-shot)",
    "fade_out": "Fade to transparent (one-shot)",
    "dissolve_out": "Burn away with glowing edge (one-shot)",
    "dissolve_in": "Materialise with glowing edge (one-shot)",
    "flip": "Card-style horizontal flip (looping)",
    "slide_in": "Slide in from the left (one-shot)",
}


def animate(img: Image.Image, name: str, frames: int = 8, amplitude: float = 1.0, color="#ffffff", seed: int = 7) -> list[Image.Image]:
    """Frames of a procedural animation of one sprite. Canvas size is unchanged, so leave transparent margin
    (use pad) if the motion is large. amplitude scales the motion."""
    if name not in ANIMATIONS:
        raise ValueError(f"unknown animation '{name}'. Choose from {sorted(ANIMATIONS)}")
    im = rgba(img)
    base = _premul(im)
    h, w = base.shape[:2]
    n = max(2, int(frames))
    rng = np.random.default_rng(seed)
    out = []
    noise = None
    if name.startswith("dissolve"):
        noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), max(2.0, min(h, w) / 40))
        noise = (noise - noise.min()) / max(noise.max() - noise.min(), 1e-6)
    for i in range(n):
        t = i / n if name in ("idle_bob", "breathe", "pulse", "float", "wobble", "bounce", "flip") else i / (n - 1)
        s = math.sin(2 * math.pi * t)
        a = base
        if name == "idle_bob":
            a = _affine(base, ty=-s * h * 0.03 * amplitude)
        elif name == "breathe":
            k = 0.035 * amplitude * s
            a = _affine(base, sx=1 - k * 0.5, sy=1 + k, anchor=(0.5, 1.0))
        elif name == "pulse":
            k = 1 + 0.08 * amplitude * s
            a = _affine(base, sx=k, sy=k)
        elif name == "float":
            a = _affine(base, ty=-s * h * 0.04 * amplitude, rot=math.sin(2 * math.pi * t + 1) * 2.5 * amplitude, tx=math.sin(2 * math.pi * t * 2) * w * 0.01 * amplitude)
        elif name == "wobble":
            a = _affine(base, rot=s * 8 * amplitude, anchor=(0.5, 1.0))
        elif name == "shake":
            decay = (1 - t) ** 1.5
            a = _affine(base, tx=rng.uniform(-1, 1) * w * 0.05 * decay * amplitude, ty=rng.uniform(-1, 1) * h * 0.03 * decay * amplitude)
        elif name == "hit_flash":
            k = math.sin(math.pi * t) ** 0.7
            col = np.array([*hex_color(color)], np.float32)
            a = base.copy()
            a[..., :3] = a[..., :3] * (1 - k) + col * (a[..., 3:4] / 255.0) * k
        elif name == "bounce":
            hop = abs(math.sin(math.pi * t))
            squash = max(0.0, 1 - hop * 6)                 # strongest on the frames that touch the ground
            a = _affine(base, sx=1 + 0.12 * squash * amplitude, sy=1 - 0.14 * squash * amplitude, ty=-hop * h * 0.22 * amplitude, anchor=(0.5, 1.0))
        elif name == "pop_in":
            k = t / 0.6 if t < 0.6 else 1 + 0.15 * math.sin((t - 0.6) / 0.4 * math.pi) * amplitude   # grow, then overshoot
            a = _affine(base, sx=max(k, 0.01), sy=max(k, 0.01), anchor=(0.5, 0.9)) * min(1.0, t * 3)
        elif name == "fade_in":
            a = base * t
        elif name == "fade_out":
            a = base * (1 - t)
        elif name.startswith("dissolve"):
            k = t if name == "dissolve_out" else 1 - t
            thr = k * 1.15
            keep = (noise >= thr).astype(np.float32)
            edge = ((noise >= thr) & (noise < thr + 0.07)).astype(np.float32)
            edge = cv2.GaussianBlur(edge, (0, 0), 1.0)
            a = base * keep[..., None]
            glow_c = np.array([*hex_color(color if color != "#ffffff" else "#ff9a3c")], np.float32)
            a[..., :3] += glow_c * edge[..., None] * (base[..., 3:4] / 255.0)
            a[..., 3] = np.minimum(255, a[..., 3] + edge * base[..., 3] * 0.9)
        elif name == "flip":
            a = _affine(base, sx=max(abs(math.cos(2 * math.pi * t * 0.5)), 0.03))
        elif name == "slide_in":
            e = 1 - (1 - t) ** 3
            a = _affine(base, tx=-(1 - e) * w * 0.8 * amplitude) * min(1.0, t * 4)
        out.append(_unpremul(np.clip(a, 0, 255)))
    return out


# --------------------------------------------------------------------------- atlas
def pack_atlas(images: list[Image.Image], names: list[str] | None = None, columns: int = 0, padding: int = 2, trim: bool = False,
               pow2: bool = False, uniform: bool = True, image_name: str = "atlas.png") -> tuple[Image.Image, dict]:
    """Pack sprites into a grid sheet and describe it in the TexturePacker 'JSON hash' format (Phaser, PixiJS and
    most engines read it) plus a simple grid block (columns/rows/cell) for Unity/Godot slicing."""
    ims = [rgba(i) for i in images]
    names = names or [f"frame_{i:03d}" for i in range(len(ims))]
    trimmed = []
    for im in ims:
        if trim:
            c, (l, t, r, b) = autocrop(im)
            trimmed.append((c, (l, t, im.width, im.height)))
        else:
            trimmed.append((im, (0, 0, im.width, im.height)))
    n = len(ims)
    cols = columns or math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    cw = max(c.width for c, _ in trimmed) if uniform or trim else max(c.width for c, _ in trimmed)
    ch = max(c.height for c, _ in trimmed)
    W, H = cols * (cw + padding) + padding, rows * (ch + padding) + padding
    if pow2:
        W, H = next_pow2(W), next_pow2(H)
    sheet = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    frames = {}
    for i, ((c, (sx, sy, ow, oh)), name) in enumerate(zip(trimmed, names)):
        r, col = divmod(i, cols)
        x = padding + col * (cw + padding) + ((cw - c.width) // 2 if uniform and not trim else 0)
        y = padding + r * (ch + padding) + ((ch - c.height) // 2 if uniform and not trim else 0)
        sheet.alpha_composite(c, (x, y))
        frames[name] = {"frame": {"x": x, "y": y, "w": c.width, "h": c.height}, "rotated": False, "trimmed": bool(trim),
                        "spriteSourceSize": {"x": sx, "y": sy, "w": c.width, "h": c.height}, "sourceSize": {"w": ow, "h": oh}}
    atlas = {"frames": frames,
             "meta": {"app": "CharacterArtStudio", "image": image_name, "format": "RGBA8888", "size": {"w": W, "h": H}, "scale": "1"},
             "grid": {"columns": cols, "rows": rows, "cell": {"w": cw, "h": ch}, "padding": padding, "count": n}}
    return sheet, atlas


def compose_layers(layers: list[tuple[Image.Image, int, int, float]], width: int, height: int, background=None) -> Image.Image:
    """Stack sprites onto a canvas: (image, x, y, scale) with x,y the top-left in pixels. Background is None (transparent)
    or a hex colour."""
    canvas = Image.new("RGBA", (width, height), (*hex_color(background), 255) if background else (0, 0, 0, 0))
    for im, x, y, s in layers:
        im = rgba(im)
        if s != 1:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        canvas.paste(im, (int(x), int(y)), im)             # paste with its own alpha; clips at the canvas edges
    return canvas


def frame_icon(img: Image.Image, shape: str = "rounded", size: int = 128, border: int = 4, border_color="#f5d76e",
               background="#2b2f4a", background2=None, padding: float = 0.12) -> Image.Image:
    """Wrap a sprite in a game-style icon frame: shaped plate (flat or vertical gradient), border ring, sprite inset."""
    mask = shape_mask((size, size), shape)
    top, bot = hex_color(background), hex_color(background2 or background)
    grad = np.linspace(0, 1, size)[:, None, None]
    plate = (np.array(top) * (1 - grad) + np.array(bot) * grad) * np.ones((1, size, 1))
    base = Image.fromarray(plate.astype(np.uint8)).convert("RGBA")
    base.putalpha(mask)
    inner = int(size * (1 - 2 * padding))
    sprite, _ = autocrop(img, 0)
    k = min(inner / sprite.width, inner / sprite.height)
    sprite = sprite.resize((max(1, round(sprite.width * k)), max(1, round(sprite.height * k))), Image.LANCZOS)
    base.alpha_composite(sprite, ((size - sprite.width) // 2, (size - sprite.height) // 2))
    if border:
        ring = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(max(3, border * 2 + 1))))
        r = Image.new("RGBA", (size, size), (*hex_color(border_color), 255))
        r.putalpha(ring)
        base.alpha_composite(r)
    return base
