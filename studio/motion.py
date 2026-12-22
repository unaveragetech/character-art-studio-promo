"""Pixel-space motion: transition effects, Ken Burns camera moves and optical-flow frame interpolation.

None of this needs the GPU, so effects are instant and can be previewed and tweaked freely.
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter

EFFECTS = {
    "fade": "Crossfade",
    "wipe_right": "Wipe →",
    "wipe_left": "Wipe ←",
    "wipe_down": "Wipe ↓",
    "wipe_up": "Wipe ↑",
    "push_left": "Push ←",
    "push_right": "Push →",
    "zoom_in": "Zoom through",
    "zoom_out": "Zoom out",
    "dip_black": "Dip to black",
    "dip_white": "Dip to white",
    "iris": "Iris",
    "blur": "Blur dissolve",
}

MOTIONS = {
    "none": "Still",
    "zoom_in": "Slow zoom in",
    "zoom_out": "Slow zoom out",
    "pan_right": "Pan →",
    "pan_left": "Pan ←",
    "pan_up": "Pan ↑",
    "pan_down": "Pan ↓",
    "alternate": "Alternate per shot",
    "alive": "Living shots (AI video model)",
}


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), np.float32)


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _soft(m: np.ndarray, edge: float) -> np.ndarray:
    return np.clip(m / max(edge, 1e-4), 0, 1)[..., None]


def _zoom(a: np.ndarray, k: float) -> np.ndarray:
    h, w = a.shape[:2]
    cw, ch = w / k, h / k
    x0, y0 = (w - cw) / 2, (h - ch) / 2
    M = np.float32([[k, 0, -x0 * k], [0, k, -y0 * k]])
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def effect(name: str, a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    """Frame at progress t (0 = a, 1 = b)."""
    b = b.convert("RGB").resize(a.size, Image.LANCZOS)
    A, B = _arr(a), _arr(b)
    h, w = A.shape[:2]
    if name.startswith("wipe_"):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = {"wipe_right": xx / w, "wipe_left": 1 - xx / w, "wipe_down": yy / h, "wipe_up": 1 - yy / h}[name]
        edge = 0.12
        m = _soft(t * (1 + edge) - u, edge)
        return _img(A * (1 - m) + B * m)
    if name.startswith("push_"):
        s = 1 if name == "push_left" else -1
        shift = int(round(t * w)) * s
        out = np.zeros_like(A)
        if s > 0:
            out[:, : w - shift] = A[:, shift:]
            out[:, w - shift:] = B[:, :shift]
        else:
            sh = -shift
            out[:, sh:] = A[:, : w - sh]
            out[:, :sh] = B[:, w - sh:]
        return _img(out)
    if name in ("zoom_in", "zoom_out"):
        e = t * t * (3 - 2 * t)
        if name == "zoom_in":
            return _img(_zoom(A, 1 + 0.6 * e) * (1 - e) + _zoom(B, 1.45 - 0.45 * e) * e)
        return _img(A * (1 - e) + _zoom(B, 1.5 - 0.5 * e) * e)
    if name in ("dip_black", "dip_white"):
        c = 0.0 if name == "dip_black" else 255.0
        k = 1 - 2 * t if t < 0.5 else 2 * t - 1
        base = A if t < 0.5 else B
        return _img(base * k + c * (1 - k))
    if name == "iris":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
        m = _soft(t * 1.1 - r, 0.1)
        return _img(A * (1 - m) + B * m)
    if name == "blur":
        s = np.sin(np.pi * t) * max(w, h) / 40
        if s > 0.3:
            A = cv2.GaussianBlur(A, (0, 0), s)
            B = cv2.GaussianBlur(B, (0, 0), s)
        return _img(A * (1 - t) + B * t)
    return _img(A * (1 - t) + B * t)                      # fade


def _kb_state(motion: str, amount: float, e: float, index: int = 0, w: int = 1, h: int = 1) -> tuple[float, float, float]:
    """Camera (zoom, centre x, centre y) of the slow move at eased progress e in 0..1."""
    if motion == "alternate":
        motion = ["zoom_in", "pan_right", "zoom_out", "pan_left"][index % 4]
    z, cx, cy = 1.0, w / 2, h / 2
    if motion == "zoom_in":
        z = 1 + amount * e
    elif motion == "zoom_out":
        z = 1 + amount * (1 - e)
    elif motion in ("pan_right", "pan_left", "pan_down", "pan_up"):
        z = 1 + amount
        span, vspan = (w - w / z) / 2, (h - h / z) / 2
        if motion == "pan_right":
            cx = w / 2 - span + 2 * span * e
        elif motion == "pan_left":
            cx = w / 2 + span - 2 * span * e
        elif motion == "pan_down":
            cy = h / 2 - vspan + 2 * vspan * e
        elif motion == "pan_up":
            cy = h / 2 + vspan - 2 * vspan * e
    return z, cx, cy


def apply_camera(arr: np.ndarray, z: float, cx: float, cy: float) -> np.ndarray:
    h, w = arr.shape[:2]
    cw, ch = w / z, h / z
    x0, y0 = cx - cw / 2, cy - ch / 2
    M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def kb_edge_state(motion: str, amount: float, end: bool, index: int, w: int, h: int) -> tuple[float, float, float]:
    """Camera at the first (end=False) or last (end=True) frame of a shot's slow move."""
    return _kb_state(motion, amount, 1.0 if end else 0.0, index, w, h)


def ken_burns(img: Image.Image, motion: str, amount: float, n: int, index: int = 0) -> list[Image.Image]:
    """n frames of a slow camera move over a still. amount = fraction of the frame travelled/zoomed."""
    w, h = img.size
    arr = _arr(img)
    out = []
    for k in range(n):
        e = (k / max(1, n - 1))
        e = e * e * (3 - 2 * e)
        out.append(_img(apply_camera(arr, *_kb_state(motion, amount, e, index, w, h))))
    return out


_DIS = None


def interpolate(a: Image.Image, b: Image.Image, n: int) -> list[Image.Image]:
    """n frames between a and b using bidirectional optical flow (DIS) warping + blend.
    Works well for the small motions between consecutive morph frames; falls back to a plain blend
    where the two frames are too different to track."""
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    b = b.convert("RGB").resize(a.size, Image.LANCZOS)
    A, B = _arr(a), _arr(b)
    ga = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    f_ab = _DIS.calc(ga, gb, None)
    f_ba = _DIS.calc(gb, ga, None)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mag = float(np.median(np.hypot(f_ab[..., 0], f_ab[..., 1])))
    out = []
    for i in range(1, n + 1):
        t = i / (n + 1)
        if mag > 0.08 * max(w, h):                      # large motion: flow is unreliable, blend instead
            out.append(_img(A * (1 - t) + B * t))
            continue
        wa = cv2.remap(A, gx + t * f_ba[..., 0], gy + t * f_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        wb = cv2.remap(B, gx + (1 - t) * f_ab[..., 0], gy + (1 - t) * f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out.append(_img(wa * (1 - t) + wb * t))
    return out
