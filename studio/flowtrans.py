"""Coherent in-between frames from two images: camera-motion estimation + residual optical flow + occlusion-aware blending.

Why this exists: a crossfade shows two half-transparent pictures (double exposure) and a latent "morph" has no relationship to either
picture, so neither reads as video. Two shots of the same scene differ mostly by a camera move (zoom, pan, roll), which can be estimated
exactly from matched features and *interpolated geometrically*; what is left (people moving, parallax) is small enough for dense optical
flow. Where the two images genuinely do not match, the blend is sharpened so the double-exposure phase is as short as possible.

    plan = analyze(a, b)               # camera move + alignment quality
    frame = render(plan, t)            # t in (0, 1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

_DIS = None


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), np.uint8)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class Plan:
    A0: np.ndarray                     # A as given (resized); used for the single-resample render
    A: np.ndarray                      # A in B's coordinate system after the global (camera) alignment (for flow estimation)
    B: np.ndarray
    a: complex = 1 + 0j                # similarity transform A -> B as z' = a z + b (complex plane, pixel units)
    b: complex = 0j
    inliers: int = 0
    inlier_ratio: float = 0.0
    align_err: float = 1.0             # mean abs error of the aligned pair over the overlap, 0..1 (low = same content)
    raw_err: float = 1.0
    flow_ab: np.ndarray | None = None  # residual flow in B coordinates
    flow_ba: np.ndarray | None = None
    mode: str = "dissolve"             # camera | flow | dissolve
    size: tuple = (0, 0)
    mask_a: np.ndarray | None = None   # where A (aligned to B's frame) has real content
    notes: dict = field(default_factory=dict)


def _gray(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def estimate_camera(A: np.ndarray, B: np.ndarray):
    """Similarity transform A->B (scale, rotation, translation) from SIFT matches with RANSAC. Returns (a, b, inliers, ratio) or None."""
    ga, gb = _gray(A), _gray(B)
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.78 * n.distance]
    if len(good) < 10:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.995)
    if M is None or inl is None:
        return None
    n_in = int(inl.sum())
    a = complex(M[0, 0], M[1, 0])
    b = complex(M[0, 1 - 1 + 2], M[1, 2])
    s = abs(a)
    if not (0.2 < s < 5.0):
        return None
    return a, b, n_in, n_in / len(good)


def _mat(a: complex, b: complex, e: float) -> np.ndarray:
    """2x3 matrix of the e-th power of the similarity z -> a z + b (fixed-point form, so zoom/rotation happen about the same point)."""
    if abs(a - 1) < 1e-6:
        at, bt = 1 + 0j, b * e
    else:
        zs = b / (1 - a)
        at = (abs(a) ** e) * complex(math.cos(e * math.atan2(a.imag, a.real)), math.sin(e * math.atan2(a.imag, a.real)))
        bt = zs * (1 - at)
    return np.float32([[at.real, -at.imag, bt.real], [at.imag, at.real, bt.imag]])


def _warp(img, M, size, inverse=True, border=cv2.BORDER_REFLECT, interp=cv2.INTER_LINEAR):
    flags = interp | (cv2.WARP_INVERSE_MAP if inverse else 0)
    return cv2.warpAffine(img, M, size, flags=flags, borderMode=border)


def _flow(ga, gb):
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(ga, gb, None)


def _err(x, y, mask=None):
    sx = cv2.resize(x, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    sy = cv2.resize(y, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = np.abs(sx - sy).mean(-1) / 255.0
    if mask is not None:
        m = cv2.resize(mask.astype(np.float32), (96, 96), interpolation=cv2.INTER_AREA) > 0.9
        if m.sum() > 200:
            return float(d[m].mean())
    return float(d.mean())


def analyze(a: Image.Image, b: Image.Image, max_side: int = 640) -> Plan:
    """Estimate how image A turns into image B and how trustworthy that is."""
    b = b.convert("RGB")
    a = a.convert("RGB")
    w, h = b.size
    k = min(1.0, max_side / max(w, h))
    size = (max(64, int(w * k)) // 2 * 2, max(64, int(h * k)) // 2 * 2)
    A = _arr(a.resize(size, Image.LANCZOS))
    B = _arr(b.resize(size, Image.LANCZOS))
    plan = Plan(A0=A, A=A, B=B, size=size)
    plan.raw_err = _err(A, B)
    cam = estimate_camera(A, B)
    mask = np.ones(A.shape[:2], np.float32)
    if cam is not None and cam[2] >= 10 and cam[3] >= 0.25:
        plan.a, plan.b, plan.inliers, plan.inlier_ratio = cam
        full = _mat(plan.a, plan.b, 1.0)
        Aal = _warp(A, full, size, inverse=False)                      # A in B's coordinates
        mask = _warp(np.ones(A.shape[:2], np.float32), full, size, inverse=False, border=cv2.BORDER_CONSTANT)
        err = _err(Aal, B, mask)
        if err < plan.raw_err * 0.9 or err < 0.12:
            plan.A, plan.mode, plan.align_err = Aal, "camera", err
    if plan.mode == "dissolve":
        plan.align_err = plan.raw_err
        plan.mask_a = np.ones(A.shape[:2], np.float32)
    else:
        plan.mask_a = mask
    # residual local motion
    ga, gb = _gray(plan.A), _gray(B)
    f_ab, f_ba = _flow(ga, gb), _flow(gb, ga)
    mag = float(np.median(np.hypot(f_ab[..., 0], f_ab[..., 1])))
    plan.notes["flow_median_px"] = round(mag, 2)
    if mag < 0.06 * max(size) and plan.align_err < 0.10:           # only trust dense flow when the content already matches well
        wa = _warp_flow(plan.A, f_ba, 1.0)                              # A pulled all the way onto B
        e2 = _err(wa, B, plan.mask_a)
        if e2 < plan.align_err * 0.85:
            plan.flow_ab, plan.flow_ba = f_ab, f_ba
            plan.align_err = e2
            if plan.mode == "dissolve":
                plan.mode = "flow"
    return plan


def _warp_flow(img, flow, k):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + k * flow[..., 0], gy + k * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def mix_weight(t: float, plan: Plan) -> float:
    """How much of B at time t. Well-aligned pairs cross-dissolve over the whole move; mismatched ones snap over a short window."""
    q = float(np.clip((plan.align_err - 0.04) / 0.16, 0.0, 1.0))        # 0 = same content, 1 = unrelated
    width = 1.0 - 0.75 * q
    return float(smoothstep((t - 0.5) / max(width, 0.2) + 0.5))


def _apply(M, X, Y):
    return M[0, 0] * X + M[0, 1] * Y + M[0, 2], M[1, 0] * X + M[1, 1] * Y + M[1, 2]


def _inside(x, y, w, h, feather=6.0):
    d = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    return np.clip(d / feather, 0.0, 1.0).astype(np.float32)


def render(plan: Plan, t: float, out_size: tuple | None = None) -> Image.Image:
    """Frame at time t. Camera move, residual flow and the final sampling are composed into ONE coordinate map per source image, so
    each source is resampled exactly once (no repeated blur from align-then-warp)."""
    h, w = plan.B.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    camera = plan.mode != "dissolve"
    if camera:
        wx, wy = _apply(_mat(plan.a, plan.b, 1.0 - t), X, Y)             # output pixel -> coordinates in B's frame at time t
    else:
        wx, wy = X, Y
    bx, by, ax, ay = wx, wy, wx, wy
    if plan.flow_ab is not None:
        fb = cv2.remap(plan.flow_ab, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fa = cv2.remap(plan.flow_ba, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        bx, by = wx + (1 - t) * fb[..., 0], wy + (1 - t) * fb[..., 1]
        ax, ay = wx + t * fa[..., 0], wy + t * fa[..., 1]
    if camera:
        ax, ay = _apply(_mat(plan.a, plan.b, -1.0), ax, ay)                # aligned-A coordinates -> A's own pixels
    A_t = cv2.remap(plan.A0, ax.astype(np.float32), ay.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    B_t = cv2.remap(plan.B, bx.astype(np.float32), by.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    mA = _inside(ax, ay, w, h)
    mB = _inside(bx, by, w, h)
    w_b = mix_weight(t, plan)
    # Disagreement-aware blend: where the two aligned pictures show the same thing, dissolve smoothly; where they differ (parallax, a person who moved,
    # something only one shot has) a 50/50 mix is a ghost, so pick one side with a short soft edge instead. This is what removes the translucent bands.
    dis = cv2.GaussianBlur(np.abs(A_t - B_t).mean(-1) / 255.0, (0, 0), 4.0)
    s_dis = np.clip((dis - 0.07) / 0.14, 0.0, 1.0).astype(np.float32)
    hard = np.clip((w_b - 0.5) * 5.0 + 0.5, 0.0, 1.0)
    w_eff = (1.0 - s_dis) * w_b + s_dis * hard
    wA = (1 - w_eff) * mA
    wB = w_eff * mB
    tot = wA + wB
    wA = np.where(tot > 1e-4, wA / np.maximum(tot, 1e-4), 1 - w_eff)     # nothing valid either way: fall back to the plain mix
    out = A_t * wA[..., None] + B_t * (1 - wA)[..., None]
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if out_size and img.size != out_size:
        img = img.resize(out_size, Image.LANCZOS)
    return img


def interpolate_frames(a: Image.Image, b: Image.Image, n: int) -> list[Image.Image]:
    """n evenly spaced in-between frames (drop-in for motion.interpolate)."""
    plan = analyze(a, b)
    return [render(plan, i / (n + 1), b.convert("RGB").size) for i in range(1, n + 1)]
