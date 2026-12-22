"""Salient-object cut-outs with a small segmentation network (ISNet "general use", ONNX, CPU).

Colour-based background removal only works on flat backgrounds; AI pictures rarely have one. This model finds the main object whatever is behind
it, so stickers, sprites and "remove background" work on busy pictures too. Weights (~170 MB, from the rembg project releases) download once on
first use into models/cutout/. Runs with onnxruntime on the CPU in about 1-3 s per picture, so it never competes with the image model for VRAM.
"""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import ROOT
MODEL_DIR = ROOT / "models" / "cutout"
NAME = "isnet-general-use.onnx"
URL = f"https://github.com/danielgatis/rembg/releases/download/v0.0.0/{NAME}"
SIZE = 1024
_lock = threading.Lock()
_sess = None


def installed() -> bool:
    return (MODEL_DIR / NAME).exists() and (MODEL_DIR / NAME).stat().st_size > 100_000_000


def ensure() -> Path:
    path = MODEL_DIR / NAME
    if not installed():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    return path


def _session():
    global _sess
    with _lock:
        if _sess is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            _sess = ort.InferenceSession(str(ensure()), sess_options=opts, providers=["CPUExecutionProvider"])
        return _sess


def alpha_of(img: Image.Image) -> np.ndarray:
    """Soft alpha (float 0..1, same size as the picture) of the main object."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([1.0, 1.0, 1.0], np.float32)
    x = x.transpose(2, 0, 1)[None]
    sess = _session()
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    pred = (pred - pred.min()) / max(1e-6, float(pred.max() - pred.min()))
    return np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def cutout(img: Image.Image, keep: str = "main", feather: float = 0.8, pad: int = 0) -> tuple[Image.Image, dict]:
    """RGBA cut-out of the main object. keep='main' drops stray fragments (anything much smaller than the biggest piece); keep='all' keeps every piece."""
    rgb = np.asarray(img.convert("RGB"))
    a = alpha_of(img)
    hard = (a > 0.5).astype(np.uint8)
    info = {"method": "isnet"}
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_ids = [i + 1 for i, ar in enumerate(areas) if keep == "all" or ar >= max(0.12 * areas.max(), 40)]
        keepmask = np.isin(lab, keep_ids).astype(np.uint8)
        # keep soft edges only next to the kept pieces
        near = cv2.dilate(keepmask, np.ones((9, 9), np.uint8)).astype(np.float32)
        a = a * near
    a = np.where(a < 0.06, 0.0, a)
    if feather > 0:
        a = cv2.GaussianBlur(a, (0, 0), feather)
    a = np.clip((a - 0.08) / 0.84, 0, 1)                                     # steeper edge: no grey halo
    out = Image.fromarray(np.dstack([rgb, (a * 255).astype(np.uint8)]), "RGBA")
    ys, xs = np.where(a > 0.04)
    info["cover"] = round(float((a > 0.5).mean()), 3)
    if len(xs) and pad >= 0:
        out = out.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(out.width, xs.max() + 1 + pad), min(out.height, ys.max() + 1 + pad)))
    return out, info
