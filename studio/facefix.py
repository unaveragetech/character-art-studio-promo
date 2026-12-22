"""Face detail pass: find faces, re-render each one at full resolution, blend it back.

Why: in a full-body or medium shot a face is 20-40 px wide, far too small for Stable Diffusion to draw (waxy skin, odd eyes). Cropping around the
face and re-rendering that crop at 512 px gives the model ~5-20x more pixels to work with. Detection is YuNet (a 233 KB face detector that ships
with OpenCV), so it needs no vision model and no GPU; the weights download once into models/face/ on first use.
"""

from __future__ import annotations

import math
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .engine import Cancelled

from .config import ROOT
MODEL = ROOT / "models" / "face" / "yunet.onnx"
URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
_lock = threading.Lock()
_det = None


def available() -> bool:
    return MODEL.exists() and MODEL.stat().st_size > 100_000


def ensure() -> Path:
    if not available():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(MODEL)
    return MODEL


def detect(img: Image.Image, min_score: float = 0.6, min_px: int = 12) -> list[dict]:
    """Faces as dicts (x, y, w, h, score), biggest first."""
    global _det
    with _lock:
        if _det is None:
            _det = cv2.FaceDetectorYN.create(str(ensure()), "", (320, 320), min_score, 0.3, 5000)
        arr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = arr.shape[:2]
        _det.setInputSize((w, h))
        _det.setScoreThreshold(min_score)
        _, faces = _det.detect(arr)
    out = []
    for f in (faces if faces is not None else []):
        x, y, fw, fh = [float(v) for v in f[:4]]
        if min(fw, fh) < min_px or float(f[-1]) < min_score:
            continue
        out.append(dict(x=x, y=y, w=fw, h=fh, score=float(f[-1])))
    return sorted(out, key=lambda d: -d["w"] * d["h"])


def _box(f: dict, W: int, H: int, scale: float) -> tuple[int, int, int, int]:
    cx, cy = f["x"] + f["w"] / 2, f["y"] + f["h"] * 0.55
    side = int(min(max(max(f["w"], f["h"]) * scale, 96), min(W, H)))
    l = int(min(max(cx - side / 2, 0), W - side))
    t = int(min(max(cy - side / 2, 0), H - side))
    return l, t, l + side, t + side


def fix_faces(engine, img: Image.Image, prompt: str, strength: float = 0.5, seed: int = 0, max_faces: int = 4, scale: float = 3.2,
              progress=lambda m: None, cancelled=lambda: False) -> tuple[Image.Image, list[dict]]:
    """Returns (picture with its faces re-rendered, list of what was found). Faces already larger than ~35% of the picture are left alone
    (the whole picture was already rendered at a size where the face is fine)."""
    from .refine import _match_color
    out = img.convert("RGB")
    W, H = out.size
    faces = [f for f in detect(out) if max(f["w"], f["h"]) < 0.35 * min(W, H)][:max_faces]
    m = getattr(engine, "model", None) or {}
    steps = max(int(m.get("steps", 4)), math.ceil(3.0 / max(strength, 0.2)))    # img2img runs int(steps x strength) steps: always give it >= 3 real ones
    done = []
    for k, f in enumerate(faces):
        if cancelled():
            raise Cancelled()
        progress(f"Face detail {k + 1}/{len(faces)}")
        box = _box(f, W, H, scale)
        side = box[2] - box[0]
        crop = out.crop(box)
        up = crop.resize((512, 512), Image.LANCZOS)
        pr = f"(detailed face, natural skin texture, clear symmetrical eyes, sharp focus:1.25), {prompt}"
        gen = engine.generate(dict(prompt=pr, width=512, height=512, steps=steps, guidance=float(m.get("guidance", 0.0)), scheduler=m.get("scheduler", "euler_a"),
                                   seed=seed + 31 * k, init=up, strength=strength))
        gen = _match_color(gen.resize(crop.size, Image.LANCZOS), crop)
        # blend through an oval around the face so hair, clothes and the scene outside it are untouched
        mask = Image.new("L", crop.size, 0)
        fx, fy = (f["x"] + f["w"] / 2 - box[0]), (f["y"] + f["h"] / 2 - box[1])
        ax, ay = f["w"] * 0.85, f["h"] * 1.0
        arr = np.zeros((side, side), np.uint8)
        cv2.ellipse(arr, (int(fx), int(fy)), (max(4, int(ax)), max(4, int(ay))), 0, 0, 360, 255, -1)
        mask = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(max(2.0, f["w"] * 0.22)))
        out.paste(gen, box[:2], mask)
        done.append({"x": round(f["x"]), "y": round(f["y"]), "w": round(f["w"]), "h": round(f["h"]), "score": round(f["score"], 2)})
    return out, done


def restore_faces(frames: list, refs: list, min_score: float = 0.5, grow: float = 1.0) -> list:
    """Put sharp faces back after the video model has repainted a clip. For every frame the faces are found in the matching reference frame (the
    flow-composed frame or the keyframe, whose faces went through the face detail pass) and pasted over the repainted frame through a soft oval, so
    the motion model keeps animating everything else but never softens a face. Frames and refs must be the same size and the same length."""
    out = []
    for fr, ref in zip(frames, refs):
        im = fr.convert("RGB")
        if im.size != ref.size:
            ref = ref.convert("RGB").resize(im.size, Image.LANCZOS)
        try:
            faces = detect(ref, min_score=min_score, min_px=10)
        except Exception:       # noqa: BLE001  (a detector hiccup must never lose a frame)
            faces = []
        for f in faces[:4]:
            pad = 0.25 * max(f["w"], f["h"])
            box = (max(0, int(f["x"] - pad)), max(0, int(f["y"] - pad)), min(im.width, int(f["x"] + f["w"] + pad)), min(im.height, int(f["y"] + f["h"] + pad)))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            m = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8)
            cx, cy = f["x"] + f["w"] / 2 - box[0], f["y"] + f["h"] / 2 - box[1]
            cv2.ellipse(m, (int(cx), int(cy)), (max(3, int(f["w"] * 0.8 * grow)), max(3, int(f["h"] * 0.95 * grow))), 0, 0, 360, 255, -1)
            mask = Image.fromarray(m).filter(ImageFilter.GaussianBlur(max(1.5, f["w"] * 0.18)))
            im.paste(ref.crop(box), box[:2], mask)
        out.append(im)
    return out
