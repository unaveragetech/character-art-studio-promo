"""Tiny super-resolution network (Real-ESRGAN "general x4v3", SRVGGNetCompact, 1.2M parameters, 4.7 MB) for crisper exports.

A 576x448 frame is soft on any screen; plain resizing only makes it bigger. This network adds real edge and texture detail, and at this size it
costs ~30-60 ms per frame on the GPU. Weights download once into models/superres/. Output is x4; callers downscale to the size they want
(an x2 export = run x4, then Lanczos down by half, which is also the cleanest way to use it).
"""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import ROOT
MODEL = ROOT / "models" / "superres" / "realesr-general-x4v3.pth"
URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
_lock = threading.Lock()
_net = None


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.up = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.up(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def available() -> bool:
    return MODEL.exists() and MODEL.stat().st_size > 1_000_000


def ensure() -> Path:
    if not available():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(MODEL)
    return MODEL


def _load(device):
    global _net
    with _lock:
        if _net is None:
            net = SRVGGNetCompact()
            sd = torch.load(str(ensure()), map_location="cpu", weights_only=True)
            net.load_state_dict(sd["params"] if "params" in sd else sd, strict=True)
            _net = net.eval()
        return _net.to(device)


@torch.no_grad()
def upscale4(img: Image.Image, device: str = "cuda", half: bool = True) -> Image.Image:
    """x4 super-resolution of one picture (tiled when large so VRAM stays small)."""
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    net = _load(dev)
    use_half = half and dev == "cuda"
    if use_half:
        net = net.half()
    arr = np.asarray(img.convert("RGB"), np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(dev)
    if use_half:
        x = x.half()
    H, W = x.shape[2:]
    tile, pad = 384, 8
    out = torch.zeros(1, 3, H * 4, W * 4, device=dev, dtype=x.dtype)
    for y in range(0, H, tile):
        for xx in range(0, W, tile):
            y0, x0 = max(0, y - pad), max(0, xx - pad)
            y1, x1 = min(H, y + tile + pad), min(W, xx + tile + pad)
            o = net(x[:, :, y0:y1, x0:x1])
            oy0, ox0 = (y - y0) * 4, (xx - x0) * 4
            hh, ww = min(tile, H - y) * 4, min(tile, W - xx) * 4
            out[:, :, y * 4:y * 4 + hh, xx * 4:xx * 4 + ww] = o[:, :, oy0:oy0 + hh, ox0:ox0 + ww]
    res = out.clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    if use_half:
        net.float()
    return Image.fromarray((res * 255.0 + 0.5).astype(np.uint8))


def upscale(img: Image.Image, factor: float = 2.0, device: str = "cuda", mix: float = 0.7) -> Image.Image:
    """The picture at `factor` times its size: the x4 network downscaled cleanly, blended with a plain Lanczos resize. The network alone makes skies and
    water slightly flat and posterized; 30% of the plain resize keeps natural gradients while the edges stay sharp (mix=1 is the network alone)."""
    big = upscale4(img, device)
    w, h = round(img.width * factor / 2) * 2, round(img.height * factor / 2) * 2
    sr = big.resize((w, h), Image.LANCZOS) if (w, h) != big.size else big
    if mix >= 0.999:
        return sr
    return Image.blend(img.convert("RGB").resize((w, h), Image.LANCZOS), sr, float(mix))
