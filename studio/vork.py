"""vork bridge: GPU-rendered 3D / VFX (https://github.com/voyager-so/vork) as a CAS asset source.

vork is a Rust renderer driven by scene JSON. CAS drives its CLI (`vork sim ...`, `vork render ...`), renders RGBA frames
on a transparent background, and hands them back as PIL images so game.py can pack sprite sheets / GIFs / stills like any
other CAS effect. Nothing here touches the diffusion engine, so VFX renders do not need the SD model loaded.

Install the renderer once:  npm install -g @voyager-so/vork   (then `vork setup`). Override the binary with VORK_BIN.
"""

import colorsys
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import LIB, ROOT

WORK = LIB / "vork"
WORK.mkdir(parents=True, exist_ok=True)
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class VorkError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------- binary
_bin_cache: dict = {}


def find_vork() -> str | None:
    """Path of the vork executable, or None. VORK_BIN wins, then PATH, then the usual per-user install folders."""
    cands = [os.environ.get("VORK_BIN"), str(Path(ROOT) / "vork" / "vork.exe")]   # the installer bundles it in <app>/vork
    cands.append(shutil.which("vork"))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        cands.append(str(Path(local) / "Programs" / "vork" / "vork.exe"))
    cands += [str(Path.home() / ".local" / "bin" / "vork"), str(Path.home() / ".local" / "lib" / "vork" / "vork")]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def _need_bin() -> str:
    b = find_vork()
    if not b:
        raise VorkError("vork is not installed. Run `npm install -g @voyager-so/vork` and then `vork setup` (needs a recent NVIDIA GPU), "
                        "or set VORK_BIN to the vork executable.")
    return b


def status(probe: bool = False) -> dict:
    """Installed? version? Cheap by default; probe=True also runs `vork setup --skip-warmup` to confirm the GPU (a few seconds)."""
    b = find_vork()
    out = {"installed": bool(b), "path": b, "presets": sorted(PRESETS), "work_dir": str(WORK)}
    if not b:
        out["install"] = "npm install -g @voyager-so/vork && vork setup"
        return out
    if "version" not in _bin_cache or _bin_cache.get("path") != b:
        try:
            p = subprocess.run([b, "--version"], capture_output=True, text=True, timeout=30, creationflags=CREATE_NO_WINDOW)
            _bin_cache.update(path=b, version=(p.stdout or p.stderr).strip().splitlines()[0] if (p.stdout or p.stderr) else "?")
        except Exception as e:  # noqa: BLE001
            _bin_cache.update(path=b, version=f"error: {e}")
    out["version"] = _bin_cache["version"]
    if probe:
        try:
            p = subprocess.run([b, "setup", "--skip-warmup"], capture_output=True, text=True, timeout=180, creationflags=CREATE_NO_WINDOW)
            txt = (p.stdout or "") + (p.stderr or "")
            gpu = re.search(r"^GPU:\s*(.+)$", txt, re.M)
            out["gpu"] = gpu.group(1).strip() if gpu else None
            out["gpu_ok"] = p.returncode == 0 and bool(gpu) and "not supported" not in txt.lower()
            out["path_tracing"] = "Path rendering available" in txt
        except Exception as e:  # noqa: BLE001
            out["gpu_ok"], out["gpu_error"] = False, str(e)
    return out


def help_topic(topic: str = "", all_fields: bool = False) -> str:
    """`vork help [TOPIC] [--all]` — the engine's own agent-oriented reference."""
    cmd = [_need_bin(), "help"] + ([topic] if topic else []) + (["--all"] if all_fields else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, creationflags=CREATE_NO_WINDOW)
    return (p.stdout or p.stderr or "").strip()


# ----------------------------------------------------------------------------------------------------- process runner
def _run(cmd: list[str], job=None, cwd: Path | None = None, label: str = "vork", timeout: float = 3600) -> str:
    """Run a vork command, stream its progress lines into the job, honour cancellation. Returns combined output."""
    p = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
    lines: list[str] = []

    def pump():
        for ln in p.stdout:  # type: ignore[union-attr]
            ln = ln.rstrip()
            lines.append(ln)
            if job and ln.startswith("["):
                job.update(message=f"{label}: {re.sub(r'^\[\d+s\]\s*', '', ln)[:110]}")

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    t0 = time.time()
    while p.poll() is None:
        if job is not None and getattr(job, "cancelled", False):
            p.kill()
            t.join(2)
            from .engine import Cancelled
            raise Cancelled()
        if time.time() - t0 > timeout:
            p.kill()
            raise VorkError(f"{label} timed out after {int(timeout)}s")
        time.sleep(0.25)
    t.join(5)
    out = "\n".join(lines)
    if p.returncode != 0:
        errs = [ln for ln in lines if ln.lower().startswith(("error", "refus")) or "error:" in ln.lower()]
        raise VorkError(f"{label} failed (exit {p.returncode}): " + (errs[-1] if errs else out[-600:]))
    return out


# ----------------------------------------------------------------------------------------------------- presets
# Each preset returns (scene_skeleton, sims). Camera/resolution are filled in by build(); the sim options are vork `sim smoke` options.
def _sphere_sources(center, radius, density, temp, fuel):
    srcs = [{"shape": "sphere", "center": center, "radius": radius, "field": "density", "operation": "add", "value": density}]
    if temp:
        srcs.append({"shape": "sphere", "center": center, "radius": radius, "field": "temperature", "operation": "add", "value": temp})
    if fuel:
        srcs.append({"shape": "sphere", "center": center, "radius": radius, "field": "fuel", "operation": "add", "value": fuel})
    return srcs


PRESETS = {
    "fire": dict(
        res=(320, 480), warmup=1.5, fps=12, exposure=-1.1, cam=([0, 1.1, 4.0], [0, 1.0, 0]), light=None,
        smoke={"domain": {"center": [0, 1.1, 0], "size": [1.6, 2.4, 1.6], "voxel_size": 0.04},
               "sources": _sphere_sources([0, 0.25, 0], 0.3, 2.0, 1500, 3.0),
               "burn_rate": 6.0, "buoyancy": 0.004, "cooling_rate": 1.6,
               "shaping": {"turbulence": {"swirl_size": 0.5, "amplitude": 1.2, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
    "torch": dict(
        res=(256, 448), warmup=1.5, fps=12, exposure=-0.9, cam=([0, 0.85, 3.2], [0, 0.8, 0]), light=None,
        smoke={"domain": {"center": [0, 0.9, 0], "size": [1.0, 1.8, 1.0], "voxel_size": 0.04},
               "sources": _sphere_sources([0, 0.15, 0], 0.16, 1.5, 1400, 2.2),
               "burn_rate": 6.0, "buoyancy": 0.004,
               "shaping": {"turbulence": {"swirl_size": 0.35, "amplitude": 1.0, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
    "smoke": dict(
        res=(320, 480), warmup=1.2, fps=12, exposure=0.0, cam=([0, 1.1, 4.0], [0, 1.0, 0]), light=(1.0, [0.82, 0.82, 0.85]),
        smoke={"domain": {"center": [0, 1.1, 0], "size": [1.6, 2.4, 1.6], "voxel_size": 0.04},
               "sources": [{"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.2, "field": "density", "operation": "add", "value": 1.5},
                           {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.2, "field": "temperature", "operation": "add", "value": 300}],
               "buoyancy": 0.003, "dissipation": 0.05,
               "shaping": {"turbulence": {"swirl_size": 0.6, "amplitude": 1.0, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 1.6}}),
    "candle": dict(
        res=(192, 384), warmup=1.5, fps=12, exposure=0.8, cam=([0, 0.45, 1.8], [0, 0.4, 0]), light=None,
        smoke={"domain": {"center": [0, 0.5, 0], "size": [0.5, 1.0, 0.5], "voxel_size": 0.02},
               "sources": _sphere_sources([0, 0.08, 0], 0.09, 2.5, 1300, 2.5),
               "burn_rate": 6.0, "buoyancy": 0.004,
               "shaping": {"turbulence": {"swirl_size": 0.2, "amplitude": 0.5, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
    "campfire": dict(
        res=(448, 384), warmup=1.5, fps=12, exposure=-1.0, cam=([0, 0.9, 4.6], [0, 0.8, 0]), light=None,
        smoke={"domain": {"center": [0, 1.0, 0], "size": [2.0, 2.0, 2.0], "voxel_size": 0.05},
               "sources": [s for c in ([-0.3, 0.2, 0], [0.3, 0.2, 0.1], [0, 0.2, -0.25]) for s in _sphere_sources(c, 0.22, 1.5, 1400, 2.2)],
               "burn_rate": 6.0, "buoyancy": 0.004,
               "shaping": {"turbulence": {"swirl_size": 0.5, "amplitude": 1.3, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
    "inferno": dict(
        res=(384, 512), warmup=1.5, fps=12, exposure=-2.2, cam=([0, 1.6, 6.0], [0, 1.5, 0]), light=None,
        smoke={"domain": {"center": [0, 1.6, 0], "size": [2.4, 3.2, 2.4], "voxel_size": 0.08},
               "sources": _sphere_sources([0, 0.35, 0], 0.5, 1.5, 1100, 2.2),
               "burn_rate": 7.0, "buoyancy": 0.005,
               "shaping": {"turbulence": {"swirl_size": 0.8, "amplitude": 2.0, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
    "steam": dict(
        res=(320, 480), warmup=1.0, fps=12, exposure=1.0, cam=([0, 1.1, 4.0], [0, 1.0, 0]), light=(3.0, [1.0, 1.0, 1.0]),
        smoke={"domain": {"center": [0, 1.1, 0], "size": [1.6, 2.4, 1.6], "voxel_size": 0.04},
               "sources": [{"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.16, "field": "density", "operation": "add", "value": 2.5},
                           {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.16, "field": "temperature", "operation": "add", "value": 500}],
               "buoyancy": 0.004, "dissipation": 0.15,
               "shaping": {"turbulence": {"swirl_size": 0.4, "amplitude": 0.8, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 2.0}}),
    "dark_smoke": dict(
        res=(320, 480), warmup=1.2, fps=12, exposure=-0.5, cam=([0, 1.1, 4.0], [0, 1.0, 0]), light=(0.35, [0.7, 0.7, 0.75]),
        smoke={"domain": {"center": [0, 1.1, 0], "size": [1.6, 2.4, 1.6], "voxel_size": 0.04},
               "sources": [{"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.24, "field": "density", "operation": "add", "value": 2.5},
                           {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.24, "field": "temperature", "operation": "add", "value": 400}],
               "buoyancy": 0.003, "dissipation": 0.03,
               "shaping": {"turbulence": {"swirl_size": 0.6, "amplitude": 1.2, "threshold_field": "density", "threshold": 0.01}},
               "look": {"extinction": 3.0}}),
}

# colour word -> (target hue in degrees, saturation gain). Fire is retinted by rotating its hue (not by scaling channels, which turns it muddy);
# grey smoke stays grey and the white-hot core stays white.
TINTS = {"orange": None, "fire": None, "red": (2, 1.15), "gold": (45, 1.0), "yellow": (55, 1.0), "green": (115, 1.15), "toxic green": (95, 1.25),
         "cyan": (180, 1.2), "blue": (215, 1.3), "electric blue": (222, 1.4), "purple": (275, 1.25), "violet": (265, 1.25), "magenta": (310, 1.2),
         "pink": (332, 1.0), "white": "white"}


def tint(frames: list[Image.Image], color: str | None) -> list[Image.Image]:
    spec = TINTS.get((color or "").strip().lower())
    if not spec:
        return frames
    rgba = [np.asarray(f.convert("RGBA")) for f in frames]
    if spec == "white":
        out = []
        for a in rgba:
            g = a[..., :3].mean(-1, keepdims=True)
            out.append(Image.fromarray(np.concatenate([np.repeat(np.clip(g * 1.15, 0, 255), 3, -1), a[..., 3:]], -1).astype(np.uint8), "RGBA"))
        return out
    target, gain = spec
    hsv = [np.asarray(Image.fromarray(a[..., :3], "RGB").convert("HSV")).astype(np.float32) for a in rgba]
    # the effect's own hue: median over saturated, visible pixels of the whole sequence (circular-safe: fire sits around orange)
    hs = np.concatenate([h[..., 0][(h[..., 1] > 60) & (a[..., 3] > 40)] for h, a in zip(hsv, rgba)])
    base = float(np.median(hs)) * 360 / 255 if hs.size else 30.0
    shift = (target - base) * 255 / 360
    out = []
    for h, a in zip(hsv, rgba):
        h = h.copy()
        sat = h[..., 1] / 255.0
        h[..., 0] = (h[..., 0] + shift) % 255
        h[..., 1] = np.clip(h[..., 1] * gain, 0, 255)
        rgb = np.asarray(Image.fromarray(h.astype(np.uint8), "HSV").convert("RGB"))
        out.append(Image.fromarray(np.concatenate([rgb, a[..., 3:]], -1), "RGBA"))
    return out


def _view(exposure: float) -> dict:
    return {"program": "std/standard", "inputs": {"exposure": float(exposure)}}


def build_preset(name: str, spec: dict) -> tuple[dict, list[dict], dict]:
    """Scene + sim chain + render defaults for a preset. spec may override duration, resolution, exposure, seed, size and any smoke option via `sim`."""
    if name not in PRESETS:
        raise VorkError(f"unknown vork preset '{name}'. Choose from {sorted(PRESETS)}, or pass a full scene")
    p = PRESETS[name]
    res = spec.get("resolution") or p["res"]
    fps = int(spec.get("fps") or p["fps"])
    frames = max(2, min(int(spec.get("frames", 16)), 96))
    warm = float(spec.get("warmup", p["warmup"]))
    loop = bool(spec.get("loop", False))
    overlap = max(2, frames // 4) if loop else 0
    start = int(round(warm * fps))
    total = start + frames + overlap
    nodes = [{"type": "camera", "translation": p["cam"][0], "target": p["cam"][1]}]
    if p["light"]:
        nodes.append({"type": "light", "shape": "environment", "energy": p["light"][0], "color": p["light"][1]})
    scene = {"version": 2, "nodes": nodes,
             "composition": {"view": _view(spec.get("exposure", p["exposure"]))},
             "render": {"resolution": [int(res[0]), int(res[1])], "fps": fps, "duration": total / fps, "background": "transparent"}}
    opts = json.loads(json.dumps(p["smoke"]))
    opts.update({"name": name, "dt": "1/96"})
    if spec.get("seed") is not None:
        opts["seed"] = int(spec["seed"]) & 0xFFFFFFFF
    for k, v in (spec.get("sim") or {}).items():  # advanced: override any `vork sim smoke` option
        opts[k] = v
    render = {"start": start, "frames": frames, "overlap": overlap, "fps": fps, "profile": spec.get("profile", "std/path"),
              "samples": int(spec.get("samples", 24))}
    return scene, [{"solver": "smoke", "options": opts}], render


# ----------------------------------------------------------------------------------------------------- pipeline
def _crop_union(frames: list[Image.Image], pad: float = 0.04) -> list[Image.Image]:
    """Crop every frame to the same box: the union of all alpha, so a tight sprite keeps its motion in place."""
    box = None
    for f in frames:
        a = np.asarray(f.getchannel("A"))
        ys, xs = np.where(a > 6)
        if len(xs):
            b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        raise VorkError("vork rendered nothing visible (every frame is transparent). Raise exposure/emission, move the camera closer, "
                        "or check the scene with `vork check`")
    w, h = frames[0].size
    px, py = int((box[2] - box[0]) * pad) + 1, int((box[3] - box[1]) * pad) + 1
    box = (max(0, box[0] - px), max(0, box[1] - py), min(w, box[2] + px), min(h, box[3] + py))
    return [f.crop(box) for f in frames]


def _loop_blend(frames: list[Image.Image], n: int, overlap: int) -> list[Image.Image]:
    """Make n frames loop seamlessly from n+overlap rendered ones: the first `overlap` frames cross-fade from the tail."""
    arr = [np.asarray(f.convert("RGBA"), np.float32) for f in frames]
    for a in arr:  # premultiply so blending never bleeds colour out of transparent pixels
        a[..., :3] *= a[..., 3:4] / 255.0
    out = []
    for i in range(n):
        if i < overlap:
            w = (i + 1) / (overlap + 1)
            a = arr[n + i] * (1 - w) + arr[i] * w
        else:
            a = arr[i]
        al = a[..., 3:4]
        rgb = np.where(al > 0, a[..., :3] * 255.0 / np.maximum(al, 1e-3), 0)
        out.append(Image.fromarray(np.clip(np.concatenate([rgb, al], -1), 0, 255).astype(np.uint8), "RGBA"))
    return out


def render_frames(scene: dict, sims: list[dict], render: dict, job=None, keep: bool = False) -> tuple[list[Image.Image], dict]:
    """Run the sim chain, render, and return (RGBA frames, info). `render`: start, frames, overlap, fps, profile, samples, [seed]."""
    b = _need_bin()
    wd = WORK / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    wd.mkdir(parents=True, exist_ok=True)
    try:
        cur = scene
        for i, s in enumerate(sims):
            if job:
                job.update(message=f"vork: simulating ({s['solver']})")
            req = wd / f"sim{i}_req.json"
            rep = wd / f"sim{i}_reply.json"
            req.write_text(json.dumps({"scene": cur, "options": s["options"]}), encoding="utf-8")
            _run([b, "sim", s["solver"], req.name, "--output", rep.name], job, wd, f"vork sim {s['solver']}", timeout=1800)
            cur = json.loads(rep.read_text(encoding="utf-8"))["scene"]
        sp = wd / "scene.json"
        sp.write_text(json.dumps(cur), encoding="utf-8")
        n, ov, st = int(render["frames"]), int(render.get("overlap", 0)), int(render.get("start", 0))
        out_dir = wd / "frames"
        out_dir.mkdir()
        if job:
            job.update(total=n + ov, done=0, message="vork: rendering frames (first run compiles shaders and can take a few minutes)")
        cmd = [b, "render", sp.name, "--profile", render.get("profile", "std/path"), "--set", f"samples={int(render.get('samples', 24))}",
               "--frame-start", str(st), "--frame-end", str(st + n + ov - 1), "--out", "frames"]
        if render.get("seed") is not None:
            cmd += ["--set", f"seed={int(render['seed'])}"]
        if render.get("gpu") is not None:
            cmd += ["--gpu", str(render["gpu"])]
        txt = _run(cmd, job, wd, "vork render", timeout=7200)
        files = sorted(out_dir.glob("*.png"))
        if not files:
            raise VorkError("vork produced no frames. Output:\n" + txt[-500:])
        frames = [Image.open(f).convert("RGBA") for f in files]
        for f in frames:
            f.load()
        warnings = [ln for ln in txt.splitlines() if "WARNING" in ln or ln.startswith("warning")][:6]
        info = {"vork_version": _bin_cache.get("version"), "rendered": len(frames), "profile": render.get("profile", "std/path"), "warnings": warnings}
        if ov and len(frames) >= n + ov:
            frames = _loop_blend(frames, n, ov)
        if job:
            job.update(done=n + ov, message="vork: post-processing")
        return frames, info
    finally:
        if not keep:
            shutil.rmtree(wd, ignore_errors=True)


def finish_frames(frames: list[Image.Image], size: int, color: str | None = None, crop: bool = True) -> list[Image.Image]:
    """Tint, tight-crop (same box for all frames) and scale so the long side is `size`."""
    frames = tint(frames, color)
    if crop:
        frames = _crop_union(frames)
    w, h = frames[0].size
    s = size / max(w, h)
    nw, nh = max(8, round(w * s)), max(8, round(h * s))
    return [f.resize((nw, nh), Image.LANCZOS) for f in frames]


def prepare_scene(spec: dict) -> tuple[dict, list[dict], dict]:
    """Resolve a request into (scene, sims, render). Either spec['preset'] or spec['scene'] (dict, or a path to a scene .json)."""
    if spec.get("scene") is not None:
        sc = spec["scene"]
        if isinstance(sc, str):
            sc = json.loads(Path(sc).read_text(encoding="utf-8")) if not sc.lstrip().startswith("{") else json.loads(sc)
        if "scene" in sc and "version" not in sc:  # a builder reply
            sc = sc["scene"]
        sc = json.loads(json.dumps(sc))
        r = sc.setdefault("render", {})
        r.setdefault("background", "transparent")
        if spec.get("resolution"):
            r["resolution"] = [int(x) for x in spec["resolution"]]
        fps = int(spec.get("fps") or r.get("fps") or 12)
        r["fps"] = fps
        n = max(1, min(int(spec.get("frames", 16)), 240))
        start = int(spec.get("start_frame", 0))
        if spec.get("duration"):
            n = max(1, min(int(round(float(spec["duration"]) * fps)), 240))
        if n == 1:
            r["duration"] = max(r.get("duration", 1), (start + 1) / fps)
        else:
            r["duration"] = max(float(r.get("duration", 0)), (start + n) / fps)
        sims = [{"solver": s["solver"], "options": s["options"]} for s in (spec.get("sims") or [])]
        render = {"start": start, "frames": n, "overlap": 0, "fps": fps, "profile": spec.get("profile", "std/final"),
                  "samples": int(spec.get("samples", 16)), "seed": spec.get("seed")}
        return sc, sims, render
    return build_preset(spec.get("preset") or spec.get("kind") or "fire", spec)
