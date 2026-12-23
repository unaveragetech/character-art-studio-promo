"""Model registry: the built-in few-step models, the user's own Hugging Face additions, and the last-used selection.

Every model must be a diffusers Stable Diffusion 1.x/2.x pipeline (single CLIP text encoder, 4-channel latents). The engine's
reference attention, inpainting and transition morphing are written against that UNet, and SD-sized weights are what fit
next to everything else on a shared 8 GB GPU. SDXL-class models (SDXL Turbo and friends) are rejected on purpose: the UNet alone is
~5 GB in fp16 and they need a different text-encoder and conditioning path.

SD-Turbo is the fallback: if a selected model cannot be downloaded or loaded (or crashed the last startup), the studio loads it.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from .config import LIB

FALLBACK_ID = "sd-turbo"
DEFAULT_ID = "hyper-dreamshaper"     # what a fresh install starts with; SD-Turbo is the fallback if it cannot load
SETTINGS = LIB / "settings.json"
CUSTOM = LIB / "models.json"
LOADING_MARK = LIB / ".model_loading"

# steps/guidance/scheduler are the defaults the Create page adopts when the model is selected.
# ref: reference attention (character/storyboard consistency) works with this model's sampler.
BUILTIN = [
    dict(id="sd-turbo", name="SD-Turbo", repo="stabilityai/sd-turbo", family="sd2", role="fallback", steps=2, guidance=0.0, scheduler="euler_a",
         size=512, vram_gb=2.6, download_gb=2.6, ref=True, speed="~0.25 s",
         note="Adversarially distilled SD 2.1. The studio's reference model: 1-4 steps, very stable, best consistency features. Always the fallback.",
         license="Stability AI community license"),
    dict(id="hyper-dreamshaper", name="DreamShaper 8 + Hyper-SD", repo="Lykon/dreamshaper-8", family="sd15", role="recommended", steps=4, guidance=0.0,
         scheduler="euler_a", size=512, vram_gb=2.4, download_gb=2.4, ref=True, speed="~0.4 s", min_steps=4,
         lora=dict(repo="ByteDance/Hyper-SD", weight="Hyper-SD15-4steps-lora.safetensors", scale=1.0),
         note="DreamShaper 8 with the Hyper-SD 4-step LoRA fused in: bright, detailed painted art with far better prompt adherence than SD-Turbo "
              "(elves, armour, props), at turbo-like speed and SD-Turbo-sized VRAM.", license="CreativeML OpenRAIL-M"),
    dict(id="dreamshaper-lcm", name="DreamShaper 8 (LCM)", repo="Lykon/dreamshaper-8-lcm", family="sd15", role="quality", steps=5, guidance=0.0,
         scheduler="euler_a", size=512, vram_gb=2.2, download_gb=3.4, ref=True, speed="~0.5 s", min_steps=4,
         note="DreamShaper 8 distilled with LCM: moody, realistic-painterly looks in 4-8 steps. Also works with the LCM sampler (guidance 1-1.5).",
         license="CreativeML OpenRAIL-M"),
    dict(id="sdxs", name="SDXS-512 DreamShaper", repo="IDKiro/sdxs-512-dreamshaper", family="sd15", role="fast", steps=1, guidance=0.0, scheduler="euler_a",
         size=512, vram_gb=1.1, download_gb=1.9, ref=True, speed="~0.08 s", min_steps=1, max_steps=1,
         note="One-step distilled SD 1.5: about 3x faster than SD-Turbo and under half the VRAM. Great for drafts, big batches and tight GPUs.",
         license="OpenRAIL++"),
]
FAMILIES = {"sd2": "SD 2.x", "sd15": "SD 1.5"}

# Video (motion) models: AnimateDiff-Lightning motion adapters, 0.91 GB each, run on a clean SD 1.5 base (Lykon/dreamshaper-8).
# They are distilled for few steps; more steps = a little cleaner. Anything bigger (SVD ~6.5 GB, LTX, Wan, CogVideoX) does not fit next to the image model on 8 GB.
DEFAULT_VIDEO_ID = "lightning-4"
VIDEO_MODELS = [
    dict(id="lightning-4", name="AnimateDiff-Lightning (4 step)", repo="ByteDance/AnimateDiff-Lightning", weight="animatediff_lightning_4step_diffusers.safetensors",
         base="Lykon/dreamshaper-8", steps=4, vram_gb=3.1, download_gb=0.9, role="recommended", speed="~2 s per 16 frames",
         note="Lightweight motion module for SD 1.5: brings stills to life and cleans transitions with temporal attention. The balanced default.", license="CreativeML OpenRAIL-M"),
    dict(id="lightning-2", name="AnimateDiff-Lightning (2 step)", repo="ByteDance/AnimateDiff-Lightning", weight="animatediff_lightning_2step_diffusers.safetensors",
         base="Lykon/dreamshaper-8", steps=2, vram_gb=3.1, download_gb=0.9, role="fast", speed="~1.2 s per 16 frames",
         note="Half the steps: fastest, slightly softer detail.", license="CreativeML OpenRAIL-M"),
    dict(id="lightning-8", name="AnimateDiff-Lightning (8 step)", repo="ByteDance/AnimateDiff-Lightning", weight="animatediff_lightning_8step_diffusers.safetensors",
         base="Lykon/dreamshaper-8", steps=8, vram_gb=3.1, download_gb=0.9, role="quality", speed="~4 s per 16 frames",
         note="Eight steps: the cleanest motion and detail.", license="CreativeML OpenRAIL-M"),
]


def get_video(vid: str | None) -> dict:
    for m in VIDEO_MODELS:
        if m["id"] == vid:
            return m
    return VIDEO_MODELS[0]


def selected_video_id() -> str:
    s = _read(SETTINGS, {})
    return s.get("video_model") if any(m["id"] == s.get("video_model") for m in VIDEO_MODELS) else DEFAULT_VIDEO_ID


def remember_video(vid: str):
    s = _read(SETTINGS, {})
    s["video_model"] = vid
    LIB.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def video_installed(m: dict) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(m["repo"], m["weight"]), str) and isinstance(try_to_load_from_cache(m["base"], "model_index.json"), str)
    except Exception:
        return False


def _read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def custom_models() -> list[dict]:
    return _read(CUSTOM, [])


def all_models() -> list[dict]:
    return BUILTIN + [dict(m, role="custom") for m in custom_models()]


def get(mid: str | None) -> dict | None:
    for m in all_models():
        if m["id"] == mid or m["repo"] == mid:
            return m
    return None


def selected_id() -> str:
    s = _read(SETTINGS, {})
    return s.get("model") if get(s.get("model")) else DEFAULT_ID


def remember(mid: str):
    s = _read(SETTINGS, {})
    s["model"] = mid
    LIB.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def installed(m: dict) -> bool:
    """True when the weights are already in the local Hugging Face cache (selecting it will not download anything)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        ok = try_to_load_from_cache(m["repo"], "model_index.json")
        if not isinstance(ok, str):
            return False
        if m.get("lora"):
            return isinstance(try_to_load_from_cache(m["lora"]["repo"], m["lora"]["weight"]), str)
        return True
    except Exception:
        return False


def _http_json(url: str, timeout: float = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "character-art-studio"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def search_hf(query: str, limit: int = 12) -> list[dict]:
    """Hugging Face search for diffusers Stable Diffusion checkpoints. SDXL/other architectures are filtered out afterwards."""
    q = urllib.parse.urlencode({"search": query, "filter": "diffusers", "sort": "downloads", "direction": -1, "limit": 40, "pipeline_tag": "text-to-image"})
    rows = _http_json(f"https://huggingface.co/api/models?{q}")
    out = []
    for r in rows:
        tags = r.get("tags", [])
        if any(t in tags for t in ("diffusers:StableDiffusionXLPipeline", "flux", "diffusers:FluxPipeline", "diffusers:StableDiffusion3Pipeline")):
            continue
        if "diffusers:StableDiffusionPipeline" not in tags:
            continue
        out.append(dict(repo=r["id"], downloads=r.get("downloads", 0), likes=r.get("likes", 0), gated=bool(r.get("gated"))))
        if len(out) >= limit:
            break
    return out


def validate_repo(repo: str) -> dict:
    """Make sure a Hugging Face repo is a plain SD 1.x/2.x diffusers pipeline before the studio tries to load it."""
    repo = repo.strip()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("use a Hugging Face repo id like 'owner/name'")
    try:
        mi = _http_json(f"https://huggingface.co/{repo}/resolve/main/model_index.json")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"'{repo}' has no diffusers model_index.json (not found, gated, or a single-file checkpoint): {e}") from None
    cls = mi.get("_class_name", "")
    if cls != "StableDiffusionPipeline":
        raise ValueError(f"'{repo}' is a {cls or 'non-Stable-Diffusion'} pipeline. This studio runs SD 1.x/2.x pipelines "
                         "(SDXL/FLUX/SD3 need far more VRAM and a different engine).")
    return mi


def add_custom(repo: str, name: str = "", steps: int = 4, guidance: float = 0.0, scheduler: str = "euler_a", lora_repo: str = "", lora_weight: str = "",
               lora_scale: float = 1.0, ref: bool | None = None) -> dict:
    validate_repo(repo)
    lora_key = (lora_repo.strip(), lora_weight.strip()) if lora_repo and lora_weight else None
    if any(m["repo"] == repo and ((m["lora"]["repo"], m["lora"]["weight"]) if m.get("lora") else None) == lora_key for m in all_models()):
        raise ValueError("that model is already in the list")
    mid = "hf-" + re.sub(r"[^a-z0-9]+", "-", repo.lower() + ("-" + lora_weight.rsplit(".", 1)[0] if lora_key else "")).strip("-")
    m = dict(id=mid, name=name.strip() or repo.split("/")[-1], repo=repo, family="sd15", steps=int(steps), guidance=float(guidance), scheduler=scheduler,
             size=512, vram_gb=2.6, download_gb=None, ref=(scheduler in ("euler_a", "euler")) if ref is None else bool(ref), speed="", min_steps=int(steps),
             note="Added from Hugging Face. Few-step models (LCM, Turbo, Lightning, Hyper) work best; a normal checkpoint needs a few-step LoRA or 20+ steps.",
             license="see the model card")
    if lora_repo and lora_weight:
        m["lora"] = dict(repo=lora_repo, weight=lora_weight, scale=float(lora_scale))
    CUSTOM.write_text(json.dumps(custom_models() + [m], indent=1), encoding="utf-8")
    return m


def remove_custom(mid: str) -> bool:
    cur = custom_models()
    new = [m for m in cur if m["id"] != mid]
    if len(new) == len(cur):
        return False
    CUSTOM.write_text(json.dumps(new, indent=1), encoding="utf-8")
    if selected_id() == mid:
        remember(FALLBACK_ID)
    return True


def public(m: dict, active: str | None = None) -> dict:
    return {**m, "installed": installed(m), "active": m["id"] == active, "family_name": FAMILIES.get(m.get("family"), "SD")}
