"""Download every model the studio can use into build/stage (Hugging Face cache layout under stage/hf, plain files under stage/models).

Idempotent: finished files are skipped, so it can be re-run after an interruption.
"""
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "build" / "stage"
os.environ["HF_HOME"] = str(STAGE / "hf")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from diffusers import DiffusionPipeline  # noqa: E402

from studio import models as M  # noqa: E402


def say(*a):
    print(*a, flush=True)


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    say("download", url)
    req = urllib.request.Request(url, headers={"User-Agent": "character-art-studio-build"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def main():
    # 1. diffusers image pipelines (fp16 files exactly as the engine loads them)
    for m in M.BUILTIN:
        say("pipeline", m["repo"])
        try:
            DiffusionPipeline.download(m["repo"], variant="fp16")
        except Exception as e:  # noqa: BLE001
            say("  fp16 variant unavailable (", type(e).__name__, ") -> default files")
            DiffusionPipeline.download(m["repo"])
        if m.get("lora"):
            hf_hub_download(m["lora"]["repo"], m["lora"]["weight"])
    # 2. AnimateDiff motion adapters + their SD1.5 base
    for v in M.VIDEO_MODELS:
        say("video", v["id"])
        hf_hub_download(v["repo"], v["weight"])
        try:
            DiffusionPipeline.download(v["base"], variant="fp16")
        except Exception:  # noqa: BLE001
            DiffusionPipeline.download(v["base"])
    # 3. shot planner LLM (CPU) and the speech listener
    say("planner Qwen2.5-1.5B")
    snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    say("asr Qwen3-ASR-0.6B")
    snapshot_download("Qwen/Qwen3-ASR-0.6B", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json"])
    # 4. plain-file models
    mdir = STAGE / "models"
    fetch("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx", mdir / "voice" / "kokoro-v1.0.onnx")
    fetch("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin", mdir / "voice" / "voices-v1.0.bin")
    fetch("https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx", mdir / "face" / "yunet.onnx")
    fetch("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", mdir / "superres" / "realesr-general-x4v3.pth")
    cut = mdir / "cutout" / "isnet-general-use.onnx"
    if not cut.exists():
        cut.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "models" / "cutout" / "isnet-general-use.onnx", cut)
    say("STAGING DONE")


if __name__ == "__main__":
    main()
