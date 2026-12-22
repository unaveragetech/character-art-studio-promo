"""Download the voice engine models plus the two small helper models into the project (models/) and build/stage/hf."""
import os, shutil, sys, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ["HF_HOME"] = str(ROOT / "build" / "stage" / "hf")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from huggingface_hub import snapshot_download

def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return
    print("download", url, flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "character-art-studio-build"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)

m = ROOT / "models"
fetch("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx", m / "voice" / "kokoro-v1.0.onnx")
fetch("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin", m / "voice" / "voices-v1.0.bin")
fetch("https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx", m / "face" / "yunet.onnx")
fetch("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", m / "superres" / "realesr-general-x4v3.pth")
print("asr ...", flush=True)
snapshot_download("Qwen/Qwen3-ASR-0.6B", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json"])
print("VOICE STAGING DONE", flush=True)
