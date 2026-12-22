"""One-time setup for the CPU voice engine (Kokoro-82M speech + Qwen3-ASR-0.6B listener).

    python setup_voice.py            # creates .venv-voice, installs kokoro-onnx + qwen-asr, downloads the Kokoro model (~350 MB)
    python setup_voice.py --asr      # also pre-downloads the Qwen3-ASR weights (~1.9 GB); otherwise fetched on first use

The venv shares the main environment's packages (torch, transformers, librosa, ...) so only the small voice packages are added.
"""

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv-voice"
PY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
sys.path.insert(0, str(ROOT))


def main():
    from studio.voice import MODEL_DIR, MODEL_URLS
    if not PY.exists():
        print("creating .venv-voice ...")
        subprocess.check_call([sys.executable, "-m", "venv", "--system-site-packages", str(VENV)])
    print("installing kokoro-onnx, qwen-asr, soundfile, pyloudnorm ...")
    subprocess.check_call([str(PY), "-m", "pip", "install", "-q", "kokoro-onnx", "qwen-asr", "soundfile", "pyloudnorm", "librosa", "scipy"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        dest = MODEL_DIR / name
        if dest.exists():
            continue
        print("downloading", name, "...")
        urllib.request.urlretrieve(url, dest)
    if "--asr" in sys.argv:
        print("downloading Qwen3-ASR-0.6B ...")
        subprocess.check_call([str(PY), "-c", "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-ASR-0.6B')"])
    print("voice engine ready")


if __name__ == "__main__":
    main()
