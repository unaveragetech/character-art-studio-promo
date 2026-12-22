"""Central configuration. Every value can be overridden with an environment variable."""

import logging
import os
import sys
from pathlib import Path

# Frozen (PyInstaller) build: the install folder is the folder holding the exe; models/ and hf/ (Hugging Face cache) sit next to it.
FROZEN = bool(getattr(sys, "frozen", False))
ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
if FROZEN:
    os.environ.setdefault("HF_HOME", str(ROOT / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

HOST = os.environ.get("STUDIO_HOST", "127.0.0.1")
PORT = int(os.environ.get("STUDIO_PORT", "7865"))

# Image model (Hugging Face id or local path). Reference attention, inpainting and the transition engine
# are written for SD-Turbo-style (SD 2.x UNet) pipelines.
MODEL_ID = os.environ.get("STUDIO_MODEL", "stabilityai/sd-turbo")

# Local language model used for shot planning and prompt enhance (Hugging Face id, runs on CPU).
PLANNER_MODEL = os.environ.get("STUDIO_PLANNER", "Qwen/Qwen2.5-1.5B-Instruct")

# Vision model server (Ollama). The first vision-capable model is chosen unless one is selected in the UI.
OLLAMA_URL = os.environ.get("STUDIO_OLLAMA", "http://127.0.0.1:11434")

def _library_default() -> Path:
    """Frozen build: the installer can store a custom library folder (images, projects) in library.path next to the exe."""
    f = ROOT / "library.path"
    if FROZEN and f.exists():
        try:
            t = f.read_text(encoding="utf-8").strip()
            if t:
                return Path(t)
        except OSError:
            pass
    return ROOT / "library"


LIB = Path(os.environ.get("STUDIO_LIBRARY", _library_default()))


def setup_logging() -> None:
    LIB.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger("studio")
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    for h in (logging.FileHandler(LIB / "studio.log", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
