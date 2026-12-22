# PyInstaller spec: the studio as a one-folder app (models are added later by the installer-packaging step).
# Build:  build\venv\Scripts\python.exe -m PyInstaller build\studio.spec --noconfirm --distpath build\dist --workpath build\work
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent

KEEP_MODELS = {"auto", "clip", "qwen2", "qwen3", "qwen2_audio", "qwen2_5_omni", "qwen3_omni_moe", "whisper", "bert", "t5", "gpt2", "llama"}


def _tf_filter(name: str) -> bool:
    parts = name.split(".")
    if len(parts) >= 3 and parts[1] == "models":
        return parts[2] in KEEP_MODELS
    return True


datas, binaries, hiddenimports = [], [], []
for pkg in ("kokoro_onnx", "qwen_asr", "qwen_omni_utils", "espeakng_loader", "phonemizer", "imageio_ffmpeg", "soundfile", "pyloudnorm", "librosa",
            "onnxruntime", "cv2", "sox", "language_tags", "segments", "csvw", "dlinfo", "nagisa", "soynlp", "peft", "accelerate", "safetensors"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:  # package not installed / nothing to collect
        print("collect_all skipped", pkg, e)

KEEP_PIPES = {"stable_diffusion", "animatediff", "pipeline_utils", "auto_pipeline", "pipeline_loading_utils", "free_init_utils", "free_noise_utils",
              "onnx_utils", "deprecated", "pipeline_flax_utils"}


def _df_filter(name: str) -> bool:
    parts = name.split(".")
    if len(parts) >= 3 and parts[1] == "pipelines":
        return parts[2] in KEEP_PIPES
    return True


hiddenimports += collect_submodules("diffusers", filter=_df_filter)
hiddenimports += collect_submodules("transformers", filter=_tf_filter)
hiddenimports += collect_submodules("studio")
hiddenimports += ["uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto", "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on",
                  "multipart", "tkinter", "websockets", "huggingface_hub"]
datas += collect_data_files("diffusers") + collect_data_files("transformers", includes=["**/*.json", "**/*.txt"])
for dist in ("kernels", "tqdm", "regex", "requests", "packaging", "filelock", "numpy", "tokenizers", "safetensors", "huggingface_hub", "diffusers", "transformers",
             "accelerate", "peft", "torch", "pillow", "importlib_metadata", "pyyaml", "hf_xet", "psutil", "scipy", "librosa", "soundfile", "onnxruntime"):
    try:
        datas += copy_metadata(dist)
    except Exception as e:
        print("no metadata for", dist, e)
datas += collect_data_files("kernels")
datas += [(str(ROOT / "studio" / "static"), "studio/static")]

EXCLUDES = ["gradio", "gradio_client", "streamlit", "streamlit_webrtc", "IPython", "ipykernel", "notebook", "matplotlib", "tensorflow", "jax", "flax",
            "xformers", "bitsandbytes", "triton", "pytest", "scikit_build", "nltk", "flask", "flask_cors", "flask_socketio", "flask_sqlalchemy",
            "sqlalchemy", "mcp", "tkinter.test", "torchao", "torchcodec"]

a = Analysis([str(ROOT / "run_studio.py")], pathex=[str(ROOT)], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             hookspath=[], runtime_hooks=[], excludes=EXCLUDES, noarchive=False, module_collection_mode={'diffusers': 'pyz+py'})
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="CharacterArtStudio", console=True, icon=str(ROOT / "build" / "app.ico") if (ROOT / "build" / "app.ico").exists() else None)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="CharacterArtStudio")
