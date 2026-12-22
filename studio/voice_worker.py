"""Voice worker: runs in the project's .venv-voice and keeps Kokoro (CPU) and Qwen3-ASR loaded between requests.

Protocol: one JSON object per line on stdin -> one JSON object per line on stdout. Library chatter goes to stderr.
    {"cmd": "status"}                     -> {"ok", "voices": [...], "asr": bool}
    {"cmd": "render", ...}                -> renders a line to a wav, returns analysis
    {"cmd": "listen", "path": ...}        -> transcript from Qwen3-ASR-0.6B (CPU)
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

_proto = sys.stdout
sys.stdout = sys.stderr            # anything the libraries print must not corrupt the protocol

import numpy as np                 # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio import voicefx as vx   # noqa: E402

from studio.config import ROOT   # noqa: E402
MODEL = ROOT / "models" / "voice" / "kokoro-v1.0.onnx"
VOICES = ROOT / "models" / "voice" / "voices-v1.0.bin"
ASR_ID = os.environ.get("STUDIO_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")

_k = None
_asr = None


def kokoro():
    global _k
    if _k is None:
        from kokoro_onnx import Kokoro
        _k = Kokoro(str(MODEL), str(VOICES))
    return _k


def asr():
    global _asr
    if _asr is None:
        import torch
        from qwen_asr import Qwen3ASRModel
        torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
        _asr = Qwen3ASRModel.from_pretrained(ASR_ID, dtype=torch.float32, device_map="cpu", max_inference_batch_size=1, max_new_tokens=256)
    return _asr


def style_of(blend):
    """blend: [[voice, weight], ...] or a single voice name -> Kokoro style vector (voices mix linearly)."""
    k = kokoro()
    if isinstance(blend, str):
        return k.get_voice_style(blend)
    tot = sum(float(w) for _, w in blend) or 1.0
    return sum(k.get_voice_style(v) * (float(w) / tot) for v, w in blend)


def lang_of(blend) -> str:
    first = blend if isinstance(blend, str) else max(blend, key=lambda b: b[1])[0]
    return "en-gb" if first.startswith("b") else "en-us"


def render(req: dict) -> dict:
    k = kokoro()
    profile = req.get("profile") or {}
    blend = profile.get("blend") or "af_heart"
    style = style_of(blend)
    lang = lang_of(blend)
    sr = vx.SR
    seed = int(req.get("seed") or profile.get("seed") or 0)
    rng = np.random.default_rng(seed)
    intensity = float(req.get("intensity", 1.0))
    base_speed = float(profile.get("speed", 1.0)) * float(req.get("speed", 1.0))
    segs = vx.merge_short(vx.parse_markup(req["text"], req.get("emotion", "neutral")))
    parts = []
    t0 = time.time()
    first_speech = True
    for sg in segs:
        if sg["kind"] == "pause":
            parts.append(np.zeros(int(sr * sg["seconds"]), np.float32))
            continue
        if sg["kind"] == "breath":
            parts.append(vx.breath_sound(sr, sg["seconds"], sg.get("loud", False), rng))
            continue
        emo = sg["emotion"]
        E = vx.EMOTIONS[emo]
        # one pitch for the whole line (a steady voice), made by clean resampling; Kokoro's speed compensates the duration change
        st = float(np.clip(float(profile.get("pitch", 0)) + E["pitch"] * intensity, -4.0, 4.0))
        f = vx.pitch_factor(st)
        sent_parts = []
        for i, txt in enumerate(t for t in sg["text"].split("*")):
            if not txt.strip():
                continue
            emph = i % 2 == 1
            speed = base_speed * (1.0 + (E["speed"] - 1.0) * intensity) * (0.92 if emph else 1.0)
            speed *= 1.0 + float(rng.normal()) * E["jitter"] * 0.02 * intensity     # tiny pace variation between sentences, no pitch jitter
            speed = float(np.clip(speed / f, 0.55, 1.5))
            y, _ = k.create(vx.prepare_speech(txt.strip(), emo), voice=style, speed=speed, lang=lang)
            y = vx.trim_silence(np.asarray(y, np.float32), sr)
            y = vx.varispeed(y, sr, st)
            sent_parts.append(vx.process_segment(y, sr, profile, emo, intensity, rng, emphasis=emph))
        y = vx.crossfade_concat(sent_parts, sr, 0.02)
        if not first_speech:
            parts.append(np.zeros(int(sr * 0.2 * E["pause"] * float(profile.get("pause", 1.0))), np.float32))
        first_speech = False
        parts.append(y)
    y = vx.crossfade_concat(parts, sr, 0.015) if parts else np.zeros(sr // 4, np.float32)
    y = vx.add_room(y, sr, float(profile.get("room", 0.0)), seed)
    y = vx.trim_silence(y, sr, -50, 0.12)
    y = np.concatenate([np.zeros(int(sr * 0.05), np.float32), y, np.zeros(int(sr * 0.18), np.float32)])
    target = float(profile.get("lufs", -18.0)) + float(np.clip(np.mean([vx.EMOTIONS[s["emotion"]]["gain"] for s in segs if s["kind"] == "speech"] or [0]), -9, 6)) * 0.5
    y = vx.normalize_loudness(y, sr, target)
    import soundfile as sf
    out = Path(req["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), y, sr, subtype="PCM_16")
    info = vx.analyze(y, sr)
    info.update(seconds_to_render=round(time.time() - t0, 2), sample_rate=sr, segments=len([s for s in segs if s["kind"] == "speech"]))
    if req.get("waveform"):
        vx.waveform_png(y, req["waveform"])
    return info


def listen(req: dict) -> dict:
    t0 = time.time()
    res = asr().transcribe(audio=req["path"], language=req.get("language") or "English")
    r = res[0]
    return {"text": (r.text or "").strip(), "language": getattr(r, "language", None), "seconds": round(time.time() - t0, 2)}


def handle(req: dict) -> dict:
    cmd = req.get("cmd")
    if cmd == "status":
        return {"voices": sorted(kokoro().get_voices()), "asr_loaded": _asr is not None, "asr_model": ASR_ID}
    if cmd == "render":
        return render(req)
    if cmd == "listen":
        return listen(req)
    if cmd == "analyze":
        import soundfile as sf
        y, sr = sf.read(req["path"], dtype="float32")
        return vx.analyze(y if y.ndim == 1 else y.mean(1), sr)
    if cmd == "quit":
        raise SystemExit
    raise ValueError(f"unknown cmd {cmd}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            out = {"ok": True, **handle(json.loads(line))}
        except SystemExit:
            break
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        _proto.write(json.dumps(out) + "\n")
        _proto.flush()


if __name__ == "__main__":
    main()
