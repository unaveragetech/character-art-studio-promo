"""Objective voice-quality check (run with .venv-voice/Scripts/python.exe tests/voice_quality.py).

Compares the studio's processed speech with raw Kokoro output using Praat measures of voice naturalness:
harmonics-to-noise ratio (higher is cleaner), local jitter and shimmer (lower is steadier). Phase-vocoder pitch shifting, distortion and
noise show up here as a lower HNR and higher jitter; the processed voices should stay close to the raw model.
"""
import sys
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import studio.voice_worker as W   # noqa: E402
from studio import voice as V      # noqa: E402

TEXT = ("You really thought you could sneak past me? Oh, that is adorable. Guards, seize them! "
        "I only wanted the sword, nothing more, and I would never hurt anyone.")
SHORT = "Stay quiet. They are coming."


def metrics(path) -> dict:
    s = parselmouth.Sound(str(path))
    h = call(s.to_harmonicity_cc(), "Get mean", 0, 0)
    pp = call(s, "To PointProcess (periodic, cc)", 75, 500)
    jit = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    shim = call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100
    return dict(hnr=round(h, 1), jitter=round(jit, 2), shimmer=round(shim, 2))


def raw(voice, speed=1.0, text=TEXT):
    k = W.kokoro()
    y, sr = k.create(text, voice=W.style_of(voice), speed=speed, lang=W.lang_of(voice))
    import soundfile as sf
    p = ROOT / "tmp_voice" / f"raw_{voice if isinstance(voice, str) else 'blend'}.wav"
    sf.write(str(p), y, sr)
    return p


def main():
    (ROOT / "tmp_voice").mkdir(exist_ok=True)
    rows = []
    cases = [
        ("orc", V.design_profile("huge orc blacksmith, he", "Grukk", 3, existing=[])),
        ("elf", V.design_profile("gentle young elf healer, she", "Lyra", 4, existing=[])),
        ("goblin", V.design_profile("tiny cheerful goblin thief, he", "Pip", 5, existing=[])),
        ("narrator", dict(blend=[["af_heart", 1.0]], pitch=0, speed=1.0)),
    ]
    for name, prof in cases:
        prof = V.clean_profile(prof)
        base = raw(prof["blend"][0][0])
        r = metrics(base)
        rows.append((f"{name}: raw {prof['blend'][0][0]}", r))
        for emo in ("neutral", "angry", "sad", "excited"):
            out = ROOT / "tmp_voice" / f"q_{name}_{emo}.wav"
            W.handle(dict(cmd="render", text=TEXT, emotion=emo, profile=prof, out=str(out), seed=2))
            rows.append((f"{name}: studio {emo}  [{V.describe_profile(prof)}]", metrics(out)))
    print(f"{'case':78s} {'HNR dB':>7s} {'jitter%':>8s} {'shimmer%':>9s}")
    for k, m in rows:
        print(f"{k[:78]:78s} {m['hnr']:7.1f} {m['jitter']:8.2f} {m['shimmer']:9.2f}")
    raw_h = np.mean([m['hnr'] for k, m in rows if ': raw' in k])
    pro_h = np.mean([m['hnr'] for k, m in rows if ': studio' in k])
    print(f"\nmean HNR  raw {raw_h:.1f} dB  studio {pro_h:.1f} dB  (drop {raw_h - pro_h:+.1f} dB)")


if __name__ == "__main__":
    main()
