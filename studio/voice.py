"""CPU voice engine: character voice design, line rendering, and the listen-and-fix loop.

Speech comes from Kokoro-82M (ONNX, CPU) and Qwen3-ASR-0.6B listens to every line, the voice twin of the image repair loop:
render -> listen -> measure -> adjust -> keep the best attempt. Both models live in a worker process running the project's
.venv-voice so the studio itself stays light and never needs the GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import voicefx as vx
from .config import FROZEN, LIB, ROOT

VENV_PY = ROOT / ".venv-voice" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODEL_DIR = ROOT / "models" / "voice"
MODEL_URLS = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
}
AUDIO_TMP = LIB / "audio_tmp"

# Official Kokoro voice grades (hexgrad/Kokoro-82M VOICES.md): quality and amount of training data. Only grade C and above are used as base voices
# (the D and F voices are noticeably rougher); weights favour the best ones. Variety comes from blending, pitch/size and pace.
GRADES = {"af_heart": 4.0, "af_bella": 3.5, "af_nicole": 3.0, "bf_emma": 3.0, "af_aoede": 2.0, "af_kore": 2.0, "af_sarah": 2.0, "bf_isabella": 1.4,
          "af_nova": 1.4, "af_alloy": 1.4,
          "am_fenrir": 2.0, "am_michael": 2.0, "am_puck": 2.0, "bm_fable": 1.4, "bm_george": 1.4}
FEMALE = [v for v in GRADES if v[1] == "f"]
MALE = [v for v in GRADES if v[1] == "m"]

# archetype keywords -> profile nudges (pitch semitones, speed, tilt dB, breath, grit, expressiveness, room)
TRAITS = [
    (r"\b(orc|ogre|troll|giant|brute|golem|minotaur|barbarian)\b", dict(pitch=-2.4, speed=0.93, tilt=-1.2, grit=0.10, expressiveness=0.8, gender="male")),
    (r"\b(dwarf|dwarven)\b", dict(pitch=-1.4, speed=0.97, tilt=-0.6, grit=0.05, gender="male")),
    (r"\b(goblin|imp|gremlin|fairy|sprite|pixie|child|kid|boy|girl|young|little)\b", dict(pitch=2.2, speed=1.06, tilt=1.0, expressiveness=1.2)),
    (r"\b(elf|elven|elegant|noble|aristocrat|queen|princess|prince|king)\b", dict(pitch=0.3, speed=0.97, tilt=0.6, breath=0.02, british=True)),
    (r"\b(old|elder|ancient|sage|wizard|mage|hermit|grandm\w+|grandf\w+|veteran)\b", dict(pitch=-1.1, speed=0.93, tilt=-0.9, breath=0.03, british=True, expressiveness=0.9)),
    (r"\b(knight|soldier|guard|captain|warrior|paladin|commander)\b", dict(pitch=-0.8, speed=0.98, tilt=0.3, expressiveness=0.85)),
    (r"\b(villain|evil|dark|necromancer|demon|vampire|assassin|sinister|cruel)\b", dict(pitch=-1.5, speed=0.93, tilt=-1.0, breath=0.04, grit=0.06, british=True)),
    (r"\b(rogue|thief|trickster|bard|merchant|jester|cheerful|playful)\b", dict(pitch=0.6, speed=1.04, tilt=0.8, expressiveness=1.25)),
    (r"\b(robot|android|machine|ai|construct)\b", dict(pitch=-0.4, speed=1.0, tilt=1.2, grit=0.06, expressiveness=0.35)),
    (r"\b(healer|priestess|priest|gentle|kind|soft|nurse|monk)\b", dict(pitch=-0.3, speed=0.95, tilt=-0.5, breath=0.04, expressiveness=1.0)),
    (r"\b(tired|weary|sleepy|lazy)\b", dict(speed=0.9, tilt=-1.2, breath=0.03)),
]
_FEM = r"\b(she|her|woman|girl|lady|female|queen|princess|priestess|witch|sorceress|mother|sister|daughter|heroine|maiden|huntress|archer\s+girl)\b"
_MAL = r"\b(he|his|him|man|boy|male|king|prince|priest|wizard|father|brother|son|hero|lad|gentleman)\b"


def _rng(seed, key=""):
    return random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:12], 16))


def design_profile(description: str = "", name: str = "", seed: int | None = None, gender: str = "", existing: list | None = None, **overrides) -> dict:
    """Invent a distinctive voice from a character description. Deterministic for (description, name, seed) and re-rolled
    until it is audibly different from every voice in `existing` (same base voice and a pitch within ~1.5 st counts as too close)."""
    text = f"{name} {description}".lower()
    seed = int(seed if seed is not None else int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
    traits: dict = {}
    for pat, d in TRAITS:
        if re.search(pat, text):
            for k, v in d.items():
                traits[k] = (traits.get(k, 0) + v) if k in ("pitch", "tilt", "breath", "grit") else (traits.get(k, 1) * v if k in ("speed", "expressiveness") else v)
    g = (gender or traits.get("gender") or "").lower()
    if not g:
        f, m = len(re.findall(_FEM, text)), len(re.findall(_MAL, text))
        g = "female" if f > m else "male" if m > f else _rng(seed, "g").choice(["female", "male"])
    for attempt in range(14):
        rg = _rng(seed + attempt * 7919, "voice")
        pool = FEMALE if g.startswith("f") else MALE if g.startswith("m") else FEMALE + MALE
        if traits.get("british"):
            brit = [v for v in pool if v.startswith("b")]
            pool = brit + pool[:4] if brit else pool
        a = rg.choices(pool, weights=[GRADES[v] for v in pool])[0]
        rest = [v for v in pool if v != a]
        b = rg.choices(rest, weights=[GRADES[v] for v in rest])[0]
        wa = round(rg.uniform(0.6, 0.85), 2)
        prof = dict(
            blend=[[a, wa], [b, round(1 - wa, 2)]],
            pitch=round(max(-3.0, min(3.0, float(traits.get("pitch", 0)) + rg.uniform(-0.8, 0.8) + (0.0 if g.startswith("f") else -0.3))), 2),
            speed=round(max(0.9, min(1.08, float(traits.get("speed", 1.0)) * rg.uniform(0.98, 1.03))), 3),
            tilt=round(max(-1.5, min(1.5, float(traits.get("tilt", 0)) + rg.uniform(-0.5, 0.5))), 2),
            breath=round(min(0.08, max(0.0, float(traits.get("breath", 0)))), 3),
            grit=round(min(0.12, max(0.0, float(traits.get("grit", 0)))), 3),
            expressiveness=round(float(traits.get("expressiveness", 1.0)) * rg.uniform(0.95, 1.1), 2),
            room=round(float(traits.get("room", 0)), 2), pause=1.0, lufs=-18.0, seed=seed % 100000, gender=g,
        )
        prof.update({k: v for k, v in overrides.items() if v is not None})
        if all(not _too_close(prof, o) for o in (existing or [])):
            break
    prof["summary"] = describe_profile(prof)
    return prof


def _too_close(a: dict, b: dict) -> bool:
    if not b or not b.get("blend"):
        return False
    pa, pb = max(a["blend"], key=lambda x: x[1])[0], max(b["blend"], key=lambda x: x[1])[0]
    return pa == pb and abs(float(a.get("pitch", 0)) - float(b.get("pitch", 0))) < 1.5


def describe_profile(p: dict) -> str:
    voices = " + ".join(f"{v} {int(w * 100)}%" for v, w in p.get("blend", []))
    bits = [voices, f"{float(p.get('pitch', 0)):+.1f} st", f"{float(p.get('speed', 1)):.2f}x"]
    if float(p.get("grit", 0)) > 0.05:
        bits.append("gravelly")
    if float(p.get("breath", 0)) > 0.05:
        bits.append("breathy")
    if float(p.get("tilt", 0)) > 1.2:
        bits.append("bright")
    elif float(p.get("tilt", 0)) < -1.2:
        bits.append("dark")
    return ", ".join(bits)


def clean_profile(p: dict | None) -> dict:
    """Validate/clamp a user-supplied profile so a bad slider never crashes the worker."""
    p = dict(p or {})
    lim = dict(pitch=(-4, 4), speed=(0.75, 1.3), tilt=(-3, 3), breath=(0, 0.3), grit=(0, 0.3), expressiveness=(0, 2), room=(0, 0.6), pause=(0.3, 2.5), lufs=(-30, -10))
    for k, (lo, hi) in lim.items():
        if k in p and p[k] is not None:
            p[k] = round(float(min(hi, max(lo, float(p[k])))), 3)
    bl = p.get("blend")
    if isinstance(bl, str):
        bl = [[bl, 1.0]]
    if bl:
        p["blend"] = [[str(v), max(0.0, float(w))] for v, w in bl][:4]
    else:
        p["blend"] = [["af_heart", 1.0]]
    return p


# ------------------------------------------------------------------------------------------------ worker process
class VoiceEngine:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.voice_names: list[str] = []

    def installed(self) -> dict:
        return {"venv": FROZEN or VENV_PY.exists(), "kokoro_model": all((MODEL_DIR / f).exists() for f in MODEL_URLS), "worker": True}

    def available(self) -> bool:
        i = self.installed()
        return bool(i["venv"] and i["kokoro_model"])

    def _start(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
        # Frozen exe: the same executable runs the worker (run_studio.py dispatches on --voice-worker); no separate Python environment exists.
        cmd = [sys.executable, "--voice-worker"] if FROZEN else [str(VENV_PY), str(ROOT / "studio" / "voice_worker.py")]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                     cwd=str(ROOT), env=env, bufsize=1, creationflags=flags)

    def call(self, req: dict, timeout: float = 600) -> dict:
        if not self.available():
            raise RuntimeError("Voice engine not installed. Run setup_voice.py (creates .venv-voice and downloads the Kokoro model).")
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                self.proc = None
                raise RuntimeError("voice worker exited unexpectedly")
            out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", "voice worker error"))
        return out

    def voices(self) -> list[str]:
        if not self.voice_names:
            self.voice_names = self.call({"cmd": "status"})["voices"]
        return self.voice_names

    def stop(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(5)
                except Exception:
                    self.proc.kill()
            self.proc = None

    # ---------------------------------------------------------------------------------------- listen-and-fix loop
    def speak(self, text: str, profile: dict, emotion: str = "neutral", intensity: float = 1.0, seed: int | None = None,
              out_path: Path | None = None, waveform: Path | None = None, qa: bool = True, max_attempts: int = 3,
              wer_limit: float = 0.15, on_progress=None) -> dict:
        """Render one line and, when qa is on, listen to it with Qwen3-ASR and fix what is wrong. Returns the best attempt."""
        emotion = vx.norm_emotion(emotion)
        profile = clean_profile(profile)
        spoken = re.sub(r"\[[^\]]*\]", " ", text).replace("*", "")
        spoken = re.sub(r"\s+", " ", spoken).strip()
        if not spoken:
            raise ValueError("nothing to say")
        AUDIO_TMP.mkdir(parents=True, exist_ok=True)
        out_path = Path(out_path or AUDIO_TMP / f"line_{int(time.time() * 1000)}.wav")
        seed = int(seed if seed is not None else profile.get("seed", 0))
        attempts: list[dict] = []
        best = None
        speed_mul, inten, cur_text, prof = 1.0, float(intensity), text, dict(profile)
        n = max(1, int(max_attempts)) if qa else 1
        for i in range(n):
            tmp = out_path.with_name(out_path.stem + f"_try{i}.wav")
            if on_progress:
                on_progress(f"rendering attempt {i + 1}" if qa else "rendering")
            info = self.call({"cmd": "render", "text": cur_text, "emotion": emotion, "intensity": inten, "speed": speed_mul, "profile": prof,
                              "out": str(tmp), "seed": seed + i * 31, "waveform": str(waveform) if (waveform and i == 0) else None})
            rec = {"attempt": i + 1, "speed": round(speed_mul, 3), "intensity": round(inten, 2), "duration": info["duration"], "lufs": info.get("lufs"),
                   "clipped": info.get("clipped"), "max_gap": info.get("max_gap"), "issues": [], "fixes": []}
            if qa:
                if on_progress:
                    on_progress(f"listening (attempt {i + 1})")
                heard = self.call({"cmd": "listen", "path": str(tmp)})
                rec["heard"] = heard["text"]
                rec["wer"] = round(vx.word_error_rate(spoken, heard["text"]), 3)
                words = max(1, len(vx.normalize_words(spoken)))
                speaking = max(0.3, info["duration"] - info.get("lead_silence", 0) - info.get("tail_silence", 0))
                rec["words_per_sec"] = round(words / speaking, 2)
                lo, hi = vx.EMOTIONS[emotion]["rate"]
                if rec["wer"] > wer_limit:
                    rec["issues"].append(f"hard to understand (heard '{heard['text']}', WER {rec['wer']:.0%})")
                if info.get("clipped", 0) > 0.001:
                    rec["issues"].append("clipping")
                if info.get("max_gap", 0) > 1.2 and "[pause" not in text.lower():
                    rec["issues"].append("long dead air")
                if rec["words_per_sec"] > hi * 1.15:
                    rec["issues"].append(f"too fast for {emotion} ({rec['words_per_sec']} wps)")
                elif rec["words_per_sec"] < lo * 0.85:
                    rec["issues"].append(f"too slow for {emotion} ({rec['words_per_sec']} wps)")
                if info.get("hnr") is not None and info["hnr"] < 6.5:
                    rec["issues"].append(f"rough or noisy voice (HNR {info['hnr']} dB)")
                if info.get("lufs") is not None and abs(info["lufs"] - (-18.0 + vx.EMOTIONS[emotion]["gain"] * 0.5)) > 5:
                    rec["issues"].append(f"level off ({info['lufs']} LUFS)")
            rec["score"] = round(1.0 - min(1.0, rec.get("wer", 0.0)) - 0.08 * len(rec["issues"]), 3)
            rec["_file"] = str(tmp)
            rec["analysis"] = info
            attempts.append(rec)
            if best is None or rec["score"] > best["score"]:
                best = rec
            if not rec["issues"]:
                break
            if i + 1 < n:
                rec["fixes"] = self._plan_fixes(rec, text)
                for iss in rec["issues"]:
                    if "understand" in iss:
                        speed_mul *= 0.9
                    elif "too fast" in iss:
                        speed_mul *= 0.9
                    elif "too slow" in iss:
                        speed_mul *= 1.1
                    elif "clipping" in iss or "level off" in iss:
                        prof["lufs"] = float(prof.get("lufs", -18)) - 2.5
                    elif "dead air" in iss:
                        prof["pause"] = max(0.4, float(prof.get("pause", 1.0)) * 0.6)
                    elif "rough or noisy" in iss:
                        prof["grit"], prof["breath"], prof["room"], prof["tilt"] = 0.0, 0.0, 0.0, 0.0
                        inten = max(0.5, inten * 0.7)
                if any("understand" in x for x in rec["issues"]):
                    inten = max(0.5, inten * 0.8)                      # big emotions smear consonants; ease off a little
                    cur_text = re.sub(r"(?<=[a-z])\s+(?=(and|but|so|because|then)\b)", ", ", cur_text) if i == 0 else cur_text
        final = Path(best["_file"])
        out_path.unlink(missing_ok=True)
        final.replace(out_path)
        for a in attempts:
            Path(a["_file"]).unlink(missing_ok=True)
            a.pop("_file", None)
        best_no = best["attempt"]
        return {"file": str(out_path), "analysis": best["analysis"], "qa": {"enabled": qa, "chosen_attempt": best_no, "attempts": [
            {k: v for k, v in a.items() if k != "analysis"} for a in attempts], "clean": not best["issues"]}, "heard": best.get("heard"),
            "emotion": emotion, "text": text}

    @staticmethod
    def _plan_fixes(rec: dict, text: str) -> list[str]:
        fx = []
        for iss in rec["issues"]:
            if "understand" in iss:
                fx.append("slower pace, softer emotion, re-seeded")
            elif "too fast" in iss:
                fx.append("slow down")
            elif "too slow" in iss:
                fx.append("speed up")
            elif "clipping" in iss or "level off" in iss:
                fx.append("lower target loudness")
            elif "dead air" in iss:
                fx.append("shorten pauses")
            elif "rough or noisy" in iss:
                fx.append("remove grit, breath and EQ")
        return fx


engine = VoiceEngine()
