"""Voice DSP for the CPU speech engine: emotion presets, inline markup, per-character voice processing and acoustic analysis.

Pure numpy/scipy/librosa so it runs in the voice worker (venv) and in tests. Kokoro supplies the neutral speech; everything
that makes a voice *this character's* and *this emotion* happens here: formant/pitch shift, spectral tilt, breath, grit and room.
"""

from __future__ import annotations

import math
import re

import numpy as np

SR = 24000

# speed x, pitch semitones, jitter = per-sentence random pitch/speed variation (humanness), gain dB, pause x, breath 0-1,
# tilt dB (+ brighter), grit 0-1.  rate: expected words/sec range, pstd: expected pitch std (semitones) range for QA.
EMOTIONS = {
    "neutral":   dict(speed=1.00, pitch=0.0,  jitter=0.30, gain=0.0,  pause=1.0,  breath=0.00, tilt=0.0,  grit=0.00, rate=(1.6, 3.8), pstd=(1.2, 5.5)),
    "happy":     dict(speed=1.06, pitch=0.7,  jitter=0.45, gain=1.0,  pause=0.85, breath=0.00, tilt=0.8,  grit=0.00, rate=(2.0, 4.2), pstd=(2.0, 7.0)),
    "excited":   dict(speed=1.12, pitch=1.2,  jitter=0.60, gain=2.0,  pause=0.75, breath=0.00, tilt=1.2,  grit=0.00, rate=(2.4, 4.8), pstd=(2.5, 8.0)),
    "sad":       dict(speed=0.88, pitch=-0.9, jitter=0.25, gain=-2.5, pause=1.4,  breath=0.00, tilt=-1.0, grit=0.00, rate=(1.0, 2.9), pstd=(0.6, 3.8)),
    "angry":     dict(speed=1.06, pitch=-0.4, jitter=0.50, gain=3.0,  pause=0.8,  breath=0.00, tilt=1.0,  grit=0.04, rate=(2.0, 4.4), pstd=(2.0, 7.5)),
    "fearful":   dict(speed=1.12, pitch=1.0,  jitter=0.60, gain=-1.0, pause=0.9,  breath=0.03, tilt=0.5,  grit=0.00, rate=(2.2, 4.8), pstd=(2.0, 8.0)),
    "whisper":   dict(speed=0.92, pitch=0.0,  jitter=0.15, gain=-7.0, pause=1.2,  breath=0.12, tilt=1.5,  grit=0.00, rate=(1.2, 3.4), pstd=(0.4, 5.0)),
    "shout":     dict(speed=1.02, pitch=0.8,  jitter=0.40, gain=4.0,  pause=0.7,  breath=0.00, tilt=1.5,  grit=0.06, rate=(1.6, 4.0), pstd=(1.5, 7.0)),
    "tender":    dict(speed=0.92, pitch=-0.3, jitter=0.25, gain=-2.0, pause=1.3,  breath=0.03, tilt=-0.5, grit=0.00, rate=(1.2, 3.1), pstd=(0.8, 4.5)),
    "sarcastic": dict(speed=0.95, pitch=-0.5, jitter=0.60, gain=0.0,  pause=1.25, breath=0.00, tilt=-0.5, grit=0.00, rate=(1.4, 3.5), pstd=(1.8, 7.0)),
    "tired":     dict(speed=0.86, pitch=-1.1, jitter=0.20, gain=-3.0, pause=1.5,  breath=0.03, tilt=-1.5, grit=0.00, rate=(0.9, 2.7), pstd=(0.4, 3.2)),
    "confident": dict(speed=0.98, pitch=-0.5, jitter=0.25, gain=1.5,  pause=1.1,  breath=0.00, tilt=0.3,  grit=0.00, rate=(1.5, 3.5), pstd=(1.0, 5.0)),
    "menacing":  dict(speed=0.88, pitch=-1.4, jitter=0.15, gain=0.0,  pause=1.6,  breath=0.02, tilt=-1.0, grit=0.05, rate=(1.0, 2.9), pstd=(0.5, 3.6)),
    "curious":   dict(speed=1.02, pitch=0.5,  jitter=0.55, gain=0.0,  pause=1.0,  breath=0.00, tilt=0.5,  grit=0.00, rate=(1.6, 3.9), pstd=(1.8, 6.5)),
}
EMOTION_ALIASES = {"joy": "happy", "joyful": "happy", "cheerful": "happy", "yell": "shout", "scream": "shout", "furious": "angry", "mad": "angry",
                   "afraid": "fearful", "scared": "fearful", "nervous": "fearful", "quiet": "whisper", "soft": "tender", "loving": "tender",
                   "snide": "sarcastic", "sleepy": "tired", "calm": "neutral", "serious": "confident", "evil": "menacing", "dark": "menacing",
                   "wonder": "curious", "sorrow": "sad", "melancholy": "sad", "thrilled": "excited"}

# keyword hints for auto emotion (no model needed; punctuation and wording carry most of the signal in game dialogue)
_HINTS = [("shout", r"\b(attack|charge|now|run|fire|die|move)\b.*!{1,}|!{2,}|[A-Z]{4,}[ !]"), ("angry", r"\b(damn|hate|how dare|enough|traitor|fool|liar|curse|never)\b"),
          ("fearful", r"\b(afraid|scared|please don't|no no|help|hide|run away|oh gods?|monster)\b"), ("sad", r"\b(sorry|lost|gone|miss|died|goodbye|alone|tears|farewell)\b"),
          ("happy", r"\b(thank|wonderful|great|love|yay|glad|welcome|friend|hooray|haha)\b"), ("excited", r"\b(amazing|incredible|wow|look at|finally|we did it)\b|!"),
          ("menacing", r"\b(you will|soon|nothing can|surrender|mine|kneel|your end)\b"), ("tender", r"\b(sweetheart|dear|rest now|safe|i'm here|shh)\b"),
          ("curious", r"\?\s*$|\b(wonder|what is|who are|strange|interesting|how does)\b"), ("tired", r"\b(tired|weary|long day|exhausted|sigh|rest)\b"),
          ("sarcastic", r"\b(oh sure|how nice|great\.\.\.|wonderful\.\.\.|of course you did|yeah right)\b")]


def norm_emotion(e: str | None) -> str:
    e = (e or "neutral").strip().lower()
    e = EMOTION_ALIASES.get(e, e)
    return e if e in EMOTIONS else "neutral"


def guess_emotion(text: str) -> str:
    t = text.strip()
    for emo, pat in _HINTS:
        flags = 0 if emo == "shout" else re.I
        if re.search(pat, t, flags):
            return emo
    return "neutral"


# ------------------------------------------------------------------------------------------------ text preparation
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + _num_words(n % 100))
    if n < 1_000_000:
        return _num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num_words(n % 1000))
    return str(n)


def expand_text(text: str) -> str:
    """Spell out digits and tidy symbols so the model never mumbles a number; also what ASR output is compared against."""
    t = re.sub(r"(\d+)%", lambda m: _num_words(int(m.group(1))) + " percent", text)
    t = re.sub(r"\b(\d{1,6})\b", lambda m: _num_words(int(m.group(1))), t)
    t = t.replace("&", " and ").replace("+", " plus ").replace("…", "...")
    return re.sub(r"\s+", " ", t).strip()


def normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", expand_text(text).lower().replace("-", " "))


def word_error_rate(ref: str, hyp: str) -> float:
    r, h = normalize_words(ref), normalize_words(hyp)
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


_TAG = re.compile(r"\[\s*(pause|beat|breath|sigh|laugh)?\s*([a-z]+|[0-9.]+)?\s*\]", re.I)


def parse_markup(text: str, emotion: str = "neutral") -> list[dict]:
    """Split a line into segments. [angry] switches emotion for what follows, [pause 0.6] inserts silence, [breath]/[sigh]
    add a breath, *word* is emphasised. Sentences become separate segments so each gets its own human-like variation."""
    segs: list[dict] = []
    cur = norm_emotion(emotion)
    pos = 0

    def add_text(chunk: str):
        for s in re.split(r"(?<=[.!?…])\s+", chunk.strip()):
            if s.strip():
                segs.append(dict(kind="speech", text=s.strip(), emotion=cur))

    for m in _TAG.finditer(text):
        add_text(text[pos:m.start()])
        pos = m.end()
        kw, arg = (m.group(1) or "").lower(), (m.group(2) or "").lower()
        if kw in ("pause", "beat"):
            try:
                segs.append(dict(kind="pause", seconds=min(3.0, float(arg or 0.5))))
            except ValueError:
                segs.append(dict(kind="pause", seconds=0.5))
        elif kw in ("breath", "sigh", "laugh"):
            segs.append(dict(kind="breath", seconds=0.55 if kw == "sigh" else 0.35, loud=kw != "breath"))
        elif arg:
            cur = norm_emotion(arg)
    add_text(text[pos:])
    return segs


def merge_short(segs: list[dict], min_words: int = 5, max_chars: int = 230) -> list[dict]:
    """Kokoro is weak on very short utterances (docs: under ~10-20 tokens) and best on 100-200 tokens, so tiny sentences are spoken together
    with their neighbour when they share an emotion and nothing (a pause tag) separates them."""
    out: list[dict] = []
    for sg in segs:
        prev = out[-1] if out else None
        if (sg["kind"] == "speech" and prev and prev["kind"] == "speech" and prev["emotion"] == sg["emotion"]
                and (len(prev["text"].split()) < min_words or len(sg["text"].split()) < min_words) and len(prev["text"]) + len(sg["text"]) < max_chars):
            prev["text"] = f"{prev['text']} {sg['text']}"
            continue
        out.append(dict(sg))
    return out


def prepare_speech(text: str, emotion: str) -> str:
    """Punctuation shapes Kokoro's prosody, so nudge it per emotion without changing the words."""
    t = expand_text(text.replace("*", ""))
    if emotion in ("sad", "tired", "tender") and not t.endswith(("...", "?")):
        t = t.rstrip(".!") + "..."
    elif emotion in ("excited", "angry", "shout") and not t.endswith(("!", "?")):
        t = t.rstrip(".") + "!"
    elif emotion == "whisper":
        t = t.rstrip("!") + "..." if not t.endswith("?") else t
    return t


# ------------------------------------------------------------------------------------------------ DSP
def _lowpass_noise(n: int, sr: int, lo: float, hi: float, rng) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    sos = butter(2, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfilt(sos, rng.standard_normal(n)).astype(np.float32)


def tilt_eq(y: np.ndarray, sr: int, db: float) -> np.ndarray:
    """Gentle brightness control: blend of the signal and its high/low-passed copy (db>0 brighter, <0 darker)."""
    if abs(db) < 0.1:
        return y
    from scipy.signal import butter, sosfilt
    k = 10 ** (abs(db) / 20) - 1
    if db > 0:
        hp = sosfilt(butter(1, 1800, "highpass", fs=sr, output="sos"), y)
        return y + hp * k * 0.6
    lp = sosfilt(butter(1, 1800, "lowpass", fs=sr, output="sos"), y)
    return y + (lp - y) * min(0.85, k * 0.5)


def varispeed(y: np.ndarray, sr: int, st: float) -> np.ndarray:
    """Pitch (and formants, like a bigger or smaller speaker) by high-quality resampling: no phase vocoder, so no phasey/robotic
    artefacts. It also changes duration by 2^(-st/12); the caller compensates by asking Kokoro for the inverse speed."""
    if abs(st) < 0.02:
        return y
    import soxr
    f = 2.0 ** (st / 12.0)
    return soxr.resample(y.astype(np.float32), sr, sr / f, quality="VHQ").astype(np.float32)


def pitch_factor(st: float) -> float:
    return 2.0 ** (st / 12.0)


def time_scale(y: np.ndarray, rate: float) -> np.ndarray:
    if abs(rate - 1) < 0.01:
        return y
    import librosa
    return librosa.effects.time_stretch(y, rate=rate)


def add_breath(y: np.ndarray, sr: int, amount: float, rng) -> np.ndarray:
    if amount <= 0.01:
        return y
    noise = _lowpass_noise(len(y), sr, 1500, 7500, rng)
    from scipy.ndimage import uniform_filter1d
    env = uniform_filter1d(np.abs(y), int(sr * 0.03))
    env = env / (env.max() + 1e-6)
    return y + noise * (0.015 + 0.10 * env) * amount * 1.6


def add_grit(y: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.01:
        return y
    drive = 1.0 + amount * 3.0                      # parallel saturation: adds harmonics but keeps the clean signal underneath
    return y * (1.0 - amount * 0.8) + np.tanh(y * drive) / drive * (amount * 0.8)


def add_room(y: np.ndarray, sr: int, wet: float, seed: int = 0) -> np.ndarray:
    if wet <= 0.01:
        return y
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    n = int(sr * (0.25 + 0.6 * wet))
    ir = rng.standard_normal(n) * np.exp(-np.linspace(0, 6, n))
    ir[0] = 0
    full = np.zeros(len(y) + n, np.float32)
    wetsig = fftconvolve(y, ir * 0.05, mode="full")[:len(y) + n]
    full[:len(wetsig)] = wetsig
    out = np.concatenate([y, np.zeros(n, np.float32)]) * (1 - wet * 0.35) + full * wet * 2.0
    return out.astype(np.float32)


def trim_silence(y: np.ndarray, sr: int, thresh_db: float = -45, keep: float = 0.06) -> np.ndarray:
    if len(y) == 0:
        return y
    frame = int(sr * 0.01)
    n = len(y) // frame
    if n < 2:
        return y
    rms = np.sqrt((y[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-9) + 1e-9)
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return y
    a, b = max(0, idx[0] * frame - int(keep * sr)), min(len(y), (idx[-1] + 1) * frame + int(keep * sr))
    return y[a:b]


def normalize_loudness(y: np.ndarray, sr: int, lufs: float = -18.0, peak_db: float = -1.0) -> np.ndarray:
    if len(y) < sr // 5:
        return y
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        cur = meter.integrated_loudness(y.astype(np.float64))
        if np.isfinite(cur):
            y = y * 10 ** ((lufs - cur) / 20)
    except Exception:
        y = y / (np.abs(y).max() + 1e-6) * 0.3
    peak = np.abs(y).max()
    lim = 10 ** (peak_db / 20)
    if peak > lim:
        y = np.tanh(y / lim * 0.9) * lim / np.tanh(0.9)
    return y.astype(np.float32)


def crossfade_concat(parts: list[np.ndarray], sr: int, fade: float = 0.012) -> np.ndarray:
    if not parts:
        return np.zeros(0, np.float32)
    out = parts[0]
    f = int(sr * fade)
    for p in parts[1:]:
        if len(out) > f and len(p) > f:
            w = np.linspace(0, 1, f, dtype=np.float32)
            out = np.concatenate([out[:-f], out[-f:] * (1 - w) + p[:f] * w, p[f:]])
        else:
            out = np.concatenate([out, p])
    return out


def process_segment(y: np.ndarray, sr: int, profile: dict, emo: str, intensity: float, rng, emphasis: bool = False) -> np.ndarray:
    """The light touch applied to a sentence of already pitch-shifted speech: gentle tilt, a little breath/grit, gain. Everything here
    is parallel and low-level on purpose (see tests/voice_quality.py: heavy processing costs harmonics-to-noise ratio and sounds robotic)."""
    E = EMOTIONS[emo]
    k = max(0.0, intensity)
    y = tilt_eq(y, sr, float(np.clip(float(profile.get("tilt", 0)) + E["tilt"] * k, -3.0, 3.0)))
    y = add_breath(y, sr, float(profile.get("breath", 0)) + E["breath"] * k, rng)
    y = add_grit(y, float(profile.get("grit", 0)) + E["grit"] * k)
    gain = E["gain"] * k + (2.0 if emphasis else 0.0)
    return (y * 10 ** (gain / 20)).astype(np.float32)


def breath_sound(sr: int, seconds: float, loud: bool, rng) -> np.ndarray:
    n = int(sr * seconds)
    env = np.sin(np.linspace(0, math.pi, n)) ** 2
    return (_lowpass_noise(n, sr, 600, 6500, rng) * env * (0.18 if loud else 0.07)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ analysis
def analyze(y: np.ndarray, sr: int = SR) -> dict:
    """Acoustic measurements used by the listening loop (no model): loudness, clipping, silences, pitch movement."""
    import librosa
    y = np.asarray(y, np.float32)
    dur = len(y) / sr
    peak = float(np.abs(y).max()) if len(y) else 0.0
    out = dict(duration=round(dur, 3), peak=round(peak, 3), clipped=round(float((np.abs(y) > 0.985).mean()), 5))
    try:
        import pyloudnorm as pyln
        out["lufs"] = round(float(pyln.Meter(sr).integrated_loudness(y.astype(np.float64))), 1)
    except Exception:
        out["lufs"] = None
    frame = int(sr * 0.02)
    n = max(1, len(y) // frame)
    rms = np.sqrt((y[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-9) + 1e-9)
    voiced = db > -38
    idx = np.where(voiced)[0]
    out["lead_silence"] = round(float(idx[0] * 0.02), 2) if len(idx) else dur
    out["tail_silence"] = round(float((n - 1 - idx[-1]) * 0.02), 2) if len(idx) else dur
    gap = best = 0
    if len(idx):
        for v in voiced[idx[0]:idx[-1] + 1]:
            gap = 0 if v else gap + 1
            best = max(best, gap)
    out["max_gap"] = round(best * 0.02, 2)
    try:
        f0 = librosa.yin(y, fmin=60, fmax=520, sr=sr, frame_length=1536, hop_length=480)
        m = voiced[:len(f0)] if len(voiced) >= len(f0) else np.pad(voiced, (0, len(f0) - len(voiced)))
        # yin hop is 20 ms, matching the rms frames above
        v = f0[m[:len(f0)]]
        v = v[(v > 62) & (v < 515)]
        if len(v) > 5:
            st = 12 * np.log2(v / np.median(v))
            out.update(f0_median=round(float(np.median(v)), 1), pitch_std=round(float(np.std(st)), 2), pitch_range=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2))
    except Exception:
        pass
    try:
        import parselmouth
        from parselmouth.praat import call
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
        out["hnr"] = round(float(call(snd.to_harmonicity_cc(), "Get mean", 0, 0)), 1)
    except Exception:
        pass
    out["dynamics_db"] = round(float(np.percentile(db[voiced], 90) - np.percentile(db[voiced], 10)), 1) if voiced.sum() > 5 else 0.0
    return out


def waveform_png(y: np.ndarray, path, w: int = 640, h: int = 200, color=(150, 120, 255)):
    """Waveform thumbnail so audio shows up in the gallery like any other asset."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (w, h), (16, 16, 28))
    d = ImageDraw.Draw(img)
    if len(y):
        step = max(1, len(y) // w)
        for x in range(w):
            seg = y[x * step:(x + 1) * step]
            if len(seg):
                a = float(np.abs(seg).max())
                hh = max(1, int(a * (h * 0.46) * 1.3))
                d.line([(x, h // 2 - hh), (x, h // 2 + hh)], fill=color)
    d.line([(0, h // 2), (w, h // 2)], fill=(60, 58, 90))
    img.save(path)
