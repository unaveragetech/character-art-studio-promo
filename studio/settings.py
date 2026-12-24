"""Global user settings: set-and-forget defaults persisted in library/settings.json.

The same file already holds the selected model ({"model": ...}, written by studio.models),
so saves here merge into it and preserve every key they do not own.

Auto-fix defaults: after every generation, small faces are re-rendered at full resolution
(facefix, no vision model needed) and hands are re-rendered when a vision model can locate
them (refine). Per-call spec values override these defaults; an absent/None spec value
means "use the setting". 1-step distilled models (max_steps == 1, e.g. SDXS) cannot do a
partial-strength img2img re-render -- one step at strength < 1 is half a denoise and smears
the region -- so auto-fix is skipped on them even when explicitly requested, with the reason
recorded in the result notes instead of silently obeying.
"""

import json
from pathlib import Path

from .config import LIB

SETTINGS_PATH = LIB / "settings.json"

DEFAULTS = {
    "auto_fix_faces": True,    # re-render small faces after generating
    "face_strength": 0.5,      # 0.3-0.8: low keeps the original face, high redraws it
    "max_faces": 4,
    "auto_fix_hands": True,    # re-render hands (needs a vision model to locate them)
    "hand_strength": 0.5,      # refine region strength; >=0.75 hallucinates, see refine.py
    "max_hands": 4,
}

_RANGES = {"face_strength": (0.3, 0.8), "hand_strength": (0.3, 0.62), "max_faces": (1, 8), "max_hands": (1, 8)}
_BOOLS = ("auto_fix_faces", "auto_fix_hands")


def _clamp(key, value):
    lo, hi = _RANGES[key]
    value = max(lo, min(hi, value))
    return int(value) if key.startswith("max_") else round(float(value), 3)


def validate(updates: dict) -> dict:
    """Clean an update dict: unknown keys and wrong types raise, numbers clamp to range."""
    out = {}
    for key, value in (updates or {}).items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown setting '{key}'. Known: {sorted(DEFAULTS)}")
        if key in _BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            out[key] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
            out[key] = _clamp(key, value)
    return out


def _read_raw(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_settings(path: Path | None = None) -> dict:
    """Effective settings: defaults overlaid with whatever valid values are stored."""
    raw = _read_raw(path or SETTINGS_PATH)
    out = dict(DEFAULTS)
    for key in DEFAULTS:
        if key not in raw:
            continue
        try:
            out.update(validate({key: raw[key]}))
        except ValueError:
            pass    # a hand-edited bad value falls back to the default, never crashes a job
    return out


def update_settings(updates: dict, path: Path | None = None) -> dict:
    """Persist provided keys only, preserving 'model' and any other keys in the file."""
    path = Path(path or SETTINGS_PATH)
    clean = validate(updates)
    raw = _read_raw(path)
    raw.update(clean)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, indent=1), encoding="utf-8")
    return load_settings(path)


def _resolve_one(spec: dict, cfg: dict, spec_keys: tuple, setting_key: str, strength_key: str, max_key: str,
                 one_step: bool) -> dict:
    explicit = next((spec[k] for k in spec_keys if spec.get(k) is not None), None)
    enabled = bool(explicit) if explicit is not None else bool(cfg[setting_key])
    source = "call" if explicit is not None else "settings"
    strength = spec.get(strength_key)
    strength = _clamp(strength_key, float(strength)) if strength is not None else cfg[strength_key]
    maximum = spec.get(max_key)
    maximum = _clamp(max_key, int(maximum)) if maximum is not None else cfg[max_key]
    skip = None
    if enabled and one_step:
        enabled, skip = False, ("auto-fix skipped: the active model is 1-step distilled, so a partial-strength "
                               "re-render would smear the region instead of fixing it")
    return {"enabled": enabled, "source": source, "strength": strength, "max": maximum, "skip_reason": skip}


def resolve_auto_fix(spec: dict | None, cfg: dict | None = None, model: dict | None = None) -> dict:
    """Precedence: explicit per-call value > global setting > built-in default. The 1-step
    guard overrides everything, including an explicit per-call True."""
    spec = spec or {}
    cfg = {**DEFAULTS, **(cfg or {})}
    one_step = bool(model) and int(model.get("max_steps") or 0) == 1
    return {
        "faces": _resolve_one(spec, cfg, ("face_detail", "auto_fix_faces"), "auto_fix_faces",
                              "face_strength", "max_faces", one_step),
        "hands": _resolve_one(spec, cfg, ("repair_hands", "auto_fix_hands"), "auto_fix_hands",
                              "hand_strength", "max_hands", one_step),
        "one_step_model": one_step,
    }
