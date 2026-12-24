"""Global auto-fix settings: defaults, persistence, validation, resolution precedence, 1-step guard.

    python tests/test_settings.py

No model is loaded and nothing is downloaded; settings files live in a temp dir.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import models, settings


def main():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "settings.json"

        # defaults when the file does not exist yet
        cfg = settings.load_settings(path)
        assert cfg == settings.DEFAULTS, cfg
        assert cfg["auto_fix_faces"] is True and cfg["auto_fix_hands"] is True

        # update preserves the model key and unknown keys, changes only what was passed
        path.write_text(json.dumps({"model": "hyper-dreamshaper", "video_model": "lightning-4", "custom": 1}))
        out = settings.update_settings({"auto_fix_faces": False, "face_strength": 0.7}, path)
        assert out["auto_fix_faces"] is False and out["face_strength"] == 0.7
        assert out["auto_fix_hands"] is True, "unpassed keys keep their values"
        raw = json.loads(path.read_text())
        assert raw["model"] == "hyper-dreamshaper" and raw["video_model"] == "lightning-4" and raw["custom"] == 1

        # validation: unknown keys and wrong types raise; numbers clamp
        for bad in ({"nope": True}, {"auto_fix_faces": "yes"}, {"face_strength": "high"}, {"max_faces": True}):
            try:
                settings.update_settings(bad, path)
                raise AssertionError(f"{bad} should have raised")
            except ValueError:
                pass
        out = settings.update_settings({"face_strength": 5, "hand_strength": 0.01, "max_faces": 99, "max_hands": 0}, path)
        assert out["face_strength"] == 0.8 and out["hand_strength"] == 0.3
        assert out["max_faces"] == 8 and out["max_hands"] == 1

        # a hand-edited bad value in the file falls back to the default instead of crashing
        path.write_text(json.dumps({"model": "sdxs", "auto_fix_faces": "banana", "face_strength": 9}))
        cfg = settings.load_settings(path)
        assert cfg["auto_fix_faces"] is True and cfg["face_strength"] == 0.8

    hyper, sdxs = models.get("hyper-dreamshaper"), models.get("sdxs")

    # precedence: absent spec -> settings; explicit spec beats settings either way
    plan = settings.resolve_auto_fix({}, dict(settings.DEFAULTS), hyper)
    assert plan["faces"]["enabled"] and plan["faces"]["source"] == "settings"
    assert plan["hands"]["enabled"] and plan["faces"]["strength"] == 0.5
    off = {**settings.DEFAULTS, "auto_fix_faces": False, "auto_fix_hands": False, "face_strength": 0.65}
    plan = settings.resolve_auto_fix({}, off, hyper)
    assert not plan["faces"]["enabled"] and not plan["hands"]["enabled"]
    plan = settings.resolve_auto_fix({"face_detail": True, "repair_hands": True}, off, hyper)
    assert plan["faces"]["enabled"] and plan["faces"]["source"] == "call"
    assert plan["faces"]["strength"] == 0.65, "strength still comes from settings when not passed"
    plan = settings.resolve_auto_fix({"face_detail": False, "face_strength": 0.35, "auto_fix_hands": False},
                                     dict(settings.DEFAULTS), hyper)
    assert not plan["faces"]["enabled"] and plan["faces"]["strength"] == 0.35
    assert not plan["hands"]["enabled"], "recipe alias auto_fix_hands resolves too"

    # 1-step guard: skipped from settings AND when explicitly forced, with a reason
    for spec in ({}, {"face_detail": True, "repair_hands": True}):
        plan = settings.resolve_auto_fix(spec, dict(settings.DEFAULTS), sdxs)
        assert plan["one_step_model"]
        assert not plan["faces"]["enabled"] and not plan["hands"]["enabled"]
        assert "1-step" in plan["faces"]["skip_reason"]
    # no model loaded yet: not treated as 1-step
    assert settings.resolve_auto_fix({}, dict(settings.DEFAULTS), None)["faces"]["enabled"]

    print("test_settings: all assertions passed")


if __name__ == "__main__":
    main()
