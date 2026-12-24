"""Set-and-forget auto-fix: after a generation, rework bad faces and hands automatically.

Faces use facefix (YuNet detection, no vision model). Hands use the refine quality loop,
which needs a vision model to locate hands -- without one the hand pass is skipped with a
note, never a failure. Resolution of what runs lives in studio.settings.resolve_auto_fix:
explicit per-call values beat the global settings, and 1-step models are always skipped.
Every outcome lands in the returned report so callers can store it in asset params.
"""

import logging

from . import facefix, settings as user_settings
from .engine import Cancelled
from .refine import refine_image

log = logging.getLogger("studio.autofix")


def apply_auto_fix(engine, inspector, img, prompt: str, spec: dict | None = None, seed: int = 0,
                   progress=lambda m: None, cancelled=lambda: False, params: dict | None = None) -> tuple:
    """-> (image, report). Never raises for a failed pass; Cancelled still propagates."""
    plan = user_settings.resolve_auto_fix(spec, user_settings.load_settings(), getattr(engine, "model", None))
    report = {"faces": dict(plan["faces"]), "hands": dict(plan["hands"]), "notes": []}
    out = img

    faces = plan["faces"]
    if faces["skip_reason"]:
        report["notes"].append(faces["skip_reason"])
    if faces["enabled"]:
        try:
            progress("Auto-fix: face detail")
            out, found = facefix.fix_faces(engine, out, prompt, strength=faces["strength"], seed=int(seed or 0),
                                           max_faces=faces["max"], progress=progress, cancelled=cancelled)
            report["faces"]["found"] = len(found)
            if not found:
                report["notes"].append("auto-fix faces: no small faces found (large faces are left alone)")
        except Cancelled:
            raise
        except Exception as e:   # noqa: BLE001 - a failed pass must not lose the generation
            log.exception("auto-fix face pass failed")
            report["faces"]["error"] = str(e)
            report["notes"].append(f"auto-fix faces failed: {e}")

    hands = plan["hands"]
    if hands["skip_reason"] and hands["skip_reason"] not in report["notes"]:
        report["notes"].append(hands["skip_reason"])
    if hands["enabled"]:
        if inspector is None or not inspector.available():
            report["hands"]["skipped"] = "no vision model"
            report["notes"].append("auto-fix hands skipped: no vision model available to locate hands "
                                    "(start Ollama with a vision model to enable hand repair)")
        else:
            try:
                progress("Auto-fix: hands")
                out, rep = refine_image(engine, inspector, out, prompt,
                                        {"enabled": True, "regions": ["hand"], "strength": hands["strength"],
                                         "tries": 1, "max_regions": hands["max"], "verify": "metrics"},
                                        params or {}, seed=int(seed or 0), progress=progress, cancelled=cancelled)
                report["hands"]["fixed"] = rep.get("fixed", 0)
                report["hands"]["regions"] = len(rep.get("regions") or [])
                if not rep.get("regions"):
                    report["notes"].append("auto-fix hands: no hands found")
            except Cancelled:
                raise
            except Exception as e:   # noqa: BLE001
                log.exception("auto-fix hand pass failed")
                report["hands"]["error"] = str(e)
                report["notes"].append(f"auto-fix hands failed: {e}")
    return out, report
