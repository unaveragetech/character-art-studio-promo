"""Machine-readable description of every setting the UI exposes (ranges, choices, defaults).

The MCP server serves this from `list_options` and validates agent input against it, so an agent can discover
exactly what each slider/toggle/dropdown in the web UI accepts.
"""

from .engine import SCHEDULERS
from .motion import EFFECTS, MOTIONS
from .stitch import ARCS

CLIP_SKIPS = [1, 2, 3]
SEED_MODES = ["random", "fixed", "increment"]
SIZES = {"Square": [512, 512], "Portrait": [448, 576], "Tall": [384, 640], "Landscape": [576, 448], "Wide": [640, 384], "Cinema": [768, 320]}
SHEET_LAYOUTS = ["grid", "filmstrip", "column", "comic", "sprite"]
ASPECTS = ["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9"]


def _n(lo, hi, step=1, default=None, label=""):
    return {"type": "number", "min": lo, "max": hi, "step": step, "default": default, "ui": label}


def _c(choices, default=None, label=""):
    return {"type": "choice", "choices": list(choices), "default": default, "ui": label}


def _b(default=False, label=""):
    return {"type": "bool", "default": default, "ui": label}


CREATE_SPEC = {
    "prompt": {"type": "text", "ui": "Prompt"},
    "styles": {"type": "list", "ui": "Styles & modifiers (list of {id, weight 0.4-1.8}; ids from list_options)"},
    "negative": {"type": "text", "ui": "Negative prompt (only used when guidance > 1)"},
    "width": _n(256, 768, 64, 512, "Size › Width"),
    "height": _n(256, 768, 64, 512, "Size › Height"),
    "steps": _n(1, 8, 1, 2, "Sampling › Steps"),
    "guidance": _n(0, 3, 0.1, 0, "Sampling › Guidance (CFG)"),
    "scheduler": _c(SCHEDULERS, "euler_a", "Sampling › Sampler"),
    "clip_skip": _c(CLIP_SKIPS, 1, "Sampling › Text encoder depth"),
    "seed_mode": _c(SEED_MODES, "random", "Seed › mode"),
    "seed": _n(0, 2**31 - 1, 1, None, "Seed"),
    "count": _n(1, 64, 1, 1, "Batch › Images"),
    "matrix": _b(False, "Batch › Prompt matrix"),
    "init_asset_id": {"type": "asset_id", "ui": "Image to image › source image"},
    "strength": _n(0.1, 1.0, 0.05, 0.65, "Image to image › Denoise strength"),
    "hires": {"type": "object", "ui": "Size › Hires fix", "fields": {"enabled": _b(False), "scale": _n(1.25, 2, 0.25, 1.5), "strength": _n(0.2, 0.8, 0.05, 0.45)}},
}

QUALITY_SPEC = {
    "enabled": _b(False, "Inspect & repair after generating"),
    "regions": {"type": "multi", "choices": ["face", "hand", "foot"], "default": ["face", "hand"], "ui": "Regions to repair"},
    "strength": _n(0.3, 0.62, 0.02, 0.5, "Repair intensity"),
    "leash": _n(3, 10, 0.5, 6.5, "Change limit"),
    "tries": _n(1, 4, 1, 3, "Renders per region"),
    "verify": _c(["metrics", "vision"], "metrics", "Verification (Fast / Careful)"),
    "best_of": _n(1, 4, 1, 1, "Best of N (whole image)"),
    "max_regions": _n(1, 12, 1, 6, "Maximum regions"),
    "criteria": {"type": "object", "ui": "Acceptance criteria: {hand|face|foot: [rule]}; rule = {type:count, what, min, max} or {type:yesno, question, expect}"},
    "scope": _c(["failing", "all"], "failing", "Only fix failing / Polish all"),
    "attempts": _n(1, 6, 1, 3, "Attempts per failing region"),
    "time_budget": _n(60, 600, 30, 240, "Time budget per image (s)"),
}

CRITERIA_PRESETS = {
    "hand": {
        "Exactly 5 fingers": {"type": "count", "what": "fingers", "min": 5, "max": 5},
        "4-5 fingers (allows a hidden one)": {"type": "count", "what": "fingers", "min": 4, "max": 5},
        "No merged, doubled or extra fingers": {"type": "yesno", "question": "Does this hand have any fingers that are merged together, doubled, or extra?", "expect": False},
        "Looks natural, not melted": {"type": "yesno", "question": "Does this hand look natural and anatomically plausible?", "expect": True},
    },
    "face": {
        "Two eyes": {"type": "count", "what": "eyes", "min": 2, "max": 2},
        "Eyes match each other": {"type": "yesno", "question": "Are both eyes the same size, at the same height, and looking the same direction?", "expect": True},
        "Nose and mouth clearly formed": {"type": "yesno", "question": "Are the nose and mouth clearly formed and undistorted?", "expect": True},
    },
    "foot": {
        "5 toes": {"type": "count", "what": "toes", "min": 5, "max": 5},
        "Looks natural": {"type": "yesno", "question": "Does this foot look natural and anatomically plausible?", "expect": True},
    },
}

ADJUST_SPEC = {
    "exposure": _n(-2, 2, 0.05, 0, "Exposure"), "brightness": _n(-1, 1, 0.02, 0, "Brightness"), "contrast": _n(-1, 1, 0.02, 0, "Contrast"),
    "highlights": _n(-1, 1, 0.02, 0, "Highlights"), "shadows": _n(-1, 1, 0.02, 0, "Shadows"), "saturation": _n(-1, 1, 0.02, 0, "Saturation"),
    "hue": _n(-180, 180, 2, 0, "Hue shift"), "temperature": _n(-1, 1, 0.02, 0, "Temperature"), "tint": _n(-1, 1, 0.02, 0, "Tint"),
    "clarity": _n(-1, 1, 0.02, 0, "Clarity"), "sharpen": _n(0, 1, 0.02, 0, "Sharpen"), "vignette": _n(0, 1, 0.02, 0, "Vignette"), "grain": _n(0, 1, 0.02, 0, "Film grain"),
}

TRANSFORM_SPEC = {
    "rotate": {"type": "number", "ui": "Rotate (degrees clockwise; 90/180/270 are lossless)", "min": -360, "max": 360},
    "flip_h": _b(False, "Flip horizontal"), "flip_v": _b(False, "Flip vertical"),
    "crop_aspect": _c(ASPECTS, None, "Crop to aspect"),
    "crop_box": {"type": "box", "ui": "Crop to box [x1,y1,x2,y2] as 0-1 fractions"},
    "resize_w": _n(64, 4096, 1, None, "Resize width (keeps aspect)"),
}

EDIT_SPEC = {
    "paint": {"prompt": "text", "creativity": _n(0.4, 1, 0.05, 0.9, "Creativity"), "context": _n(0.15, 0.8, 0.05, 0.4, "Context"),
              "count": _n(1, 4, 1, 1, "Variants"), "keep_style": _b(True, "Keep the original style"), "seamless": _b(True, "Blend seamlessly"),
              "box|boxes|mask": "area to change"},
    "sticker": {"prompt": "text (what to add)", "sticker_asset_id": "use an existing library image instead of generating one", "rotate": _n(-45, 45, 1, 0, "Rotate"),
                "scale": _n(0.4, 1.6, 0.05, 1.0, "Size"), "flip": _b(False, "Flip"), "anchor": _c(["center", "bottom"], "center", "Sits on"),
                "shadow": _n(0, 0.8, 0.05, 0.35, "Shadow"), "harmonize": _n(0, 0.5, 0.05, 0.3, "Blend into the scene"), "match": _n(0, 1, 0.05, 0.35, "Match colors"),
                "count": _n(1, 4, 1, 1, "Variants"), "box|boxes|mask": "area where it goes"},
    "extend": {"left": _n(0, 768, 64, 0), "right": _n(0, 768, 64, 0), "top": _n(0, 768, 64, 0), "bottom": _n(0, 768, 64, 0), "to_aspect": _c(ASPECTS, None, "aspect chips"),
               "prompt": "text"},
    "upscale": {"scale": _c([1.5, 2, 3, 4], 2, "Scale"), "detail": _n(0.2, 0.6, 0.05, 0.4, "Detail strength"), "sharpen": _n(0, 1, 0.05, 0.2, "Sharpen")},
    "variations": {"count": _n(1, 12, 1, 4, "How many"), "strength": _n(0.2, 0.8, 0.05, 0.5, "Strength (centre)"), "spread": _n(0, 0.4, 0.05, 0.2, "Spread")},
}

STORY_SETTINGS_SPEC = {
    "width": _n(256, 768, 64, 576, "Look & model › Frame size"), "height": _n(256, 768, 64, 448, "Look & model › Frame size"),
    "steps": _n(1, 8, 1, 4, "Look & model › Steps"), "scheduler": _c(SCHEDULERS, "euler_a", "Look & model › Sampler"),
    "clip_skip": _c(CLIP_SKIPS, 1, "clip skip"), "guidance": _n(0, 3, 0.1, 0, "Look & model › guidance (the model's default is applied when a storyboard is created)"),
    "styles": {"type": "list", "ui": "Look & model › styles [{id, weight}] (or style_ids on plan_storyboard)"},
    "quality": {"type": "object", "ui": "Quality loop (keyframes) — same fields as the Create quality loop", "fields": QUALITY_SPEC},
    "face_detail": _b(True, "Look & model › Face detail pass"), "face_strength": _n(0.3, 0.8, 0.05, 0.5, "Look & model › Face detail strength"),
    "continuity": _b(True, "Cast & continuity › Continuity engine"),
    "cast_strength": _n(0, 1, 0.05, 1.0, "Cast › Element strength"), "prev_strength": _n(0, 0.8, 0.05, 0.35, "Cast › Previous-shot carry-over"),
    "trans_ref": _n(0, 1, 0.05, 1.0, "Cast › Transition continuity"),
    "kf_mode": _c(["independent", "shared", "chained"], "chained", "Keyframes › Consistency"),
    "kf_strength": _n(0.3, 0.95, 0.05, 0.65, "Keyframes › Chain strength"), "chain_ref": _c(["first", "prev"], "prev", "Keyframes › Reference"),
    "seed_mode": _c(["random", "fixed"], "random", "Keyframes › Random / Fixed seed"), "seed": _n(0, 2**31 - 1, 1, None, "Keyframes › seed"),
    "trans_frames": _n(0, 24, 1, 8, "Transitions › Frames between shots"), "trans_method": _c(["flow", "morph", "blend", "fade", "effect"], "flow", "Transitions › Method"),
    "trans_effect": _c(EFFECTS, "fade", "Transitions › Effect"), "trans_strength": _n(0.15, 0.8, 0.05, 0.35, "Transitions › Refine strength (flow, blend)"),
    "trans_video": _b(True, "Transitions › Temporal repaint (video model)"), "trans_video_strength": _n(0.15, 0.7, 0.05, 0.35, "Transitions › Video repaint strength"),
    "trans_morph_strength": _n(0.5, 0.9, 0.05, 0.75, "Transitions › Morph strength (unrelated shots)"),
    "alive_strength": _n(0.3, 0.9, 0.05, 0.65, "Output › Living shots strength"), "alive_prompt": "text (Output › Living shots motion words)",
    "ease": _c(["in_out", "linear", "in", "out"], "in_out", "Transitions › Easing"),
    "fps": _n(4, 30, 1, 12, "Output › FPS"), "hold_ms": _n(100, 3000, 100, 700, "Output › Hold"), "loop": _c(["loop", "once", "pingpong"], "loop", "Output › Playback"),
    "motion": _c(MOTIONS, "alternate", "Output › Camera motion on holds"), "motion_amount": _n(0.04, 0.3, 0.02, 0.08, "Output › Motion amount"),
    "smooth": _c([1, 2, 3, 4], 2, "Output › Smooth with optical flow"), "export_scale": _n(1, 3, 0.5, 2, "Output › HD export (super-resolution)"),
    "sheet_layout": _c(SHEET_LAYOUTS, "comic", "Output › Sheet layout"), "sheet_cols": _n(1, 8, 1, 3, "Output › Columns"),
    "sheet_cell": _n(192, 640, 32, 384, "Output › Cell"), "sheet_gutter": _n(0, 48, 1, 16, "gutter"), "sheet_border": _n(0, 10, 1, 0, "Output › Border"),
    "sheet_radius": _n(0, 32, 1, 0, "Output › Radius"),
}

SHOT_FIELDS = {"caption": "text", "prompt": "text (supports @CastName)", "cast": "list of cast names present in the shot", "motion": _c(MOTIONS, None, "per-shot camera motion")}
PAIR_OVERRIDE_FIELDS = {"method": _c(["flow", "morph", "blend", "effect"], None, "per-pair style"), "frames": _n(0, 24, 1, None, "0 = hard cut"), "effect": _c(EFFECTS, None, "effect")}

COMPOSE_SPEC = {
    "layout": _c(SHEET_LAYOUTS + [], "grid", "Layout"), "cols": _n(1, 12, 1, 4, "Columns"), "cell": _n(128, 768, 32, 384, "Cell size"),
    "gutter": _n(0, 48, 1, 16, "Gutter"), "border": _n(0, 12, 1, 0, "Border"), "radius": _n(0, 40, 1, 0, "Corner radius"),
    "captions": _b(False, "Prompt captions"), "bg": {"type": "color", "default": "#0e0e14"}, "title": "text", "fps": _n(1, 30, 1, 8, "GIF frames per second"),
}


def check(spec: dict, values: dict, where: str = "settings") -> dict:
    """Validate a dict against a spec: unknown keys and bad choices raise ValueError listing the valid options;
    numbers are clamped into range."""
    out = {}
    for k, v in values.items():
        if k not in spec:
            raise ValueError(f"unknown {where} key '{k}'. Valid keys: {sorted(spec)}")
        s = spec[k]
        if isinstance(s, dict) and s.get("type") == "choice" and v is not None and v not in s["choices"]:
            raise ValueError(f"{where} '{k}' must be one of {s['choices']} (got {v!r})")
        if isinstance(s, dict) and s.get("type") == "number" and isinstance(v, (int, float)) and "min" in s:
            v = max(s["min"], min(s["max"], v))
        out[k] = v
    return out
