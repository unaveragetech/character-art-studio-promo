"""Quality loop: vision-guided localisation, region re-rendering and verification.

What was measured to be reliable (and what was not) with the local 4B VLM:
  * grounding of faces / hands / feet            -> accurate, used for localisation
  * absolute 0-10 quality scores                 -> poorly calibrated, NOT used
  * pairwise A/B with both orders asked          -> position-biased alone, but correct when both
                                                    orders agree; disagreement = abstain
  * region re-render at strength ~0.5            -> fixes mushy faces / fused fingers
  * region re-render at strength >= 0.75         -> hallucinates (extra hands, ghosts)
So repairs are gated by deterministic structure-preservation metrics, with the VLM as an optional veto.
"""

import base64
import io
import json
import time

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .config import OLLAMA_URL as OLLAMA

REGION_SCHEMA = {
    "type": "object",
    "properties": {"regions": {"type": "array", "items": {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": ["face", "hand", "foot", "person"]},
                       "box": {"type": "array", "items": {"type": "integer"}}},
        "required": ["kind", "box"]}}},
    "required": ["regions"],
}
PAIR_SCHEMA = {"type": "object", "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]}},
               "required": ["winner"]}

DEFAULTS = {
    "enabled": False,
    "regions": ["face", "hand"],       # which kinds to repair
    "strength": 0.5,                   # base img2img strength for region re-render
    "tries": 3,                        # renders per region (different strengths / seeds)
    "max_regions": 6,
    "verify": "metrics",               # metrics | vision
    "leash": 6.5,                      # max low-frequency drift allowed (lower = more conservative)
    "edge_min": 0.85,                  # min edge-structure correlation with the original
    "best_of": 1,                      # whole-image candidates compared by the vision model
    "criteria": {},                    # {kind: [rule]} user-defined acceptance rules, see Rule below
    "scope": "failing",                # failing = only touch regions that fail their rules | all = polish everything
    "attempts": 3,                     # candidates checked against the rules per failing region
    "time_budget": 240,                # seconds of vision checking allowed per image
}

# A rule is {"type": "count", "what": "fingers", "min": 5, "max": 5, "enabled": True}
#         or {"type": "yesno", "question": "...", "expect": False, "enabled": True}


def merge_opts(o: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update(o or {})
    return out


def _b64(im: Image.Image, max_side: int) -> str:
    im = im.convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


class Inspector:
    """Thin client for a vision-capable model served by a local Ollama."""

    def __init__(self):
        self.model = None
        self._caps: dict[str, bool] = {}

    def _vision(self, name: str) -> bool:
        if name not in self._caps:
            try:
                r = requests.post(f"{OLLAMA}/api/show", json={"model": name}, timeout=5).json()
                self._caps[name] = "vision" in (r.get("capabilities") or [])
            except Exception:
                self._caps[name] = False
        return self._caps[name]

    def models(self) -> list[str]:
        try:
            names = [m["name"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=3).json().get("models", [])]
        except Exception:
            return []
        vis = [n for n in names if self._vision(n)]
        vis.sort(key=lambda n: (0 if "qwen3-vl" in n else 1 if "vl" in n else 2, n))
        return vis

    def available(self) -> bool:
        return bool(self.models())

    def choose(self) -> str | None:
        if self.model:
            return self.model
        m = self.models()
        self.model = m[0] if m else None
        return self.model

    def _chat(self, content: str, images: list[str], schema: dict, budget=3000) -> dict | None:
        model = self.choose()
        if not model:
            return None
        for attempt, num in enumerate((budget, budget * 2)):
            try:
                r = requests.post(f"{OLLAMA}/api/chat", json=dict(
                    model=model, stream=False, format=schema, keep_alive="3m",
                    options=dict(temperature=0, num_predict=num),
                    messages=[{"role": "user", "content": content + (" Do not deliberate; answer immediately." if attempt else ""),
                               "images": images}]), timeout=300).json()
                return json.loads(r["message"]["content"])
            except Exception:
                continue            # thinking ate the budget or bad JSON: retry once with a larger one
        return None

    # --- single-shot answers (no retry: reasoning runaways must not blow the time budget)
    def _ask(self, content: str, img: Image.Image, schema: dict, budget=1800, side=384):
        model = self.choose()
        if not model:
            return None
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json=dict(
                model=model, stream=False, format=schema, keep_alive="3m",
                options=dict(temperature=0, num_predict=budget),
                messages=[{"role": "user", "content": content, "images": [_b64(img, side)]}]), timeout=180).json()
            return json.loads(r["message"]["content"])
        except Exception:
            return None

    def vote(self, crop: Image.Image, content: str, schema: dict, key: str, deadline: float | None = None):
        """Ask over normal / mirrored / zoomed views until two answers agree.
        -> (value | None, votes). None = no agreement (unsure), never a guess."""
        w, h = crop.size
        zoom = crop.crop((int(w * .1), int(h * .1), int(w * .9), int(h * .9))).resize((w, h), Image.LANCZOS)
        votes = []
        for view in (crop, ImageOps.mirror(crop), zoom):
            if deadline and time.time() > deadline:
                break
            out = self._ask(content, view, schema)
            v = None if out is None else out.get(key)
            votes.append(v)
            valid = [x for x in votes if x is not None]
            for cand in set(valid):
                if valid.count(cand) >= 2:
                    return cand, votes
        return None, votes

    # --- localisation
    def ground(self, img: Image.Image, kinds=("face", "hand", "foot")) -> list[dict] | None:
        what = " and ".join(f"every visible human {k}" for k in kinds)
        out = self._chat(
            f"Detect {what} in this image. Return tight bounding boxes [x1,y1,x2,y2] as integers on a 0-1000 scale "
            "relative to the image width and height (origin top-left). Think briefly.",
            [_b64(img, 768)], REGION_SCHEMA)
        if out is None:
            return None
        W, H = img.size
        res = []
        for r in out.get("regions", []):
            b = r.get("box") or []
            if len(b) == 4 and r.get("kind") in kinds:
                x1, y1, x2, y2 = (b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000)
                if x2 > x1 and y2 > y1:
                    res.append({"kind": r["kind"], "box": [max(0, x1), max(0, y1), min(W, x2), min(H, y2)]})
        return res

    # --- comparison
    def _pair(self, a: Image.Image, b: Image.Image, what: str, side: int) -> str | None:
        q = (f"Image A and Image B are two versions of the same {what}. Which one is the more natural, sharp and anatomically "
             "correct (right finger counts, symmetric faces, no melted, doubled, ghosted or smeared parts, no odd colour patches) "
             "and matches the description best? Answer with JSON winner A, B or tie. Think briefly.")
        out = self._chat(q, [_b64(a, side), _b64(b, side)], PAIR_SCHEMA)
        return (out or {}).get("winner")

    def compare(self, x: Image.Image, y: Image.Image, what: str, side=384, prompt: str = "") -> str:
        """'x' / 'y' only when BOTH orderings agree, otherwise 'abstain' (the model is position-biased)."""
        w = what + (f" (intended: {prompt})" if prompt else "")
        r1 = self._pair(x, y, w, side)
        r2 = self._pair(y, x, w, side)
        if r1 == "A" and r2 == "B":
            return "x"
        if r1 == "B" and r2 == "A":
            return "y"
        return "abstain"


# ---------------------------------------------------------------------------
# CV helpers
# ---------------------------------------------------------------------------

_HAAR = None


def haar_faces(img: Image.Image) -> list[dict]:
    global _HAAR
    if _HAAR is None:
        if not hasattr(cv2, "CascadeClassifier"):   # opencv-python 5.x removed it; no detector beats a 500
            _HAAR = False
        else:
            _HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if _HAAR.empty():
                _HAAR = False
    if not _HAAR:
        return []
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    found = _HAAR.detectMultiScale(g, scaleFactor=1.1, minNeighbors=6, minSize=(24, 24))
    return [{"kind": "face", "box": [float(x), float(y), float(x + w), float(y + h)]} for x, y, w, h in found]


def _gray(a): return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)


def structure_metrics(orig: Image.Image, new: Image.Image) -> dict:
    """Calibrated on 5 hand/face crops: faithful repairs gave drift 5-6, edge corr .84-.90; hallucinated
    ones gave drift 8-16, edge corr .67-.75."""
    a = np.asarray(orig.convert("RGB").resize((256, 256), Image.LANCZOS)).astype(np.float32)
    b = np.asarray(new.convert("RGB").resize((256, 256), Image.LANCZOS)).astype(np.float32)
    x = cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA)
    y = cv2.resize(b, (24, 24), interpolation=cv2.INTER_AREA)
    drift = float(np.abs(x - y).mean())

    def edges(v):
        g = cv2.GaussianBlur(_gray(v), (0, 0), 2)
        e = cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2
        return np.sqrt(cv2.resize(e, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
    ea, eb = edges(a), edges(b)
    corr = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 1e-6 and eb.std() > 1e-6 else 1.0
    shift = float(np.abs(a.reshape(-1, 3).mean(0) - b.reshape(-1, 3).mean(0)).max())
    return {"drift": round(drift, 2), "edge": round(corr, 3), "color": round(shift, 2)}


def _match_color(src: Image.Image, ref: Image.Image) -> Image.Image:
    a = np.asarray(src.convert("RGB"), dtype=np.float32)
    b = np.asarray(ref.convert("RGB"), dtype=np.float32)
    out = (a - a.mean((0, 1))) / (a.std((0, 1)) + 1e-5) * b.std((0, 1)) + b.mean((0, 1))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _square(box, W, H, pad, floor=96):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(min(max(max(x2 - x1, y2 - y1) * (1 + 2 * pad), floor), min(W, H)))
    l = int(min(max(cx - side / 2, 0), W - side))
    t = int(min(max(cy - side / 2, 0), H - side))
    return l, t, l + side, t + side


def _feather_mask(size: int) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    k = size * 0.14
    ImageDraw.Draw(m).rectangle([k, k, size - k, size - k], fill=255)
    return m.filter(ImageFilter.GaussianBlur(size * 0.09))


PAD = {"face": 0.6, "hand": 0.5, "foot": 0.5}
# Faces drift in identity much sooner than hands do, so they get a gentler re-render.
STRENGTH_SCALE = {"face": 0.72, "hand": 1.0, "foot": 1.0}
KIND_PROMPT = {
    "face": "(detailed face:1.3), symmetrical eyes, natural skin, sharp focus",
    "hand": "(detailed hand:1.3), natural anatomy, five fingers, sharp focus",
    "foot": "(detailed foot:1.2), natural anatomy, sharp focus",
}


def _render_region(engine, img, sq, prompt, kind, strength, seed, params):
    crop = img.crop(sq)
    up = crop.resize((512, 512), Image.LANCZOS)
    out = engine.generate(dict(
        prompt=f"{KIND_PROMPT[kind]}, {prompt}", width=512, height=512, steps=4, seed=seed, init=up, strength=strength,
        scheduler=params.get("scheduler", "euler_a"), clip_skip=params.get("clip_skip", 1)))
    out = _match_color(out, up).resize(crop.size, Image.LANCZOS)
    res = img.copy()
    res.paste(out, sq[:2], _feather_mask(crop.size[0]))
    return res


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def pick_best(inspector: Inspector, imgs: list[Image.Image], prompt: str, progress=lambda m: None):
    """Single-elimination: a challenger replaces the champion only if it wins under both orderings."""
    best, log = 0, []
    for i in range(1, len(imgs)):
        progress(f"Comparing candidate {i + 1}/{len(imgs)}")
        r = inspector.compare(imgs[best], imgs[i], "AI-generated image", side=640, prompt=prompt)
        log.append({"candidate": i, "result": {"x": "kept", "y": "replaced", "abstain": "abstain"}[r]})
        if r == "y":
            best = i
    return best, log


NOUN = {"face": "human face", "hand": "human hand", "foot": "human foot"}
COUNT_SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
YESNO_SCHEMA = {"type": "object", "properties": {"answer": {"type": "boolean"}}, "required": ["answer"]}


def rule_label(rule: dict) -> str:
    if rule["type"] == "count":
        lo, hi = rule.get("min", 0), rule.get("max", 0)
        return f"{rule['what']}: {lo}" if lo == hi else f"{rule['what']}: {lo}-{hi}"
    return f"{rule['question']} -> {'yes' if rule.get('expect', True) else 'no'}"


def evaluate_region(inspector: Inspector, crop: Image.Image, kind: str, rules: list[dict], deadline: float | None):
    """-> {"status": met | unmet | unsure, "rules": [{label, value, ok, votes}]}. A rule is only 'ok' when two
    independent views agree; disagreement or silence is 'unsure' and never counts as a pass."""
    results = []
    for rule in rules:
        noun = NOUN[kind]
        if rule["type"] == "count":
            q = (f"This is a close crop of one {noun} from an AI-generated image. Count the {rule['what']} you can clearly "
                 f"see (include a thumb among fingers). Answer with JSON {{count}}. Think briefly.")
            value, votes = inspector.vote(crop, q, COUNT_SCHEMA, "count", deadline)
            ok = None if value is None else rule.get("min", 0) <= value <= rule.get("max", 99)
        else:
            q = (f"This is a close crop of one {noun} from an AI-generated image. Question: {rule['question']} "
                 "Answer with JSON {answer} true or false. Think briefly.")
            value, votes = inspector.vote(crop, q, YESNO_SCHEMA, "answer", deadline)
            ok = None if value is None else (value == rule.get("expect", True))
        results.append({"label": rule_label(rule), "value": value, "ok": ok, "votes": votes})
    oks = [r["ok"] for r in results]
    status = "unmet" if False in oks else "met" if oks and all(o is True for o in oks) else "unsure"
    return {"status": status, "rules": results}


def refine_image(engine, inspector: Inspector, img: Image.Image, prompt: str, opts: dict, params: dict | None = None,
                 seed: int = 0, progress=lambda m: None, cancelled=lambda: False):
    """-> (image, report). Never returns something that failed the structure gate.

    With user-defined criteria for a region kind:
      scope=failing  regions that already satisfy every rule are left untouched
      candidates are accepted only when the rules are confirmed (two agreeing views); an unconfirmed
      candidate is used only if the original is known to fail, and the region is then reported 'unmet'."""
    o = merge_opts(opts)
    params = params or {}
    t0 = time.time()
    W, H = img.size
    wanted = tuple(o["regions"]) or ("face", "hand")
    rules_for = {k: [r for r in (o["criteria"].get(k) or []) if r.get("enabled", True)] for k in wanted}
    use_vlm = inspector.available()
    deadline = t0 + float(o["time_budget"])
    progress("Locating " + ", ".join(wanted))
    regions, detector = None, "vlm"
    if use_vlm:
        regions = inspector.ground(img, wanted)
    if regions is None:
        detector = "haar" if "face" in wanted else "none"
        regions = haar_faces(img) if "face" in wanted else []
    regions = [r for r in regions
               if 20 <= max(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]) <= 0.8 * min(W, H)]
    regions.sort(key=lambda r: (r["kind"] != "face", -(r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1])))
    regions = regions[: int(o["max_regions"])]

    report = {"detector": detector, "regions": [], "fixed": 0, "ok": 0, "unmet": 0, "verify": o["verify"],
              "scope": o["scope"] if any(rules_for.values()) else "all"}
    cur = img
    for n, r in enumerate(regions):
        if cancelled():
            break
        kind, box = r["kind"], r["box"]
        rules = rules_for.get(kind) or []
        sq = _square(box, W, H, PAD[kind])
        entry = {"kind": kind, "box": [round(v, 1) for v in box], "tried": []}
        report["regions"].append(entry)
        have_rules = bool(rules) and use_vlm

        base_eval = None
        if have_rules:
            progress(f"Checking {kind} {n + 1}/{len(regions)} against your criteria")
            base_eval = evaluate_region(inspector, cur.crop(sq), kind, rules, deadline)
            entry["baseline"] = base_eval
            if base_eval["status"] == "met" and o["scope"] == "failing":
                entry.update(status="ok", reason="already meets your criteria")
                report["ok"] += 1
                continue

        progress(f"Repairing {kind} {n + 1}/{len(regions)}")
        base_s = float(o["strength"]) * STRENGTH_SCALE[kind]
        ladder = [max(0.25, base_s - 0.1), max(0.25, base_s - 0.04), base_s, min(0.62, base_s + 0.06)]
        want = max(int(o["tries"]), int(o["attempts"]) if have_rules else 0)
        strengths = ladder[-want:] if want <= len(ladder) else ladder + [base_s] * (want - len(ladder))
        passing = []
        for k, st in enumerate(strengths):
            if cancelled():
                break
            cand = _render_region(engine, cur, sq, prompt, kind, st, seed + 101 * (n + 1) + k, params)
            m = structure_metrics(cur.crop(sq), cand.crop(sq))
            ok = m["drift"] <= o["leash"] and m["edge"] >= o["edge_min"]
            entry["tried"].append({"strength": round(st, 2), **m, "ok": ok})
            if ok:
                passing.append((st, cand))
        if not passing:
            entry.update(status="kept", reason="every attempt changed too much (rejected as hallucination risk)")
            if have_rules:
                report["unmet"] += 1 if (base_eval and base_eval["status"] == "unmet") else 0
            continue
        passing.sort(key=lambda sc: abs(sc[0] - base_s))     # closest to the requested strength first

        if have_rules:
            chosen, verdict, final_eval, checked, unsure_pick = None, "met", None, 0, None
            for st, cand in passing[: int(o["attempts"])]:
                if time.time() > deadline:
                    entry["reason"] = "time budget used up"
                    break
                progress(f"Checking repaired {kind} {n + 1}/{len(regions)} (attempt {checked + 1})")
                ev = evaluate_region(inspector, cand.crop(sq), kind, rules, deadline)
                checked += 1
                if ev["status"] == "met":
                    chosen, final_eval = (st, cand), ev
                    break
                if ev["status"] == "unsure" and unsure_pick is None:
                    unsure_pick, unsure_eval = (st, cand), ev
            entry["attempts"] = checked
            if chosen is None and unsure_pick is not None and base_eval and base_eval["status"] == "unmet":
                chosen, verdict, final_eval = unsure_pick, "unconfirmed", unsure_eval
            if chosen is None:
                entry.update(status="unmet", reason=entry.get("reason") or "no attempt satisfied your criteria; original kept")
                report["unmet"] += 1
            else:
                entry.update(status="fixed", strength=round(chosen[0], 2), verdict=verdict, final=final_eval)
                if verdict == "unconfirmed":
                    report["unmet"] += 1
                cur = chosen[1]
                report["fixed"] += 1
            continue

        choice, verdict = None, "metrics"
        if o["verify"] == "vision" and use_vlm:
            abstained = None
            for st, cand in passing[:2]:
                progress(f"Verifying {kind} {n + 1}/{len(regions)}")
                v = inspector.compare(cur.crop(sq), cand.crop(sq), f"close crop of a {kind}")
                if v == "y":
                    choice, verdict = (st, cand), "confirmed"
                    break
                if v == "abstain" and abstained is None:
                    abstained = (st, cand)
            if choice is None and abstained is not None:
                choice, verdict = abstained, "abstained"
            if choice is None:
                entry.update(status="kept", reason="vision model preferred the original")
        else:
            choice = passing[0]
        if choice is not None:
            entry.update(status="fixed", strength=round(choice[0], 2), verdict=verdict)
            cur = choice[1]
            report["fixed"] += 1
    report["ms"] = int((time.time() - t0) * 1000)
    return cur, report
