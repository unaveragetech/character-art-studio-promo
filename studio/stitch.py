"""Stitch tooling: scene -> shot prompts, sheet compositing, GIF / MP4 export."""

import math
import random
import re
import subprocess
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import PLANNER_MODEL

# --------------------------------------------------------------------------
# Shot planning
# --------------------------------------------------------------------------

ARCS = {
    "cinematic": {
        "label": "Cinematic sequence",
        "shots": [
            ("Establishing", "extreme wide establishing shot, vast environment, subject small in frame"),
            ("Introduction", "wide shot, full body, subject centered, clear silhouette"),
            ("Medium", "medium shot, waist up, natural pose, soft depth of field"),
            ("Detail", "extreme close-up on a telling detail, macro, shallow focus"),
            ("Low angle", "low angle hero shot, looking up, dramatic sky"),
            ("Action", "dynamic action pose, motion blur, dutch angle, mid-movement"),
            ("Close-up", "intense close-up portrait, eyes in focus, emotional expression"),
            ("Climax", "dramatic wide shot, peak moment, strong rim light, particles in the air"),
            ("Aftermath", "quiet aftermath, back to camera, long shadows, still air"),
            ("Resolution", "final wide shot, silhouette against the horizon, peaceful"),
        ],
    },
    "turnaround": {
        "label": "Character turnaround & poses",
        "shots": [
            ("Front", "front view, full body, neutral standing pose, plain studio background"),
            ("Three-quarter", "three-quarter view, full body, plain studio background"),
            ("Profile", "side profile view, full body, plain studio background"),
            ("Back", "view from behind, full body, plain studio background"),
            ("Action pose", "dynamic action pose, full body, plain studio background"),
            ("Expression", "head and shoulders portrait, smiling, plain studio background"),
            ("Expression 2", "head and shoulders portrait, angry expression, plain studio background"),
            ("Sitting", "seated casual pose, full body, plain studio background"),
        ],
    },
    "time": {
        "label": "Passage of time (dawn to night)",
        "shots": [
            ("Pre-dawn", "pre-dawn blue hour, faint stars, cold light"),
            ("Sunrise", "sunrise, warm orange light spilling in, long shadows"),
            ("Morning", "bright clear morning, fresh crisp light"),
            ("Midday", "harsh midday sun, high contrast, short shadows"),
            ("Golden hour", "golden hour, glowing warm backlight, lens flare"),
            ("Dusk", "dusk, purple and magenta sky, first lights turning on"),
            ("Night", "deep night, moonlight, glowing lights, rich shadows"),
            ("Late night", "late night, mist, cold moonlit atmosphere"),
        ],
    },
    "seasons": {
        "label": "Four seasons",
        "shots": [
            ("Spring", "spring, blossoms, soft green growth, gentle rain light"),
            ("Summer", "summer, lush greens, deep blue sky, bright sunlight"),
            ("Autumn", "autumn, falling red and gold leaves, low warm light"),
            ("Winter", "winter, snow-covered, cold blue palette, breath mist"),
        ],
    },
    "comic": {
        "label": "Comic page beats",
        "shots": [
            ("Setup", "wide establishing panel, calm scene, setting the mood"),
            ("Inciting moment", "medium panel, subject notices something, surprised expression"),
            ("Reaction", "close-up panel, strong emotional reaction"),
            ("Action", "dynamic panel, dramatic perspective, speed lines"),
            ("Impact", "extreme close-up panel, impact moment, bold contrast"),
            ("Aftermath", "wide panel, quiet aftermath, subject reflecting"),
        ],
    },
    "journey": {
        "label": "Journey / quest",
        "shots": [
            ("Departure", "setting out at the start of a journey, doorway or gate, hopeful"),
            ("Open road", "wide landscape, small figure travelling through it"),
            ("Obstacle", "facing a daunting obstacle, tense atmosphere"),
            ("Discovery", "discovering something wondrous, awe, glowing light"),
            ("Trial", "dramatic confrontation, high stakes, strong contrast"),
            ("Return", "returning home changed, warm light, relieved mood"),
        ],
    },
}


def _framing(scene: str, n: int, arc: str) -> list[dict]:
    shots = ARCS.get(arc, ARCS["cinematic"])["shots"]
    if n >= len(shots):
        picks = [shots[i % len(shots)] for i in range(n)]
    else:
        idx = [round(i * (len(shots) - 1) / max(1, n - 1)) for i in range(n)] if n > 1 else [0]
        picks = [shots[i] for i in idx]
    return [{"caption": c, "prompt": p} for c, p in picks]


def heuristic_plan(scene: str, n: int, arc: str) -> dict:
    """Template plan: one recurring subject (the scene text) present in every shot."""
    return {
        "anchor": "",
        "cast": [{"name": "Subject", "kind": "character", "desc": scene.strip().rstrip(".")}],
        "shots": [dict(s, cast=["Subject"]) for s in _framing(scene, n, arc)],
        "source": "template",
    }


SYSTEM = (
    "You are a storyboard artist writing prompts for a CLIP-based text-to-image model. "
    "Prompts are comma-separated short visual phrases (under 25 words), no sentences. "
    "A story bible lists recurring CAST members with one fixed visual description each; "
    "shot prompts describe only framing, action and place and must NOT repeat the cast descriptions."
)


def _user_prompt(scene: str, n: int, arc_label: str) -> str:
    return (
        "Example\n"
        "Scene idea: a botanist and her little drone tending plants in a greenhouse on Mars\n"
        "Plan 2 sequential shots (Cinematic sequence).\n"
        "CAST:\n"
        "- Ilse | character | tall botanist, silver braid, white lab coat, orange gloves\n"
        "- Pip | prop | small round white drone with a single blue lens eye\n"
        "SETTING: domed glass greenhouse on Mars, rust-red light, rows of glowing plants\n"
        "1. Tending plants | hands pruning a glowing vine, drone hovering close | Ilse, Pip\n"
        "2. Dust storm | looking up through the glass dome at a rolling orange storm | Ilse\n\n"
        f"Scene idea: {scene}\n"
        f"Plan {n} sequential shots ({arc_label}). Use 1-3 cast members. Reply in exactly this format and nothing else:\n"
        "CAST:\n- <Name> | <character, prop or setting> | <fixed visual description, 8-15 words>\n"
        "SETTING: <the main location and light>\n"
        + "\n".join(f"{i}. <2-3 word caption> | <shot prompt> | <cast names present>" for i in range(1, n + 1))
    )


class LocalLLM:
    """Lazy local instruct model (CPU) used for shot planning and prompt assist."""

    def __init__(self, model_id=PLANNER_MODEL):
        self.model_id = model_id
        self.tok = self.model = None
        self.lock = threading.Lock()

    def available(self) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache
            return isinstance(try_to_load_from_cache(self.model_id, "config.json"), str)
        except Exception:
            return False

    def ensure(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.float32).eval()

    def unload(self):
        self.tok = self.model = None

    def chat(self, system: str, user: str, max_new_tokens=400, temperature=0.8) -> str:
        import torch
        with self.lock:
            self.ensure()
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            if not torch.is_tensor(ids):
                ids = ids["input_ids"]
            with torch.no_grad():
                out = self.model.generate(
                    ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                    temperature=max(temperature, 0.01), top_p=0.9, repetition_penalty=1.05,
                )
            return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


LLM = LocalLLM()


def parse_plan(text: str, n: int):
    """-> (setting, cast[{name,kind,desc}], shots[{caption,prompt,names}])"""
    setting, cast, shots = "", [], []
    for line in text.splitlines():
        m = re.match(r"\s*(?:SETTING|ANCHOR):\s*(.+)", line, re.I)
        if m:
            setting = m.group(1).strip().strip('"')
            continue
        m = re.match(r"\s*[-*]\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.+)", line)
        if m:
            kind = m.group(2).strip().lower()
            kind = kind if kind in ("character", "prop", "setting") else ("prop" if "prop" in kind or "object" in kind else "character")
            cast.append({"name": re.sub(r"[^\w .'-]", "", m.group(1)).strip(), "kind": kind, "desc": m.group(3).strip(" \"'")})
            continue
        m = re.match(r"\s*\d+[.)]\s*([^|]+?)\s*\|\s*([^|]+?)\s*(?:\|\s*(.*))?$", line)
        if m:
            names = [x.strip() for x in (m.group(3) or "").split(",") if x.strip()]
            shots.append({"caption": m.group(1).strip(" *_\"'<>"), "prompt": m.group(2).strip(" \"'<>"), "names": names})
    return setting, cast, shots[:n]


def _clean_phrase(t: str) -> str:
    """Turn a sentence into CLIP-friendly phrases."""
    t = re.sub(r"\b(she|he|they)\b\s+", "", t.strip(), flags=re.I)
    t = re.sub(r"[.;!]+\s*", ", ", t).strip(" ,")
    return t[:1].lower() + t[1:] if t else t


def _tidy_desc(line: str) -> str:
    """Drop 'hair:' / 'age -' labels and dangling fragments, keep the first 9 phrases."""
    parts = []
    for x in line.split(","):
        x = re.sub(r"^\s*\w+\s*[:\-–]\s+", "", x.strip()).strip(" -–:")
        if len(x) >= 3:
            parts.append(x)
    return ", ".join(parts[:9])


def refine_cast(scene: str, cast: list[dict]) -> list[dict]:
    """One narrow call per cast member: the small model writes far better single-subject looks than it
    does inside a big structured reply. Other members' names are stripped so descriptions never bleed."""
    names = [c["name"] for c in cast]
    for c in cast:
        others = [x for x in names if x != c["name"]]
        try:
            out = LLM.chat(
                "You write character design notes for an image model. Output ONLY one line of 8-14 "
                "comma-separated visual phrases: age, hair or fur, face, clothing, colours, distinctive "
                "markings or objects carried. No names, no actions, no story, no other characters.",
                f"Scene: {scene}\nDescribe only the appearance of: {c['name']} ({c['kind']}).",
                max_new_tokens=48, temperature=0.5)
        except Exception:
            continue
        line = out.strip().splitlines()[0] if out.strip() else ""
        line = re.sub(r"^[^:]{0,30}:\s*", "", line) if ":" in line[:30] else line
        for o in others + [c["name"]]:
            line = re.sub(rf"\b{re.escape(o)}\b'?s?", "", line, flags=re.I)
        line = re.sub(r"\s{2,}", " ", re.sub(r"\s*,\s*(,\s*)+", ", ", line)).strip(" ,.")
        line = _tidy_desc(line)             # short: the CLIP window is 75 tokens
        if len(line) > 12:
            c["desc"] = line
    return cast


def llm_plan(scene: str, n: int, arc: str) -> dict:
    label = ARCS.get(arc, ARCS["cinematic"])["label"]
    raw = LLM.chat(SYSTEM, _user_prompt(scene, n, label), max_new_tokens=140 + 60 * n)
    setting, cast, shots = parse_plan(raw, n)
    frames = _framing(scene, n, arc)
    # the small model sometimes parrots the few-shot example; drop anything not grounded in the scene
    low = scene.lower()
    cast = [c for c in cast if c["name"].lower() not in ("ilse", "pip") or c["name"].lower() in low]
    if "greenhouse" in setting.lower() and "greenhouse" not in low:
        setting = ""
    cast = refine_cast(scene, cast)
    if not cast:                                 # model ignored the format: one subject from the scene text
        base = heuristic_plan(scene, n, arc)
        cast = base["cast"]
        for s in shots:
            s["names"] = ["Subject"]
    known = {c["name"].lower(): c["name"] for c in cast}
    out = []
    for i in range(n):
        f = frames[i]
        if i < len(shots):
            beat = _clean_phrase(shots[i]["prompt"])
            names = [known[x.lower()] for x in shots[i]["names"] if x.lower() in known]
            text = f"{shots[i]['caption']} {shots[i]['prompt']}".lower()
            names += [c["name"] for c in cast if c["name"] not in names and re.search(rf"{re.escape(c['name'].lower())}", text)]
            names = names or [cast[0]["name"]]
            out.append({"caption": shots[i]["caption"] or f["caption"],
                        "prompt": f"{f['prompt']}, {beat}" if beat else f["prompt"], "cast": names})
        else:
            out.append(dict(f, cast=[cast[0]["name"]]))
    return {"anchor": setting, "cast": cast, "shots": out, "source": "llm", "raw": raw}


def assist_prompt(idea: str, mode: str) -> str:
    sys_msg = (
        "You write prompts for Stable Diffusion Turbo (CLIP text encoder, 75 tokens). "
        "Output ONLY the prompt: comma-separated visual phrases, no sentences, no quotes, under 45 words. "
        "Order by importance: subject, action, setting, lighting, composition, medium."
    )
    if mode == "variations":
        user = f"Write 4 distinct alternative prompts for this idea, one per line, no numbering:\n{idea}"
        return LLM.chat(sys_msg, user, max_new_tokens=260, temperature=0.95)
    user = f"Expand this idea into one richly detailed prompt:\n{idea}"
    return LLM.chat(sys_msg, user, max_new_tokens=110, temperature=0.7)


# --------------------------------------------------------------------------
# Compositing
# --------------------------------------------------------------------------

def _font(size: int):
    for name in ("segoeuib.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _hex(c: str, default=(14, 14, 20)):
    try:
        c = c.lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def _cover(img: Image.Image, w: int, h: int) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), (w, h), Image.LANCZOS)


def _round(img: Image.Image, r: int) -> Image.Image:
    if r <= 0:
        return img
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.size[0] - 1, img.size[1] - 1), r, fill=255)
    out = img.convert("RGBA")
    out.putalpha(mask)
    return out


def compose_sheet(images, captions=None, layout="grid", cols=3, cell=384, gutter=16,
                  bg="#0e0e14", border=0, radius=0, caption_band=True, title=None) -> Image.Image:
    n = len(images)
    captions = captions or [None] * n
    bgc = _hex(bg)
    ch = max(18, cell // 14)
    font = _font(ch)
    show_cap = caption_band and any(captions)
    band = int(ch * 1.9) if show_cap else 0
    sprite = layout == "sprite"
    if sprite:
        gutter, band, show_cap = 0, 0, False

    if layout in ("filmstrip", "column"):
        cols = n if layout == "filmstrip" else 1
    cols = max(1, min(cols, n))

    if layout == "comic":
        pattern, rows = [2, 3, 2, 1, 3, 2], []
        i, k = 0, 0
        while i < n:
            r = min(pattern[k % len(pattern)], n - i)
            rows.append(list(range(i, i + r)))
            i += r
            k += 1
        row_w = 3 * cell + 2 * gutter
        row_h = int(cell * 0.85)
        total_w = row_w + 2 * gutter
        total_h = gutter + sum(row_h + band + gutter for _ in rows) + (60 if title else 0)
        sheet = Image.new("RGB", (total_w, total_h), (250, 248, 242) if bg == "comic" else bgc)
        d = ImageDraw.Draw(sheet)
        y = gutter + (60 if title else 0)
        if title:
            d.text((gutter, gutter // 2), title, font=_font(34), fill=(240, 240, 250))
        for row in rows:
            k = len(row)
            pw = (row_w - gutter * (k - 1)) // k
            x = gutter
            for idx in row:
                tile = _cover(images[idx], pw, row_h)
                if border:
                    tile = ImageOps.expand(tile, border=border, fill=(10, 10, 14))
                t = _round(tile, radius)
                sheet.paste(t, (x, y), t if t.mode == "RGBA" else None)
                if show_cap and captions[idx]:
                    d.text((x + 6, y + row_h + (border * 2) + 4), captions[idx], font=font, fill=(235, 235, 245))
                x += pw + gutter
            y += row_h + band + gutter
        return sheet

    rows = math.ceil(n / cols)
    cw = cell + border * 2
    cell_h = int(cell * (images[0].height / images[0].width)) if n else cell
    chh = cell_h + border * 2
    top = 64 if title else 0
    W = gutter + cols * (cw + gutter) if not sprite else cols * cw
    H = top + (gutter + rows * (chh + band + gutter) if not sprite else rows * chh)
    sheet = Image.new("RGB", (W, H), bgc)
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((gutter, 14), title, font=_font(32), fill=(240, 240, 250))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        x = c * (cw + gutter) + gutter if not sprite else c * cw
        y = top + (r * (chh + band + gutter) + gutter if not sprite else r * chh)
        tile = _cover(im, cell, cell_h)
        if border:
            tile = ImageOps.expand(tile, border=border, fill=(250, 250, 255))
        t = _round(tile, radius)
        sheet.paste(t, (x, y), t if t.mode == "RGBA" else None)
        if show_cap and captions[i]:
            d.text((x + 4, y + chh + int(ch * 0.35)), f"{i + 1}  {captions[i]}", font=font, fill=(205, 205, 225))
    return sheet


# --------------------------------------------------------------------------
# Animation export
# --------------------------------------------------------------------------

def save_gif(frames, durations_ms, path: Path, loop=True, max_side=640):
    out = []
    for f in frames:
        f = f.convert("RGB")
        if max(f.size) > max_side:
            s = max_side / max(f.size)
            f = f.resize((int(f.width * s), int(f.height * s)), Image.LANCZOS)
        out.append(f)
    out[0].save(path, save_all=True, append_images=out[1:], duration=durations_ms,
                loop=0 if loop else 1, optimize=False, disposal=2)


def save_mp4(frames, repeats, fps, path: Path, transform=None) -> bool:
    """transform(frame) -> frame is applied to each distinct frame just before it is written (used for super-resolution, which is too heavy to hold in memory)."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    first = transform(frames[0]) if transform else frames[0]
    w, h = first.size
    w, h = w - w % 2, h - h % 2
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
           "-preset", "medium", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for n_, (f, rep) in enumerate(zip(frames, repeats)):
            if transform:
                f = first if n_ == 0 else transform(f)
            raw = f.convert("RGB").resize((w, h), Image.LANCZOS).tobytes()
            for _ in range(rep):
                proc.stdin.write(raw)
        proc.stdin.close()
        proc.wait(timeout=180)
    except Exception:
        proc.kill()
        return False
    return proc.returncode == 0 and path.exists()
