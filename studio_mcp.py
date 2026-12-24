"""Character Art Studio — MCP server.

Lets an AI agent make game assets with the studio: characters that stay consistent across poses, sprites,
icons, tileable textures, VFX sheets, head/bust/body crops, animations and atlases, plus the studio's editing,
repair and storyboard tools. It is a thin client of the running studio (one process owns the GPU); if the studio
is not running it is started for you.

Run:      python studio_mcp.py              (stdio — what Claude Code / Claude Desktop launch)
          python studio_mcp.py --http 8765  (streamable HTTP, for remote agents)
Register: claude mcp add art-studio -- python /path/to/studio_mcp.py

How it reads: every tool takes simple arguments and returns the same shape —
    {"ok": true, "assets": [{"id", "file", "w", "h", ...}], ...}  plus a small preview image.
Asset ids are strings; pass them to any other tool. Call `help` first.
"""

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path

import requests
from mcp.server.fastmcp import Context, FastMCP, Image as MCPImage
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    from studio.config import LIB as _LIB
    LIB_IMAGES = Path(_LIB) / "images"
except Exception:      # studio package not importable: fall back to URLs
    LIB_IMAGES = None
BASE = os.environ.get("STUDIO_URL", f"http://127.0.0.1:{os.environ.get('STUDIO_PORT', '7865')}").rstrip("/")

mcp = FastMCP(
    "art-studio",
    instructions=(
        "Game-asset studio. Call `help` first (topic 'start'). Typical flow: create_character -> character_view -> "
        "crop_subject / remove_background -> animate_sprite -> pack_spritesheet -> export_assets. "
        "Every tool returns asset ids you can feed to the next tool. GPU tools wait for the result by default."),
)

# ----------------------------------------------------------------------------------------------------- plumbing
_started = False
_last_ok = 0.0


def _http(method: str, path: str, **kw):
    r = requests.request(method, BASE + path, timeout=kw.pop("timeout", 900), **kw)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(f"studio {method} {path}: {detail}")
    return r


def _api(method: str, path: str, body=None, **kw):
    return _http(method, path, json=body if body is not None else {}, **kw).json()


def ensure_studio(timeout: int = 900) -> None:
    """Start the studio if it is not running, then wait for the model to be ready."""
    global _started, _last_ok
    if _started and time.time() - _last_ok < 8:
        return                                           # checked a moment ago
    try:
        up = requests.get(BASE + "/api/status", timeout=3).json()
        if _started:                                     # still up: remember, and do not wait for the model again
            _last_ok = time.time()
            return
    except Exception:
        _started = False                                 # the studio went away mid-session (crash, GPU reset, closed): start it again
        if "STUDIO_URL" in os.environ:
            raise RuntimeError(f"Studio at {BASE} is not reachable")
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        subprocess.Popen([sys.executable, str(ROOT / "run_studio.py"), "--no-browser"], cwd=ROOT, creationflags=flags,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=(os.name != "nt"))
        up = {"engine": {"state": "loading"}}
    t0 = time.time()
    while up["engine"]["state"] != "ready":
        if up["engine"]["state"] == "error":
            raise RuntimeError(f"Studio model failed to load: {up['engine']['message']}")
        if time.time() - t0 > timeout:
            raise RuntimeError(f"Studio is still loading the model ({up['engine'].get('message', 'loading')}). The GPU may be busy with other jobs; try again shortly")
        time.sleep(1.5)
        try:
            up = requests.get(BASE + "/api/status", timeout=3).json()
        except Exception:
            up = {"engine": {"state": "loading"}}
    _started = True
    _last_ok = time.time()


async def _model_defaults() -> dict:
    """Steps / guidance / sampler of the active image model (a 4-step model run at 2 steps is soft), with safe fallbacks."""
    try:
        ms = await call("GET", "/api/models")
        m = next((x for x in ms["models"] if x["active"]), None)
        if m:
            return {"steps": m["steps"], "guidance": m["guidance"], "scheduler": m["scheduler"]}
    except Exception:
        pass
    return {"steps": 4, "guidance": 0.0, "scheduler": "euler_a"}


async def call(method: str, path: str, body=None, **kw):
    """Blocking HTTP in a worker thread so the MCP event loop stays responsive. If the studio has stopped, it is restarted and the call retried once."""
    global _started
    await asyncio.to_thread(ensure_studio)
    try:
        return await asyncio.to_thread(_api, method, path, body, **kw)
    except requests.ConnectionError:
        _started = False
        await asyncio.to_thread(ensure_studio)
        return await asyncio.to_thread(_api, method, path, body, **kw)


def _asset(rec: dict) -> dict:
    """Compact, consistent description of an asset. `file` is an absolute path when the studio is on this machine."""
    p = rec.get("params") or {}
    local = BASE.startswith(("http://127.0.0.1", "http://localhost"))
    out = {"id": rec["id"], "file": str(LIB_IMAGES / rec["file"]) if (local and LIB_IMAGES) else f"{BASE}/lib/images/{rec['file']}",
           "w": rec["w"], "h": rec["h"], "kind": rec["kind"]}
    if p.get("tool"):
        out["tool"] = p["tool"]
    if rec.get("tags"):
        out["tags"] = rec["tags"]
    if rec.get("parent"):
        out["parent"] = rec["parent"]
    if p.get("atlas"):
        out["atlas"] = {"grid": p["atlas"].get("grid"), "frames": list(p["atlas"]["frames"])[:64]}
    return out


async def _records(ids: list[str]) -> list[dict]:
    return [await call("GET", f"/api/images/{i}") for i in ids]


def _checker(size, cell=14) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (205, 205, 210))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if (x // cell + y // cell) % 2:
                px[x, y] = (150, 150, 158)
    return img


def _fetch_image(rec: dict) -> Image.Image:
    if rec["file"].lower().endswith((".gif", ".mp4", ".wav")):
        r = _http("GET", f"/lib/thumbs/{rec['id']}.webp", timeout=60)
    else:
        r = _http("GET", f"/lib/images/{rec['file']}", timeout=120)
    return Image.open(io.BytesIO(r.content))


def _preview(recs: list[dict], max_side: int = 768, cols: int | None = None) -> MCPImage | None:
    """One JPEG contact sheet of the assets on a checkerboard, so transparency is visible."""
    if not recs:
        return None
    tiles = []
    for rec in recs[:12]:
        try:
            im = _fetch_image(rec).convert("RGBA")
        except Exception:
            continue
        tiles.append(im)
    if not tiles:
        return None
    n = len(tiles)
    cols = cols or (1 if n == 1 else 2 if n <= 4 else 4)
    rows = -(-n // cols)
    wide = max(t.width / t.height for t in tiles) > 3          # sprite sheets / strips: one per row
    if wide:
        cols, rows = 1, n
    cell_w = max_side // cols
    cell_h = max_side // rows if not wide else max(48, int(cell_w / max(t.width / t.height for t in tiles)))
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (34, 34, 40))
    for k, im in enumerate(tiles):
        im.thumbnail((cell_w - 6, cell_h - 6), Image.LANCZOS)
        bg = _checker(im.size)
        bg.paste(im, (0, 0), im)
        sheet.paste(bg, ((k % cols) * cell_w + 3, (k // cols) * cell_h + 3))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=84)
    return MCPImage(data=buf.getvalue(), format="jpeg")


async def _finish(summary: dict, ids: list[str] | None = None, preview: bool = True, extra_recs: list[dict] | None = None):
    recs = extra_recs if extra_recs is not None else (await _records(ids or []))
    body = {"ok": True, **summary, "assets": [_asset(r) for r in recs]}
    out: list = [json.dumps(body, indent=1)]
    if preview:
        pv = await asyncio.to_thread(_preview, recs)
        if pv:
            out.append(pv)
    return out


async def _wait(job: dict, ctx: Context | None, timeout: float = 900) -> dict:
    """Poll a studio job until it finishes, reporting progress to the agent."""
    t0 = time.time()
    last = ""
    while True:
        try:
            j = await call("GET", f"/api/jobs/{job['id']}")
        except requests.HTTPError as e:
            if getattr(e.response, "status_code", 0) == 404:
                raise RuntimeError("the studio stopped and was restarted while this job was running, so the job was lost. Run the tool again") from None
            raise
        if ctx and (j["message"] != last):
            last = j["message"]
            try:
                await ctx.report_progress(j.get("done", 0), max(j.get("total", 1), 1), j["message"])
            except Exception:
                pass
        if j["state"] == "done":
            return j
        if j["state"] in ("error", "cancelled"):
            raise RuntimeError(f"job {j['state']}: {j.get('error') or j['message']}")
        if time.time() - t0 > timeout:
            raise TimeoutError(f"job {job['id']} still running ({j['message']}); call wait_for_job('{job['id']}') to keep waiting")
        await asyncio.sleep(0.6)


async def _run_job(path: str, body: dict, ctx, wait: bool, timeout: float = 900, kinds: tuple = ("asset", "image", "sheet", "anim", "keyframe", "frame")):
    job = await call("POST", path, body)
    if not wait:
        return job, None
    j = await _wait(job, ctx, timeout)
    recs = await _records(j["results"])
    return j, [r for r in recs if r["kind"] in kinds]



# ----------------------------------------------------------------------------------------------------- toolset
TOOLSET = os.environ.get("STUDIO_MCP_TOOLSET", "all").lower()      # "core" exposes only the essentials
CORE = {"help", "list_options", "studio_status", "list_assets", "show_asset", "update_asset", "generate_image", "make_sprite", "make_icon",
        "make_texture", "make_effect", "create_character", "character_view", "character_sheet", "make_portrait", "crop_subject",
        "remove_background", "stylize", "animate_sprite", "pack_spritesheet", "repair_image", "edit_region", "upscale_image",
        "wait_for_job", "export_assets", "make_vfx", "vork_status", "vork_help", "get_settings", "update_settings"}


def tool():
    """Register a tool (all of them, or only the CORE set when STUDIO_MCP_TOOLSET=core)."""
    def deco(fn):
        if TOOLSET == "core" and fn.__name__ not in CORE:
            return fn
        return mcp.tool()(fn)
    return deco


_cat: dict = {}


async def catalog() -> dict:
    """Option lists and per-control specs served by the studio (cached)."""
    if not _cat or time.time() - _cat.get("_t", 0) > 600:
        lib = await call("GET", "/api/library-data")
        game = await call("GET", "/api/game/catalog")
        _cat.clear()
        _cat.update({"lib": lib, "game": game, "specs": game["specs"], "_t": time.time()})
    return _cat


def validate(spec: dict, values: dict, where: str) -> dict:
    """Reject unknown keys / bad choices with a message listing what is valid; clamp numbers into range."""
    out = {}
    for k, v in (values or {}).items():
        if k not in spec:
            raise ValueError(f"unknown {where} '{k}'. Valid: {sorted(spec)}")
        sp = spec[k]
        if isinstance(sp, dict) and sp.get("type") == "choice" and v is not None and v not in sp["choices"]:
            raise ValueError(f"{where} '{k}' must be one of {sp['choices']} (got {v!r})")
        if isinstance(sp, dict) and sp.get("type") == "number" and isinstance(v, (int, float)) and not isinstance(v, bool) and "min" in sp:
            v = max(sp["min"], min(sp["max"], v))
        out[k] = v
    return out


def _j(x) -> str:
    return json.dumps(x, indent=1, default=str)

# ----------------------------------------------------------------------------------------------------- help
GUIDE = {
    "start": """ART STUDIO — quick start
Every tool returns asset ids (strings). Feed an id into any other tool. Files are PNGs with real alpha.

FASTEST PATHS
  one sprite ........ make_sprite("orc warrior", style="pixel", size=128, pixelate=4)
  one icon .......... make_icon("blue mana potion", frame="hex")
  tile texture ...... make_texture("mossy cobblestone")
  vfx animation ..... make_effect("fire", color="orange", frames=12)   (AI-painted, any kind)
  3D vfx (vork) ..... make_vfx("fire", frames=16, loop=True)   (real GPU volumetric sim; transparent sheet + GIF; see help "vork")
  consistent hero ... create_character("Lyra", "elf archer, silver hair, green cloak")
                      -> character_view(id, "running") / character_view(id, "aiming a bow, side view")
                      -> character_sheet(id)   (turnaround + expressions)
                      -> make_portrait(id, expression="angry")   (circular avatar)
  crop a head ....... crop_subject(asset_id, mode="head", shape="circle", size=256)
  animate ........... animate_sprite(asset_id, "breathe")  ->  sheet + gif + atlas JSON
  ship it ........... export_assets([ids], folder="my_game/sprites")
  live video ........ make_video("a lighthouse keeper's last night")   (scene -> keyframes -> living shots -> MP4)
  animate a still ... animate_image(asset_id, motion="wind in her hair")
  switch model ...... list_models() -> select_model("dreamshaper-lcm")   (SD-Turbo is always the fallback)
  voice lines ....... voice_script("Lyra: Hello!
Grukk (angry): Leave!", cast={"Grukk": "huge orc, he"})  -> wav per line

ALL IDS COME FROM RESULTS. Use list_assets() to find earlier work. Use show_asset(id) to look at one.
GPU tools wait for the result (wait=True). Pass wait=False to get a job_id, then wait_for_job(job_id).
AUTO-FIX IS ON BY DEFAULT: bad faces (and hands, when a vision model is available) are reworked after every generation.
get_settings() / update_settings(auto_fix_faces=False) control the set-and-forget defaults; per-call arguments override.
Ask help(topic) for: ui, characters, models, settings, video, voice, sprites, crop, vfx, animation, textures, editing, storyboard, export, tips.
NEW TO THIS? help('ui') maps every web-UI control to its tool; list_options() lists every choice and range.""",
    "characters": """CHARACTERS (consistent across poses/outfits/expressions)
1. create_character(name, description, style) -> makes `candidates` looks (default 3). The first is the canonical look.
   Look at the preview; if another candidate is better: choose_character_look(character_id, index).
2. character_view(character_id, prompt) -> any pose/outfit/action/expression. The canonical look is used as a reference
   at every denoising step, so the character stays recognisable. Returns a cut-out sprite (background removed, trimmed).
   Good prompts: "running", "casting a spell, glowing hands", "wearing a red cape", "sitting, side view", "attack pose".
3. character_sheet(character_id, views?, expressions?) -> one atlas of the turnaround + expressions.
4. make_portrait(character_id, expression, shape) -> head crop as an avatar (circle/rounded/hex...).
Tips: describe the character with concrete, visible traits (hair, clothes, colours, items). Keep the description
under ~25 words. Same description + style = same character. Use `consistency` (0-1) to loosen the reference.""",
    "sprites": """SPRITES AND ICONS
make_sprite(description, style, size, view, remove_background, pixelate, outline, count)
  style: pixel | flat | cartoon | painted | chibi | realistic | anime | lowpoly | dark  (or any free text)
  view: front | side | back | 3q | topdown | isometric
  pixelate=4 turns the result into chunky pixel art (colors=16 sets the palette size). outline=2 adds a 2px outline.
make_icon(description, style, size, frame) frame: rounded | circle | hex | diamond | shield | none
Then: stylize(id, "outline"|"shadow"|"glow"|...) and animate_sprite(id, ...). Generate several (count=4) and pick.""",
    "crop": """CROPPING AND CUT-OUTS
crop_subject(asset_id, mode, shape, size, aspect, padding, border, border_color)
  mode: head | face | bust | waist | body | subject | box   (box needs box=[x1,y1,x2,y2] as 0-1 fractions)
  shape: square | circle | rounded | hex | diamond | shield   (circle/hex/diamond force 1:1)
  head/face/bust/waist find the face with the vision model (OpenCV as fallback), then crop proportionally.
  index=0 is the largest face; index="all" returns one crop per face.
remove_background(asset_id, method="model") -> RGBA cut-out of the main object on any background (default method 'auto' is a colour fill that needs a plain one).
stylize(id, "trim") trims transparent borders; stylize(id, "resize", {"width":64,"pixel_perfect":true}).""",
    "vfx": """VFX AND EFFECTS
make_effect(kind, color, frames, size, loop, additive)
  kinds: fire explosion smoke magic_burst lightning energy_orb slash water_splash ice sparkles poison_cloud heal shield dust impact portal aura
  (or pass description="..." for anything else). Returns an RGBA sprite sheet + atlas JSON + a GIF preview.
  Brightness becomes opacity, so it composites over any background. additive=True also returns an RGB-on-black sheet
  for engines that use additive blending. loop=True makes the last frame flow into the first.
Colour it: stylize(id, "colors", {"hue": 120}) ; glow it: stylize(id, "glow").""",
    "vork": """VORK 3D / VFX ENGINE (GPU-rendered from code, github.com/voyager-so/vork)
make_vfx(preset="fire"|"torch"|"candle"|"campfire"|"inferno"|"smoke"|"steam"|"dark_smoke", color, frames, size, loop, fps, exposure, samples, seed) -> transparent sprite sheet + atlas JSON + GIF.
  Real volumetric fire/smoke simulation rendered with path tracing on the GPU, not AI-painted. First run compiles shaders (a few minutes), then ~20-60 s.
  color retints (red blue green purple cyan white gold pink). loop=True cross-fades the tail into the start. exposure lowers/raises brightness (stops).
  sim={...} overrides any `vork sim smoke` option (domain, sources, burn_rate, buoyancy, ...).
make_vfx(scene={...}) renders ANY vork scene JSON (3D, particles, rigid bodies, 2D motion graphics) on a transparent background:
  frames=1 -> a PNG asset (a 3D render); frames>1 -> sprite sheet + GIF. sims=[{"solver":"smoke|particles|rigid|soft","options":{...}}] runs vork simulators first.
  profile: std/previs (fast, clay) | std/final (default for scenes) | std/path (slowest, volumes need it). resolution=[w,h], fps, duration, start_frame, crop.
vork_help(topic) returns the engine's own reference (e.g. "sim/smoke", "materials", "particles", "2d"); vork_status() reports install/GPU.
Needs: npm install -g @voyager-so/vork && vork setup (recent NVIDIA GPU).""",
    "animation": """ANIMATION (procedural, no GPU)
animate_sprite(asset_id, animation, frames, fps, amplitude) -> sprite sheet + GIF + atlas JSON.
  looping: idle_bob breathe pulse float wobble bounce flip
  one-shot: shake hit_flash pop_in fade_in fade_out dissolve_out dissolve_in slide_in
pack_spritesheet(asset_ids, columns, padding, trim) packs any sprites into one atlas (TexturePacker JSON-hash format
+ a grid block for Unity/Godot slicing). compose_layers(layers=[{id,x,y,scale}], width, height) builds scenes.""",
    "textures": """TEXTURES
make_texture(description, size, tileable_axes="both"|"x"|"y") makes a seamless tile (the seam is repainted by the model)
and a 2x2 preview. make_tileable(asset_id) fixes any existing image. stylize(id, "normal_map") makes a normal map.
For a looping side-scroller background: generate_image a wide scene, then make_tileable(axes="x").""",
    "settings": """GLOBAL SETTINGS (set and forget)
get_settings() shows the defaults; update_settings(...) changes only the keys you pass and persists them.
auto_fix_faces (default on) re-renders small faces after every generation, no vision model needed.
auto_fix_hands (default on) re-renders hands when a vision model can locate them; without one it is skipped with a note.
face_strength 0.3-0.8 · hand_strength 0.3-0.62 · max_faces / max_hands 1-8.
Per-call arguments (generate_image face_detail/repair_hands, recipe auto_fix_faces/auto_fix_hands) override for one call;
omitting them (None) uses these settings. On 1-step models (SDXS) auto-fix always skips with a note: a partial-strength
re-render smears instead of fixing. The same toggles live in the web UI Create page, Quality loop panel.""",
    "editing": """EDITING GENERATED IMAGES
Auto-fix already reworks faces/hands after generation (see help "settings"); these tools are for existing pictures.
repair_image(asset_id, regions, fingers) finds faces/hands and re-renders them; fingers=5 means "a hand only counts as
fixed when it has 5 fingers" (checked by the vision model; slower).
ADD something to a picture: add_sticker(asset_id, "a small orange cat sitting", box=[x1,y1,x2,y2]) generates it separately, cuts it out with the segmentation
model, fits it into the area, matches colours, adds a shadow and blends it in (anchor="bottom" makes it stand on the area's lower edge). The sticker comes back
as a transparent asset too: add_sticker(other_asset_id, sticker_asset_id=that_id, box=...) places it again without generating anything.
CHANGE what is there: edit_region(asset_id, prompt, box=[x1,y1,x2,y2]) repaints only that area (seamless=True blends it into the lighting around it;
creativity < 0.9 reworks the existing content, which is right for fixes and recolouring). For new objects prefer add_sticker.
remove_background(asset_id, method="model") cuts out the main object on any background. extend_canvas(...) outpaints.
upscale_image(asset_id, scale) up to 4096px. make_variations(asset_id). generate_image(...) for free-form images.""",
    "storyboard": """STORYBOARDS (consistent multi-shot sequences with transitions -> GIF/MP4)
plan_storyboard(scene, shots, arc, settings, demo) -> project (cast + shots + settings). Every slider in the Storyboard panels is a key in `settings`
(list_options('storyboard')): update_storyboard(project_id, settings={"trans_frames":6,"trans_method":"effect","trans_effect":"wipe_right","smooth":2,...}).
edit_shots / edit_cast change the shot cards and the story bible; design_cast_looks + choose_cast_look pick canonical looks.
render_storyboard(project_id, stage, shot_indices, reseed) runs all / cast / keyframes / transitions (re-roll one shot: shot_indices=[2], reseed=True).
TRANSITIONS: trans_method "flow" (default) estimates the camera move between two shots (zoom/pan/roll) and the leftover motion, builds each in-between from
that and lightly repaints it (trans_strength 0.15-0.5): real frames of one continuous move; shots that do not match fall back to a short sharp dissolve.
"morph" (latent morph) and "blend" are the older generative methods, "effect" and "fade" are instant. Use 8+ trans_frames, smooth=2 for extra fluidity.
get_storyboard reports per-pair `trans_info` (mode: camera | flow | dissolve, alignment error) so you can see which pairs tracked well. For shots that
should flow, make them similar: write prompts for the same place, and use kf_mode="chained" so each keyframe starts from the previous one.
update_storyboard(pair_overrides=...) customises single transitions; export_storyboard re-exports with new fps/hold/loop/smooth/motion/sheet options.
get_storyboard(project_id, full=True) shows everything editable.""",
    "ui": """EVERYTHING IN THE WEB UI IS HERE TOO
Create page ............. generate_image (every control) · enhance_prompt · count_tokens · presets · list_options · import_image (drop an image)
Quality loop ............ generate_image(quality={...}) · repair_image (all settings + criteria) · inspect_image · vision_model
Auto-fix settings ....... get_settings · update_settings (Create page Quality loop toggles; per-call args override)
Gallery ................. list_assets (search/filter/sort) · list_tags · update_asset (star/rating/tags/note) · delete_assets · compose_sheet · show_asset (metadata, history)
Lightbox ................ show_asset · get_generation_settings · generate_image(reuse_settings_from=..) · repair_image · inspect_image
Edit page ............... edit_region (Paint) · extend_canvas · upscale_image · make_variations · adjust_image (13 sliders + looks) · transform_image (crop/rotate/flip/resize)
Storyboard .............. plan_storyboard · update_storyboard · edit_shots · edit_cast · design_cast_looks · choose_cast_look · render_storyboard · export_storyboard · get_storyboard · list/delete_storyboards
Guide / tour ............ help · list_options
Plus game-asset tools the UI does not have: characters, sprites, icons, textures, VFX, crops, animation, atlases, export.
list_options('<section>') returns the exact ranges/choices of every control. STUDIO_MCP_TOOLSET=core shows only the ~25 essentials.""",
    "video": """VIDEO (scene -> living video)
make_video("A young lighthouse keeper and her cat on the last stormy night", shots=6)   one call: plan, keyframes, living shots, transitions, MP4 + GIF
animate_image(asset_id, motion="wind in her hair, waves rolling", strength=0.65)          bring any still to life (GIF + MP4)
HOW IT WORKS: the video model (AnimateDiff-Lightning on an SD 1.5 base, list_video_models) adds real motion to each shot (motion="alive" in the storyboard
settings, strength = alive_strength) and repaints the camera-tracked transitions with temporal attention (trans_video, trans_video_strength).
Shots flow best when they share a place: write prompts for one location, keep kf_mode="chained". Edit afterwards with edit_shots / update_storyboard,
re-render only what changed with render_storyboard(stage="animate"|"transitions", shot_indices=[2]). stage="animate" re-does the living shots only.
VRAM: the image model is parked on the CPU while the video model runs, so it fits an 8 GB card; the first video job downloads ~0.9 GB.""",
    "models": """IMAGE MODELS (the Model picker)
list_models() ................ every model, which is active, which are on disk, each one's defaults and VRAM
select_model("dreamshaper-lcm") switch (downloads from Hugging Face the first time; a few GB). Failure falls back to SD-Turbo.
search_models("anime lcm") / add_model("owner/name", steps=4, scheduler="lcm", lora_repo=..., lora_weight=...) add your own SD 1.x/2.x model.
After a switch use that model's defaults (list_models shows steps / guidance / scheduler): LCM models want ~5 steps, guidance 1-1.5, scheduler lcm;
SD-Turbo and SDXS want guidance 0 and 1-2 steps. SD-Turbo stays the stable fast fallback and has the best character-consistency support (ref=true).
SDXL-class models (SDXL Turbo, Lightning) are not offered: ~7 GB VRAM and a different pipeline.""",
    "voice": """VOICES (CPU text-to-speech, no GPU needed)
voice_script("Lyra: Hello there!
Grukk (angry): [shout] Leave!", cast={"Grukk": "huge orc blacksmith, he"}) -> a wav per line + one scene wav
voice_say("You shall not pass!", character="Grukk", emotion="menacing")        one line
voice_design("Lyra") / voice_adjust("Lyra", {"pitch": 1.5, "breath": 0.1})     create or tweak a character's voice
voice_check(asset_id)                                                          listen back: transcript, word error rate, loudness, pitch
Every character gets its own voice (base-voice blend + pitch/size, pace, brightness, breathiness, grit, room), designed from the description
and kept different from the other characters. Emotions: neutral happy excited sad angry fearful whisper shout tender sarcastic tired
confident menacing curious. Markup inside a line: [angry] [pause 0.6] [breath] [sigh] *emphasis*. Leave emotion empty to have it picked
from the wording. qa=True (default) makes Qwen3-ASR listen to each line and re-render it if words are lost, it clips or is off-pace.
Voice lines are 'audio' assets: the file is a 24 kHz mono wav, the preview is its waveform. First use of the listener downloads ~1.9 GB.
If voice_options() says not available, run `python setup_voice.py` once.""",
    "export": """EXPORT
export_assets(asset_ids, folder, format, names, scale, pixel_perfect) writes files under the export directory
(default library/exports, or STUDIO_EXPORT_DIR to point straight at your game project's asset folder).
Sheets also get their .json atlas written next to them. Folders cannot escape the export directory.""",
    "tips": """TIPS
- Plain background in = clean cut-out out. make_sprite/character_view already ask for it.
- Pixel art: make_sprite(style="pixel", pixelate=4, colors=12) beats asking the model for pixels directly.
- Consistent set: reuse the same character_id; vary only the `prompt`.
- Speed: ~0.25 s per image; effects ~4 s; characters ~1 s per view; vision-model steps (crop head, repair) 10-40 s.
- count>1 generates alternatives — view the preview and keep the best id.
- Everything lands in the studio's Gallery too (http://127.0.0.1:7865), tagged and linked to its parent.""",
}


@tool()
async def help(topic: str = "start"):
    """[LEARN] How to use this server. Read topic 'start' first. Topics: start, ui, characters, sprites, crop, vfx, vork,
    animation, textures, editing, settings, storyboard, export, tips."""
    return GUIDE.get(topic.lower().strip(), "Unknown topic. Choose from: " + ", ".join(GUIDE))


@tool()
async def studio_status():
    """[LEARN] Is the studio ready? GPU memory, whether a vision model is available for crops/repair, library size,
    jobs running, and the export folder."""
    st = await call("GET", "/api/status")
    ins = await call("GET", "/api/inspector")
    cat = await call("GET", "/api/game/catalog")
    return json.dumps({"engine": st["engine"]["state"], "device": st["engine"].get("device"), "vision_model": ins["model"] if ins["available"] else None,
                       "library": st["stats"], "running_jobs": [j["title"] for j in st["jobs"] if j["state"] in ("queued", "running")],
                       "export_dir": cat["export_root"], "base_url": BASE}, indent=1)


@tool()
async def list_assets(kind: str = "asset", tag: str = "", search: str = "", favorites_only: bool = False, min_rating: int = 0, sort: str = "new",
                      project: str = "", limit: int = 12, offset: int = 0) -> list:
    """[LEARN] Browse the library (the Gallery's search, filters and sort). kind: asset (sprites/crops/effects/icons), image,
    keyframe, frame, sheet, anim, raw (originals before cut-out/repair), cast, or '' for everything; comma-separate several.
    sort: new | old | rating | seed. Returns ids and a contact-sheet preview."""
    q = (f"/api/images?kind={kind}&tag={tag}&q={search}&fav={'true' if favorites_only else 'false'}&min_rating={min_rating}"
         f"&sort={sort}&project={project}&limit={min(limit, 48)}&offset={offset}")
    r = await call("GET", q)
    return await _finish({"count": len(r["items"]), "total": r["total"]}, extra_recs=r["items"])


@tool()
async def show_asset(asset_id: str) -> list:
    """[LEARN] Look at one asset: preview, size, file path, rating/tags/notes, how it was made (its prompt and settings),
    and its edit history (parent chain: what it was derived from, e.g. the original before a repair)."""
    rec = await call("GET", f"/api/images/{asset_id}")
    chain, cur = [], rec
    while cur.get("parent") and len(chain) < 8:
        try:
            cur = await call("GET", f"/api/images/{cur['parent']}")
        except Exception:
            break
        chain.append({"id": cur["id"], "kind": cur["kind"], "tool": (cur.get("params") or {}).get("tool")})
    body = {"prompt": rec["prompt"], "seed": rec["seed"], "rating": rec["rating"], "favorite": rec["fav"], "note": rec["note"], "tags": rec["tags"],
            "history": chain, "params": {k: v for k, v in rec["params"].items() if k not in ("atlas", "refine")}}
    if (rec["params"] or {}).get("refine"):
        rf = rec["params"]["refine"]
        body["repair_report"] = {"fixed": rf.get("fixed"), "already_fine": rf.get("ok"), "unmet": rf.get("unmet"),
                                 "regions": [{"kind": g["kind"], "status": g["status"], "box": g["box"]} for g in rf.get("regions", [])]}
    return await _finish(body, extra_recs=[rec])


@tool()
async def update_asset(asset_id: str, tags: list[str] | None = None, favorite: bool | None = None, rating: int | None = None,
                       note: str | None = None, project: str | None = None) -> str:
    """[LEARN] Organise an asset (the Gallery's star, rating, tags and notes). tags REPLACES the tag list; rating 0-5."""
    body: dict = {}
    if tags is not None:
        body["tags"] = tags
    if favorite is not None:
        body["fav"] = favorite
    if rating is not None:
        body["rating"] = max(0, min(5, rating))
    if note is not None:
        body["note"] = note
    if project is not None:
        body["project"] = project
    rec = await call("PATCH", f"/api/images/{asset_id}", body)
    return json.dumps({"ok": True, "id": rec["id"], "tags": rec["tags"], "favorite": rec["fav"], "rating": rec["rating"], "note": rec["note"]})


# ----------------------------------------------------------------------------------------------------- make
def _auto_spec(auto_fix_faces, auto_fix_hands, face_strength=None, hand_strength=None) -> dict:
    """Per-call auto-fix overrides for recipe tools; None values are omitted so the global
    settings decide (set-and-forget). Explicit bools override for this call only."""
    return {k: v for k, v in dict(auto_fix_faces=auto_fix_faces, auto_fix_hands=auto_fix_hands,
                                  face_strength=face_strength, hand_strength=hand_strength).items() if v is not None}


@tool()
async def generate_image(prompt: str = "", count: int | None = None, width: int | None = None, height: int | None = None, styles: list | None = None,
                         negative: str | None = None, steps: int | None = None, guidance: float | None = None, scheduler: str | None = None,
                         clip_skip: int | None = None, seed: int | None = None, seed_mode: str | None = None, matrix: bool | None = None,
                         init_asset_id: str | None = None, strength: float | None = None, hires: dict | None = None, quality: dict | None = None,
                         repair: bool = False, preset: str | None = None, reuse_settings_from: str | None = None, tags: list[str] | None = None,
                         face_detail: bool | None = None, face_strength: float | None = None,
                         repair_hands: bool | None = None, hand_strength: float | None = None,
                         wait: bool = True, ctx: Context = None) -> list:
    """[MAKE] Free-form text-to-image / image-to-image — every control of the Create page.
    prompt: supports (word:1.3) emphasis, [word] soften, {red|blue} random choice, and with matrix=True every {a|b} group is expanded to all combinations.
    styles: list of style ids ("anime") or {"id","weight"} (weight 0.4-1.8) — ids from list_options('styles').
    width/height 256-768 (multiples of 64) · steps 1-8 (use the active model's own count from list_models: 4 for the default, below it images get soft) · guidance 0-3 (0 native; negative only applies >1) · scheduler (list_options('schedulers'))
    · clip_skip 1-3 · seed + seed_mode random|fixed|increment · count 1-64 · init_asset_id + strength 0.1-1 = image-to-image
    · hires {"enabled":true,"scale":1.5,"strength":0.45} · quality = the quality loop (list_options('quality')) or repair=True for faces+hands.
    Auto-fix is set-and-forget: face_detail=None (default) uses the global auto_fix_faces setting (on unless changed via
    update_settings), re-rendering every small face (20-40 px in a full-body shot, which otherwise looks like wax) at full
    resolution. face_detail=True/False overrides the setting for this call; face_strength=None uses the setting (0.5).
    repair_hands=None likewise uses auto_fix_hands; hands need a vision model to locate, without one the pass is skipped
    and the result notes say so. On 1-step models (SDXS) auto-fix is always skipped with a note: a partial-strength
    re-render would smear the region instead of fixing it.
    preset: apply a saved preset by name (see presets). reuse_settings_from: asset id whose prompt/size/seed/sampler to restore (locks its seed)."""
    cat = await catalog()
    spec = cat["specs"]["create"]
    md = await _model_defaults()
    cfg = {"prompt": "", "styles": [], "negative": "", "width": 512, "height": 512, "steps": md["steps"], "guidance": md["guidance"], "scheduler": md["scheduler"], "clip_skip": 1,
           "seed_mode": "random", "seed": None, "count": 1, "matrix": False, "strength": 0.65, "hires": {"enabled": False, "scale": 1.5, "strength": 0.45},
           "quality": {"enabled": False}}
    if preset:
        pr = (await call("GET", "/api/library-data"))["presets"].get(preset)
        if pr is None:
            raise ValueError(f"no preset '{preset}'. Existing: {sorted((await call('GET', '/api/library-data'))['presets'])}")
        cfg.update({k: v for k, v in pr.items() if k in cfg})
    if reuse_settings_from:
        r = await call("GET", f"/api/images/{reuse_settings_from}")
        p = r["params"]
        cfg.update(prompt=p.get("base_prompt") or r["prompt"], negative=r["negative"] or "", width=p.get("width", r["w"]), height=p.get("height", r["h"]),
                   steps=p.get("steps", 2), guidance=p.get("guidance", 0.0), scheduler=p.get("scheduler", "euler_a"), clip_skip=p.get("clip_skip", 1),
                   seed=r["seed"], seed_mode="fixed", count=1)
        cfg["styles"] = [{"text": st["text"], "weight": st.get("weight", 1.0)} for st in (p.get("styles") or [])]
    explicit = dict(prompt=prompt or None, count=count, width=width, height=height, negative=negative, steps=steps, guidance=guidance, scheduler=scheduler,
                    clip_skip=clip_skip, seed=seed, seed_mode=seed_mode, matrix=matrix, strength=strength)
    validate(spec, {k: v for k, v in explicit.items() if v is not None and k != "prompt"}, "generate_image argument")
    cfg.update({k: v for k, v in explicit.items() if v is not None})
    if seed is not None and seed_mode is None:
        cfg["seed_mode"] = "fixed"
    if hires:
        validate(spec["hires"]["fields"], hires, "hires field")
        cfg["hires"] = {**cfg["hires"], **hires}
    if repair:
        quality = {"enabled": True, "regions": ["face", "hand"], **(quality or {})}
    if quality:
        cfg["quality"] = {**cfg["quality"], **validate(cat["specs"]["quality"], {**quality}, "quality field")}
    if not cfg["prompt"].strip():
        raise ValueError("prompt is empty")
    by_id = {x["id"]: x["text"] for x in cat["lib"]["styles"]}
    resolved = []
    for st in (styles if styles is not None else cfg["styles"]):
        if isinstance(st, str):
            st = {"id": st, "weight": 1.0}
        text = st.get("text") or by_id.get(st.get("id"))
        if not text:
            raise ValueError(f"unknown style id '{st.get('id')}'. See list_options('styles')")
        resolved.append({"text": text, "weight": float(st.get("weight", 1.0))})
    body = dict(prompt=cfg["prompt"], styles=resolved, negative=cfg["negative"], width=cfg["width"], height=cfg["height"], steps=cfg["steps"],
                guidance=cfg["guidance"], scheduler=cfg["scheduler"], clip_skip=cfg["clip_skip"], seed_mode=cfg["seed_mode"], seed=cfg["seed"],
                count=min(int(cfg["count"]), 64), matrix=cfg["matrix"], strength=cfg["strength"], hires=cfg["hires"], quality=cfg["quality"], tags=tags or [])
    for k, v in dict(face_detail=face_detail, face_strength=face_strength, repair_hands=repair_hands, hand_strength=hand_strength).items():
        if v is not None:   # absent = global settings decide (set-and-forget auto-fix)
            body[k] = v
    if init_asset_id:
        body["init"] = {"image_id": init_asset_id}
    j, recs = await _run_job("/api/generate", body, ctx, wait, timeout=3600, kinds=("image",))
    if not wait:
        return [json.dumps({"ok": True, "job_id": j["id"]})]
    fixed = [r["params"]["refine"]["fixed"] for r in recs if (r["params"] or {}).get("refine")]
    notes = [n for r in recs for n in ((r["params"] or {}).get("auto_fix") or {}).get("notes", [])]
    faces = sum(((r["params"] or {}).get("auto_fix") or {}).get("faces", {}).get("found", 0) for r in recs)
    return await _finish({"count": len(recs), **({"regions_repaired": sum(fixed)} if fixed else {}),
                          **({"auto_fix_faces_found": faces} if faces else {}),
                          **({"auto_fix_notes": sorted(set(notes))} if notes else {})}, extra_recs=recs)


@tool()
async def make_sprite(description: str, style: str = "cartoon", size: int = 256, view: str = "front", remove_background: bool = True,
                      pixelate: int = 0, colors: int = 16, outline: int = 0, count: int = 1, seed: int | None = None,
                      auto_fix_faces: bool | None = None, auto_fix_hands: bool | None = None,
                      face_strength: float | None = None, hand_strength: float | None = None,
                      wait: bool = True, ctx: Context = None):
    """[MAKE] A game sprite: generated on a plain background, cut out, trimmed and scaled so its longest side is `size`.
    style: pixel|flat|cartoon|painted|chibi|realistic|anime|lowpoly|dark or free text. view: front|side|back|3q|topdown|isometric.
    pixelate=N makes N-pixel blocks (try 4) with `colors` palette colours; outline=N adds an N px outline.
    auto_fix_faces/hands=None uses the global settings (on by default); True/False overrides per call. Skipped on 1-step models."""
    spec = dict(description=description, style=style, size=size, view=view, remove_background=remove_background, pixelate=pixelate, colors=colors,
                outline=outline, count=min(count, 8), seed=seed, **_auto_spec(auto_fix_faces, auto_fix_hands, face_strength, hand_strength))
    j, recs = await _run_job("/api/game/sprite", spec, ctx, wait, kinds=("asset",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"count": len(recs)}, extra_recs=recs)


@tool()
async def make_icon(description: str, style: str = "cartoon", size: int = 128, frame: str = "rounded", border_color: str = "#f5d76e",
                    background: str = "#2b2f4a", pixelate: int = 0, count: int = 1, seed: int | None = None,
                    auto_fix_faces: bool | None = None, auto_fix_hands: bool | None = None,
                    face_strength: float | None = None, hand_strength: float | None = None,
                    wait: bool = True, ctx: Context = None):
    """[MAKE] An inventory/ability icon: item on a framed plate. frame: rounded|circle|hex|diamond|shield|none.
    auto_fix_faces/hands=None uses the global settings (on by default); True/False overrides per call. Skipped on 1-step models."""
    spec = dict(description=description, style=style, size=size, frame=frame, border_color=border_color, background=background,
                pixelate=pixelate, count=min(count, 8), seed=seed, **_auto_spec(auto_fix_faces, auto_fix_hands, face_strength, hand_strength))
    j, recs = await _run_job("/api/game/icon", spec, ctx, wait, kinds=("asset",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"count": len(recs)}, extra_recs=recs)


@tool()
async def make_texture(description: str, size: int = 512, tileable_axes: str = "both", style: str = "painted", method: str = "inpaint",
                       seed: int | None = None, wait: bool = True, ctx: Context = None):
    """[MAKE] A seamless tileable texture (stone, grass, lava, metal...). tileable_axes: both|x|y. method: inpaint (model
    repaints the seam, best) | blend (fast cross-fade). Returns the tile and a 2x2 tiling preview."""
    spec = dict(description=description, size=size, axes=tileable_axes, style=style, method=method, seed=seed)
    j, recs = await _run_job("/api/game/texture", spec, ctx, wait, kinds=("asset", "sheet"))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"note": "first asset is the tile, second the 2x2 preview"}, extra_recs=recs)


@tool()
async def make_effect(kind: str = "fire", color: str = "orange", frames: int = 12, size: int = 256, loop: bool = True, fps: int = 16,
                      description: str = "", additive: bool = False, seed: int | None = None, width: int | None = None,
                      height: int | None = None, bound: str = "", detail: float = 0.6, procedural: bool | None = None, silhouette: bool | None = None,
                      wait: bool = True, ctx: Context = None):
    """[MAKE] An animated VFX sprite sheet with alpha + atlas JSON + GIF preview.
    kind: fire explosion smoke magic_burst lightning energy_orb slash water_splash ice sparkles poison_cloud heal shield dust impact portal aura.
    Or give description for anything else. color is a word ("electric blue", "toxic green"). frames 4-48.
    Each kind renders on its natural canvas (fire/lightning tall, slash wide), so frames are not square; size is the long side.
    width/height (multiples of 64) override the canvas. bound: "box" (default, fades each edge) | "circle" | "none".
    detail 0-1.5 adds local contrast/sharpening for fine flame tongues. procedural (lightning default True) draws real
    forked bolts with branches and a glow, blended over the AI frames; procedural=False is AI-only. silhouette (fire/aura default True) shapes the sheet into a teardrop flame."""
    spec = dict(kind=kind, color=color, frames=frames, size=size, loop=loop, fps=fps, description=description, additive=additive, seed=seed,
                width=width, height=height, bound=bound, detail=detail)
    if procedural is not None:
        spec["procedural"] = procedural
    if silhouette is not None:
        spec["silhouette"] = silhouette
    j, recs = await _run_job("/api/game/effect", spec, ctx, wait, kinds=("asset", "anim"))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"fps": fps, "loop": loop}, extra_recs=recs)


# ----------------------------------------------------------------------------------------------------- vork (GPU 3D / VFX engine)
@tool()
async def make_vfx(preset: str = "fire", color: str = "", frames: int = 16, size: int = 256, loop: bool = False, fps: int = 12, exposure: float | None = None,
                   samples: int = 24, seed: int | None = None, scene: dict | None = None, sims: list | None = None, sim: dict | None = None,
                   profile: str = "", resolution: list | None = None, duration: float | None = None, start_frame: int = 0, crop: bool | None = None,
                   description: str = "", wait: bool = True, ctx: Context = None):
    """[MAKE] 3D VFX rendered on the GPU by the vork engine (real volumetric simulation, not AI-painted). Transparent sprite sheet + atlas JSON + GIF.
    preset: fire | torch | candle | campfire | inferno | smoke | steam | dark_smoke. color retints it (red, blue, green, purple, cyan, gold, ...). loop=True makes it seamless.
    OR pass scene={vork scene JSON} to render anything vork can draw (3D shots, particles, rigid bodies, 2D motion graphics); sims=[{"solver","options"}]
    runs vork simulators (smoke/particles/rigid/soft) before rendering. frames=1 returns a single PNG. Use vork_help(topic) to learn the scene format
    (start with "index", "sim/smoke", "sim/particles", "materials"). First render compiles shaders and takes minutes; later ones are fast."""
    spec = dict(frames=frames, size=size, loop=loop, fps=fps, samples=samples, description=description)
    if scene is not None:
        spec["scene"] = scene
        if sims:
            spec["sims"] = sims
        if profile:
            spec["profile"] = profile
        if crop is not None:
            spec["crop"] = crop
        if duration:
            spec["duration"] = duration
        spec["start_frame"] = start_frame
    else:
        spec["preset"] = preset
        if sim:
            spec["sim"] = sim
        if profile:
            spec["profile"] = profile
    if color:
        spec["color"] = color
    if exposure is not None:
        spec["exposure"] = exposure
    if seed is not None:
        spec["seed"] = seed
    if resolution:
        spec["resolution"] = resolution
    j, recs = await _run_job("/api/game/vork/render", spec, ctx, wait, timeout=7200, kinds=("asset", "anim"))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"fps": fps, "loop": loop, "engine": "vork"}, extra_recs=recs)


@tool()
async def vork_status(check_gpu: bool = False) -> str:
    """[LEARN] Is the vork 3D/VFX engine installed and usable? Version, binary path, presets, and (check_gpu=True) the GPU it will render on."""
    return _j(await call("GET", f"/api/game/vork/status?probe={'true' if check_gpu else 'false'}", timeout=240))


@tool()
async def vork_help(topic: str = "", all_fields: bool = False) -> str:
    """[LEARN] The vork engine's own reference, written for agents. topic: '' (index), 2d, nodes, materials, lights, cameras, sim/smoke, sim/particles,
    sim/rigid, fog, std, profiles, errors... all_fields=True lists every field of the topic. Read this before authoring a scene for make_vfx(scene=...)."""
    r = await call("GET", f"/api/game/vork/help?topic={urllib.parse.quote(topic)}&all={'true' if all_fields else 'false'}", timeout=90)
    return r["text"]


# ----------------------------------------------------------------------------------------------------- image models
@tool()
async def list_models() -> str:
    """[LEARN] The image models (the Model picker): built-in few-step Stable Diffusion models plus any added from Hugging Face. Shows which is
    active, which are already on disk, their defaults (steps, guidance, sampler) and VRAM. SD-Turbo is the always-available fallback."""
    r = await call("GET", "/api/models")
    return _j({"active": r["active"], "fallback": r["fallback"], "engine": {"state": r["state"], "message": r["message"], "notice": r["notice"]},
               "models": [{k: m.get(k) for k in ("id", "name", "repo", "role", "family_name", "steps", "guidance", "scheduler", "vram_gb", "installed", "active",
                                                 "ref", "speed", "note", "license")} for m in r["models"]]})


@tool()
async def select_model(model: str, wait: bool = True, ctx: Context = None) -> str:
    """[MODEL] Switch the image model (id from list_models, e.g. "dreamshaper-lcm", "sdxs", "sd-turbo"). A model that is not on disk is downloaded from
    Hugging Face first (a few GB). If loading fails the studio falls back to SD-Turbo and says so in `notice`. After switching, use the new model's
    defaults: generate_image(steps=..., guidance=..., scheduler=...) as shown by list_models. Models with ref=false skip reference consistency."""
    r = await call("POST", "/api/models/select", {"id": model}, timeout=60)
    if not wait:
        return _j({"ok": True, "started": r.get("started", True)})
    t0 = time.time()
    while time.time() - t0 < 1800:
        st = await call("GET", "/api/status")
        e = st["engine"]
        if ctx:
            try:
                await ctx.report_progress(int(time.time() - t0), 1800, e["message"])
            except Exception:
                pass
        if e["state"] != "loading":
            break
        await asyncio.sleep(1.5)
    r = await call("GET", "/api/models")
    act = next((m for m in r["models"] if m["active"]), {})
    ok = act.get("id") == model
    return _j({"ok": ok, "active": act.get("id"), "defaults": {k: act.get(k) for k in ("steps", "guidance", "scheduler")}, "state": r["state"],
               "notice": r["notice"], "note": None if ok else "the requested model did not load; SD-Turbo (the fallback) is active"})


@tool()
async def search_models(query: str) -> str:
    """[MODEL] Search Hugging Face for Stable Diffusion 1.x/2.x diffusers models you can add (SDXL/FLUX/SD3 are filtered out: they do not fit this
    engine's VRAM budget). Then add_model(repo)."""
    return _j(await call("GET", f"/api/models/search?q={urllib.parse.quote(query)}", timeout=60))


@tool()
async def add_model(repo: str, name: str = "", steps: int = 4, guidance: float = 0.0, scheduler: str = "euler_a", lora_repo: str = "",
                    lora_weight: str = "", lora_scale: float = 1.0) -> str:
    """[MODEL] Add a Hugging Face model to the picker. repo = "owner/name" of a diffusers Stable Diffusion 1.x/2.x pipeline. Few-step models (LCM, Turbo,
    Hyper) run in 1-8 steps; for an ordinary checkpoint give a few-step LoRA (lora_repo + lora_weight, e.g. latent-consistency/lcm-lora-sdv1-5 /
    pytorch_lora_weights.safetensors with scheduler "lcm"). steps/guidance/scheduler become the model's defaults. Nothing is downloaded until select_model."""
    body = dict(repo=repo, name=name, steps=steps, guidance=guidance, scheduler=scheduler, lora_repo=lora_repo, lora_weight=lora_weight, lora_scale=lora_scale)
    return _j(await call("POST", "/api/models/add", body, timeout=60))


@tool()
async def remove_model(model: str) -> str:
    """[MODEL] Remove a model you added from the picker (built-in models cannot be removed; downloaded files stay in the Hugging Face cache)."""
    return _j(await call("DELETE", f"/api/models/{model}"))


# ----------------------------------------------------------------------------------------------------- global settings
@tool()
async def get_settings() -> str:
    """[SETTINGS] The set-and-forget global defaults: auto_fix_faces / auto_fix_hands (both on by default), face_strength,
    hand_strength, max_faces, max_hands. Generation tools use these whenever their per-call auto-fix arguments are omitted
    (None); an explicit True/False on a call overrides for that call only. On 1-step models (SDXS) auto-fix is always
    skipped with a note, because a partial-strength re-render would smear the region."""
    return _j(await call("GET", "/api/settings"))


@tool()
async def update_settings(auto_fix_faces: bool | None = None, face_strength: float | None = None, max_faces: int | None = None,
                          auto_fix_hands: bool | None = None, hand_strength: float | None = None, max_hands: int | None = None) -> str:
    """[SETTINGS] Change the set-and-forget global defaults; only the arguments you pass change, the rest keep their values.
    Persisted in library/settings.json (the selected model key is preserved). face_strength 0.3-0.8 (low keeps the original
    face, high redraws it) · hand_strength 0.3-0.62 · max_faces/max_hands 1-8. Hands also need a vision model to locate;
    without one the hand pass is skipped with a note in the result. Returns the effective settings."""
    body = {k: v for k, v in dict(auto_fix_faces=auto_fix_faces, face_strength=face_strength, max_faces=max_faces,
                                  auto_fix_hands=auto_fix_hands, hand_strength=hand_strength, max_hands=max_hands).items() if v is not None}
    if not body:
        raise ValueError("pass at least one setting to change")
    return _j(await call("POST", "/api/settings", body))


# ----------------------------------------------------------------------------------------------------- video
@tool()
async def animate_image(asset_id: str, prompt: str = "", motion: str = "", frames: int = 16, strength: float = 0.65, fps: int = 12, loop: str = "loop",
                        steps: int | None = None, seed: int | None = None, wait: bool = True, ctx: Context = None):
    """[VIDEO] Bring a still to life with the video model (AnimateDiff-Lightning, ~10-25 s): hair, cloth, water, clouds and light move while the
    picture stays itself. Returns a GIF and an MP4. strength 0.45 = barely moves, 0.65 = natural (default), 0.8 = lots of motion and the prompt may
    repaint parts. motion = words about HOW things move ("wind in her hair, waves rolling"); prompt = what the picture shows (defaults to the
    image's own prompt). frames 8-32 (16 = native). loop: loop | pingpong | once."""
    spec = dict(asset_id=asset_id, prompt=prompt, motion=motion, frames=frames, strength=strength, fps=fps, loop=loop, steps=steps, seed=seed)
    j, recs = await _run_job("/api/video/animate", spec, ctx, wait, timeout=1800, kinds=("anim",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"fps": fps, "frames": frames}, extra_recs=recs)


@tool()
async def make_video(scene: str, shots: int = 6, arc: str = "cinematic", living: bool = True, trans_frames: int = 8, fps: int = 12, hold_ms: int = 900,
                     style_ids: list[str] | None = None, seed: int | None = None, use_llm: bool = False, settings: dict | None = None, name: str = "",
                     wait: bool = True, ctx: Context = None):
    """[VIDEO] Describe a scene, get a video: plans the shots and cast, paints consistent keyframes, brings each shot to life with the video model
    (living=True), links shots with camera-tracked transitions repainted by the video model, and exports MP4 + GIF + storyboard sheet.
    Takes a few minutes. Returns project_id (edit it with the storyboard tools: edit_shots, update_storyboard, render_storyboard) and the exports.
    settings = any storyboard setting (list_options('storyboard')), e.g. {"alive_strength": 0.7, "trans_video_strength": 0.4, "motion_amount": 0.1}."""
    st = dict(settings or {})
    st.update(motion="alive" if living else st.get("motion", "none"), trans_frames=trans_frames, fps=fps, hold_ms=hold_ms)
    if seed is not None:
        st.update(seed_mode="fixed", seed=seed)
    cat = await catalog()
    st = validate(cat["specs"]["storyboard_settings"], st, "storyboard setting")
    p = await call("POST", "/api/stitch/create", dict(scene=scene, n=max(2, min(shots, 16)), arc=arc, style_ids=style_ids, name=name, use_llm=use_llm, settings=st), timeout=900)
    body = dict(project_id=p["id"], stage="all", reseed=True, assemble=True)
    j, recs = await _run_job("/api/stitch/run", body, ctx, wait, timeout=14400, kinds=("sheet", "anim"))
    d = p["data"]
    if not wait:
        return json.dumps({"ok": True, "project_id": p["id"], "job_id": j["id"]})
    return await _finish({"project_id": p["id"], "shots": [{"caption": x["caption"], "prompt": x["prompt"]} for x in d["shots"]],
                          "note": "the mp4 is the finished video; adjust and re-render with the storyboard tools"}, extra_recs=recs[-6:])


@tool()
async def list_video_models() -> str:
    """[LEARN] The video (motion) models: AnimateDiff-Lightning in 2, 4 and 8 step variants (0.9 GB each, run on a clean SD 1.5 base, ~3-5 GB VRAM
    while a video job runs; the image model is parked on the CPU meanwhile). Shows which is active and which are already on disk."""
    r = await call("GET", "/api/video/models")
    return _j({"active": r["active"], "loaded": r["loaded"], "state": r["state"], "message": r["message"],
               "models": [{k: m.get(k) for k in ("id", "name", "steps", "vram_gb", "installed", "active", "speed", "note", "license")} for m in r["models"]]})


@tool()
async def select_video_model(model: str, wait: bool = True) -> str:
    """[MODEL] Choose the video model (id from list_video_models: lightning-2 fast, lightning-4 default, lightning-8 cleanest). Downloads it the
    first time (~0.9 GB)."""
    await call("POST", "/api/video/select", {"id": model}, timeout=60)
    if wait:
        t0 = time.time()
        while time.time() - t0 < 1800:
            r = await call("GET", "/api/video/models")
            if r["state"] != "loading":
                break
            await asyncio.sleep(1.5)
    return _j(await call("GET", "/api/video/models"))


# ----------------------------------------------------------------------------------------------------- voices (CPU)
@tool()
async def voice_options() -> str:
    """[LEARN] Voice engine status and every choice: emotions, markup, base voices, profile fields and their ranges.
    Speech is Kokoro-82M on the CPU (about 2x faster than real time); Qwen3-ASR-0.6B listens to every line to catch mumbling."""
    st = await call("GET", "/api/voice/status")
    emo = await call("GET", "/api/voice/emotions")
    return _j({"available": st["available"], "installed": st["installed"], "tts_model": st["tts_model"], "listener_model": st["listener_model"],
               "emotions": emo, "markup": st["markup"], "base_voices": st.get("voices"),
               "profile_fields": {"blend": "[[voice, weight], ...] mixes base voices into a new one", "pitch": "-4..4 semitones (also changes voice size; stays natural within about +-3)",
                                  "speed": "0.75..1.3", "tilt": "-3..3 dB dark..bright", "breath": "0..0.3", "grit": "0..0.3 gravelly",
                                  "expressiveness": "0..2 how much emotion and natural variation", "room": "0..0.6 reverb", "pause": "0.3..2.5 gap scale",
                                  "lufs": "-30..-10 loudness"},
               "script_format": "Name (emotion): [tag] line   - one per row, # comments", "setup": None if st["available"] else "python setup_voice.py"})


@tool()
async def voice_design(character: str = "", description: str = "", gender: str = "", seed: int | None = None, overrides: dict | None = None,
                       save: bool = True) -> str:
    """[VOICE] Invent a unique voice for a character from its description (orc -> deep and gravelly, goblin -> small and quick, elf -> light and
    refined). It is kept different from every other character's voice. `character` is a character id or name; with save=True the voice is stored on
    the character. overrides adjusts fields, e.g. {"pitch": -2, "grit": 0.2, "blend": [["bm_george", 0.7], ["am_adam", 0.3]]}.
    Returns the profile; hear it with voice_say."""
    body = {"character": character or None, "description": description, "gender": gender, "seed": seed, "overrides": overrides or {}, "save": save}
    r = await call("POST", "/api/voice/design", body)
    return _j(r)


@tool()
async def voice_adjust(character: str, profile: dict) -> str:
    """[VOICE] Change fields of a character's stored voice (the sliders in the Voice page): pitch speed tilt breath grit expressiveness room pause
    lufs blend. Only the fields you pass change."""
    r = await call("PUT", f"/api/voice/profile/{character}", {"profile": profile})
    return _j(r)


@tool()
async def voice_say(text: str, character: str = "", emotion: str = "", intensity: float = 1.0, auto_emotion: bool = True, qa: bool = True,
                    max_attempts: int = 3, seed: int | None = None, profile: dict | None = None, wait: bool = True, ctx: Context = None):
    """[VOICE] One spoken line as a wav (CPU, ~2-5 s). character: id or name (a voice is designed on first use). Emotions: neutral happy excited sad
    angry fearful whisper shout tender sarcastic tired confident menacing curious (auto-picked from the wording when emotion is empty).
    Inline markup: [angry] switches emotion, [pause 0.6], [breath], [sigh], *emphasis*. With qa=True the line is transcribed by Qwen3-ASR and
    re-rendered (slower, gentler) if words are lost, it clips, or it is off-pace; the report shows every attempt."""
    spec = dict(text=text, character=character or None, emotion=emotion or None, intensity=intensity, auto_emotion=auto_emotion, qa=qa,
                max_attempts=max_attempts, seed=seed, profile=profile)
    j, recs = await _run_job("/api/voice/say", spec, ctx, wait, timeout=1800, kinds=("audio",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"qa": j["extra"].get("qa")}, extra_recs=recs)


@tool()
async def voice_script(script: str, character: str = "", cast: dict | None = None, auto_emotion: bool = True, qa: bool = True, join: bool = True,
                       gap: float = 0.35, seed: int | None = None, max_attempts: int = 3, wait: bool = True, ctx: Context = None):
    """[VOICE] A whole dialogue or a character's voice lines. One row per line: `Name (emotion): [tag] text`; rows without a name use `character`.
    cast gives descriptions for new speakers so their voices fit: {"Grukk": "huge orc blacksmith, he", "Pip": {"description": "goblin", "gender": "male"}}.
    Returns a wav per line plus (join=True) one scene wav with `gap` seconds between lines; the report lists emotion and QA result per line."""
    spec = dict(text=script, character=character or None, cast=cast or {}, auto_emotion=auto_emotion, qa=qa, join=join, gap=gap, seed=seed, max_attempts=max_attempts)
    j, recs = await _run_job("/api/voice/script", spec, ctx, wait, timeout=3600, kinds=("audio",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"report": j["extra"].get("report"), "scene_id": j["extra"].get("scene_id")}, extra_recs=recs)


@tool()
async def voice_check(asset_id: str, text: str = "") -> str:
    """[VOICE] Listen to a voice asset: Qwen3-ASR transcript, word error rate against the intended text, and acoustic measurements
    (duration, loudness, pitch, silences). Use it to verify a line before shipping it."""
    return _j(await call("POST", "/api/voice/check", {"asset_id": asset_id, "text": text}, timeout=600))


# ----------------------------------------------------------------------------------------------------- characters
@tool()
async def create_character(name: str, description: str, style: str = "painted", candidates: int = 3, width: int = 448, height: int = 640,
                           seed: int | None = None, auto_fix_faces: bool | None = None, auto_fix_hands: bool | None = None,
                           face_strength: float | None = None, hand_strength: float | None = None,
                           wait: bool = True, ctx: Context = None):
    """[CHARACTER] Design a character. Produces `candidates` full-body looks; candidate 0 is canonical. Describe visible
    traits (hair, clothes, colours, items) in under ~25 words. style: see make_sprite. Use the returned character_id.
    auto_fix_faces/hands=None uses the global settings (on by default); True/False overrides per call. Skipped on 1-step models."""
    spec = dict(name=name, description=description, style=style, candidates=candidates, width=width, height=height, seed=seed,
                **_auto_spec(auto_fix_faces, auto_fix_hands, face_strength, hand_strength))
    j, recs = await _run_job("/api/game/character", spec, ctx, wait, kinds=("asset",))
    if not wait:
        return json.dumps({"ok": True, "job_id": j["id"]})
    return await _finish({"character_id": j["extra"]["character_id"], "canonical": recs[0]["id"] if recs else None,
                          "note": "candidates are numbered 0..N in order; choose_character_look(character_id, index) to switch"}, extra_recs=recs)


@tool()
async def choose_character_look(character_id: str, candidate_index: int):
    """[CHARACTER] Make a different candidate the canonical look (index from create_character's preview order)."""
    r = await call("POST", f"/api/game/characters/{character_id}/choose", {"index": candidate_index})
    return json.dumps({"ok": True, **r})


@tool()
async def list_characters():
    """[CHARACTER] Characters created so far."""
    return json.dumps(await call("GET", "/api/game/characters"), indent=1)


@tool()
async def character_view(character_id: str, prompt: str, count: int = 1, remove_background: bool = True, max_size: int = 0, consistency: float = 1.0,
                         keep_background: bool = False, also_reference: list[str] | None = None, seed: int | None = None,
                         auto_fix_faces: bool | None = None, auto_fix_hands: bool | None = None,
                         face_strength: float | None = None, hand_strength: float | None = None,
                         wait: bool = True, ctx: Context = None):
    """[CHARACTER] The same character in any pose, outfit, action or expression. prompt e.g. "running", "attack pose with
    sword", "wearing a winter coat", "portrait, laughing". Returns cut-out sprites. consistency 0-1 (1 = strict).
    also_reference: extra asset ids (e.g. a previous view) that guide the pose/outfit a little.
    auto_fix_faces/hands=None uses the global settings (on by default); True/False overrides per call. Skipped on 1-step models."""
    spec = dict(character_id=character_id, prompt=prompt, count=min(count, 8), remove_background=remove_background, max_size=max_size or None,
                consistency=consistency, keep_background=keep_background, also_reference=also_reference or [], seed=seed,
                **_auto_spec(auto_fix_faces, auto_fix_hands, face_strength, hand_strength))
    j, recs = await _run_job("/api/game/character_view", spec, ctx, wait, kinds=("asset",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({"count": len(recs)}, extra_recs=recs)


@tool()
async def character_sheet(character_id: str, views: list[str] | None = None, expressions: list[str] | None = None, max_size: int = 512,
                          seed: int = 0, auto_fix_faces: bool | None = None, auto_fix_hands: bool | None = None,
                          face_strength: float | None = None, hand_strength: float | None = None,
                          wait: bool = True, ctx: Context = None):
    """[CHARACTER] A turnaround/expression atlas. Default views: front, three-quarter, side, back. expressions e.g.
    ["happy","angry","sad"] adds head-and-shoulders portraits. Returns one sheet asset with atlas JSON.
    auto_fix_faces/hands=None uses the global settings (on by default); True/False overrides per call. Skipped on 1-step models."""
    spec = dict(character_id=character_id, views=views, expressions=expressions, max_size=max_size, seed=seed,
                **_auto_spec(auto_fix_faces, auto_fix_hands, face_strength, hand_strength))
    j, recs = await _run_job("/api/game/character_sheet", spec, ctx, wait, timeout=1800, kinds=("sheet",))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({}, extra_recs=recs)


@tool()
async def make_portrait(character_id: str, expression: str = "neutral", shape: str = "circle", size: int = 256, border: int = 0,
                        border_color: str = "#ffffff", seed: int | None = None, ctx: Context = None):
    """[CHARACTER] A head-and-shoulders avatar: renders the character with an expression, then crops the head to a shape
    (circle|rounded|square|hex|diamond|shield) with an optional border."""
    j, recs = await _run_job("/api/game/character_view", dict(character_id=character_id, prompt=f"portrait, head and shoulders, {expression} expression, facing the camera",
                                                              count=1, remove_background=True, seed=seed), ctx, True, kinds=("asset",))
    view = recs[0]
    crop = await call("POST", "/api/game/crop", dict(id=view["id"], mode="head", shape=shape, size=size, border=border, border_color=border_color, padding=0.05))
    return await _finish({"method": crop["info"].get("method"), "source_view": view["id"]}, ids=[a["id"] for a in crop["assets"]])


# ----------------------------------------------------------------------------------------------------- process
@tool()
async def crop_subject(asset_id: str, mode: str = "head", shape: str = "square", size: int = 0, aspect: str = "", padding: float = 0.0,
                       border: int = 0, border_color: str = "#ffffff", box: list[float] | None = None, index: int | str = 0,
                       remove_background: bool = False):
    """[PROCESS] Smart crop. mode: head|face|bust|waist|body|subject|box. shape: square|circle|rounded|hex|diamond|shield.
    size = longest side in px (0 keeps the crop's size). aspect e.g. "1:1","3:4","16:9". padding grows the box (0.1 = 10%).
    box=[x1,y1,x2,y2] as 0-1 fractions for mode 'box'. index picks which face (0 = largest) or "all". Uses the vision
    model to find faces (OpenCV fallback), which can take ~10-20 s."""
    body = dict(id=asset_id, mode=mode, shape=shape, size=size or None, aspect=aspect or None, padding=padding, border=border, border_color=border_color,
                box=box, index=index, remove_background=remove_background)
    r = await call("POST", "/api/game/crop", body)
    return await _finish({"method": r["info"].get("method"), "faces_found": r["info"].get("faces")}, ids=[a["id"] for a in r["assets"]])


@tool()
async def remove_background(asset_id: str, method: str = "auto", tolerance: float = 18.0, trim: bool = True):
    """[PROCESS] Cut the subject out (RGBA). method: auto (flat background: colour fill; busy: the segmentation model once downloaded) | model
    (ISNet segmentation network: finds the main object on ANY background, ~2 s on the CPU, downloads ~170 MB the first time; best quality) | grabcut |
    chroma (key a colour). tolerance 6-40 (colour methods): higher removes more of the background."""
    r = await call("POST", "/api/game/op", dict(id=asset_id, op="remove_background", params=dict(method=method, tolerance=tolerance, trim=trim)))
    return await _finish({"info": r["info"]}, ids=[r["asset"]["id"]])


STYLIZE = ("pixelate outline shadow glow colors quantize normal_map scanlines chromatic_aberration trim pad resize flip rotate tileable_blend")


@tool()
async def stylize(asset_id: str, effect: str, params: dict | None = None):
    """[PROCESS] One-step image operations (CPU, instant). effect and params:
    pixelate {pixel_size|target_width, colors, dither} · outline {color, width, mode: outer|inner} · shadow {dx, dy, blur, opacity, color}
    · glow {color, radius, strength} · colors {hue, saturation, brightness, contrast, tint, tint_strength, grayscale} · quantize {colors, dither}
    · normal_map {strength} · scanlines {spacing, darkness} · chromatic_aberration {shift} · trim {padding} · pad {margin}
    · resize {width|height, fit: contain|cover|stretch, pixel_perfect} · flip {axis: x|y} · rotate {degrees} · tileable_blend {axes}.
    Colours are hex like "#ff8800". Effects that grow the canvas (outline, shadow, glow) add transparent padding."""
    r = await call("POST", "/api/game/op", dict(id=asset_id, op=effect, params=params or {}))
    return await _finish({"effect": effect}, ids=[r["asset"]["id"]])


@tool()
async def animate_sprite(asset_id: str, animation: str = "idle_bob", frames: int = 8, fps: int = 12, amplitude: float = 1.0,
                         color: str = "#ffffff", padding: int | None = None):
    """[PROCESS] Procedural animation of one sprite -> sprite sheet (RGBA) + GIF preview + atlas JSON.
    looping: idle_bob breathe pulse float wobble bounce flip · one-shot: shake hit_flash pop_in fade_in fade_out dissolve_out dissolve_in slide_in.
    amplitude scales the motion; color tints hit_flash / dissolve edges. padding adds transparent room for the motion."""
    body = dict(id=asset_id, animation=animation, frames=frames, fps=fps, amplitude=amplitude, color=color)
    if padding is not None:
        body["pad"] = padding
    r = await call("POST", "/api/game/animate", body)
    recs = await _records([r["sheet"]["id"], r["gif"]["id"]])
    return await _finish({"animation": animation, "fps": fps, "frames": frames, "grid": r["atlas"]["grid"]}, extra_recs=recs)


@tool()
async def pack_spritesheet(asset_ids: list[str], names: list[str] | None = None, columns: int = 0, padding: int = 2, trim: bool = False,
                           power_of_two: bool = False):
    """[PROCESS] Pack sprites into one atlas image + JSON (TexturePacker JSON-hash format and a grid block). names label
    each frame; columns=0 picks a near-square grid; power_of_two pads the sheet to 2^n."""
    r = await call("POST", "/api/game/spritesheet", dict(ids=asset_ids, names=names, columns=columns, padding=padding, trim=trim, pow2=power_of_two))
    return await _finish({"grid": r["atlas"]["grid"], "frames": list(r["atlas"]["frames"])}, ids=[r["sheet"]["id"]])


@tool()
async def compose_layers(layers: list[dict], width: int = 512, height: int = 512, background: str | None = None):
    """[PROCESS] Stack sprites on a canvas. layers: [{"id": asset_id, "x": px, "y": px, "scale": 1.0}, ...] (bottom first).
    background: hex colour or null for transparent."""
    r = await call("POST", "/api/game/layers", dict(layers=layers, width=width, height=height, background=background))
    return await _finish({}, ids=[r["asset"]["id"]])


@tool()
async def frame_icon(asset_id: str, shape: str = "rounded", size: int = 128, border: int = 4, border_color: str = "#f5d76e",
                     background: str = "#2b2f4a", background2: str | None = "#171a2e"):
    """[PROCESS] Put a cut-out sprite on a framed icon plate (shape: rounded|circle|hex|diamond|shield; background2 = gradient)."""
    r = await call("POST", "/api/game/icon_frame", dict(id=asset_id, shape=shape, size=size, border=border, border_color=border_color,
                                                        background=background, background2=background2))
    return await _finish({}, ids=[r["asset"]["id"]])


@tool()
async def make_tileable(asset_id: str, axes: str = "both", method: str = "inpaint", prompt: str = "", wait: bool = True,
                        ctx: Context = None):
    """[PROCESS] Make an existing image tile seamlessly (axes: both|x|y). method inpaint repaints the seam with the model;
    blend cross-fades (fast, noisy textures only). Returns the tile and a 2x2 preview."""
    j, recs = await _run_job("/api/game/tileable", dict(id=asset_id, axes=axes, method=method, prompt=prompt), ctx, wait, kinds=("asset", "sheet"))
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({}, extra_recs=recs)


# ----------------------------------------------------------------------------------------------------- AI edits
@tool()
async def repair_image(asset_id: str, regions: list[str] | None = None, strength: float | None = None, tries: int | None = None, verify: str | None = None,
                       leash: float | None = None, max_regions: int | None = None, criteria: dict | None = None, scope: str | None = None,
                       attempts: int | None = None, time_budget: int | None = None, fingers: int = 0, eyes: int = 0, careful: bool = False,
                       wait: bool = True, ctx: Context = None) -> list:
    """[EDIT] The quality loop on an existing image: a vision model finds faces/hands/feet and each is re-rendered at full resolution
    (every setting of the Quality loop panel). regions: face|hand|foot. strength 0.3-0.62 (repair intensity) · leash 3-10 (change limit; lower = more
    conservative) · tries 1-4 · verify metrics|vision (careful) · max_regions · scope failing|all · attempts 1-6 · time_budget 60-600 s.
    criteria = what counts as FIXED: {"hand": [{"type":"count","what":"fingers","min":5,"max":5}, {"type":"yesno","question":"Any merged fingers?","expect":false}],
    "face": [...]} (presets: list_options('criteria')). Shorthands: fingers=5, eyes=2. Rules are confirmed by two agreeing views, ~30-90 s per region."""
    cat = await catalog()
    q: dict = {"enabled": True, "regions": regions or ["face", "hand"], "verify": "vision" if careful else "metrics"}
    given = dict(strength=strength, tries=tries, verify=verify, leash=leash, max_regions=max_regions, scope=scope, attempts=attempts, time_budget=time_budget)
    q.update(validate(cat["specs"]["quality"], {k: v for k, v in given.items() if v is not None}, "quality field"))
    crit = {k: list(v) for k, v in (criteria or {}).items()}
    if fingers:
        crit.setdefault("hand", []).append({"type": "count", "what": "fingers", "min": fingers, "max": fingers})
    if eyes:
        crit.setdefault("face", []).append({"type": "count", "what": "eyes", "min": eyes, "max": eyes})
    if crit:
        q["criteria"] = {k: [{**r, "enabled": True} for r in v] for k, v in crit.items()}
        q.setdefault("scope", "failing")
        q.setdefault("attempts", 3)
        q.setdefault("time_budget", 300)
    j, recs = await _run_job("/api/refine", dict(ids=[asset_id], quality=q), ctx, wait, timeout=3600)
    if not wait:
        return [json.dumps({"ok": True, "job_id": j["id"]})]
    if not recs:
        return [json.dumps({"ok": True, "note": "nothing needed repair (or no faces/hands found)", "id": asset_id})]
    rep = recs[0]["params"].get("refine", {})
    return await _finish({"fixed": rep.get("fixed"), "already_fine": rep.get("ok"), "unmet": rep.get("unmet"), "detector": rep.get("detector")}, extra_recs=recs)


def _mask_data_url(box, boxes, mask_png_base64) -> str:
    """A data-URL mask from fractional boxes [x1,y1,x2,y2] (0-1) or an exact PNG."""
    if mask_png_base64:
        return mask_png_base64 if mask_png_base64.startswith("data:") else "data:image/png;base64," + mask_png_base64
    rects = boxes or ([box] if box else [])
    if not rects:
        raise ValueError("give box=[x1,y1,x2,y2], boxes=[...] or mask_png_base64")
    m = Image.new("L", (512, 512), 0)
    for x1, y1, x2, y2 in rects:
        m.paste(255, (int(x1 * 512), int(y1 * 512), int(x2 * 512), int(y2 * 512)))
    buf = io.BytesIO()
    m.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@tool()
async def improve_faces(asset_id: str, strength: float = 0.5, max_faces: int = 4, wait: bool = True, ctx: Context = None) -> list:
    """[EDIT] Face detail pass (Edit > Faces): finds the faces in a picture and re-renders each at full resolution, then blends it back. In a medium or
    full-body shot a face is only 20-40 px wide, which Stable Diffusion draws as wax with odd eyes; this fixes it in ~10 s with no vision model.
    Faces that are already large are left alone. strength 0.3-0.8: low keeps the original face, high redraws it. Generation does this
    automatically when auto_fix_faces is on (get_settings/update_settings); here it is for any existing picture."""
    j, recs = await _run_job("/api/tools/facefix", dict(id=asset_id, strength=strength, max_faces=max_faces), ctx, wait)
    return [json.dumps({"ok": True, "job_id": j["id"]})] if not wait else await _finish({"note": "faces re-rendered at full resolution"}, extra_recs=recs)


@tool()
async def add_sticker(asset_id: str, prompt: str = "", sticker_asset_id: str = "", box: list[float] | None = None, boxes: list[list[float]] | None = None,
                      mask_png_base64: str = "", rotate: float = 0, scale: float = 1.0, flip: bool = False, anchor: str = "center", shadow: float = 0.35,
                      harmonize: float = 0.3, match: float = 0.35, count: int = 1, seed: int | None = None, wait: bool = True, ctx: Context = None) -> list:
    """[EDIT] Add something to a picture as a STICKER: generates it separately from `prompt` (a clean single object on plain white), cuts it out,
    fits it into the area (box=[x1,y1,x2,y2] as 0-1 fractions, or mask_png_base64), matches its colours to the scene, adds a contact shadow and lets the
    model blend a thin band around it. Far more reliable than painting new content for objects, animals, props. sticker_asset_id uses an existing library
    image instead (a transparent PNG as is, or any picture with its background removed): place the same sticker in many pictures.
    rotate -45..45 · scale 0.4-1.6 · anchor center|bottom (bottom = stands on the lower edge of the area) · shadow 0-0.8 · harmonize 0-0.5 (0 = pure
    paste) · match 0-1 colour matching. Returns the new picture and, when generated, the sticker itself as a transparent asset."""
    mask = _mask_data_url(box, boxes, mask_png_base64)
    spec = dict(id=asset_id, mask=mask, prompt=prompt, sticker_id=sticker_asset_id or None, rotate=rotate, scale=scale, flip=flip, anchor=anchor, shadow=shadow,
                harmonize=harmonize, match=match, count=min(count, 4), seed=seed)
    j, recs = await _run_job("/api/tools/sticker", spec, ctx, wait)
    return [json.dumps({"ok": True, "job_id": j["id"]})] if not wait else await _finish({"note": "first asset is the new picture; a generated sticker follows as a transparent PNG"}, extra_recs=recs)


@tool()
async def edit_region(asset_id: str, prompt: str = "", box: list[float] | None = None, boxes: list[list[float]] | None = None, mask_png_base64: str = "",
                      creativity: float = 0.9, context: float = 0.25, count: int = 1, keep_style: bool = True, seamless: bool = True, wait: bool = True,
                      ctx: Context = None) -> list:
    """[EDIT] The Edit › Paint tool: change only part of an image. Give the area as box=[x1,y1,x2,y2] (0-1 fractions), several boxes, or an exact
    mask_png_base64 (white = change; any size, same aspect). prompt = what should be there (empty = just re-render).
    creativity 0.4-1: >= 0.9 paints new content that blends with the surroundings, lower reworks what is there · context 0.15-0.8 = how much
    surrounding image the model sees · count 1-4 variants · keep_style keeps the picture's look (its style tags, never its old scene text) ·
    seamless blends the new paint into the lighting of its surroundings. To ADD an object reliably, use add_sticker instead."""
    mask = _mask_data_url(box, boxes, mask_png_base64)
    spec = dict(id=asset_id, mask=mask, prompt=prompt, strength=creativity, context=context, count=min(count, 4), blend_original=keep_style, seamless=seamless)
    j, recs = await _run_job("/api/tools/edit", spec, ctx, wait)
    return [json.dumps({"ok": True, "job_id": j["id"]})] if not wait else await _finish({}, extra_recs=recs)


@tool()
async def extend_canvas(asset_id: str, left: int = 0, top: int = 0, right: int = 0, bottom: int = 0, to_aspect: str = "", prompt: str = "",
                        wait: bool = True, ctx: Context = None) -> list:
    """[EDIT] Edit › Extend (outpaint): grow the image by px on each side (0-768) and paint a seamless continuation. to_aspect ("16:9", "21:9",
    "4:3", "1:1", "9:16") computes the extension for you (like the UI's aspect chips). prompt describes what is out there."""
    if to_aspect:
        rec = await call("GET", f"/api/images/{asset_id}")
        a = {"16:9": 16 / 9, "21:9": 21 / 9, "4:3": 4 / 3, "3:4": 3 / 4, "3:2": 3 / 2, "2:3": 2 / 3, "1:1": 1.0, "9:16": 9 / 16}.get(to_aspect)
        if not a:
            raise ValueError("to_aspect must be one of 16:9, 21:9, 4:3, 3:4, 3:2, 2:3, 1:1, 9:16")
        w, h = rec["w"], rec["h"]
        left = top = right = bottom = 0
        if w / h < a:
            left = right = max(0, min(768, round((h * a - w) / 2 / 64) * 64))
        else:
            top = bottom = max(0, min(768, round((w / a - h) / 2 / 64) * 64))
    j, recs = await _run_job("/api/tools/extend", dict(id=asset_id, left=left, top=top, right=right, bottom=bottom, prompt=prompt), ctx, wait)
    return [json.dumps({"ok": True, "job_id": j["id"]})] if not wait else await _finish({"extended": [left, top, right, bottom]}, extra_recs=recs)


@tool()
async def upscale_image(asset_id: str, scale: float = 2.0, detail: float = 0.4, sharpen: float = 0.2, wait: bool = True,
                        ctx: Context = None):
    """[EDIT] Enlarge up to 4096 px with a tiled detail pass (seamless). detail 0.2-0.6: higher invents more texture."""
    j, recs = await _run_job("/api/tools/upscale", dict(id=asset_id, scale=scale, strength=detail, sharpen=sharpen), ctx, wait)
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({}, extra_recs=recs)


@tool()
async def make_variations(asset_id: str, count: int = 4, strength: float = 0.5, spread: float = 0.2, wait: bool = True,
                          ctx: Context = None):
    """[EDIT] Explore around an image: low strength = subtle, high = new compositions with the same idea."""
    j, recs = await _run_job("/api/tools/variations", dict(id=asset_id, count=min(count, 12), strength=strength, spread=spread), ctx, wait)
    return json.dumps({"ok": True, "job_id": j["id"]}) if not wait else await _finish({}, extra_recs=recs)


# ----------------------------------------------------------------------------------------------------- storyboard
@tool()
async def plan_storyboard(scene: str = "", shots: int = 6, arc: str = "cinematic", style_ids: list[str] | None = None, name: str = "",
                          use_llm: bool = False, settings: dict | None = None, demo: bool = False) -> str:
    """[STORY] Plan a multi-shot scene (cast, setting, one prompt per shot) as a storyboard project; returns project_id.
    shots 2-16 · arc cinematic|turnaround|time|seasons|comic|journey · use_llm=True lets the local language model write the beats (~1 min)
    · style_ids · settings = any storyboard setting (list_options('storyboard')) · demo=True loads the ready-made 'Lantern Keeper' story."""
    if demo:
        p = await call("POST", "/api/stitch/demo")
    else:
        cat = await catalog()
        st = validate(cat["specs"]["storyboard_settings"], settings or {}, "storyboard setting")
        if arc not in cat["lib"]["arcs"]:
            raise ValueError(f"arc must be one of {sorted(cat['lib']['arcs'])}")
        p = await call("POST", "/api/stitch/create", dict(scene=scene, n=max(2, min(shots, 16)), arc=arc, style_ids=style_ids, name=name, use_llm=use_llm, settings=st), timeout=900)
    d = p["data"]
    return _j({"ok": True, "project_id": p["id"], "name": p["name"], "cast": [{"name": c["name"], "kind": c["kind"], "desc": c["desc"]} for c in d["cast"]],
               "shots": [{"caption": s["caption"], "prompt": s["prompt"]} for s in d["shots"]]})


@tool()
async def render_storyboard(project_id: str, stage: str = "all", shot_indices: list[int] | None = None, reseed: bool | None = None, assemble: bool = True,
                            cast_names: list[str] | None = None, wait: bool = True, ctx: Context = None) -> list:
    """[STORY] Run the storyboard pipeline (the Generate / Keyframes only / Transitions only / Cast looks buttons).
    stage: all | cast | keyframes | animate (living shots only) | transitions. shot_indices (0-based) restricts to those shots and their adjoining transitions — with reseed=True
    that is the per-shot re-roll button. cast_names limits stage='cast' to those elements. assemble=False skips GIF/MP4/sheet export."""
    cast_ids = None
    if cast_names:
        d = (await call("GET", f"/api/projects/{project_id}"))["data"]
        by = {c["name"]: c["id"] for c in d["cast"]}
        missing = [n for n in cast_names if n not in by]
        if missing:
            raise ValueError(f"unknown cast {missing}; have {sorted(by)}")
        cast_ids = [by[n] for n in cast_names]
    body = dict(project_id=project_id, stage=stage, indices=shot_indices, reseed=(reseed if reseed is not None else (stage in ("all", "keyframes") and not shot_indices)),
                assemble=assemble, cast_ids=cast_ids)
    j, recs = await _run_job("/api/stitch/run", body, ctx, wait, timeout=7200, kinds=("sheet", "anim", "keyframe", "cast"))
    return [json.dumps({"ok": True, "job_id": j["id"]})] if not wait else await _finish({"project_id": project_id, "stage": stage}, extra_recs=recs[-8:])


@tool()
async def get_storyboard(project_id: str, full: bool = False) -> list:
    """[STORY] State of a storyboard: shots, keyframe ids, exports. full=True returns everything editable: settings, cast, per-pair overrides."""
    p = await call("GET", f"/api/projects/{project_id}")
    d = p["data"]
    names = {c["id"]: c["name"] for c in d["cast"]}
    ids = [s["image_id"] for s in d["shots"] if s.get("image_id")] + list((d.get("outputs") or {}).values())
    body = {"name": p["name"], "scene": d["scene"], "anchor": d.get("anchor"),
            "shots": [{"i": i, "caption": s["caption"], "prompt": s["prompt"], "cast": [names.get(c, c) for c in s.get("cast", [])], "motion": s.get("motion"),
                       "keyframe": s.get("image_id"), "transition_frames": len((d.get("trans") or {}).get(str(i), [])), "transition": (d.get("trans_info") or {}).get(str(i))}
                      for i, s in enumerate(d["shots"])],
            "outputs": d.get("outputs")}
    if full:
        body.update(settings=d["settings"], pair_overrides=d.get("pair_overrides", {}),
                    cast=[{"name": c["name"], "kind": c["kind"], "desc": c["desc"], "look": c.get("ref_image_id"), "candidates": c.get("candidates", [])} for c in d["cast"]])
    return await _finish(body, ids=ids[:12])


# ----------------------------------------------------------------------------------------------------- jobs + export
@tool()
async def wait_for_job(job_id: str, timeout_s: int = 600, ctx: Context = None):
    """[JOBS] Wait for a job started with wait=False; returns its assets."""
    j = await _wait({"id": job_id}, ctx, timeout_s)
    recs = await _records(j["results"])
    return await _finish({"job_id": job_id, "extra": j["extra"]}, extra_recs=recs)


@tool()
async def cancel_job(job_id: str):
    """[JOBS] Stop a running or queued job."""
    await call("POST", f"/api/jobs/{job_id}/cancel")
    return json.dumps({"ok": True})


@tool()
async def export_assets(asset_ids: list[str], folder: str = "assets", format: str = "png", names: list[str] | None = None, scale: float = 1.0,
                        pixel_perfect: bool = False, include_atlas: bool = True):
    """[EXPORT] Write assets to disk for your game. Files go under the studio's export directory (library/exports, or the
    STUDIO_EXPORT_DIR the studio was started with) in `folder`. format: png|webp|jpg. scale resizes (pixel_perfect = nearest
    neighbour, right for pixel art). Sprite sheets also get their .json atlas. Returns the written paths."""
    r = await call("POST", "/api/game/export", dict(ids=asset_ids, folder=folder, format=format, names=names, scale=scale, pixel_perfect=pixel_perfect,
                                                    include_atlas=include_atlas))
    return json.dumps({"ok": True, **r}, indent=1)


# ----------------------------------------------------------------------------------------------------- options, prompts, presets
@tool()
async def list_options(section: str = "") -> str:
    """[LEARN] Every choice and range the studio accepts (what each slider/dropdown in the web UI allows). Call without arguments for the
    index. Sections: styles, examples, schedulers, effects, motions, arcs, create, quality, criteria, adjust, looks, transform, edit, storyboard,
    shots, pairs, compose, sizes, game (sprite styles/views/animations/crop modes/shapes)."""
    cat = await catalog()
    lib, game, sp = cat["lib"], cat["game"], cat["specs"]
    sections = {
        "styles": [{"id": x["id"], "category": x["cat"], "name": x["name"], "text": x["text"]} for x in lib["styles"]],
        "examples": lib["examples"], "schedulers": lib["schedulers"], "effects": lib["effects"], "motions": lib["motions"], "arcs": lib["arcs"],
        "create": sp["create"], "quality": {"fields": sp["quality"], "defaults": sp["quality_defaults"]}, "criteria": sp["criteria_presets"],
        "adjust": sp["adjust"], "looks": sp["adjust_looks"], "transform": sp["transform"], "edit": sp["edit"], "storyboard": sp["storyboard_settings"],
        "shots": sp["shot_fields"], "pairs": sp["pair_override_fields"], "compose": sp["compose"], "sizes": {"presets": sp["sizes"], "aspects": sp["aspects"]},
        "game": {k: game[k] for k in ("styles", "views", "effects", "animations", "crop_modes", "shapes", "ops")},
    }
    if not section:
        return _j({"sections": list(sections), "hint": "list_options('create') shows every Create control with ranges; 'storyboard' every storyboard slider"})
    if section not in sections:
        raise ValueError(f"unknown section. Choose from {list(sections)}")
    return _j(sections[section])


@tool()
async def enhance_prompt(text: str, mode: str = "expand") -> str:
    """[LEARN] The Create page's Enhance button: the local language model rewrites an idea as a rich SD-Turbo prompt (mode 'expand'),
    or writes 4 alternatives ('variations'). ~10-30 s on CPU."""
    r = await call("POST", "/api/assist", {"text": text, "mode": mode}, timeout=600)
    return r["text"]


@tool()
async def count_tokens(text: str) -> str:
    """[LEARN] The prompt token counter. The model reads ~75 tokens; anything beyond is ignored."""
    r = await call("POST", "/api/tokens", {"text": text})
    return _j({**r, "over_limit": r["tokens"] > r["limit"]})


@tool()
async def presets(action: str = "list", name: str = "", settings: dict | None = None) -> str:
    """[LEARN] The Create page's presets. action: list | get | save | delete. settings (for save) uses the Create fields (prompt, styles
    [{id,weight}], negative, width, height, steps, guidance, scheduler, clip_skip, seed_mode, seed, count, matrix, strength, hires, quality).
    Apply one with generate_image(preset=name)."""
    lib = await call("GET", "/api/library-data")
    if action == "list":
        return _j(sorted(lib["presets"]))
    if action == "get":
        return _j(lib["presets"].get(name) or f"no preset '{name}'")
    if not name:
        raise ValueError("name is required")
    if action == "save":
        cat = await catalog()
        validate(cat["specs"]["create"], settings or {}, "preset field")
        await call("PUT", f"/api/presets/{name}", settings or {})
        return _j({"ok": True, "saved": name})
    if action == "delete":
        await call("DELETE", f"/api/presets/{name}")
        return _j({"ok": True, "deleted": name})
    raise ValueError("action must be list|get|save|delete")


# ----------------------------------------------------------------------------------------------------- library
@tool()
async def list_tags() -> str:
    """[LEARN] All tags in the library with how many assets use each (the Gallery tag chips)."""
    return _j(await call("GET", "/api/tags"))


@tool()
async def delete_assets(asset_ids: list[str]) -> str:
    """[LEARN] Move assets to the trash (library/trash). Children keep working; originals referenced by `parent` are not removed."""
    r = await call("POST", "/api/images/bulk", {"ids": asset_ids, "action": "delete"})
    return _j({"ok": True, "deleted": r["count"]})


@tool()
async def get_generation_settings(asset_id: str) -> str:
    """[LEARN] The exact prompt and settings an image was made with (the lightbox's metadata / Reuse settings). Pass the id to
    generate_image(reuse_settings_from=id) to restore them with the seed locked."""
    r = await call("GET", f"/api/images/{asset_id}")
    p = r["params"]
    return _j({"prompt": p.get("base_prompt") or r["prompt"], "final_prompt": r["prompt"], "negative": r["negative"], "seed": r["seed"], "width": p.get("width", r["w"]),
               "height": p.get("height", r["h"]), "steps": p.get("steps"), "guidance": p.get("guidance"), "scheduler": p.get("scheduler"), "clip_skip": p.get("clip_skip"),
               "styles": p.get("styles"), "hires": p.get("hires"), "gen_ms": r["gen_ms"], "tool": p.get("tool"), "parent": r["parent"]})


@tool()
async def import_image(path: str = "", base64_data: str = "", filename: str = "imported.png") -> list:
    """[LEARN] Bring an existing picture into the library so every tool can use it (Edit › Choose image › Upload). Give a file path on
    this machine or base64 image data. Returns the new asset id."""
    if path:
        p = Path(path)
        if not p.is_file():
            raise ValueError(f"no such file: {path}")
        data, filename = p.read_bytes(), p.name
    elif base64_data:
        data = base64.b64decode(base64_data.split(",", 1)[-1])
    else:
        raise ValueError("give path or base64_data")
    await asyncio.to_thread(ensure_studio)
    up = (await asyncio.to_thread(_http, "POST", "/api/upload", files={"file": (filename, data, "image/png")})).json()
    rec = await call("POST", "/api/import", {"upload_id": up["upload_id"]})
    return await _finish({}, extra_recs=[rec])


@tool()
async def compose_sheet(asset_ids: list[str], layout: str = "grid", cols: int = 4, cell: int = 384, gutter: int = 16, border: int = 0, radius: int = 0,
                        captions: bool = False, bg: str = "#0e0e14", title: str = "", as_gif: bool = False, fps: int = 8) -> list:
    """[PROCESS] The Gallery's Compose dialog: contact sheet / comic page / sprite sheet / GIF from several assets.
    layout: grid | filmstrip | column | comic | sprite · cols 1-12 · cell 128-768 px · gutter 0-48 · border 0-12 · radius 0-40 · captions = prompt captions
    · as_gif plays the images in order at fps (1-30). For game atlases with JSON use pack_spritesheet."""
    cat = await catalog()
    validate(cat["specs"]["compose"], {"layout": layout, "cols": cols, "cell": cell, "gutter": gutter, "border": border, "radius": radius, "fps": fps}, "compose field")
    body = dict(ids=asset_ids, layout=layout, cols=cols, cell=cell, gutter=gutter, border=border, radius=radius, captions=captions, bg=bg, title=title or None, fps=fps)
    if as_gif:
        body["kind"] = "gif"
    rec = await call("POST", "/api/compose", body)
    return await _finish({}, extra_recs=[rec])


# ----------------------------------------------------------------------------------------------------- edit panel: adjust / transform / inspect
@tool()
async def adjust_image(asset_id: str, look: str = "", exposure: float | None = None, brightness: float | None = None, contrast: float | None = None,
                       highlights: float | None = None, shadows: float | None = None, saturation: float | None = None, hue: float | None = None,
                       temperature: float | None = None, tint: float | None = None, clarity: float | None = None, sharpen: float | None = None,
                       vignette: float | None = None, grain: float | None = None) -> list:
    """[PROCESS] Edit › Adjust: colour grading with all 13 sliders (0 = unchanged). exposure -2..2 · brightness/contrast/highlights/shadows/saturation/
    temperature/tint/clarity -1..1 · hue -180..180 · sharpen/vignette/grain 0..1. look applies a named grade first (Cinematic, Warm film, Punchy,
    Faded, Mono, Cool night); any slider you pass overrides it."""
    cat = await catalog()
    vals = dict(exposure=exposure, brightness=brightness, contrast=contrast, highlights=highlights, shadows=shadows, saturation=saturation, hue=hue,
                temperature=temperature, tint=tint, clarity=clarity, sharpen=sharpen, vignette=vignette, grain=grain)
    params = validate(cat["specs"]["adjust"], {k: v for k, v in vals.items() if v is not None}, "adjust slider")
    if look and look not in cat["specs"]["adjust_looks"]:
        raise ValueError(f"look must be one of {sorted(cat['specs']['adjust_looks'])}")
    rec = await call("POST", "/api/tools/adjust", dict(id=asset_id, params=params, look=look or None))
    return await _finish({"look": look or None, "params": params}, extra_recs=[rec])


@tool()
async def transform_image(asset_id: str, rotate: float = 0, flip_h: bool = False, flip_v: bool = False, crop_aspect: str = "", crop_box: list[float] | None = None,
                          resize_w: int = 0) -> list:
    """[PROCESS] Edit › Crop: rotate (degrees clockwise; 90/180/270 lossless), flip horizontal/vertical, centre-crop to an aspect ratio
    (1:1 4:3 3:4 3:2 2:3 16:9 9:16 21:9) or to crop_box=[x1,y1,x2,y2] (0-1 fractions), then resize to a width (keeps aspect). Applied in that order."""
    ops = {"rotate": rotate, "flip_h": flip_h, "flip_v": flip_v, "crop_aspect": crop_aspect or None, "crop_box": crop_box, "resize_w": resize_w or 0}
    rec = await call("POST", "/api/tools/transform", dict(id=asset_id, ops=ops))
    return await _finish({"ops": {k: v for k, v in ops.items() if v}}, extra_recs=[rec])


@tool()
async def inspect_image(asset_id: str, kinds: list[str] | None = None) -> list:
    """[EDIT] Locate faces, hands, feet or whole people (the lightbox's 'Locate faces & hands'). Returns boxes as 0-1 fractions plus a preview
    with the boxes drawn. Uses the vision model (10-20 s); falls back to OpenCV faces. Feed a box to edit_region or crop_subject(mode='box')."""
    r = await call("POST", "/api/inspect", {"id": asset_id, "kinds": kinds or ["face", "hand", "foot"]}, timeout=600)
    rec = await call("GET", f"/api/images/{asset_id}")
    im = await asyncio.to_thread(lambda: _fetch_image(rec).convert("RGBA"))
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    colors = {"face": (255, 80, 120), "hand": (80, 255, 140), "foot": (80, 180, 255), "person": (255, 220, 80)}
    for g in r["regions"]:
        b = g["box"]
        box = [b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height]
        d.rectangle(box, outline=colors.get(g["kind"], (255, 255, 255)), width=max(2, im.width // 200))
        d.text((box[0] + 3, box[1] + 2), g["kind"], fill=(255, 255, 255))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return [_j({"ok": True, "source": r["source"], "regions": [{"kind": g["kind"], "box": [round(v, 3) for v in g["box"]]} for g in r["regions"]]}),
            MCPImage(data=buf.getvalue(), format="jpeg")]


@tool()
async def vision_model(action: str = "list", model: str = "") -> str:
    """[EDIT] The vision model used for locating regions and checking criteria (any vision-capable model served by Ollama).
    action: list (available + current) | set (choose `model`)."""
    if action == "set":
        return _j(await call("PUT", "/api/inspector", {"model": model}))
    return _j(await call("GET", "/api/inspector"))


@tool()
async def unload_language_model() -> str:
    """[JOBS] Free the memory used by the local language model (planner / Enhance) after using plan_storyboard(use_llm) or enhance_prompt."""
    await call("POST", "/api/llm/unload")
    return _j({"ok": True})


@tool()
async def list_jobs(limit: int = 15) -> str:
    """[JOBS] Recent and running jobs (the queue drawer): state, progress, message."""
    jobs = await call("GET", "/api/jobs")
    return _j([{k: j[k] for k in ("id", "title", "state", "done", "total", "message", "error")} for j in jobs[-limit:]])


@tool()
async def get_character(character_id: str) -> list:
    """[CHARACTER] A character's description, style, canonical look, candidates and every view made so far."""
    c = await call("GET", f"/api/game/characters/{character_id}")
    d = c["data"]
    ids = [d["canonical_id"]] + [v["id"] for v in d.get("views", [])][:10]
    return await _finish({"name": c["name"], "description": d["description"], "style": d["style"], "canonical": d["canonical_id"], "candidates": d["candidates"],
                          "views": d.get("views", [])}, ids=ids)


@tool()
async def delete_character(character_id: str) -> str:
    """[CHARACTER] Remove a character record (its images stay in the library)."""
    await call("DELETE", f"/api/game/characters/{character_id}")
    return _j({"ok": True})


# ----------------------------------------------------------------------------------------------------- storyboard editing
async def _project(project_id: str) -> dict:
    return await call("GET", f"/api/projects/{project_id}")


async def _save_project(p: dict) -> dict:
    return await call("PUT", "/api/projects", {"id": p["id"], "name": p["name"], "data": p["data"]})


def _clear_outputs(d: dict):
    d["outputs"] = None


@tool()
async def list_storyboards() -> str:
    """[STORY] Saved storyboard projects (the project dropdown)."""
    return _j([{"project_id": p["id"], "name": p["name"]} for p in await call("GET", "/api/projects")])


@tool()
async def update_storyboard(project_id: str, name: str | None = None, scene: str | None = None, anchor: str | None = None, settings: dict | None = None,
                            pair_overrides: dict | None = None) -> str:
    """[STORY] Change a storyboard's name, scene text, setting anchor, any of its settings (every slider in the Storyboard panels — see
    list_options('storyboard')), and per-transition overrides: pair_overrides={"0": {"method":"effect","effect":"wipe_right","frames":6}, "2": {"frames":0}}
    (key = shot index the transition leaves; null removes an override). settings are merged; settings.quality merges field by field."""
    cat = await catalog()
    p = await _project(project_id)
    d = p["data"]
    if name is not None:
        p["name"] = name
    if scene is not None:
        d["scene"] = scene
    if anchor is not None:
        d["anchor"] = anchor
    if settings:
        st = validate(cat["specs"]["storyboard_settings"], settings, "storyboard setting")
        if "quality" in st and isinstance(st["quality"], dict):
            st["quality"] = {**d["settings"].get("quality", {}), **validate(cat["specs"]["quality"], st["quality"], "quality field")}
        d["settings"].update(st)
    if pair_overrides is not None:
        ov = d.setdefault("pair_overrides", {})
        for k, v in pair_overrides.items():
            if v is None:
                ov.pop(str(k), None)
            else:
                ov[str(k)] = validate(cat["specs"]["pair_override_fields"], v, "pair override")
    await _save_project(p)
    return _j({"ok": True, "settings_changed": sorted(settings or {}), "pair_overrides": d.get("pair_overrides", {}),
               "note": "re-run render_storyboard (stage 'transitions' / 'keyframes') for changes to show"})


@tool()
async def edit_shots(project_id: str, operations: list[dict]) -> str:
    """[STORY] Edit the shot list (the shot cards). operations, applied in order:
    {"op":"set","index":0,"caption":"..","prompt":"..","cast":["Mara","Lantern"],"motion":"zoom_in"} ·
    {"op":"add","after":1,"caption":"..","prompt":"..","cast":[..]} (after=-1 prepends; default appends) · {"op":"remove","index":2} · {"op":"move","index":3,"to":0}.
    Prompts may use @CastName. Editing a prompt keeps its keyframe until you re-render that shot (render_storyboard shot_indices=[i], reseed=True)."""
    cat = await catalog()
    p = await _project(project_id)
    d = p["data"]
    by = {c["name"]: c["id"] for c in d["cast"]}

    def ids(names):
        bad = [n for n in names if n not in by]
        if bad:
            raise ValueError(f"unknown cast {bad}; have {sorted(by)}")
        return [by[n] for n in names]
    for op in operations:
        kind = op.get("op")
        if kind == "set":
            s = d["shots"][op["index"]]
            for k in ("caption", "prompt"):
                if k in op:
                    s[k] = op[k]
            if "cast" in op:
                s["cast"] = ids(op["cast"])
            if "motion" in op:
                s["motion"] = validate({"motion": cat["specs"]["shot_fields"]["motion"]}, {"motion": op["motion"]}, "shot field")["motion"]
        elif kind == "add":
            at = op.get("after", len(d["shots"]) - 1) + 1
            d["shots"].insert(at, {"caption": op.get("caption", f"Shot {at + 1}"), "prompt": op.get("prompt", "medium shot, "), "seed": None, "image_id": None,
                                   "cast": ids(op.get("cast", []))})
            d["trans"], d["outputs"] = {}, None
        elif kind == "remove":
            d["shots"].pop(op["index"])
            d["trans"], d["outputs"] = {}, None
        elif kind == "move":
            sh = d["shots"].pop(op["index"])
            d["shots"].insert(op["to"], sh)
            d["trans"], d["outputs"] = {}, None
        else:
            raise ValueError("op must be set|add|remove|move")
    await _save_project(p)
    return _j({"ok": True, "shots": [{"i": i, "caption": s["caption"], "prompt": s["prompt"]} for i, s in enumerate(d["shots"])]})


@tool()
async def edit_cast(project_id: str, operations: list[dict]) -> str:
    """[STORY] Edit the story bible (the Cast panel). operations:
    {"op":"add","name":"Rex","kind":"character|prop|setting","desc":"fixed visual description"} · {"op":"set","name":"Rex","desc":"..","kind":"..","new_name":".."}
    · {"op":"remove","name":"Rex"}. Descriptions are reused word for word in every shot the element appears in; after changing one, design_cast_looks again."""
    p = await _project(project_id)
    d = p["data"]
    for op in operations:
        kind, nm = op.get("op"), op.get("name")
        el = next((c for c in d["cast"] if c["name"] == nm), None)
        if kind == "add":
            if el:
                raise ValueError(f"'{nm}' already exists")
            d["cast"].append({"id": uuid.uuid4().hex[:12], "name": nm, "kind": op.get("kind", "character"), "desc": op.get("desc", ""), "ref_image_id": None, "candidates": []})
        elif kind == "set":
            if not el:
                raise ValueError(f"no cast member '{nm}'")
            for k in ("desc", "kind"):
                if k in op:
                    el[k] = op[k]
            if op.get("new_name"):
                el["name"] = op["new_name"]
        elif kind == "remove":
            if not el:
                raise ValueError(f"no cast member '{nm}'")
            d["cast"].remove(el)
            for s in d["shots"]:
                s["cast"] = [c for c in s.get("cast", []) if c != el["id"]]
        else:
            raise ValueError("op must be add|set|remove")
    await _save_project(p)
    return _j({"ok": True, "cast": [{"name": c["name"], "kind": c["kind"], "desc": c["desc"]} for c in d["cast"]]})


@tool()
async def design_cast_looks(project_id: str, cast_names: list[str] | None = None, wait: bool = True, ctx: Context = None) -> list:
    """[STORY] The 'Design look' / 'Cast looks' buttons: render 3 candidate canonical looks per cast member (all, or cast_names).
    Pick one with choose_cast_look; the first is used by default."""
    return await render_storyboard(project_id, stage="cast", cast_names=cast_names, assemble=False, wait=wait, ctx=ctx)


@tool()
async def choose_cast_look(project_id: str, cast_name: str, candidate_index: int) -> list:
    """[STORY] Click a candidate in the Cast panel: make candidate N (0-based, in the order design_cast_looks returned them) the canonical look."""
    p = await _project(project_id)
    el = next((c for c in p["data"]["cast"] if c["name"] == cast_name), None)
    if not el or not el.get("candidates"):
        raise ValueError(f"'{cast_name}' has no candidate looks yet — run design_cast_looks")
    if not 0 <= candidate_index < len(el["candidates"]):
        raise ValueError(f"candidate_index must be 0..{len(el['candidates']) - 1}")
    el["ref_image_id"] = el["candidates"][candidate_index]
    await _save_project(p)
    return await _finish({"cast": cast_name, "look": el["ref_image_id"]}, ids=[el["ref_image_id"]])


@tool()
async def export_storyboard(project_id: str, fps: int | None = None, hold_ms: int | None = None, loop: str | None = None, smooth: int | None = None,
                            motion: str | None = None, motion_amount: float | None = None, sheet_layout: str | None = None, sheet_cols: int | None = None,
                            sheet_cell: int | None = None, sheet_gutter: int | None = None, sheet_border: int | None = None, sheet_radius: int | None = None) -> list:
    """[STORY] The Output panel's Re-export: rebuild the GIF, MP4, storyboard sheet and filmstrip from existing frames with new playback options
    (no GPU). fps 4-30 · hold_ms 100-3000 · loop loop|once|pingpong · smooth 1-4 (optical-flow in-betweens) · motion + motion_amount (Ken Burns)
    · sheet_layout comic|grid|filmstrip|column|sprite and its columns/cell/gutter/border/radius. Options persist in the project."""
    cat = await catalog()
    given = dict(fps=fps, hold_ms=hold_ms, loop=loop, smooth=smooth, motion=motion, motion_amount=motion_amount, sheet_layout=sheet_layout, sheet_cols=sheet_cols,
                 sheet_cell=sheet_cell, sheet_gutter=sheet_gutter, sheet_border=sheet_border, sheet_radius=sheet_radius)
    opts = validate(cat["specs"]["storyboard_settings"], {k: v for k, v in given.items() if v is not None}, "export option")
    if opts:
        p = await _project(project_id)
        p["data"]["settings"].update(opts)
        await _save_project(p)
    outs = await call("POST", "/api/stitch/assemble", {"project_id": project_id}, timeout=900)
    recs = await _records([outs[k] for k in ("gif", "mp4", "sheet", "strip") if outs.get(k)])
    return await _finish({"project_id": project_id, "options": opts}, extra_recs=recs)


@tool()
async def delete_storyboard(project_id: str) -> str:
    """[STORY] Delete a storyboard project (its generated images stay in the library)."""
    await call("DELETE", f"/api/projects/{project_id}")
    return _j({"ok": True})


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--http") + 1]) if len(sys.argv) > sys.argv.index("--http") + 1 else 8765
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
