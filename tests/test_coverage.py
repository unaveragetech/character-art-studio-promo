"""Proves the MCP server covers the web UI.

1. Drives the real UI in Edge (Playwright), opens every view, tab, accordion and dialog and scrapes every control label.
2. Each label must be mapped in COVER to the MCP tool + parameter that provides it (or marked "ui" for pure interaction
   affordances such as the brush cursor). The mapped tool/parameter must exist in the live MCP schemas / option specs.
3. Every REST endpoint of the studio must be wrapped by the MCP server or be on the INTERNAL list.

    python tests/test_coverage.py      (studio must be running; needs `pip install playwright` and Microsoft Edge)

Adding a control to the UI without an MCP counterpart makes this test fail with the label to map.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
B = f"http://127.0.0.1:{os.environ.get('STUDIO_PORT', '7865')}"
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ------------------------------------------------------------------------------------------------ the map
# label -> "tool.param[.sub] | tool.param"  (all alternatives must exist) or "ui"
# Several controls share a label across panels, so a label may map to several parameters.
U = "ui"
COVER = {
    # --- Face detail, HD export
    "toggle:Face detail pass": "generate_image.face_detail | update_storyboard.settings.face_detail", "Face detail strength": "update_storyboard.settings.face_strength",
    "toggle:Auto-fix faces": "update_settings.auto_fix_faces | generate_image.face_detail", "Face fix strength": "update_settings.face_strength",
    "toggle:Auto-fix hands": "update_settings.auto_fix_hands | generate_image.repair_hands", "Hand fix strength": "update_settings.hand_strength",
    "Most faces": "improve_faces.max_faces", "btn:Improve faces": "improve_faces.asset_id", "btn:Faces": "improve_faces.asset_id",
    "HD export (super-resolution)": "update_storyboard.settings.export_scale", "seg:×3": "update_storyboard.settings.export_scale",
    # --- Sticker mode + seamless paint
    "What to add": "add_sticker.prompt", "Size": "add_sticker.scale", "Sits on": "add_sticker.anchor", "Shadow": "add_sticker.shadow",
    "Match colors": "add_sticker.match", "Blend into the scene": "add_sticker.harmonize", "toggle:Flip": "add_sticker.flip",
    "btn:Place sticker": "add_sticker.asset_id", "btn:Use an image from your library instead": "add_sticker.sticker_asset_id",
    "input:What should be added? e.g. a small orange cat sitting": "add_sticker.prompt", "seg:Add as sticker": "add_sticker.asset_id", "seg:Change area": "edit_region.asset_id",
    "seg:Centre of the area": "add_sticker.anchor", "seg:Bottom edge (stands)": "add_sticker.anchor", "toggle:Blend seamlessly": "edit_region.seamless",
    # --- Video (Animate tab, living shots, video repaint, video model picker)
    "Motion": "animate_image.motion", "Strength": "animate_image.strength", "Picture prompt": "animate_image.prompt", "Frames": "animate_image.frames", "btn:Bring to life": "animate_image.asset_id",
    "btn:Animate": "animate_image.asset_id", "toggle:Temporal repaint (video model)": "update_storyboard.settings.trans_video",
    "Video repaint strength": "update_storyboard.settings.trans_video_strength", "Morph strength (unrelated shots)": "update_storyboard.settings.trans_morph_strength", "Living shot strength": "update_storyboard.settings.alive_strength",
    "Living shot motion words": "update_storyboard.settings.alive_prompt", "btn:Living shots only": "render_storyboard.stage",
    "btn:Use this video model": "select_video_model.model", "chip:Default": "list_video_models",
    "input:how things move: wind in her hair, waves rolling, flickering firelight": "animate_image.motion",
    "input:what the picture shows (blank = its own prompt)": "animate_image.prompt",
    # --- Model picker
    "Guidance": "add_model.guidance", "LoRA file": "add_model.lora_weight", "LoRA repo": "add_model.lora_repo", "Name": "add_model.name", "Repo": "add_model.repo",
    "btn:Add model": "add_model.repo", "btn:In use": "list_models", "btn:Search": "search_models.query", "btn:Use this model": "select_model.model",
    "input:LoRA file, e.g. pytorch_lora_weights.safetensors": "add_model.lora_weight", "input:owner/name": "add_model.repo", "input:display name (optional)": "add_model.name",
    "input:Search Hugging Face, e.g. \"lcm dreamshaper\" or \"anime turbo\"": "search_models.query",
    "input:few-step LoRA repo (optional), e.g. latent-consistency/lcm-lora-sdv1-5": "add_model.lora_repo",
    # --- Voice (CPU speech)
    "Character": "voice_say.character | voice_script.character", "New character name": "voice_script.cast | voice_say.character",
    "Description (for the voice)": "voice_design.description | voice_script.cast", "Pitch": "voice_adjust.profile", "Pace": "voice_adjust.profile",
    "Brightness": "voice_adjust.profile", "Breathiness": "voice_adjust.profile", "Gravel": "voice_adjust.profile", "Expressiveness": "voice_adjust.profile",
    "Room": "voice_adjust.profile", "Voice mix": "voice_adjust.profile | voice_design.overrides", "Emotion": "voice_say.emotion | voice_script.script",
    "Emotion intensity": "voice_say.intensity", "btn:Design voice": "voice_design.character", "btn:Example script": U,
    "btn:Generate voice lines": "voice_script.script | voice_say.text", "btn:Listen & check": "voice_check.asset_id", "btn:Voice": U,
    "chip:Voices": "list_assets.kind", "chip:auto": "voice_say.auto_emotion", "toggle:Listen & fix with Qwen3-ASR": "voice_say.qa | voice_script.qa",
    "toggle:Join lines into one scene": "voice_script.join", "panel:Delivery": U, "panel:Voice character": U, "panel:Listen & fix": U,
    "input:One line of dialogue, or a script: Name (emotion): [tag] text": "voice_script.script | voice_say.text",
    "input:or type a new character name": "voice_script.cast", "input:who they are: \"huge orc blacksmith, he\" — the voice is designed from this": "voice_design.description",
    # --- Create / Sampling / Seed / Batch / Image-to-image / Hires
    "Prompt": "generate_image.prompt | edit_region.prompt | extend_canvas.prompt", "Negative prompt": "generate_image.negative",
    "Steps": "generate_image.steps | update_storyboard.settings.steps", "Guidance (CFG)": "generate_image.guidance",
    "Sampler": "generate_image.scheduler | update_storyboard.settings.scheduler", "Text encoder depth (clip skip)": "generate_image.clip_skip",
    "Width": "generate_image.width", "Height": "generate_image.height", "Images": "generate_image.count", "Denoise strength": "generate_image.strength",
    "Hires scale": "generate_image.hires.scale", "Refine strength": "generate_image.hires.strength | update_storyboard.settings.trans_strength",
    "toggle:Hires fix": "generate_image.hires.enabled", "toggle:Prompt matrix": "generate_image.matrix",
    "input:blank = random": "generate_image.seed", "input:seed": "update_storyboard.settings.seed",
    "btn:Enhance": "enhance_prompt.text", "btn:Example": "list_options.section", "btn:Random mix": "list_options.section",
    "icon:Roll a seed": "generate_image.seed", "btn:GenerateCtrl ↵": "generate_image.prompt", "btn:Stop": "cancel_job.job_id",
    "btn:Save": "presets.action", "input:Preset name": "presets.name", "btn:Choose image": "import_image.path | generate_image.init_asset_id",
    "icon:Use as img2img source": "generate_image.init_asset_id", "btn:Img2img": "generate_image.init_asset_id",
    "icon:Reuse settings": "generate_image.reuse_settings_from", "btn:Reuse settings": "generate_image.reuse_settings_from",
    "icon:Copy prompt": "get_generation_settings.asset_id", "btn:Prompt": "get_generation_settings.asset_id", "icon:Download": "export_assets.asset_ids",
    "btn:Download": "export_assets.asset_ids", "icon:Favorite": "update_asset.favorite", "btn:Favorite": "update_asset.favorite",
    "icon:Remove": "generate_image.styles | repair_image.criteria", "icon:Edit: paint, extend, upscale, grade": "edit_region.asset_id",
    "icon:Repair faces & hands": "repair_image.asset_id", "btn:Repair": "repair_image.asset_id",
    # --- Quality loop
    "toggle:Inspect & repair after generating": "generate_image.quality.enabled | generate_image.repair", "Regions to repair": "repair_image.regions | generate_image.quality.regions",
    "Repair intensity": "repair_image.strength | generate_image.quality.strength", "Change limit": "repair_image.leash | generate_image.quality.leash",
    "Verification": "repair_image.verify | generate_image.quality.verify", "Best of N (whole image)": "generate_image.quality.best_of",
    "Acceptance criteria": "repair_image.criteria | generate_image.quality.criteria", "When regions meet the rules…": "repair_image.scope | generate_image.quality.scope",
    "Attempts per failing region": "repair_image.attempts | generate_image.quality.attempts", "Time budget per image": "repair_image.time_budget | generate_image.quality.time_budget",
    "btn:Locate faces & hands": "inspect_image.kinds", "select:+ Add rule…/Exactly 5 fingers": "repair_image.criteria", "select:+ Add rule…/Two eyes": "repair_image.criteria",
    "input:select:": U,
    # --- Gallery
    "input:Search prompts, tags…": "list_assets.search", "select:Newest/Oldest": "list_assets.sort", "btn:Load more": "list_assets.offset", "btn:All": "list_assets.kind",
    "btn:Tag": "update_asset.tags", "Tags": "update_asset.tags", "input:add tags, comma separated": "update_asset.tags", "btn:Compose": "compose_sheet.asset_ids",
    "Layout": "compose_sheet.layout", "Columns": "compose_sheet.cols | update_storyboard.settings.sheet_cols", "Cell size": "compose_sheet.cell",
    "Gutter": "compose_sheet.gutter", "Border": "compose_sheet.border | update_storyboard.settings.sheet_border", "Corner radius": "compose_sheet.radius",
    "Background": "compose_sheet.bg", "Title": "compose_sheet.title", "input:Optional title": "compose_sheet.title", "toggle:Prompt captions": "compose_sheet.captions",
    "seg:Animated GIF": "compose_sheet.as_gif", "seg:Sheet / contact print": "compose_sheet.layout", "Frames per second": "compose_sheet.fps", "btn:Create": "compose_sheet.layout",
    "btn:Open": "show_asset.asset_id", "btn:Previous": "show_asset.asset_id", "btn:Cancel": U, "btn:Reset": "adjust_image.look",
    "icon:Move earlier": "edit_shots.operations", "icon:Move later": "edit_shots.operations",
    # --- Edit
    "Brush size": "edit_region.mask_png_base64 | edit_region.box", "btn:Clear": "edit_region.mask_png_base64", "btn:Invert": "edit_region.mask_png_base64", "btn:Undo": "edit_region.mask_png_base64",
    "toggle:Eraser (E)": "edit_region.mask_png_base64", "Creativity": "edit_region.creativity", "Context": "edit_region.context", "Variants": "edit_region.count",
    "toggle:Keep the original style": "edit_region.keep_style", "input:What should appear in the painted area? (leave empty to just re-render it)": "edit_region.prompt",
    "btn:Apply edit": "edit_region.prompt", "btn:Paint": "edit_region.prompt", "Left": "extend_canvas.left", "Right": "extend_canvas.right", "Top": "extend_canvas.top",
    "Bottom": "extend_canvas.bottom", "input:Optional: what is out there? (default: continue the scene)": "extend_canvas.prompt", "btn:Extend": "extend_canvas.left",
    "btn:Extend canvas": "extend_canvas.left", "Scale": "upscale_image.scale", "Detail strength": "upscale_image.detail", "Sharpen": "adjust_image.sharpen | upscale_image.sharpen",
    "btn:Upscale": "upscale_image.scale", "How many": "make_variations.count", "Strength (centre)": "make_variations.strength", "Spread": "make_variations.spread",
    "btn:Make variations": "make_variations.count", "btn:Variants": "make_variations.count",
    "Exposure": "adjust_image.exposure", "Brightness": "adjust_image.brightness", "Contrast": "adjust_image.contrast", "Highlights": "adjust_image.highlights",
    "Shadows": "adjust_image.shadows", "Saturation": "adjust_image.saturation", "Hue shift": "adjust_image.hue", "Temperature": "adjust_image.temperature",
    "Tint": "adjust_image.tint", "Clarity": "adjust_image.clarity", "Vignette": "adjust_image.vignette", "Film grain": "adjust_image.grain",
    "btn:Adjust": "adjust_image.look", "btn:Save adjustment": "adjust_image.look", "Rotate": "transform_image.rotate", "toggle:Flip horizontal": "transform_image.flip_h",
    "toggle:Flip vertical": "transform_image.flip_v", "Crop to aspect": "transform_image.crop_aspect", "Resize": "transform_image.resize_w", "input:width px (keeps aspect)": "transform_image.resize_w",
    "btn:Apply": "transform_image.rotate", "btn:Crop": "transform_image.crop_aspect",
    # --- Storyboard: scene, cast, shots
    "Scene prompt": "plan_storyboard.scene", "input:Describe the scene, characters and mood…": "plan_storyboard.scene", "Number of shots": "plan_storyboard.shots",
    "Sequence type": "plan_storyboard.arc", "toggle:Write shots with local language model": "plan_storyboard.use_llm", "btn:Plan shots": "plan_storyboard.scene",
    "Setting / scene anchor": "update_storyboard.anchor", "input:Recurring location & lighting, added to every shot (filled in by the planner)": "update_storyboard.anchor",
    "btn:New": "plan_storyboard.scene", "input:pname": "update_storyboard.name", "icon:Delete storyboard": "delete_storyboard.project_id", "select:Demo · The Lantern Keeper/Demo · The Lantern Keeper": "list_storyboards",
    "btn:Load demo storyboard": "plan_storyboard.demo", "btn:Add element": "edit_cast.operations", "icon:Remove element": "edit_cast.operations",
    "input:Name": "edit_cast.operations", "input:Fixed visual description — reused word for word in every shot": "edit_cast.operations", "select:character/prop": "edit_cast.operations",
    "btn:Design look": "design_cast_looks.project_id", "btn:Cast looks": "design_cast_looks.cast_names", "input:Caption": "edit_shots.operations", "select:Camera: default/Still": "edit_shots.operations",
    "icon:Remove shot": "edit_shots.operations", "icon:Re-roll this keyframe (new seed) and its transitions": "render_storyboard.shot_indices | render_storyboard.reseed",
    "icon:Regenerate only this transition": "render_storyboard.shot_indices | render_storyboard.stage", "icon:Customise this transition": "update_storyboard.pair_overrides",
    "Style for this transition": "update_storyboard.pair_overrides", "Frames": "update_storyboard.pair_overrides", "btn:Reset to default": "update_storyboard.pair_overrides",
    "btn:Generate storyboard": "render_storyboard.stage", "btn:Keyframes only": "render_storyboard.stage", "btn:Transitions only": "render_storyboard.stage",
    "btn:Re-export": "export_storyboard.project_id", "btn:Preview": "export_storyboard.fps", "btn:Save": "presets.action",
    # --- Storyboard settings
    "Frame size": "update_storyboard.settings.width | update_storyboard.settings.height", "Consistency": "update_storyboard.settings.kf_mode",
    "Chain strength": "update_storyboard.settings.kf_strength", "Reference": "update_storyboard.settings.chain_ref", "toggle:Continuity engine (reference attention)": "update_storyboard.settings.continuity",
    "Element strength": "update_storyboard.settings.cast_strength", "Previous-shot carry-over": "update_storyboard.settings.prev_strength", "Transition continuity": "update_storyboard.settings.trans_ref",
    "Frames between shots": "update_storyboard.settings.trans_frames", "Method": "update_storyboard.settings.trans_method", "Effect": "update_storyboard.settings.trans_effect | update_storyboard.pair_overrides",
    "Easing": "update_storyboard.settings.ease", "FPS": "update_storyboard.settings.fps | export_storyboard.fps", "Hold": "update_storyboard.settings.hold_ms | export_storyboard.hold_ms",
    "Playback": "update_storyboard.settings.loop | export_storyboard.loop", "Camera motion on holds": "update_storyboard.settings.motion | export_storyboard.motion",
    "Motion amount": "update_storyboard.settings.motion_amount | export_storyboard.motion_amount", "Smooth with optical flow": "update_storyboard.settings.smooth | export_storyboard.smooth",
    "Sheet layout": "update_storyboard.settings.sheet_layout | export_storyboard.sheet_layout", "Cell": "update_storyboard.settings.sheet_cell | export_storyboard.sheet_cell",
    "Radius": "update_storyboard.settings.sheet_radius | export_storyboard.sheet_radius",
    # --- Help / navigation (the help tool and list_options replace the on-screen guide)
    "btn:Guide": "help.topic", "btn:Tour": "help.topic", "btn:Replay the tour": "help.topic", "btn:Quick start": "help.topic", "btn:Shortcuts": "help.topic", "btn:Troubleshooting": "help.topic",
    "btn:Writing prompts": "help.topic", "btn:This model (SD-Turbo)": "help.topic", "btn:Quality loop & criteria": "help.topic", "btn:Storyboard workflow": "help.topic",
    "btn:Edit tools": "help.topic", "btn:Game assets & AI agents": "help.topic", "btn:Gallery": U, "btn:Story": U, "btn:Edit": U, "btn:Create": U,
    # --- panels (each is a group of the controls above)
    "panel:Batch": "generate_image.count", "panel:Cast & continuity": "update_storyboard.settings", "panel:Image to image": "generate_image.init_asset_id",
    "panel:Keyframes & consistency": "update_storyboard.settings", "panel:Look & model": "update_storyboard.settings", "panel:Output": "export_storyboard.fps",
    "panel:Presets": "presets.action", "panel:Quality loop": "generate_image.quality", "panel:Quality loop (keyframes)": "update_storyboard.settings.quality", "panel:Sampling": "generate_image.steps",
    "panel:Scene": "plan_storyboard.scene", "panel:Seed": "generate_image.seed_mode", "panel:Size & hires": "generate_image.hires", "panel:Styles & modifiers": "generate_image.styles",
    "panel:Transitions": "update_storyboard.settings.trans_method",
    # --- segmented options
    "seg:0°": "transform_image.rotate", "seg:90° ↻": "transform_image.rotate", "seg:180°": "transform_image.rotate", "seg:90° ↺": "transform_image.rotate",
    "seg:1.5×": "upscale_image.scale", "seg:2×": "upscale_image.scale", "seg:3×": "upscale_image.scale", "seg:4×": "upscale_image.scale",
    "seg:512²": "update_storyboard.settings.width", "seg:4:3": "update_storyboard.settings.height", "seg:16:10": "update_storyboard.settings.height", "seg:2:1": "update_storyboard.settings.height", "seg:3:4": "update_storyboard.settings.height",
    "seg:CLIP 1": "generate_image.clip_skip", "seg:CLIP 2": "generate_image.clip_skip", "seg:CLIP 3": "generate_image.clip_skip",
    "seg:Careful": "repair_image.verify", "seg:Fast": "repair_image.verify", "seg:Chained": "update_storyboard.settings.kf_mode", "seg:Independent": "update_storyboard.settings.kf_mode",
    "seg:Shared seed": "update_storyboard.settings.kf_mode", "seg:Fixed": "generate_image.seed_mode", "seg:Random": "generate_image.seed_mode", "seg:Increment": "generate_image.seed_mode",
    "seg:Fixed seed": "update_storyboard.settings.seed_mode", "seg:Random seed": "update_storyboard.settings.seed_mode", "seg:From previous": "update_storyboard.settings.chain_ref",
    "seg:From shot 1": "update_storyboard.settings.chain_ref", "seg:Loop": "update_storyboard.settings.loop", "seg:Once": "update_storyboard.settings.loop", "seg:Ping-pong": "update_storyboard.settings.loop",
    "seg:Off": "update_storyboard.settings.smooth", "seg:×2": "update_storyboard.settings.smooth", "seg:×3": "update_storyboard.settings.smooth", "seg:×4": "update_storyboard.settings.smooth",
    "seg:Only fix failing": "repair_image.scope", "seg:Polish all": "repair_image.scope", "seg:Blend": "update_storyboard.settings.trans_method", "seg:Blend + refine": "update_storyboard.settings.trans_method",
    "seg:Crossfade": "update_storyboard.settings.trans_method", "seg:Effect": "update_storyboard.settings.trans_method", "seg:Latent morph": "update_storyboard.settings.trans_method", "seg:Camera + flow": "update_storyboard.settings.trans_method",
    "seg:Morph": "update_storyboard.settings.trans_method", "seg:Default": "update_storyboard.pair_overrides",
}

# --- patterns for dynamic labels (data-driven chips)
CHIP_PATTERNS = [
    (r"^chip:(Square|Portrait|Tall|Landscape|Wide|Cinema) \d+×\d+$", "generate_image.width | generate_image.height"),
    (r"^chip:→ \d+:\d+$", "extend_canvas.to_aspect"),
    (r"^chip:(All|Images|Game assets|Storyboard|Sheets|Originals|Animations)$", "list_assets.kind"),
    (r"^chip:★ Favorites$", "list_assets.favorites_only"),
    (r"^chip:(Faces|Hands|Feet)$", "repair_image.regions"), (r"^chip:(Always the fallback|Recommended|Fastest|Quality|Yours|on disk)$", "list_models"),
    (r"^select:Demo · .+", "update_storyboard.project_id"), (r"^btn:Download & use video model( \(~[\d.]+ GB\))?$", "select_video_model.model"), (r"^btn:Download & use( \(~[\d.]+ GB\))?$", "select_model.model"),
    (r"^chip:(neutral|happy|excited|sad|angry|fearful|whisper|shout|tender|sarcastic|tired|confident|menacing|curious)$", "voice_say.emotion"),
    (r"^chip:(✓ heard correctly.*|best of \d+ tries)$", "voice_say.qa"), (r"^select:[a-z]{2} [a-z]+/[a-z]{2} [a-z]+$", "voice_design.overrides"),
    (r"^chip:(Remove it|Fix hands|Add detail|Change colour|Add light)$", "edit_region.prompt"),
    (r"^chip:(Cinematic|Warm film|Punchy|Faded|Mono|Cool night)$", "adjust_image.look"),
    (r"^chip:on$", U),
    (r"^chip:#", "list_assets.tag | list_tags"),                      # tag chips are data (the library's tags)
]

# REST endpoints that are deliberately not wrapped one-to-one
INTERNAL = {
    "/api/status": "used by studio_status / auto-start", "/api/library-data": "used by list_options", "/api/stitch/plan": "wrapped by plan_storyboard via /api/stitch/create",
    "/api/stitch/prompts": "UI token counter for shot cards (count_tokens covers prompts)", "/api/upload": "used by import_image", "/api/images/{iid}": "used",
    "/api/jobs/cancel-all": "UI Stop button; cancel_job cancels one job", "/api/game/characters/{cid}/choose": "used by choose_character_look",
    "/api/game/catalog": "used by list_options / validation",
    "/api/voice/parse": "voice_script parses its script server-side", "/api/voice/stop": "frees the voice worker's memory; it restarts on demand",
    "/api/voice/profile/{cid}": "voice_design returns and voice_adjust updates the profile", "/api/game/op": "used by stylize / remove_background", "/": "web UI", "/api/projects/{pid}": "used",
}


def scrape() -> set:
    j = requests.post(B + "/api/generate", json=dict(prompt="coverage probe fox", styles=[], width=512, height=512, steps=2, count=2, seed_mode="random", tags=["_cov"])).json()
    while requests.get(B + f"/api/jobs/{j['id']}").json()["state"] not in ("done", "error"):
        time.sleep(0.4)
    js = (ROOT / "tests" / "scrape_labels.js").read_text(encoding="utf-8")
    seen: set = set()
    with sync_playwright() as p:
        br = p.chromium.launch(channel="msedge", headless=True)
        pg = br.new_page(viewport={"width": 1920, "height": 1080})
        pg.add_init_script("localStorage.setItem('cas.tour','1')")
        pg.goto(B)
        pg.wait_for_selector("#v-create .promptbox")
        pg.wait_for_timeout(1200)

        def grab():
            seen.update(pg.evaluate(js))

        def view(v):
            pg.click(f"[data-v={v}]")
            pg.wait_for_timeout(600)

        def js_(code):
            pg.evaluate(code)
            pg.wait_for_timeout(350)

        def open_all(root):
            js_(f"document.querySelectorAll('{root} .acc').forEach(a=>a.classList.add('open'))")

        def enable_quality(root):
            js_("""(root)=>{const qa=[...document.querySelectorAll(root+' .acc')].find(a=>a.textContent.startsWith('Quality loop')); const sw=qa.querySelector('.switch'); if(!sw.classList.contains('on')) sw.click();
                 const s=qa.querySelector('.rulesel'); s.value='0'; s.dispatchEvent(new Event('change'));}""".replace("(root)=>{", f"()=>{{const root='{root}';"))
        view("create"); open_all("#v-create"); enable_quality("#v-create"); open_all("#v-create"); grab()
        view("gallery"); pg.wait_for_timeout(700); grab()
        js_("document.querySelectorAll('.tile .cb')[0].click(); document.querySelectorAll('.tile .cb')[1].click()")
        js_("[...document.querySelectorAll('.selbar .btn')].find(b=>b.textContent.includes('Compose')).click()"); grab()
        js_("[...document.querySelectorAll('.modal .seg button')].find(b=>b.textContent.includes('GIF')).click()"); grab()
        js_("document.querySelectorAll('.overlay').forEach(o=>o.remove())")
        js_("document.querySelectorAll('.tile.selected .cb').forEach(c=>c.click())")
        js_("document.querySelectorAll('.tile')[0].click()"); pg.wait_for_timeout(700); grab(); pg.keyboard.press("Escape")
        view("edit"); js_("[...document.querySelectorAll('#v-edit .btn')].find(b=>b.textContent.includes('Choose image')).click()"); pg.wait_for_timeout(700)
        js_("document.querySelector('.pickgrid .tile').click()"); pg.wait_for_timeout(600); grab()
        for tab in ("Paint", "Extend", "Upscale", "Variants", "Adjust", "Crop", "Animate", "Faces"):
            js_(f"[...document.querySelectorAll('.tooltabs button')].find(b=>b.textContent.includes('{tab}')).click()"); grab()
        js_("[...document.querySelectorAll('.tooltabs button')].find(b=>b.textContent.includes('Paint')).click()")
        js_("[...document.querySelectorAll('#v-edit .seg button')].find(b=>b.textContent.includes('Add as sticker')).click()"); grab()
        view("story")
        js_("[...document.querySelectorAll('#topbtns .btn')].find(b=>b.textContent.includes('Guide')).click()")
        js_("[...document.querySelectorAll('.guide .foot .btn')].find(b=>b.textContent.includes('demo')).click()"); pg.wait_for_timeout(1500)
        open_all("#v-story"); enable_quality("#v-story"); open_all("#v-story"); grab()
        js_("document.querySelector('#v-story .link .btn[title^=Customise]').click()"); js_("[...document.querySelectorAll('.modal .seg button')].find(b=>b.textContent==='Effect').click()"); grab()
        js_("document.querySelectorAll('.overlay').forEach(o=>o.remove())")
        js_("[...document.querySelectorAll('#topbtns .btn')].find(b=>b.textContent.includes('Guide')).click()")
        for i in range(8):
            js_(f"document.querySelectorAll('.guidenav button')[{i}]?.click()"); grab()
        js_("document.querySelectorAll('.overlay').forEach(o=>o.remove())")
        js_("document.querySelector('#enginepill').click()"); pg.wait_for_timeout(1200); grab()
        js_("document.querySelectorAll('.overlay').forEach(o=>o.remove())")
        br.close()
    for r in requests.get(B + "/api/images?tag=_cov&limit=50").json()["items"]:
        requests.delete(B + f"/api/images/{r['id']}")
    return seen


def lookup(label: str):
    if label in COVER:
        return COVER[label]
    plain = label.split(":", 1)[1] if ":" in label else label
    if label.split(":")[0] in ("btn", "chip", "icon", "seg", "toggle", "panel", "select", "input") and plain in COVER:
        return COVER[plain]
    for pat, target in CHIP_PATTERNS:
        if re.match(pat, label):
            return target
    return None


async def mcp_schema() -> dict:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "studio_mcp.py")], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return {t.name: set((t.inputSchema or {}).get("properties", {})) for t in (await s.list_tools()).tools}


def main():
    t0 = time.time()
    labels = scrape()
    tools = asyncio.run(mcp_schema())
    specs = requests.get(B + "/api/game/catalog").json()["specs"]
    lib = requests.get(B + "/api/library-data").json()
    style_names = {x["name"] for x in lib["styles"]} | set(lib["categories"])
    cast_like = {"Lantern", "Mara", "Smoke"}                                    # demo cast chips (data, not controls)
    subspec = {("generate_image", "quality"): set(specs["quality"]), ("generate_image", "hires"): set(specs["create"]["hires"]["fields"]),
               ("update_storyboard", "settings"): set(specs["storyboard_settings"]), ("update_storyboard", "pair_overrides"): set(specs["pair_override_fields"]),
               ("edit_shots", "operations"): set(), ("edit_cast", "operations"): set()}
    uncovered, broken, covered = [], [], 0
    for lab in sorted(labels):
        plain = lab.split(":", 1)[1] if lab.split(":")[0] in ("chip", "btn") else lab
        if lab.startswith("chip:") and (plain in style_names or plain in cast_like):
            covered += 1
            continue
        tgt = lookup(lab)
        if tgt is None:
            uncovered.append(lab)
            continue
        if tgt == U:
            covered += 1
            continue
        for alt in [a.strip() for a in tgt.split("|")]:
            parts = alt.split(".")
            tool, param = parts[0], parts[1] if len(parts) > 1 else None
            if tool not in tools:
                broken.append(f"{lab!r} -> unknown tool {tool}")
            elif param and param not in tools[tool]:
                broken.append(f"{lab!r} -> {tool} has no parameter '{param}'")
            elif len(parts) > 2 and parts[2] not in subspec.get((tool, param), {parts[2]}) and subspec.get((tool, param)):
                broken.append(f"{lab!r} -> {tool}.{param} has no field '{parts[2]}'")
        covered += 1
    print(f"UI controls scraped: {len(labels)}  | covered: {covered}  | unmapped: {len(uncovered)}  | broken mappings: {len(broken)}")
    for u in uncovered:
        print("  UNMAPPED:", u)
    for b in broken:
        print("  BROKEN:", b)

    # --- REST endpoints
    api = requests.get(B + "/openapi.json").json()["paths"]
    src = (ROOT / "studio_mcp.py").read_text(encoding="utf-8")
    found = re.findall(r'f"(/(?:api|lib)/[^"?]*)["?]', src) + re.findall(r'(?<!f)"(/(?:api|lib)/[^"{?]*)["?]', src)
    used = {re.sub(r"\{[^}]*\}", "{}", m) for m in found}
    missing = []
    for path in api:
        norm = re.sub(r"\{[^}]+\}", "{}", path)
        if norm in used or path in INTERNAL or any(norm.startswith(u.rstrip("{}").rstrip("/")) and u.endswith("{}") and norm.count("/") == u.count("/") for u in used):
            continue
        missing.append(path)
    print(f"REST endpoints: {len(api)}  | not wrapped and not marked internal: {len(missing)}")
    for m in missing:
        print("  UNWRAPPED:", m)
    ok = not uncovered and not broken and not missing
    print(f"\n{'PASS' if ok else 'FAIL'}  ({time.time() - t0:.0f}s, {len(tools)} MCP tools)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
