![Character Art Studio](docs/media/banner.png)

[![Release](https://img.shields.io/github/v/release/unaveragetech/character-art-studio-promo)](https://github.com/unaveragetech/character-art-studio-promo/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/unaveragetech/character-art-studio-promo/total)](https://github.com/unaveragetech/character-art-studio-promo/releases)
[![License: SDUC 1.1](https://img.shields.io/badge/license-SDUC%201.1-8b5cf6)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D6?logo=windows)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%208%20GB-76B900?logo=nvidia&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-82%20tools-ff7ab6)
![VFX](https://img.shields.io/badge/VFX-vork%200.9.4-f97316)

A local, offline AI art studio for Windows. It makes consistent characters, edits and extends images, builds storyboards,
makes short videos, renders GPU VFX, and speaks and listens, all on your own GPU. AI agents can drive all of it over MCP.

## Watch the tour
[![Watch the tour](docs/media/tour-poster.png)](media/CharacterArtStudio_tour.mp4)

[Play the 720p tour](media/CharacterArtStudio_tour.mp4) · [Full 1080p in the latest release](https://github.com/unaveragetech/character-art-studio-promo/releases/latest) (recorded before the VFX tab was added)

## Get running (bundled build: no Python, no internet after download)
```powershell
irm https://raw.githubusercontent.com/unaveragetech/character-art-studio-promo/main/Get-CAS.ps1 -OutFile Get-CAS.ps1
```
```powershell
powershell -ExecutionPolicy Bypass -File .\Get-CAS.ps1
```
The script downloads the release parts (about 9 GB), checks their SHA-256, joins them and starts setup. Read it first if you like.
Setup asks where to install (about 12 GB), then launch from the Start menu; the studio opens at `http://127.0.0.1:7865`.

By hand: download every file from the [release](https://github.com/unaveragetech/character-art-studio-promo/releases/latest) into one folder, run
`cmd /c copy /b CharacterArtStudio.pak.001+CharacterArtStudio.pak.002+... CharacterArtStudio.pak` (list every part), then run `CharacterArtStudio.exe`.

**Needs:** Windows 10/11 64-bit, NVIDIA GPU with 8 GB+ VRAM recommended, about 30 GB free while installing.

## What's in the bundle
| Included | Purpose |
|---|---|
| DreamShaper 8 + Hyper-SD 4-step | Main image model |
| AnimateDiff Lightning | Short video clips |
| Kokoro voices + Qwen3-ASR | Speech out and in |
| ISNet, Real-ESRGAN, YuNet | Cutout, upscaling, face detection |
| vork 0.9.4 | GPU-rendered 3D VFX |

Optional in-app downloads: SD-Turbo, LCM, SDXS, the Qwen2.5 shot planner, and an Ollama vision model for the repair loop.

## VFX tab (vork)
![Volumetric fire rendered by the VFX tab](docs/media/vork-fire.png)

Real volumetric simulation, path traced on the GPU by [vork](https://github.com/voyager-so/vork), exported as a transparent sprite sheet,
atlas JSON and GIF. Presets: `fire`, `torch`, `candle`, `campfire`, `inferno`, `smoke`, `steam`, `dark_smoke`, with hue tints and seamless loops.
`make_vfx(scene=...)` renders any vork scene. MCP tools: `make_vfx`, `vork_help`, `vork_status`.
Needs a recent NVIDIA Vulkan driver; the first render compiles shaders and takes a few minutes.

## Run from source
```powershell
pip install -r requirements.txt
```
```powershell
python setup_voice.py
```
```powershell
npm install -g @voyager-so/vork
```
```powershell
python run_studio.py
```
Install the CUDA build of PyTorch. Image models download from Hugging Face on first use.

### MCP (source checkout)
```json
{ "mcpServers": { "art-studio": { "command": "python", "args": ["C:/path/to/repo/studio_mcp.py"] } } }
```

## Docs
[Quick start](docs/QUICKSTART.md) · [Features](docs/FEATURES.md) · [MCP and agents](docs/MCP_AGENTS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Agent setup page](https://unaveragetech.github.io/character-art-studio-promo/)

## Views
| View | What it does |
|---|---|
| **Create** | Weighted prompts `(word:1.3)` `[word]`, `{a\|b}` choices, prompt matrix, 55 styles with weights, samplers, clip skip, sizes, hires fix, seed modes, batches, img2img, presets, local-LLM prompt enhance, quality loop. |
| **Gallery** | Library of every result with embedded settings. Search, filters, favourites, ratings, tags, multi-select, compose into grid / filmstrip / column / comic page / sprite sheets or GIFs. Lightbox with quality report, repair overlay, before/after. |
| **Edit** | **Paint** (masked edit), **Extend** (outpaint), **Upscale** (to 4096 px, tiled, seamless), **Variants**, **Adjust** (13-parameter grading, live preview), **Crop/rotate/resize**. Every edit is a new image linked to its parent. |
| **Storyboard** | Scene → planned shots → cast looks → keyframes → transitions → GIF / MP4 / sheet / filmstrip. |

## Quality loop (vision-guided repair)
1. A vision model (any vision-capable Ollama model; `qwen3-vl` is auto-picked) **locates** faces, hands and feet. OpenCV finds faces if Ollama is unavailable.
2. Each region is cropped with context, upscaled to 512 px, re-rendered (faces gentler than hands, to keep identity), colour-matched and feather-blended back.
3. Every attempt must pass a **structure gate** (low-frequency drift + edge correlation vs. the original), so a repair can never hallucinate far from the source.
4. **Acceptance criteria** — you define what *fixed* means per region type: count rules (`fingers: 5`, `eyes: 2`, ranges like `4–5`) and yes/no questions ("any merged fingers?" → no). A result only counts when **two of three views agree** (normal / mirrored / zoomed); disagreement is *unsure*, never a pass. *Only fix failing* leaves already-good regions untouched; *Polish all* re-renders everything but keeps a result only if it still meets your rules. A time budget bounds the cost.
5. **Careful** mode adds a before/after comparison by the vision model in both orders (only agreement counts). **Best of N** renders several whole images and keeps a challenger only if it wins in both orders.

Measured with the local 4 B vision model: localisation is accurate; absolute 0–10 scores are not (so none are used); A/B answers have a strong position bias (so a single order is never trusted); finger counting works only with the *reasoning* model and costs ~10–40 s per answer (a non-reasoning model answers "5" for everything); repair strength above ~0.6 hallucinates. Expect 15–35 s per image with the fast gate, and 30–90 s per region when criteria are active. Thresholds were calibrated on a small sample; *Change limit* adjusts them.

## Storyboard and continuity
* **Story bible**: cast, props and a setting, each with one fixed description and one canonical look. Planning is done by a local LLM (a focused second pass writes each description); everything is editable.
* **Reference attention**: at every denoising step the canonical images of the elements present (plus a light pull from the previous keyframe) are run through the UNet and their self-attention features are blended in. Identity, outfit, props and palette carry over while pose and framing change freely. Characters weigh more than props, props more than settings. `@Name` in a shot prompt inserts an element's exact wording.
* **Transitions**: *Morph* (slerped noise + lerped prompt embeddings, referencing both keyframes and the cast), *Blend* (crossfade repainted by img2img), or **13 instant effects** (crossfade, wipes, pushes, zoom through/out, dip to black/white, iris, blur dissolve). Override method, frame count (0 = hard cut) and effect **per pair** with the gear icon.
* **Camera motion**: slow zoom or pan while a keyframe holds (per shot or global). **Optical-flow smoothing** (×2–×4) inserts warped in-between frames around transitions.
* **Exports**: GIF, MP4, comic-page sheet, filmstrip, plus an in-app player.

## Edit tools
* **Paint** (*Change area*): creativity ≥ 0.9 paints new content with **latent-blended inpainting** (the known region is re-injected at every step, so the model sees the real surroundings); lower values rework existing content. Only your words and the picture's style tags reach the model (the old scene text used to drown the request and the model just repainted "more park"), and the result is Poisson-blended into its surroundings so there is no halo. Best for changing what is there.
* **Paint** (*Add as sticker*): the reliable way to **add** something. Paint where it should go and describe it: the studio generates the object on its own, cuts it out with a segmentation network, fits it to the painted area (size, rotation, flip, stands-on-bottom), matches its colours to the scene, adds a contact shadow, then lets the model re-render a thin band around it. The sticker is saved as a transparent asset you can place again, anywhere, or choose any library image as the sticker. In a test adding a balloon, cat, sword and sunflower to the same picture, painting them in produced small, faint or missing objects; stickers produced all four, whole and clean.
* **Cut-outs**: `remove_background` (and sprites, icons and stickers) use ISNet, a small segmentation network (ONNX, CPU, about 2 s, 170 MB downloaded once on first use into `models/cutout/`), so the main object is found on any background; colour-key removal ate pale subjects (a white face, a light platform). Offline it falls back to the colour methods.
* **Extend**: outpaints in ≤ 192 px passes with the same inpainting; original pixels are never altered.
* **Upscale**: Lanczos + tiled img2img detail pass with feathered overlap, up to 4096 px. The step count is chosen so the detail pass always gets at least 3 real denoise steps (it used to get one, which added almost nothing; measured sharpness 84 to 117 at the default strength).

## Use it from an AI agent (MCP): game assets on demand
`studio_mcp.py` is an [MCP](https://modelcontextprotocol.io) server that exposes the studio as **82 tools** an agent can call: consistent characters,
sprites, icons, tileable textures, VFX sheets, head/bust/body crops, procedural animation, atlas packing, editing, repair, storyboards and export. It is a thin client
of the running studio (one process owns the GPU) and **starts the studio for you** if it is not running.

```
claude mcp add art-studio -- python /path/to/CharacterArtStudio/studio_mcp.py        # Claude Code
python studio_mcp.py --http 8765                                                      # streamable HTTP for remote agents
```
Claude Desktop / any stdio client: `{"mcpServers": {"art-studio": {"command": "python", "args": ["/path/to/CharacterArtStudio/studio_mcp.py"]}}}`.
Environment: `STUDIO_URL` (use a studio on another machine), `STUDIO_EXPORT_DIR` (point exports straight at your game's asset folder).

**Simple to learn:** the agent calls `help()` first. Every tool takes plain arguments and returns the same shape, `{"ok": true, "assets": [{"id", "file", "w", "h", ...}]}`,
plus a small **preview image** (transparency shown on a checkerboard) so the agent can see its own work. Asset ids chain into every other tool. GPU tools wait for their result
(`wait=False` returns a `job_id` for `wait_for_job`). Tool descriptions are tagged by purpose:

| Group | Tools |
|---|---|
| **LEARN** | `help` `studio_status` `list_assets` `show_asset` `tag_asset` |
| **MAKE** | `make_sprite` `make_icon` `make_texture` `make_effect` `generate_image` |
| **CHARACTER** | `create_character` `choose_character_look` `character_view` `character_sheet` `make_portrait` `list_characters` |
| **PROCESS** | `crop_subject` (head/face/bust/waist/body/box, circle/rounded/hex/shield masks) `remove_background` `stylize` (pixelate, outline, shadow, glow, colours, normal map, scanlines, resize, trim…) `animate_sprite` `pack_spritesheet` `compose_layers` `frame_icon` `make_tileable` |
| **EDIT** | `repair_image` (incl. "fingers = 5" criteria) `edit_region` `extend_canvas` `upscale_image` `make_variations` |
| **STORY** | `plan_storyboard` `render_storyboard` `get_storyboard` |
| **JOBS / EXPORT** | `wait_for_job` `cancel_job` `export_assets` |

A typical agent session: `create_character("Lyra", "elf archer, silver hair, green cloak")` → `character_view(id, "aiming a bow, side view")` →
`crop_subject(view, mode="head", shape="circle", size=256)` → `animate_sprite(view, "breathe")` → `pack_spritesheet([...])` → `export_assets([...], folder="hero")`.

How the pieces work
* **Characters**: a canonical look is designed once; every later view uses it as a *reference at each denoising step* (reference attention), so the character stays recognisable in new poses, outfits and expressions.
* **Cut-outs**: assets are generated on a plain background, then keyed with a border flood fill that also follows soft vignettes (GrabCut for busy backgrounds); edge colour is un-premultiplied to avoid halos.
* **Cropping**: the vision model finds the face (OpenCV fallback); heads, busts and waist-up shots are proportional expansions of it, masked to a shape with an optional border ring.
* **VFX**: the model morphs between seeds of the same effect prompt (so frames evolve smoothly and can loop), then brightness becomes alpha, so effects composite over anything. `additive=True` also yields an RGB-on-black sheet.
* **Atlases**: every sheet gets a TexturePacker "JSON hash" file (Phaser, PixiJS and most engines read it) plus a grid block for Unity/Godot slicing.
* **Safety**: exports can only write inside the export directory (path traversal is blocked); deleting moves files to `library/trash`.

Honest limits: SD-Turbo makes stylised art, not true pixel art (the pixelate step produces the pixel look); background removal is best on plain backgrounds; head crops that use the vision model take 10–20 s;
generated VFX are suggestive frames to tweak, not hand-authored sprites (each kind renders on its natural canvas: fire and lightning tall, slashes wide; fire/aura get a flame silhouette and lightning gets procedurally drawn forked bolts). `python tests/test_mcp.py` drives all of this over real MCP and checks the files (`--slow` adds the vision-model tools). `python tests/test_coverage.py` proves every UI control and REST endpoint has an MCP equivalent; `help('ui')` maps each panel to its tools, and `STUDIO_MCP_TOOLSET=core` exposes a smaller tool set.

The promo video is built by the scripts in `promo/` (real screen recordings and real MCP calls, beat-synced to the soundtrack).

## Image models (picker)

Click the model pill in the top bar to switch the image model. All of them are Stable Diffusion 1.x/2.x few-step models that need about the same VRAM as SD-Turbo (2-3 GB for the weights, about 3 GB peak), so they run next to everything else on an 8 GB card:

| Model | Steps | Speed* | Notes |
|---|---|---|---|
| **SD-Turbo** (default, always the fallback) | 1-4 | ~0.4 s | The stable reference model. |
| DreamShaper 8 + Hyper-SD | 4 | ~0.4 s | Much better prompt adherence and detail (elves, armour, props). |
| DreamShaper 8 (LCM) | 5 | ~0.45 s | Moody, realistic-painterly looks. |
| SDXS-512 DreamShaper | 1 | ~0.08 s | Fastest, about 1 GB VRAM: drafts and big batches. |

\* measured on an RTX 5060, 512x512. SDXL Turbo and SDXL Lightning were researched and are **not offered**: the UNet alone is about 5 GB in fp16 (about 7 GB with encoders) and they need a different pipeline, which would not leave room for the rest of the studio on an 8 GB GPU.

Switching downloads the weights from Hugging Face the first time (2-3.5 GB), then takes 6-15 s. If a model fails to download or load, or a previous start died while loading, the studio loads SD-Turbo and tells you why. Selecting a model adopts its recommended steps, guidance and sampler. **Add from Hugging Face** searches for diffusers SD 1.x/2.x models (SDXL, FLUX and SD3 are filtered out and rejected with a reason) and accepts an optional few-step LoRA, so a normal checkpoint plus the LCM-LoRA becomes a fast model. MCP: `list_models`, `select_model`, `search_models`, `add_model`, `remove_model`.

## Video coherence (transitions)

Storyboard transitions default to **Camera + flow** (`trans_method: flow`), which replaced the latent morph as the default after measuring it:

1. The camera move between two keyframes (zoom, pan, roll) is estimated from SIFT feature matches (RANSAC similarity transform) and interpolated geometrically, so the in-betweens are real frames of one continuous move rather than a double exposure.
2. What is left (people moving, parallax) is handled with residual DIS optical flow; every source image is resampled once from a single composed coordinate map, so there is no repeated blur.
3. Where the two shots genuinely do not match, the dissolve is narrowed to a short sharp window instead of a long ghosted fade.
4. A light img2img repaint (`trans_strength`, default 0.35) restores detail. All frames of one transition share one noise seed, so texture does not flicker.

Also new: keyframes are **chained** by default (each shot starts from the previous image at strength 0.65), which makes consecutive shots similar enough for the camera tracker to lock on. In the demo storyboard all four pairs now track as camera or flow moves; before, most fell back to a dissolve. The slow zoom/pan on holds is carried through each transition so junctions no longer pop, and `smooth` (optical-flow smoothing) uses the same engine. `get_storyboard` reports the mode and alignment error of each pair.

`tests/test_flowtrans.py` checks the engine against known camera moves (PSNR against the true in-between frames: 54 / 40 / 67 dB for push-in, pull-out and pan, against 14-18 dB for a crossfade). `tests/video_eval.py` renders one storyboard with several methods and scores sharpness, mush and colour drift; `tests/test_junction.py` checks that the camera motion does not pop at transitions. `tests/verify_video.py` is the end-to-end check: it builds a storyboard with the defaults, renders the MP4 and GIF, decodes the MP4 and motion-compensates every consecutive frame pair (`--compare morph` scores the old method on the same shots); on the default model it finds no pops and a transition wobble of 0.21 (SD-Turbo 0.87, latent morph 4.4). Honest limit: this is camera- and motion-aware interpolation, not a video model, so two shots with completely different content still get a quick dissolve; write shot prompts for the same place and keep chained keyframes on for the smoothest result.

## Video model: describe a scene, watch it come to life

A lightweight video model, **AnimateDiff-Lightning** (ByteDance, OpenRAIL-M; a 0.91 GB motion module for SD 1.5 that runs in 4 steps), adds real motion on top of the camera/flow engine. It runs on a clean SD 1.5 base (`Lykon/dreamshaper-8`), takes about 6 s per 16-frame clip on an RTX 5060 and about 5 GB of VRAM while it runs; the image model is parked on the CPU for that time, so both fit an 8 GB card. Researched and rejected for this card: Stable Video Diffusion (about 6.5 GB, non-commercial licence), LTX-Video, Wan 2.1 and CogVideoX (multi-GB text encoders), I2VGen-XL.

* **Living shots** (`motion: alive`, strength 0.65): each keyframe is animated into a short clip (hair, cloth, water, clouds and light move; the picture stays itself) that starts and ends exactly on the keyframe, so it joins its neighbours without a jump.
* **Temporal repaint of transitions**: camera-tracked transitions are repainted by the video model as one clip, so texture and detail stay consistent from frame to frame (wobble 0.04 against 0.25 for per-frame repaint on the demo storyboard).
* **Shots with nothing in common** (a forest, then a starship): the engine detects that there is nothing to track and has the video model *generate* the in-between, a crossfade repainted at high strength with an "A becoming B" prompt, so one scene evolves into the other instead of cutting. The worst frame-to-frame jump halves (34 to 19) and the hard-cut spikes disappear.
* **Animate any image**: Edit view, *Animate* tab (or `animate_image`): motion words, strength, frames, loop; saved as GIF and MP4.
* **One call**: `make_video("A fox cub explores a snowy forest at dawn")` plans the shots and cast, paints consistent keyframes, brings each shot to life, links them, and exports MP4, GIF and a storyboard sheet.
* The video model is chosen in the model picker (2, 4 or 8 step variants, downloaded on first use). `list_video_models`, `select_video_model`.

Honest limits: this is a 16-frame motion module, so motion is subtle and local (wind, water, light, small movements), not new actions or long camera moves; at strength 0.8 and up it starts repainting parts of the picture. `tests/verify_video.py --variants video,alive` (add `--different` for the unrelated-shots case) scores the decoded MP4 frame by frame; `tests/test_mcp.py` animates an image and builds a video from a scene description.

## Voices (CPU text-to-speech)

The **Voice** view (and the `voice_*` MCP tools) turns text into spoken lines for your characters, entirely on the CPU, so it never competes with image generation for the GPU.

* **Speech:** [Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) (ONNX, Apache-2.0), about 2x faster than real time on a 12-thread CPU. It has 54 base voices; the studio blends and reshapes them.
* **Unique voices:** each character gets a voice designed from its description (orc: deep and gravelly; goblin: small and quick; elf: light and refined). A voice is a blend of base voices plus pitch/size, pace, brightness, breathiness, gravel, expressiveness and room, and a new voice is kept audibly different from the characters that already have one.
* **Emotions and tone:** neutral, happy, excited, sad, angry, fearful, whisper, shout, tender, sarcastic, tired, confident, menacing, curious. They change pace, pitch, loudness, pauses, breath and grit, with a little natural variation per sentence. Leave the emotion on *auto* and it is picked from the wording. Inline markup: `[angry]`, `[pause 0.6]`, `[breath]`, `[sigh]`, `*emphasis*`.
* **Scripts:** paste `Name (emotion): [tag] text` rows for any number of characters and get one wav per line plus a joined scene. New speakers are created on the fly; give them descriptions with `cast` (MCP) or the description box.
* **Listen & fix:** like the image repair loop, every line is transcribed by [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (also CPU). If words are lost or mumbled, it clips, or the pace is wrong for the emotion, the line is re-rendered slower and gentler and the best take is kept. The report lists every attempt.

Setup, once: `python setup_voice.py` (creates `.venv-voice`, installs `kokoro-onnx` and `qwen-asr` there, downloads about 350 MB of Kokoro files; the listener's ~1.9 GB downloads on first use, or pass `--asr`). Voice lines are `audio` assets (24 kHz mono wav with a waveform thumbnail) and appear in the Gallery under *Voices*.

Voice quality is protected by measurement: `tests/voice_quality.py` compares the studio's speech with raw Kokoro using Praat's harmonics-to-noise ratio, jitter and shimmer. The first version's pitch shifting and distortion cost 5.9 dB of HNR and doubled shimmer (the robotic sound); the current pipeline shifts pitch by clean resampling with Kokoro's speed compensating the duration, uses no per-sentence pitch jitter, merges very short sentences (the model is weak under about 10-20 tokens), picks base voices by their official quality grade, and stays within 0.9 dB of raw Kokoro. The listen-and-fix loop also flags noisy lines (HNR) and re-renders them clean.

Honest limits: Kokoro is a neutral reader, so emotion is acted by prosody and signal processing rather than by a model trained on emotive speech: it reads as clearly different moods, not as an actor's performance. Qwen3-ASR checks that the words came out clearly; it does not judge emotion, so emotional delivery is checked with measurable properties (pace, loudness, pitch) only. English voices only for now.

## Architecture
```
studio/config.py    settings            studio/engine.py   SD-Turbo: weighted prompts, samplers, img2img, hires,
studio/store.py     SQLite library                          reference attention, latent inpainting, morphing
studio/refine.py    vision inspector,   studio/tools.py    upscale, edit, extend, grading, transforms
                    criteria, repair    studio/motion.py   transition effects, Ken Burns, optical-flow interpolation
studio/stitch.py    shot planner, LLM,  studio/tasks.py    job bodies (generate, storyboard, repair, tools)
                    sheets, GIF/MP4     studio/server.py   FastAPI REST + WebSocket job events
studio/gamekit.py   sprite ops: cut-out, crop,     studio/game.py     game-asset API: characters, sprites, VFX,
                    pixel art, FX, atlas                       textures, crop, animate, export
studio_mcp.py       MCP server (82 tools)           studio/static/     single-page UI (ES modules, no build step)
tests/run_modes.py  end-to-end mode suite           tests/test_mcp.py  agent session over real MCP
```
Jobs run one at a time on a worker thread and stream progress over a WebSocket. Everything is saved under `library/` (`library/trash` holds deleted files).

## Tests
`python tests/run_modes.py` starts the server if needed and drives every mode: sizes, samplers, steps, guidance, clip skip, seed modes, matrix batches,
img2img, hires, cancel, library, compose, all edit tools, keyframe/transition modes, per-pair overrides, 12 export combinations, cast/continuity and re-roll,
asserting on real outputs (dimensions, determinism, frame counts). `--slow` adds the vision-model modes (needs Ollama). It deletes what it creates.

## Video quality defaults
Out of the box a storyboard renders with: the active model's own step count (Hyper-SD needs 4; lower values are clamped up, because a 4-step model run at 2 steps is soft); a **face detail pass** (YuNet finds faces, each is re-rendered at 512 px and blended back, and re-pasted after any video repaint so motion never softens a face); alternating Ken Burns motion, 2x frame smoothing; and **HD export** (Real-ESRGAN general-x4v3 blended 70/30 with a plain resize so skies stay smooth), 2x by default. Faces can also be fixed on any picture from Edit > Faces or the `improve_faces` MCP tool.

## Crashes
`run_studio.py` runs the server under a small supervisor. If the server process dies natively (for example the access violation in `c10.dll` seen on a shared, full GPU), the supervisor logs the exit code to `library/crash.log` (with a Python traceback when available) and restarts it, up to 5 times in 10 minutes; the browser shows "Server stopped, reconnecting…" and the MCP server restarts it too. The root cause of that rare PyTorch crash is not identified; close other GPU programs if it recurs.

## Troubleshooting
* *First image slow*: the model warms up once per launch (~20 s).
* *"No vision model"*: start Ollama and pull a vision model.
* *Out of memory*: lower size or hires scale; close other GPU apps.
* *Continuity not applied*: each shot must list its cast members; reference attention needs an Euler sampler (selected automatically).

## Rebuild the bundle
`build/studio.spec` (PyInstaller) then `build/pack.py`.

## Licence and attribution

The app shows this credit on its **About** screen (button in the top bar).
[SDUC License v1.1](LICENSE): source-available, not OSI open source. Commercial use requires visible credit.
**Credit: Tcoder-beelzebub and The Infi Dev Team.** Bundled models and libraries keep their own licences: see [NOTICE.md](NOTICE.md).
