"""FastAPI server: REST + WebSocket job events + static UI."""

import asyncio
import io
import queue
import threading
import time
import logging
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import gamekit, models, motion, stitch, tools
from . import settings as user_settings
from .engine import SCHEDULERS, Cancelled, Engine
from .store import IMG_DIR, LIB, THUMB_DIR, Store, new_id
from .styles import CATEGORIES, EXAMPLES, NEGATIVE_DEFAULT, STYLES
from .tasks import UPLOAD_DIR, Studio, compose_prompt, shot_prompt

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("studio")

app = FastAPI(title="Character Art Studio")
engine = Engine()
store = Store()
studio = Studio(engine, store)
from .video import VideoEngine  # noqa: E402

video = VideoEngine(engine)
studio.video = video


# ---------------------------------------------------------------- jobs / events
class Hub:
    def __init__(self):
        self.clients: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, ev: dict):
        if not self.loop:
            return
        for q in list(self.clients):
            self.loop.call_soon_threadsafe(q.put_nowait, ev)


hub = Hub()


class Job:
    def __init__(self, kind: str, title: str, fn, spec: dict):
        self.id = new_id()
        self.kind, self.title, self.fn, self.spec = kind, title, fn, spec
        self.state = "queued"
        self.done = self.total = 0
        self.message = "Queued"
        self.error = None
        self.cancelled = False
        self.created = time.time()
        self.started = self.finished = None
        self._last_step = 0.0
        self.results: list[str] = []      # ids of images this job produced
        self.extra: dict = {}             # job-specific ids (e.g. character_id)
        self.needs_engine = True          # False for jobs that do not use the diffusion model (vork renders)

    def view(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
                "done": self.done, "total": self.total, "message": self.message, "error": self.error,
                "created": self.created, "started": self.started, "finished": self.finished,
                "results": self.results, "extra": self.extra}

    def update(self, **kw):
        for k in ("done", "total", "message"):
            if k in kw:
                setattr(self, k, kw[k])
        hub.publish({"type": "job", "job": self.view()})

    def step(self, s, t):
        now = time.time()
        if now - self._last_step > 0.04 or s == t:
            self._last_step = now
            hub.publish({"type": "step", "job_id": self.id, "step": s, "steps": t})

    def image(self, rec: dict):
        self.results.append(rec["id"])
        hub.publish({"type": "image", "job_id": self.id, "image": rec})


class JobManager:
    def __init__(self):
        self.q: queue.Queue[Job] = queue.Queue()
        self.jobs: dict[str, Job] = {}
        self.current: Job | None = None
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, job: Job) -> Job:
        self.jobs[job.id] = job
        self.q.put(job)
        hub.publish({"type": "job", "job": job.view()})
        return job

    def cancel(self, jid: str):
        job = self.jobs.get(jid)
        if not job:
            return
        job.cancelled = True
        if job is self.current:
            engine.cancel_flag.set()
        elif job.state == "queued":
            job.state, job.message = "cancelled", "Cancelled"
            hub.publish({"type": "job", "job": job.view()})

    def cancel_all(self):
        for j in list(self.jobs.values()):
            if j.state in ("queued", "running"):
                self.cancel(j.id)

    def _worker(self):
        while True:
            job = self.q.get()
            if job.cancelled:
                continue
            self.current = job
            engine.cancel_flag.clear()
            job.state, job.started, job.message = "running", time.time(), "Starting"
            hub.publish({"type": "job", "job": job.view()})
            try:
                if job.needs_engine and engine.state != "ready":
                    job.message = "Waiting for model"
                    hub.publish({"type": "job", "job": job.view()})
                    while engine.state == "loading":
                        time.sleep(0.2)
                    if engine.state != "ready":
                        raise RuntimeError(engine.message)
                job.fn(job, job.spec)
                job.state, job.message = "done", "Done"
            except Cancelled:
                job.state, job.message = "cancelled", "Cancelled"
            except Exception as e:  # noqa: BLE001
                log.exception("job %s failed", job.title)
                job.state, job.error, job.message = "error", str(e), str(e)
            finally:
                job.finished = time.time()
                self.current = None
                hub.publish({"type": "job", "job": job.view()})
                if job.state == "done" and job.kind == "stitch" and job.spec.get("project_id"):
                    hub.publish({"type": "project", "id": job.spec["project_id"]})


jobs = JobManager()


@app.on_event("startup")
async def _startup():
    hub.loop = asyncio.get_running_loop()
    threading.Thread(target=engine.load, daemon=True).start()


# ---------------------------------------------------------------- info
@app.get("/api/status")
def status():
    return {
        "engine": {"state": engine.state, "message": engine.message, "device": engine.device,
                   "vram": engine.vram(), "model": (engine.model or {}).get("repo"), "model_id": (engine.model or {}).get("id"),
                   "model_name": (engine.model or {}).get("name"), "notice": engine.notice},
        "video": {"model_id": (video.model or {}).get("id") or models.selected_video_id(), "loaded": video.loaded(), "state": video.state, "message": video.message},
        "llm": {"available": stitch.LLM.available(), "loaded": stitch.LLM.model is not None,
                "model": stitch.LLM.model_id},
        "stats": store.stats(),
        "jobs": [j.view() for j in list(jobs.jobs.values())[-30:]],
    }


# ---------------------------------------------------------------- global settings
@app.get("/api/settings")
def get_settings():
    """Set-and-forget defaults (auto-fix faces/hands). Stored in library/settings.json
    alongside the selected model; per-call spec values override these."""
    return {"settings": user_settings.load_settings(), "defaults": user_settings.DEFAULTS}


@app.post("/api/settings")
def post_settings(body: dict = Body(...)):
    try:
        return {"settings": user_settings.update_settings(body), "defaults": user_settings.DEFAULTS}
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------- models
def _model_view():
    active = (engine.model or {}).get("id")
    return {"models": [models.public(m, active) for m in models.all_models()], "active": active, "fallback": models.FALLBACK_ID,
            "state": engine.state, "message": engine.message, "notice": engine.notice}


@app.get("/api/models")
def list_models():
    return _model_view()


@app.post("/api/models/select")
def select_model(body: dict = Body(...)):
    m = models.get(body.get("id", ""))
    if not m:
        raise HTTPException(404, f"unknown model '{body.get('id')}'")
    if engine.state == "loading":
        raise HTTPException(409, "a model is already loading")
    if m["id"] == (engine.model or {}).get("id") and engine.state == "ready":
        engine.notice = None
        return {**_model_view(), "started": False}
    engine.state, engine.message = "loading", f"Switching to {m['name']}…"
    threading.Thread(target=engine.switch, args=(m["id"],), daemon=True).start()
    hub.publish({"type": "ping", "engine": engine.state, "message": engine.message, "vram": engine.vram()})
    return {**_model_view(), "started": True}


@app.get("/api/models/search")
def search_models(q: str = ""):
    try:
        return {"results": models.search_hf(q)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Hugging Face search failed: {e}")


@app.post("/api/models/add")
def add_model(body: dict = Body(...)):
    try:
        m = models.add_custom(body.get("repo", ""), body.get("name", ""), int(body.get("steps", 4)), float(body.get("guidance", 0.0)),
                              body.get("scheduler", "euler_a"), body.get("lora_repo", ""), body.get("lora_weight", ""), float(body.get("lora_scale", 1.0)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"model": models.public(m)}


@app.delete("/api/models/{mid}")
def remove_model(mid: str):
    m = models.get(mid)
    if not m or m.get("role") != "custom":
        raise HTTPException(400, "only models you added can be removed")
    if (engine.model or {}).get("id") == mid:
        raise HTTPException(409, "that model is active; select another first")
    return {"ok": models.remove_custom(mid)}


# ---------------------------------------------------------------- video models
def _video_view():
    return {"models": [dict(m, installed=models.video_installed(m), active=m["id"] == models.selected_video_id()) for m in models.VIDEO_MODELS],
            "active": models.selected_video_id(), "loaded": video.loaded(), "state": video.state, "message": video.message}


@app.get("/api/video/models")
def list_video_models():
    return _video_view()


@app.post("/api/video/select")
def select_video_model(body: dict = Body(...)):
    m = next((x for x in models.VIDEO_MODELS if x["id"] == body.get("id")), None)
    if not m:
        raise HTTPException(404, f"unknown video model '{body.get('id')}'")
    if video.state == "loading":
        raise HTTPException(409, "a video model is already loading")
    models.remember_video(m["id"])
    video.state, video.message = "loading", f"Preparing {m['name']}…"

    def go():
        try:
            video.load(m["id"])
        except Exception as e:  # noqa: BLE001
            log.exception("video model failed to load")
            video.state, video.message = "error", f"{type(e).__name__}: {str(e)[:200]}"
    threading.Thread(target=go, daemon=True).start()
    return _video_view()


@app.post("/api/video/animate")
def video_animate(spec: dict = Body(...)):
    if not store.get_image(spec.get("asset_id", "")):
        raise HTTPException(404, "image not found")
    j = jobs.submit(Job("video", "Animate image", studio.run_animate, spec))
    return j.view()


@app.get("/api/library-data")
def library_data():
    return {
        "styles": STYLES, "categories": CATEGORIES, "negative": NEGATIVE_DEFAULT, "examples": EXAMPLES,
        "schedulers": SCHEDULERS, "effects": motion.EFFECTS, "motions": motion.MOTIONS,
        "arcs": {k: v["label"] for k, v in stitch.ARCS.items()},
        "presets": store.list_presets(),
    }


@app.post("/api/tokens")
def tokens(body: dict = Body(...)):
    return engine.token_info(body.get("text", ""))


# ---------------------------------------------------------------- generate
def _title(spec):
    return (spec.get("prompt") or "").strip()[:60] or "Generation"


@app.post("/api/generate")
def generate(spec: dict = Body(...)):
    j = jobs.submit(Job("generate", _title(spec), studio.run_generate, spec))
    return j.view()


@app.get("/api/jobs")
def list_jobs():
    return [j.view() for j in jobs.jobs.values()]


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    j = jobs.jobs.get(jid)
    if not j:
        raise HTTPException(404)
    return j.view()


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str):
    jobs.cancel(jid)
    return {"ok": True}


@app.post("/api/jobs/cancel-all")
def cancel_all():
    jobs.cancel_all()
    return {"ok": True}


@app.post("/api/import")
def import_upload(body: dict = Body(...)):
    """Register an uploaded file as a library image so it can be edited like any other."""
    p = UPLOAD_DIR / Path(body["upload_id"]).name
    if not p.exists():
        raise HTTPException(404)
    img = Image.open(p).convert("RGB")
    return studio.save_image(img, kind="image", prompt="(imported image)", params={"tool": "import"})


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Not an image")
    uid = new_id() + ".png"
    img.save(UPLOAD_DIR / uid)
    return {"upload_id": uid, "w": img.width, "h": img.height, "url": f"/lib/uploads/{uid}"}


# ---------------------------------------------------------------- library
@app.get("/api/images")
def images(q: str = "", kind: str = "", fav: bool = False, project: str = "", tag: str = "",
           sort: str = "new", limit: int = 120, offset: int = 0, min_rating: int = 0):
    kinds = [k for k in kind.split(",") if k] or None
    return store.list_images(q, kinds, fav, project or None, tag or None, sort, limit, offset, min_rating)


@app.get("/api/images/{iid}")
def image(iid: str):
    rec = store.get_image(iid)
    if not rec:
        raise HTTPException(404)
    return rec


@app.patch("/api/images/{iid}")
def patch_image(iid: str, body: dict = Body(...)):
    return store.update_image(iid, **body)


@app.delete("/api/images/{iid}")
def delete_image(iid: str):
    return {"ok": store.delete_image(iid)}


@app.post("/api/images/bulk")
def bulk(body: dict = Body(...)):
    ids, action = body.get("ids", []), body.get("action")
    for iid in ids:
        if action == "delete":
            store.delete_image(iid)
        elif action == "fav":
            store.update_image(iid, fav=bool(body.get("value", True)))
        elif action == "tag":
            rec = store.get_image(iid)
            if rec:
                tags = sorted(set(rec["tags"]) | {body["value"]}) if body.get("add", True) else \
                    [t for t in rec["tags"] if t != body["value"]]
                store.update_image(iid, tags=tags)
    return {"ok": True, "count": len(ids)}


@app.get("/api/tags")
def tags():
    return store.tag_counts()


@app.post("/api/compose")
def compose(body: dict = Body(...)):
    ids = body.get("ids", [])
    recs = [store.get_image(i) for i in ids]
    recs = [r for r in recs if r]
    if not recs:
        raise HTTPException(400, "No images")
    imgs = [Image.open(IMG_DIR / r["file"]).convert("RGB") for r in recs]
    caps = [r["prompt"][:48] for r in recs] if body.get("captions") else None
    if body.get("kind") == "gif":
        fps = int(body.get("fps", 8))
        gid = new_id()
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{gid}.gif"
        stitch.save_gif(imgs, [int(1000 / fps)] * len(imgs), IMG_DIR / name, loop=True)
        t = imgs[0].copy()
        t.thumbnail((420, 420))
        t.save(THUMB_DIR / f"{gid}.webp")
        return store.add_image(id=gid, file=name, thumb=f"{gid}.webp", w=imgs[0].width, h=imgs[0].height,
                               kind="anim", prompt="Composed animation", params={"format": "gif", "from": ids})
    sheet = stitch.compose_sheet(
        imgs, caps, layout=body.get("layout", "grid"), cols=int(body.get("cols", 3)),
        cell=int(body.get("cell", 384)), gutter=int(body.get("gutter", 16)), bg=body.get("bg", "#0e0e14"),
        border=int(body.get("border", 0)), radius=int(body.get("radius", 0)), title=body.get("title") or None)
    return studio.save_image(sheet, kind="sheet", prompt="Composed sheet", params={"from": ids, **body})


# ---------------------------------------------------------------- stitch
def _with_ids(plan: dict) -> dict:
    """Give cast members ids and translate shot cast names to ids."""
    ids = {}
    for c in plan.get("cast", []):
        c["id"] = new_id()
        c.setdefault("ref_image_id", None)
        c.setdefault("candidates", [])
        ids[c["name"]] = c["id"]
    for s in plan["shots"]:
        s["cast"] = [ids[n] for n in s.get("cast", []) if n in ids]
    return plan


@app.post("/api/stitch/prompts")
def stitch_prompts(body: dict = Body(...)):
    d = body["data"]
    out = []
    for i in range(len(d["shots"])):
        text = shot_prompt(d, i)
        out.append({"prompt": text, **engine.token_info(text)})
    return out


@app.post("/api/stitch/plan")
def stitch_plan(body: dict = Body(...)):
    scene = body.get("scene", "").strip()
    n = max(2, min(int(body.get("n", 6)), 16))
    arc = body.get("arc", "cinematic")
    if not scene:
        raise HTTPException(400, "Describe the scene first")
    if body.get("use_llm", True) and stitch.LLM.available():
        try:
            return _with_ids(stitch.llm_plan(scene, n, arc))
        except Exception as e:  # noqa: BLE001
            log.exception("LLM planning failed")
            plan = stitch.heuristic_plan(scene, n, arc)
            plan["note"] = f"LLM failed ({e}); used templates"
            return _with_ids(plan)
    return _with_ids(stitch.heuristic_plan(scene, n, arc))


@app.post("/api/assist")
def assist(body: dict = Body(...)):
    if not stitch.LLM.available():
        raise HTTPException(400, "Local language model not found")
    return {"text": stitch.assist_prompt(body.get("text", ""), body.get("mode", "expand"))}


@app.post("/api/llm/unload")
def llm_unload():
    stitch.LLM.unload()
    return {"ok": True}


@app.get("/api/projects")
def projects():
    return store.list_projects()


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    p = store.get_project(pid)
    if not p:
        raise HTTPException(404)
    return p


@app.put("/api/projects")
def put_project(body: dict = Body(...)):
    return store.save_project(body.get("id"), body.get("name") or "Untitled storyboard", body["data"])


@app.delete("/api/projects/{pid}")
def del_project(pid: str):
    store.delete_project(pid)
    return {"ok": True}


STORY_DEFAULTS = dict(
    width=576, height=448, steps=2, scheduler="euler_a", clip_skip=1, styles=[{"id": "painterly", "weight": 1}, {"id": "volumetric", "weight": 1}],
    quality={"enabled": False}, continuity=True, cast_strength=1, prev_strength=0.35, trans_ref=1, kf_mode="chained", kf_strength=0.65,
    chain_ref="prev", seed_mode="random", seed="", trans_frames=8, trans_method="flow", trans_effect="fade", trans_strength=0.35, trans_video=True, trans_video_strength=0.35, trans_morph_strength=0.75, face_detail=True, face_strength=0.5,
    alive_strength=0.65, alive_prompt="gentle natural motion, wind in hair and clothes, drifting light, cinematic", ease="in_out",
    motion="alternate", motion_amount=0.08, smooth=2, export_scale=2, fps=12, hold_ms=700, loop="loop", sheet_layout="comic", sheet_cols=3, sheet_cell=384,
    sheet_gutter=16, sheet_border=0, sheet_radius=0)


def story_defaults() -> dict:
    """STORY_DEFAULTS with the active model's own steps / guidance / sampler (a 1-step model and a 5-step one need different settings)."""
    m = engine.model or {}
    d = dict(STORY_DEFAULTS)
    if m:
        d.update(steps=int(m.get("steps", d["steps"])), guidance=float(m.get("guidance", 0.0)), scheduler=m.get("scheduler", d["scheduler"]))
    return d


@app.post("/api/stitch/create")
def stitch_create(body: dict = Body(...)):
    """Plan a scene and save it as a storyboard project with the app's default settings (used by the MCP server)."""
    plan = stitch_plan({"scene": body.get("scene", ""), "n": body.get("n", 6), "arc": body.get("arc", "cinematic"), "use_llm": body.get("use_llm", False)})
    settings = {**story_defaults(), **(body.get("settings") or {})}
    if body.get("style_ids"):
        settings["styles"] = [{"id": i, "weight": 1} for i in body["style_ids"]]
    data = {"scene": body["scene"], "anchor": plan["anchor"], "cast": plan["cast"], "arc": body.get("arc", "cinematic"), "n": len(plan["shots"]),
            "shots": [{**sh, "seed": None, "image_id": None} for sh in plan["shots"]], "trans": {}, "outputs": None, "settings": settings}
    return store.save_project(None, body.get("name") or body["scene"][:40], data)


@app.post("/api/stitch/demo")
def stitch_demo():
    """The ready-made 'Lantern Keeper' storyboard (same as the in-app Load demo)."""
    def cid():
        return new_id()
    mara, lantern, smoke = cid(), cid(), cid()

    def sh(caption, prompt, cast):
        return {"caption": caption, "prompt": prompt, "seed": None, "image_id": None, "cast": cast}
    data = {
        "scene": "A young lighthouse keeper named Mara with a red lantern and her old grey cat Smoke, on the last stormy night before the lighthouse goes automatic",
        "anchor": "storm-lashed lighthouse on a rocky coast, dusk, rain, moody light", "arc": "cinematic", "n": 5, "trans": {}, "outputs": None,
        "settings": story_defaults(),
        "cast": [
            {"id": mara, "name": "Mara", "kind": "character", "desc": "young woman, short dark hair, round glasses, mustard yellow raincoat with hood, green scarf", "ref_image_id": None, "candidates": []},
            {"id": lantern, "name": "Lantern", "kind": "prop", "desc": "antique brass lantern with a glowing red glass", "ref_image_id": None, "candidates": []},
            {"id": smoke, "name": "Smoke", "kind": "character", "desc": "old grey tabby cat with amber eyes", "ref_image_id": None, "candidates": []}],
        "shots": [
            sh("Arrival", "wide shot, walking up a stormy cliff path toward the lighthouse", [mara, lantern]),
            sh("Doorway", "medium shot, standing in a stone doorway, rain falling", [mara, smoke]),
            sh("The climb", "low angle, climbing a spiral staircase inside the tower", [mara, lantern]),
            sh("The lamp", "close-up portrait, lighting the great lamp, golden glow", [mara]),
            sh("Dawn", "wide shot, sitting on the gallery rail at sunrise, calm sea, cat beside her", [mara, smoke])]}
    return store.save_project(None, "Demo · The Lantern Keeper", data)


@app.post("/api/stitch/run")
def stitch_run(spec: dict = Body(...)):
    j = jobs.submit(Job("stitch", f"Storyboard · {spec.get('stage', 'all')}", studio.run_stitch, spec))
    return j.view()


@app.post("/api/stitch/assemble")
def stitch_assemble(body: dict = Body(...)):
    try:
        return studio.assemble(body["project_id"], opts=body.get("opts"))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------- quality loop
@app.get("/api/inspector")
def inspector_info():
    ins = studio.inspector
    models = ins.models()
    return {"available": bool(models), "models": models, "model": ins.choose()}


@app.put("/api/inspector")
def inspector_set(body: dict = Body(...)):
    studio.inspector.model = body.get("model") or None
    return inspector_info()


@app.post("/api/refine")
def refine(body: dict = Body(...)):
    ids = body.get("ids") or []
    if not ids:
        raise HTTPException(400, "No images")
    j = jobs.submit(Job("refine", f"Repair {len(ids)} image{'s' if len(ids) > 1 else ''}", studio.run_refine, body))
    return j.view()


@app.post("/api/inspect")
def inspect_image(body: dict = Body(...)):
    """Where are the faces / hands / feet? Boxes are returned normalised 0-1 for overlays."""
    from .refine import haar_faces
    img = studio.load_image(body["id"])
    if img is None:
        raise HTTPException(404)
    kinds = tuple(body.get("kinds") or ("face", "hand", "foot"))
    regs = studio.inspector.ground(img, kinds) if studio.inspector.available() else None
    src = "vision"
    if regs is None:
        regs, src = haar_faces(img), "opencv"
    W, H = img.size
    return {"source": src, "regions": [{"kind": r["kind"], "box": [r["box"][0] / W, r["box"][1] / H, r["box"][2] / W, r["box"][3] / H]} for r in regs]}


# ---------------------------------------------------------------- image tools
def _tool_job(kind: str, title: str, fn, body: dict):
    if not body.get("id"):
        raise HTTPException(400, "No source image")
    return jobs.submit(Job(kind, title, fn, body)).view()


@app.post("/api/tools/upscale")
def tool_upscale(body: dict = Body(...)):
    return _tool_job("tool", f"Upscale ×{body.get('scale', 2):g}", studio.run_upscale, body)


@app.post("/api/tools/edit")
def tool_edit(body: dict = Body(...)):
    if not body.get("mask"):
        raise HTTPException(400, "Paint a mask first")
    return _tool_job("tool", "Masked edit", studio.run_edit, body)


@app.post("/api/tools/facefix")
def tool_facefix(body: dict = Body(...)):
    return _tool_job("tool", "Face detail", studio.run_facefix, body)


@app.post("/api/tools/sticker")
def tool_sticker(body: dict = Body(...)):
    if not body.get("mask"):
        raise HTTPException(400, "Paint the area where the sticker should go")
    return _tool_job("tool", "Sticker", studio.run_sticker, body)


@app.post("/api/tools/extend")
def tool_extend(body: dict = Body(...)):
    return _tool_job("tool", "Extend canvas", studio.run_extend, body)


@app.post("/api/tools/variations")
def tool_variations(body: dict = Body(...)):
    return _tool_job("tool", "Variations", studio.run_variations, body)


@app.post("/api/tools/adjust")
def tool_adjust(body: dict = Body(...)):
    """preview=true returns a PNG of a downscaled render (fast, for sliders); otherwise saves a new image."""
    rec = store.get_image(body["id"])
    img = studio.load_keep_alpha(body["id"])
    if not rec or img is None:
        raise HTTPException(404)
    if body.get("preview"):
        small = img.copy()
        small.thumbnail((int(body.get("max", 900)), int(body.get("max", 900))))
        buf = io.BytesIO()
        graded = tools.adjust(small, {**tools.LOOKS.get(body.get("look"), {}), **(body.get("params") or {})})
        (gamekit.on_checker(graded) if graded.mode == "RGBA" else graded).save(buf, "JPEG", quality=88)
        return Response(buf.getvalue(), media_type="image/jpeg")
    params = {**tools.LOOKS.get(body.get("look"), {}), **(body.get("params") or {})}
    out = tools.adjust(img, params)
    return studio._derive(rec, out, "adjust", {"adjust": params, "look": body.get("look")})


@app.post("/api/tools/transform")
def tool_transform(body: dict = Body(...)):
    rec = store.get_image(body["id"])
    img = studio.load_keep_alpha(body["id"])
    if not rec or img is None:
        raise HTTPException(404)
    return studio._derive(rec, tools.transform(img, body.get("ops") or {}), "transform", {"ops": body.get("ops")})


# ---------------------------------------------------------------- presets
@app.put("/api/presets/{name}")
def put_preset(name: str, body: dict = Body(...)):
    store.save_preset(name, body)
    return store.list_presets()


@app.delete("/api/presets/{name}")
def del_preset(name: str):
    store.delete_preset(name)
    return store.list_presets()


# ---------------------------------------------------------------- websocket + static
@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q: asyncio.Queue = asyncio.Queue()
    hub.clients.add(q)
    try:
        await sock.send_json({"type": "hello"})
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), timeout=20)
                await sock.send_json(ev)
            except asyncio.TimeoutError:
                await sock.send_json({"type": "ping", "engine": engine.state, "message": engine.message,
                                      "vram": engine.vram()})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.discard(q)


from .game import build_router  # noqa: E402

app.include_router(build_router(studio, store, jobs, Job, engine))

from .voice_routes import build_voice_router  # noqa: E402

app.include_router(build_voice_router(studio, store, jobs, Job))

app.mount("/lib/images", StaticFiles(directory=IMG_DIR), name="images")
app.mount("/lib/thumbs", StaticFiles(directory=THUMB_DIR), name="thumbs")
app.mount("/lib/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
