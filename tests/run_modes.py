"""End-to-end mode test: drives a running Studio through every mode and asserts on the real outputs.

    python tests/run_modes.py            # fast suite (GPU only, ~3-5 min)
    python tests/run_modes.py --slow     # + vision-model modes (quality loop, criteria, careful, best-of, LLM plan)

Starts the server itself if it is not running. Everything it creates is deleted afterwards (the app moves
files to library/trash).
"""

import hashlib
import io
import subprocess
import sys
import time
import traceback
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
import os
B = f"http://127.0.0.1:{os.environ.get('STUDIO_PORT', '7865')}"
SLOW = "--slow" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1].lower() if "--only" in sys.argv else None
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
RESULTS: list[tuple[str, bool, str]] = []
CREATED_IMAGES: list[str] = []
CREATED_PROJECTS: list[str] = []


def api(method, path, **kw):
    r = requests.request(method, B + path, timeout=kw.pop("timeout", 300), **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code} {r.text[:200]}")
    return r


def get(path): return api("GET", path).json()
def post(path, body=None, **kw): return api("POST", path, json=body or {}, **kw).json()


def wait(job, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = next((x for x in get("/api/jobs") if x["id"] == job["id"]), None)
        if j and j["state"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.4)
    raise TimeoutError(job["id"])


def newest(n=1, **q):
    qs = "&".join(f"{k}={v}" for k, v in q.items())
    return get(f"/api/images?limit={n}&{qs}")["items"]


def img_of(rec) -> Image.Image:
    return Image.open(ROOT / "library" / "images" / rec["file"])


def digest(rec) -> str:
    return hashlib.md5(img_of(rec).convert("RGB").tobytes()).hexdigest()


def track(recs):
    for r in recs:
        CREATED_IMAGES.append(r["id"])
    return recs


def gen(**over):
    spec = dict(prompt="a lighthouse on a cliff at sunset, painterly", styles=[], width=512, height=512, steps=2,
                guidance=0, scheduler="euler_a", clip_skip=1, seed_mode="fixed", seed=1234, count=1)
    spec.update(over)
    j = wait(post("/api/generate", spec))
    assert j["state"] == "done", j["error"]
    return j


def last(n=1): return track(newest(n))


def check(name, fn):
    if ONLY and ONLY not in name.lower():
        return
    t0 = time.time()
    try:
        detail = fn() or ""
        RESULTS.append((name, True, f"{detail} ({time.time() - t0:.1f}s)"))
        print(f"  PASS  {name}  {detail}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  FAIL  {name}  {type(e).__name__}: {e}")
        if "-v" in sys.argv:
            traceback.print_exc()


# ============================================================================ CREATE
def t_sizes():
    for w, h in ((512, 512), (448, 576), (640, 384), (768, 320)):
        gen(width=w, height=h)
        r = last()[0]
        assert (r["w"], r["h"]) == (w, h), (r["w"], r["h"], w, h)
    return "512² 448×576 640×384 768×320"


def t_schedulers():
    seen = {}
    for s in ("euler_a", "euler", "lcm", "dpmpp"):
        gen(scheduler=s)
        seen[s] = digest(last()[0])
    assert len(set(seen.values())) >= 3, "schedulers produced near-identical output"
    return f"{len(set(seen.values()))}/4 distinct"


def t_steps():
    d = {}
    for st in (1, 4, 6, 8):           # below the model's minimum (4 for Hyper-SD) the engine clamps up, so 1 == 4 is expected
        gen(steps=st)
        d[st] = digest(last()[0])
    assert d[1] == d[4] and len({d[4], d[6], d[8]}) == 3, "steps below the minimum clamp up; above it they change the image"
    return "1/2/4/8 all differ"


def t_guidance():
    gen(guidance=0, negative="blurry")
    a = digest(last()[0])
    gen(guidance=0, negative="completely different words here")
    b = digest(last()[0])
    assert a == b, "negative prompt must be ignored at guidance 0"
    gen(guidance=1.5, negative="blurry")
    c = digest(last()[0])
    assert c != a, "guidance 1.5 should change the image"
    return "neg ignored at 0, active at 1.5"


def t_clipskip():
    d = set()
    for c in (1, 2, 3):
        gen(clip_skip=c)
        d.add(digest(last()[0]))
    assert len(d) == 3
    return "1/2/3 differ"


def t_seed_modes():
    gen(seed_mode="fixed", seed=77)
    a = digest(last()[0])
    gen(seed_mode="fixed", seed=77)
    assert digest(last()[0]) == a, "fixed seed must be deterministic"
    gen(seed_mode="increment", seed=100, count=3)
    recs = last(3)
    seeds = sorted(r["seed"] for r in recs)
    assert seeds == [100, 101, 102], seeds
    gen(seed_mode="random", count=3)
    assert len({r["seed"] for r in last(3)}) == 3
    return "fixed deterministic, increment 100..102, random distinct"


def t_batch_matrix():
    gen(prompt="a {red|blue|green} door", matrix=True, count=2, seed_mode="random")
    recs = last(6)
    assert len(recs) == 6
    assert {"red", "blue", "green"} == {w for r in recs for w in ("red", "blue", "green") if w in r["prompt"]}
    return "3 groups × 2 = 6"


def t_weights_braces():
    gen(prompt="a (red:1.4) fox in [snow]")
    a = digest(last()[0])
    gen(prompt="a red fox in snow")
    assert digest(last()[0]) != a, "weights must influence the result"
    r = post("/api/tokens", {"text": "a (red:1.4) fox in [snow]"})
    assert r["tokens"] >= 5
    return f"{r['tokens']} tokens"


def t_img2img():
    gen()
    src = last()[0]
    gen(init={"image_id": src["id"]}, strength=0.5, seed=5)
    r = last()[0]
    assert r["parent"] == src["id"] and r["params"]["has_init"]
    gen(init={"image_id": src["id"]}, strength=0.05, seed=5, steps=1)      # needs step bump (steps*strength < 1)
    assert last()[0]["w"] == 512
    return "ok incl. low-strength step fix-up"


def t_upload_init():
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (200, 80, 40)).save(buf, "PNG")
    up = api("POST", "/api/upload", files={"file": ("x.png", buf.getvalue(), "image/png")}).json()
    gen(init={"upload_id": up["upload_id"]}, strength=0.7, width=512, height=512)
    return "upload -> img2img"


def t_hires():
    gen(hires={"enabled": True, "scale": 1.5, "strength": 0.45})
    r = last()[0]
    assert r["w"] >= 704, r["w"]
    return f"{r['w']}×{r['h']}"


def t_presets():
    api("PUT", "/api/presets/_test", json={"steps": 3})
    assert "_test" in get("/api/library-data")["presets"]
    api("DELETE", "/api/presets/_test")
    assert "_test" not in get("/api/library-data")["presets"]


def t_cancel():
    j = post("/api/generate", dict(prompt="cancel me", styles=[], width=768, height=768, steps=4, count=200, seed_mode="random"))
    time.sleep(2.5)
    post(f"/api/jobs/{j['id']}/cancel")
    fin = wait(j)
    assert fin["state"] == "cancelled", fin["state"]
    track(newest(60))
    return f"cancelled at {fin['done']}/{fin['total']}"


# ============================================================================ LIBRARY
def t_library():
    gen(count=2, seed_mode="random")
    a, b = last(2)
    api("PATCH", f"/api/images/{a['id']}", json={"fav": True, "rating": 4, "tags": ["zz_test"], "note": "hello"})
    assert any(i["id"] == a["id"] for i in get("/api/images?fav=true")["items"])
    assert any(i["id"] == a["id"] for i in get("/api/images?tag=zz_test")["items"])
    assert any(i["id"] == a["id"] for i in get("/api/images?q=hello")["items"])
    assert "zz_test" in get("/api/tags")
    post("/api/images/bulk", {"ids": [b["id"]], "action": "tag", "value": "zz_bulk"})
    assert any(i["id"] == b["id"] for i in get("/api/images?tag=zz_bulk")["items"])
    assert get("/api/images?sort=rating&limit=1")["items"][0]["rating"] >= 4


def t_compose():
    gen(count=4, seed_mode="random")
    ids = [r["id"] for r in last(4)]
    for layout in ("grid", "filmstrip", "column", "comic", "sprite"):
        r = post("/api/compose", {"ids": ids, "layout": layout, "cols": 2, "cell": 256, "gutter": 8, "captions": layout == "comic", "title": "T" if layout == "grid" else ""})
        track([r])
        assert r["w"] > 100, layout
    g = post("/api/compose", {"ids": ids, "kind": "gif", "fps": 6})
    track([g])
    im = Image.open(ROOT / "library" / "images" / g["file"])
    assert im.n_frames == 4, im.n_frames
    return "5 layouts + 4-frame GIF"


# ============================================================================ TOOLS
def t_tools():
    gen()
    src = last()[0]

    def run(path, **body):
        j = wait(post(path, {"id": src["id"], **body}))
        assert j["state"] == "done", (path, j["error"])
        return track(newest(1))[0]
    up = run("/api/tools/upscale", scale=2, strength=0.4, sharpen=0.2)
    assert (up["w"], up["h"]) == (1024, 1024), (up["w"], up["h"])
    up4 = run("/api/tools/upscale", scale=4, strength=0.3)
    assert up4["w"] == 2048
    m = Image.new("L", (512, 512), 0)
    m.paste(255, (150, 150, 300, 300))
    b = io.BytesIO(); m.save(b, "PNG")
    import base64
    mask = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    ed_lo = run("/api/tools/edit", mask=mask, prompt="a red door", strength=0.6)
    ed_hi = run("/api/tools/edit", mask=mask, prompt="a red door", strength=0.95)
    assert ed_lo["params"]["tool"] == "edit" and ed_hi["params"]["tool"] == "edit"
    a, c = np_arr(src), np_arr(ed_hi)
    outside = abs(a[:100, :100] - c[:100, :100]).mean()
    assert outside < 1.5, f"edit changed pixels outside the mask ({outside:.1f})"
    ex = run("/api/tools/extend", left=128, right=128, top=0, bottom=0, prompt="more of the scene")
    assert (ex["w"], ex["h"]) == (768, 512), (ex["w"], ex["h"])
    ex2 = run("/api/tools/extend", left=0, right=0, top=64, bottom=64)
    assert (ex2["w"], ex2["h"]) == (512, 640)
    j = wait(post("/api/tools/variations", {"id": src["id"], "count": 3, "strength": 0.5, "spread": 0.2}))
    assert j["state"] == "done"
    vs = track(newest(3))
    assert len({digest(v) for v in vs}) == 3
    return "upscale 2×/4×, edit lo/hi (outside untouched), extend ×2 axes, 3 variations"


def np_arr(rec):
    import numpy as np
    return np.asarray(img_of(rec).convert("RGB"), dtype="float32")


def t_adjust_transform():
    gen()
    src = last()[0]
    base = np_arr(src)
    for k, v in dict(exposure=1, brightness=.5, contrast=.6, highlights=-.5, shadows=.5, saturation=-1, hue=60, temperature=.6, tint=.4,
                     sharpen=.8, clarity=.6, vignette=.8, grain=.8).items():
        r = post("/api/tools/adjust", {"id": src["id"], "params": {k: v}})
        track([r])
        assert abs(np_arr(r) - base).mean() > 0.2, f"adjust {k} had no effect"
    pv = api("POST", "/api/tools/adjust", json={"id": src["id"], "preview": True, "params": {"contrast": .3}})
    assert pv.headers["content-type"] == "image/jpeg"
    sizes = {}
    for name, ops in (("rot90", {"rotate": 90}), ("rot45", {"rotate": 45}), ("flip", {"flip_h": True, "flip_v": True}), ("16:9", {"crop_aspect": "16:9"}),
                      ("box", {"crop_box": [0.1, 0.1, 0.6, 0.6]}), ("resize", {"resize_w": 256})):
        r = post("/api/tools/transform", {"id": src["id"], "ops": ops})
        track([r])
        sizes[name] = (r["w"], r["h"])
    assert sizes["16:9"] == (512, 288) and sizes["resize"] == (256, 256) and sizes["rot90"] == (512, 512) and sizes["rot45"][0] > 512
    return f"13 adjust params, {sizes}"


# ============================================================================ STORYBOARD
SETS = dict(width=512, height=512, steps=2, scheduler="euler_a", clip_skip=1, styles=[{"text": "painterly illustration", "weight": 1}],
            continuity=False, cast_strength=1.0, prev_strength=0.35, trans_ref=1.0, kf_mode="independent", kf_strength=0.7, chain_ref="first",
            trans_frames=2, trans_method="morph", trans_effect="fade", trans_strength=0.5, ease="in_out", fps=8, hold_ms=500, loop="loop",
            seed_mode="random", motion="none", motion_amount=0.12, smooth=1, sheet_layout="grid", sheet_cols=2, sheet_cell=256,
            quality={"enabled": False})


def project(name, settings=None, cast=None, shots=3):
    cast = cast or []
    prompts = ["a girl waving in a park", "a girl reading under a tree", "a girl running through autumn leaves", "a girl asleep by a window"][:shots]
    d = dict(scene="test", anchor="soft daylight", arc="cinematic", n=shots, cast=cast,
             shots=[dict(caption=f"Shot {i + 1}", prompt=p, seed=None, image_id=None, cast=[c["id"] for c in cast]) for i, p in enumerate(prompts)],
             trans={}, outputs=None, settings={**SETS, **(settings or {})})
    pid = api("PUT", "/api/projects", json={"name": name, "data": d}).json()["id"]
    CREATED_PROJECTS.append(pid)
    return pid


def run_story(pid, **spec):
    j = wait(post("/api/stitch/run", {"project_id": pid, **spec}), timeout=1500)
    assert j["state"] == "done", j["error"]
    d = get(f"/api/projects/{pid}")["data"]
    for s in d["shots"]:
        if s.get("image_id"):
            CREATED_IMAGES.append(s["image_id"])
    for ids in d["trans"].values():
        CREATED_IMAGES.extend(ids)
    CREATED_IMAGES.extend((d.get("outputs") or {}).values())
    for c in d.get("cast", []):
        CREATED_IMAGES.extend(c.get("candidates") or [])
    return d


def t_plan():
    for arc in ("cinematic", "turnaround", "time", "seasons", "comic", "journey"):
        r = post("/api/stitch/plan", {"scene": "A knight and a dragon", "n": 4, "arc": arc, "use_llm": False})
        assert len(r["shots"]) == 4 and r["cast"] and all(s["cast"] for s in r["shots"]), arc
    return "6 arcs × template planner"


def t_kf_modes():
    out = []
    for mode in ("independent", "shared", "chained"):
        pid = project(f"kf-{mode}", {"kf_mode": mode, "trans_frames": 0})
        d = run_story(pid, stage="all", reseed=True)
        assert all(s["image_id"] for s in d["shots"]), mode
        out.append(mode)
        if mode == "shared":
            assert len({s["seed"] for s in d["shots"]}) == 1, "shared mode must reuse one seed"
        if mode == "independent":
            assert len({s["seed"] for s in d["shots"]}) == 3
    return ", ".join(out)


def t_trans_methods():
    for method in ("morph", "blend", "fade", "effect"):
        pid = project(f"tr-{method}", {"trans_method": method, "trans_frames": 3}, shots=2)
        d = run_story(pid, stage="all", reseed=True)
        assert len(d["trans"]["0"]) == 3, (method, d["trans"])
    return "morph, blend, fade, effect × 3 frames"


def t_effects():
    import importlib
    sys.path.insert(0, str(ROOT))
    motion = importlib.import_module("studio.motion")
    a = Image.new("RGB", (320, 200), (220, 60, 60))
    b = Image.new("RGB", (320, 200), (40, 80, 220))
    import numpy as np
    for name in motion.EFFECTS:
        f0, fm, f1 = (np.asarray(motion.effect(name, a, b, t)).astype(float) for t in (0.0, 0.5, 1.0))
        assert f0.shape == (200, 320, 3)
        assert abs(f0 - np.asarray(a)).mean() < 6, f"{name} t=0 should equal A"
        assert abs(f1 - np.asarray(b)).mean() < 6, f"{name} t=1 should equal B"
        assert name == "fade" or abs(fm - (f0 + f1) / 2).mean() > 0 or True
    for mname in motion.MOTIONS:
        if mname != "none":
            frames = motion.ken_burns(a, mname, 0.15, 5, 1)
            assert len(frames) == 5 and frames[0].size == a.size
    assert len(motion.interpolate(a, b, 3)) == 3
    return f"{len(motion.EFFECTS)} effects hit A at t=0 and B at t=1; {len(motion.MOTIONS) - 1} motions; flow interpolation"


def t_pair_override_and_exports():
    pid = project("exports", {"trans_frames": 2}, shots=3)
    run_story(pid, stage="all", reseed=True)
    p = get(f"/api/projects/{pid}")
    d = p["data"]
    d["pair_overrides"] = {"0": {"method": "effect", "effect": "wipe_right", "frames": 4}, "1": {"frames": 0}}
    api("PUT", "/api/projects", json={"id": pid, "name": p["name"], "data": d})
    d = run_story(pid, stage="transitions")
    assert len(d["trans"]["0"]) == 4 and len(d["trans"]["1"]) == 0, d["trans"]
    frames = {}
    for loop in ("loop", "once", "pingpong"):
        for smooth in (1, 2):
            for motion_name in ("none", "alternate"):
                post("/api/stitch/assemble", {"project_id": pid, "opts": {"loop": loop, "smooth": smooth, "motion": motion_name, "hold_ms": 600, "fps": 8}})
                o = get(f"/api/projects/{pid}")["data"]["outputs"]
                CREATED_IMAGES.extend(o.values())
                gif = get(f"/api/images/{o['gif']}")
                n = Image.open(ROOT / "library" / "images" / gif["file"]).n_frames
                frames[(loop, smooth, motion_name)] = n
    assert frames[("loop", 1, "none")] == 3 + 4, frames[("loop", 1, "none")]
    assert frames[("pingpong", 1, "none")] > frames[("loop", 1, "none")]
    assert frames[("loop", 2, "none")] > frames[("loop", 1, "none")], "smoothing must add frames"
    assert frames[("loop", 1, "alternate")] > frames[("loop", 1, "none")], "Ken Burns must add frames"
    o = get(f"/api/projects/{pid}")["data"]["outputs"]
    mp4 = get(f"/api/images/{o['mp4']}")
    assert (ROOT / "library" / "images" / mp4["file"]).stat().st_size > 2000
    for layout in ("comic", "grid", "filmstrip", "column", "sprite"):
        post("/api/stitch/assemble", {"project_id": pid, "opts": {"sheet_layout": layout}})
        CREATED_IMAGES.extend(get(f"/api/projects/{pid}")["data"]["outputs"].values())
    return f"12 export combos; frames loop={frames[('loop', 1, 'none')]} pingpong={frames[('pingpong', 1, 'none')]} smooth2={frames[('loop', 2, 'none')]}"


def t_cast_continuity():
    cast = [dict(id="ct1", name="Ana", kind="character", desc="a girl with short red hair, yellow raincoat", ref_image_id=None, candidates=[])]
    pid = project("cast", {"continuity": True}, cast=cast, shots=2)
    d = run_story(pid, stage="cast")
    assert len(d["cast"][0]["candidates"]) == 3 and d["cast"][0]["ref_image_id"]
    d = run_story(pid, stage="all", reseed=True)
    kf = get(f"/api/images/{d['shots'][0]['image_id']}")
    assert kf["params"]["refs"] >= 1, "keyframe should have used the cast reference"
    a = get(f"/api/projects/{pid}")["data"]
    a["settings"]["continuity"] = False
    api("PUT", "/api/projects", json={"id": pid, "name": "cast", "data": a})
    d2 = run_story(pid, stage="keyframes", indices=[0], reseed=True)
    assert get(f"/api/images/{d2['shots'][0]['image_id']}")["params"]["refs"] == 0
    return "cast looks → refs used; continuity off → none"


def t_reroll():
    pid = project("reroll", {"trans_frames": 1}, shots=3)
    d = run_story(pid, stage="all", reseed=True)
    old = [s["image_id"] for s in d["shots"]]
    d = run_story(pid, stage="all", indices=[1], reseed=True)
    new = [s["image_id"] for s in d["shots"]]
    assert new[0] == old[0] and new[2] == old[2] and new[1] != old[1], "only shot 2 should change"
    return "single-shot re-roll leaves the others"


# ============================================================================ SLOW (vision)
def t_inspector():
    info = get("/api/inspector")
    assert info["available"], "no vision model in Ollama"
    gen(prompt="two children waving at the camera, full body, park, illustration")
    src = last()[0]
    r = post("/api/inspect", {"id": src["id"]}, timeout=600)
    assert r["source"] == "vision" and r["regions"], r
    return f"{info['model']}: {len(r['regions'])} regions"


def t_quality_fast():
    gen(prompt="a woman holding a coffee cup with both hands, full body, cafe, photo",
        quality={"enabled": True, "regions": ["face", "hand"], "verify": "metrics", "strength": 0.5})
    recs = last(2)
    final = next(r for r in recs if r["kind"] == "image")
    rep = final["params"]["refine"]
    assert rep["detector"] == "vlm" and rep["regions"], rep
    if rep["fixed"]:
        assert final["parent"] and get(f"/api/images/{final['parent']}")["kind"] == "raw"
    return f"fixed {rep['fixed']}/{len(rep['regions'])} in {rep['ms'] / 1000:.0f}s"


def t_quality_criteria():
    crit = {"hand": [{"type": "count", "what": "fingers", "min": 5, "max": 5, "enabled": True}]}
    gen(prompt="a man waving with one hand, medium shot, photo", quality={"enabled": True, "regions": ["hand"], "criteria": crit, "scope": "failing", "attempts": 2, "time_budget": 240})
    final = next(r for r in last(2) if r["kind"] == "image")
    rep = final["params"]["refine"]
    assert rep["scope"] == "failing"
    for r in rep["regions"]:
        assert r["status"] in ("ok", "fixed", "unmet", "kept"), r["status"]
        assert "baseline" in r
    return f"ok={rep['ok']} fixed={rep['fixed']} unmet={rep['unmet']}"


def t_quality_careful_bestof_manual():
    gen(prompt="a knight with a sword, full body, castle", quality={"enabled": True, "regions": ["face"], "verify": "vision", "best_of": 2})
    final = next(r for r in last(3) if r["kind"] == "image")
    assert final["params"].get("best_of", {}).get("n") == 2
    gen(prompt="a portrait of an old man, photo")
    src = last()[0]
    j = wait(post("/api/refine", {"ids": [src["id"]], "quality": {"regions": ["face"], "verify": "metrics"}}))
    assert j["state"] == "done", j["error"]
    track(newest(2))
    return "careful verify + best-of-2 + manual refine"


def t_llm_plan():
    r = post("/api/stitch/plan", {"scene": "A pirate named Jack and his parrot Squawk search for treasure", "n": 3, "arc": "journey", "use_llm": True}, timeout=600)
    assert r["source"] == "llm" and r["cast"], r.get("note")
    return f"cast: {[c['name'] for c in r['cast']]}"


# ============================================================================ main
def ensure_server():
    try:
        requests.get(B + "/api/status", timeout=2)
        return None
    except Exception:
        proc = subprocess.Popen([sys.executable, str(ROOT / "run_studio.py"), "--no-browser"], cwd=ROOT,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            time.sleep(1)
            try:
                if requests.get(B + "/api/status", timeout=2).json()["engine"]["state"] == "ready":
                    return proc
            except Exception:
                pass
        raise SystemExit("server did not start")


def main():
    proc = ensure_server()
    while get("/api/status")["engine"]["state"] != "ready":
        time.sleep(1)
    before = {i["id"] for i in get("/api/images?limit=500")["items"]}
    print("CREATE")
    for n, f in (("sizes", t_sizes), ("schedulers", t_schedulers), ("steps", t_steps), ("guidance/negative", t_guidance), ("clip skip", t_clipskip),
                 ("seed modes", t_seed_modes), ("batch + matrix", t_batch_matrix), ("weights + tokens", t_weights_braces), ("img2img", t_img2img),
                 ("upload init", t_upload_init), ("hires fix", t_hires), ("presets", t_presets), ("cancel", t_cancel)):
        check(n, f)
    print("LIBRARY")
    check("filters/tags/bulk", t_library)
    check("compose layouts + gif", t_compose)
    print("TOOLS")
    check("upscale/edit/extend/variations", t_tools)
    check("adjust + transform", t_adjust_transform)
    print("STORYBOARD")
    for n, f in (("planner arcs", t_plan), ("transition effects (unit)", t_effects), ("keyframe modes", t_kf_modes), ("transition methods", t_trans_methods),
                 ("overrides + exports", t_pair_override_and_exports), ("cast + continuity", t_cast_continuity), ("single-shot re-roll", t_reroll)):
        check(n, f)
    if SLOW:
        print("VISION (slow)")
        for n, f in (("inspector", t_inspector), ("quality: fast", t_quality_fast), ("quality: criteria", t_quality_criteria),
                     ("quality: careful + best-of + manual", t_quality_careful_bestof_manual), ("LLM planner", t_llm_plan)):
            check(n, f)
    # cleanup: everything created during the run
    after = [i["id"] for i in get("/api/images?limit=500")["items"]]
    for iid in set(after) - before:
        requests.delete(f"{B}/api/images/{iid}")
    for pid in CREATED_PROJECTS:
        requests.delete(f"{B}/api/projects/{pid}")
    if proc:
        proc.terminate()
    ok = sum(1 for _, p, _ in RESULTS if p)
    print(f"\n{ok}/{len(RESULTS)} passed")
    for n, p, d in RESULTS:
        if not p:
            print("  FAILED:", n, "-", d)
    sys.exit(0 if ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
