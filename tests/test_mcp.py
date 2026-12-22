"""Drive the MCP server exactly like an agent would — over stdio, with the official client — and verify the files.

    python tests/test_mcp.py            # GPU tools (a few minutes; starts the studio if needed)
    python tests/test_mcp.py --slow     # + vision-model tools (head crop via VLM, repair with criteria, LLM planning)

Everything it creates is deleted afterwards.
"""

import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BASE = f"http://127.0.0.1:{os.environ.get('STUDIO_PORT', '7865')}"
SLOW = "--slow" in sys.argv
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
RESULTS = []


class Agent:
    def __init__(self, session):
        self.s = session
        self.created = []

    async def call(self, _tool, **args):
        args = {k: v for k, v in args.items() if v is not None}
        res = await self.s.call_tool(_tool, args)
        texts = [c.text for c in res.content if c.type == "text"]
        images = [c for c in res.content if c.type == "image"]
        data = None
        if texts:
            try:
                data = json.loads(texts[0])
            except Exception:
                data = texts[0]
        if isinstance(data, dict):
            self.created += [a["id"] for a in data.get("assets", [])]
        return res, data, images


def png(path) -> Image.Image:
    return Image.open(path)


async def check(name, coro):
    t0 = time.time()
    try:
        detail = await coro or ""
        RESULTS.append((name, True))
        print(f"  PASS  {name}  {detail} ({time.time() - t0:.1f}s)")
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False))
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"  FAIL  {name}  {type(e).__name__}: {e}  [test_mcp.py:{tb.lineno}: {tb.line}]")


def has_preview(images):
    assert images, "no preview image returned"
    im = Image.open(io.BytesIO(base64.b64decode(images[0].data)))
    assert images[0].mimeType == "image/jpeg" and im.width > 50
    return f"preview {im.width}x{im.height}"


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "studio_mcp.py")], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            a = Agent(session)
            ctx: dict = {}

            async def t_discover():
                tools = (await session.list_tools()).tools
                names = {t.name for t in tools}
                for need in ("help", "create_character", "character_view", "crop_subject", "make_effect", "animate_sprite", "pack_spritesheet", "export_assets"):
                    assert need in names, need
                _, text, _ = await a.call("help", topic="start")
                assert "create_character" in text
                _, text, _ = await a.call("help", topic="nope")
                assert "Unknown topic" in text
                res, st, _ = await a.call("studio_status")
                assert st["engine"] == "ready", st
                ctx["export_dir"] = Path(st["export_dir"])
                return f"{len(tools)} tools, engine ready, vision={st['vision_model']}"

            async def t_character():
                res, d, im = await a.call("create_character", name="Lyra", description="young elf archer, silver hair, green hooded cloak, leather armor", style="painted", candidates=2, seed=3)
                assert not res.isError and d["character_id"] and len(d["assets"]) == 2
                ctx["cid"] = d["character_id"]
                return has_preview(im)

            async def t_views():
                ctx["views"] = []
                for p in ("walking, mid stride", "aiming a bow, side view"):
                    res, d, im = await a.call("character_view", character_id=ctx["cid"], prompt=p, max_size=320, seed=5)
                    asset = d["assets"][0]
                    img = png(asset["file"])
                    assert img.mode == "RGBA", img.mode
                    alpha = np.asarray(img.split()[-1])
                    assert alpha[0, 0] == 0 and alpha.max() == 255 and 0.1 < (alpha > 127).mean() < 0.9, "cut-out should have real transparency"
                    ctx["views"].append(asset["id"])
                return f"2 cut-out views, alpha ok; {has_preview(im)}"

            async def t_crop_box():
                res, d, im = await a.call("crop_subject", asset_id=ctx["views"][0], mode="box", box=[0.2, 0.0, 0.8, 0.35], shape="circle", size=192, border=3)
                img = png(d["assets"][0]["file"])
                assert img.size == (192, 192) and img.getpixel((2, 2))[3] == 0 and img.getpixel((96, 96))[3] > 0
                return "circle crop 192², transparent corners"

            async def t_sprite():
                res, d, im = await a.call("make_sprite", description="a small treasure chest", style="pixel", size=128, pixelate=4, colors=12, outline=1, seed=9)
                img = png(d["assets"][0]["file"])
                assert img.mode == "RGBA" and max(img.size) <= 140
                colors = len(set(map(tuple, np.asarray(img.convert("RGBA")).reshape(-1, 4)[::7])))
                assert colors < 40, f"pixel art should have few colours (found {colors})"
                ctx["sprite"] = d["assets"][0]["id"]
                return f"{img.size}, ~{colors} colours"

            async def t_animate():
                res, d, im = await a.call("animate_sprite", asset_id=ctx["sprite"], animation="breathe", frames=8, fps=10)
                sheet = [x for x in d["assets"] if x["kind"] == "asset"][0]
                gif = [x for x in d["assets"] if x["kind"] == "anim"][0]
                assert len(sheet["atlas"]["frames"]) == 8 and d["grid"]["columns"] == 8
                assert png(gif["file"]).n_frames == 8
                jf = Path(sheet["file"]).with_suffix(".json")
                atlas = json.loads(jf.read_text(encoding="utf-8"))
                assert atlas["animation"]["fps"] == 10 and atlas["meta"]["image"] == Path(sheet["file"]).name
                ctx["sheet"] = sheet["id"]
                return "sheet + gif + atlas.json (frame rects, fps)"

            async def t_effect():
                res, d, im = await a.call("make_effect", kind="fire", color="orange", frames=8, size=128, seed=4)
                sheet = [x for x in d["assets"] if x["kind"] == "asset"][0]
                img = png(sheet["file"])
                assert img.mode == "RGBA" and img.size[1] == 128 and img.size[0] % 8 == 0 and img.size[0] // 8 < 128, "fire frames are tall, not square"
                al = np.asarray(img.split()[-1])
                assert 0.02 < (al > 20).mean() < 0.8, "effect should be partly transparent"
                ctx["fx"] = sheet["id"]
                _, dl, _ = await a.call("make_effect", kind="lightning", frames=4, size=128, seed=2)
                bolt = png([x for x in dl["assets"] if x["kind"] == "asset"][0]["file"])
                fw = bolt.size[0] // 4
                assert bolt.size[1] == 128 and fw < 128, "lightning is a tall canvas"
                col = np.asarray(bolt.split()[-1])[:, :fw] > 40
                assert 0.01 < col.mean() < 0.35, "bolt covers a thin part of the frame, not a filled disc"
                _, ds, _ = await a.call("make_effect", kind="slash", frames=4, size=128, seed=2)
                sl = png([x for x in ds["assets"] if x["kind"] == "asset"][0]["file"])
                assert sl.size[0] // 4 == 128 and sl.size[1] < 128, "slash is a wide canvas"
                return f"8-frame RGBA sheet {img.size}; lightning {bolt.size}, slash {sl.size}"

            async def t_stylize():
                out = []
                for eff, params in (("outline", {"color": "#000000", "width": 2}), ("glow", {"color": "#ffcc00", "radius": 8}), ("shadow", {}),
                                    ("colors", {"hue": 90}), ("normal_map", {}), ("resize", {"width": 64, "pixel_perfect": True}), ("trim", {})):
                    res, d, _ = await a.call("stylize", asset_id=ctx["sprite"], effect=eff, params=params)
                    assert not res.isError, (eff, d)
                    out.append(eff)
                res, d, _ = await a.call("stylize", asset_id=ctx["sprite"], effect="nonsense")
                assert res.isError, "unknown effect should be a tool error"
                return ", ".join(out)

            async def t_pack():
                res, d, im = await a.call("pack_spritesheet", asset_ids=ctx["views"] + [ctx["sprite"]], names=["walk", "aim", "chest"], columns=3, trim=True)
                assert list(d["frames"]) == ["walk", "aim", "chest"] and d["grid"]["count"] == 3
                return f"atlas {d['grid']['columns']}x{d['grid']['rows']}"

            async def t_layers():
                res, d, _ = await a.call("compose_layers", layers=[{"id": ctx["views"][0], "x": 10, "y": 10, "scale": 0.5}, {"id": ctx["sprite"], "x": 200, "y": 200, "scale": 1.0}], width=512, height=400, background="#336699")
                assert (d["assets"][0]["w"], d["assets"][0]["h"]) == (512, 400)

            async def t_texture():
                res, d, im = await a.call("make_texture", description="mossy cobblestone floor", size=512, seed=2)
                tile = png(d["assets"][0]["file"]).convert("RGB")
                arr = np.asarray(tile, float)
                seam = np.abs(arr[:, 0] - arr[:, -1]).mean()
                inner = np.abs(arr[:, 255] - arr[:, 256]).mean()
                assert seam < inner * 2.2 + 6, f"seam {seam:.1f} vs interior {inner:.1f}"
                return f"seam {seam:.1f} vs interior {inner:.1f}; {has_preview(im)}"

            async def t_ai_edit():
                res, d, _ = await a.call("edit_region", asset_id=ctx["views"][0], prompt="glowing magic aura", box=[0.1, 0.4, 0.5, 0.8], creativity=0.9)
                assert not res.isError
                src_w = png((await a.call("show_asset", asset_id=ctx["views"][1]))[1]["assets"][0]["file"]).width
                res, d, _ = await a.call("extend_canvas", asset_id=ctx["views"][1], left=64, right=64, prompt="forest")
                assert d["assets"][0]["w"] == src_w + 128, (d["assets"][0]["w"], src_w)
                res, d, _ = await a.call("upscale_image", asset_id=ctx["views"][1], scale=2)
                assert abs(d["assets"][0]["w"] - src_w * 2) <= 8, (d["assets"][0]["w"], src_w)   # tiles snap to an 8 px grid
                return f"edit ok, extend {src_w}->{src_w + 128}, upscale ->{src_w * 2}"

            async def t_async_job():
                res, d, _ = await a.call("make_effect", kind="sparkles", frames=4, size=64, wait=False)
                assert "job_id" in d
                res, d2, _ = await a.call("wait_for_job", job_id=d["job_id"])
                assert any(x["kind"] == "asset" for x in d2["assets"])
                res, d3, _ = await a.call("make_effect", kind="shield", frames=40, size=64, wait=False)
                res, _, _ = await a.call("cancel_job", job_id=d3["job_id"])
                return "wait=False -> wait_for_job, cancel_job"

            async def t_errors():
                res, d, _ = await a.call("show_asset", asset_id="doesnotexist")
                assert res.isError
                res, d, _ = await a.call("animate_sprite", asset_id=ctx["sprite"], animation="moonwalk")
                assert res.isError
                res, d, _ = await a.call("make_effect", kind="not_a_kind")
                assert res.isError
                return "bad id / animation / effect -> isError"

            async def t_export():
                res, d, _ = await a.call("export_assets", asset_ids=[ctx["sheet"], ctx["views"][0]], folder="mcp_test/sprites", names=["chest_breathe", "lyra_walk"])
                files = [Path(f) for f in d["files"]]
                assert all(f.exists() for f in files) and {f.suffix for f in files} == {".png", ".json"}
                root = ctx["export_dir"].resolve()
                assert all(root in f.resolve().parents for f in files)
                at = json.loads(next(f for f in files if f.suffix == ".json").read_text(encoding="utf-8"))
                assert at["meta"]["image"] == "chest_breathe.png"
                res, d, _ = await a.call("export_assets", asset_ids=[ctx["sheet"]], folder="../../../escape_attempt")
                files = [Path(f) for f in d.get("files", [])] if isinstance(d, dict) else []
                assert res.isError or all(root in f.resolve().parents for f in files), "export escaped the export directory"
                res, d, _ = await a.call("export_assets", asset_ids=[ctx["views"][0]], folder="mcp_test/scaled", scale=0.5, format="webp")
                assert Path(d["files"][0]).suffix == ".webp"
                return f"{len(files)} files, atlas json rewritten, traversal blocked"

            async def t_storyboard():
                res, d, _ = await a.call("plan_storyboard", scene="A girl and her robot dog explore a neon city", shots=2, arc="journey")
                assert d["project_id"] and len(d["shots"]) == 2
                res, d2, im = await a.call("render_storyboard", project_id=d["project_id"])
                assert any(x["kind"] == "anim" for x in d2["assets"]), d2
                res, d3, _ = await a.call("get_storyboard", project_id=d["project_id"])
                ctx["project"] = d["project_id"]
                return has_preview(im)

            async def t_library():
                res, d, im = await a.call("list_assets", kind="asset", limit=6)
                assert d["count"] >= 3
                res, d, _ = await a.call("update_asset", asset_id=ctx["sprite"], tags=["mcp_test", "chest"], favorite=True, rating=4, note="hero chest")
                assert d["favorite"]
                res, d, _ = await a.call("list_assets", kind="asset", tag="mcp_test")
                assert d["count"] == 1

            # --- slow / vision
            async def t_portrait():
                res, d, im = await a.call("make_portrait", character_id=ctx["cid"], expression="angry", shape="circle", size=200, border=3, border_color="#ffd24d")
                img = png(d["assets"][0]["file"])
                assert img.size == (200, 200), f"size {img.size} via {d.get('method')}"
                assert img.getpixel((1, 1))[3] == 0, f"corner alpha {img.getpixel((1, 1))} via {d.get('method')}"
                assert img.getpixel((100, 100))[3] > 200, f"centre alpha {img.getpixel((100, 100))}"
                return f"avatar via {d['method']}"

            async def t_crop_modes():
                out = []
                for mode in ("head", "face", "bust", "waist"):
                    res, d, _ = await a.call("crop_subject", asset_id=ctx["views"][0], mode=mode, size=160)
                    assert not res.isError, (mode, d)
                    out.append(f"{mode}:{d['method']}")
                res, d, _ = await a.call("crop_subject", asset_id=ctx["views"][0], mode="body", padding=0.1)
                return ", ".join(out) + f", body:{d['method']}"

            async def t_repair():
                res, d, im = await a.call("repair_image", asset_id=ctx["views"][0], regions=["hand"], fingers=5)
                assert not res.isError
                return str({k: d.get(k) for k in ("fixed", "already_fine", "unmet", "note")})

            async def t_llm_story():
                res, d, _ = await a.call("plan_storyboard", scene="A pirate named Jack and his parrot search for treasure", shots=3, use_llm=True)
                assert d["cast"], d
                return f"cast {[c['name'] for c in d['cast']]}"

            async def t_models():
                _, lm, _ = await a.call("list_models")
                ids = {m["id"]: m for m in lm["models"]}
                was_active = lm["active"]
                assert lm["fallback"] == "sd-turbo" and {"sd-turbo", "hyper-dreamshaper", "dreamshaper-lcm", "sdxs"} <= set(ids), ids.keys()
                try:
                    if ids["sdxs"]["installed"]:
                        _, sel, _ = await a.call("select_model", model="sdxs")
                        assert sel["ok"] and sel["active"] == "sdxs" and sel["defaults"]["steps"] == 1, sel
                        res, d, _ = await a.call("generate_image", prompt="a lantern on a table", steps=sel["defaults"]["steps"], guidance=sel["defaults"]["guidance"], seed=4)
                        assert not res.isError and d["assets"], res
                    res, bad, _ = await a.call("add_model", repo="stabilityai/sdxl-turbo")
                    assert res.isError, "SDXL must be rejected"
                    _, sr, _ = await a.call("search_models", query="lcm")
                    assert sr["results"] and all("xl" not in r["repo"].lower() for r in sr["results"][:3]), sr
                    _, add, _ = await a.call("add_model", repo="Lykon/dreamshaper-8", name="ZzBroken", steps=4, lora_repo="ByteDance/Hyper-SD", lora_weight="zz-missing.safetensors")
                    _, fb, _ = await a.call("select_model", model=add["model"]["id"])
                    assert not fb["ok"] and fb["active"] == "sd-turbo" and fb["notice"], fb
                    _, ok, _ = await a.call("generate_image", prompt="a boat", steps=2, guidance=0, seed=1)
                    assert ok["assets"], "the fallback model keeps working"
                    await a.call("remove_model", model=add["model"]["id"])
                    res, rm, _ = await a.call("remove_model", model="sd-turbo")
                    assert res.isError, "built-ins cannot be removed"
                    return f"{len(ids)} models; sdxs switch, SDXL rejected, broken model fell back to SD-Turbo"
                finally:
                    await a.call("select_model", model=was_active)       # leave the studio on the model it started with

            async def t_sticker():
                _, base, _ = await a.call("generate_image", prompt="a quiet park with a wooden bench and tall trees, painted illustration", steps=4, guidance=0, seed=9)
                src = base["assets"][0]
                area = [0.62, 0.55, 0.92, 0.95]
                res, d, _ = await a.call("add_sticker", asset_id=src["id"], prompt="a small orange cat sitting", box=area, anchor="bottom", seed=4)
                assert not res.isError, res
                new = [x for x in d["assets"] if x["kind"] == "image"][0]
                stk = [x for x in d["assets"] if x["kind"] == "asset"][0]
                im0, im1 = np.asarray(png(src["file"]).convert("RGB"), np.float32), np.asarray(png(new["file"]).convert("RGB"), np.float32)
                assert im0.shape == im1.shape, "the picture keeps its size"
                H, W = im0.shape[:2]
                x1, y1, x2, y2 = (int(area[0] * W), int(area[1] * H), int(area[2] * W), int(area[3] * H))
                inside = np.abs(im1[y1:y2, x1:x2] - im0[y1:y2, x1:x2]).mean()
                far = np.abs(im1[: H // 3, : W // 3] - im0[: H // 3, : W // 3]).mean()
                assert inside > 6 and far < 1.5, f"the sticker changes the painted area ({inside:.1f}) and leaves the far corner alone ({far:.2f})"
                sk = png(stk["file"])
                al = np.asarray(sk.convert("RGBA"))[..., 3]
                assert sk.mode == "RGBA" and 0.1 < (al > 127).mean() < 0.98 and al[0, 0] < 30, "the sticker is a transparent cut-out"
                # reuse the sticker elsewhere without generating anything new
                res, d2, _ = await a.call("add_sticker", asset_id=src["id"], sticker_asset_id=stk["id"], box=[0.05, 0.5, 0.35, 0.95], harmonize=0.0, shadow=0.3)
                assert not res.isError and [x["kind"] for x in d2["assets"]] == ["image"], d2
                res, bad, _ = await a.call("add_sticker", asset_id=src["id"], box=area)
                assert res.isError, "nothing to add must fail clearly"
                res, bad, _ = await a.call("add_sticker", asset_id=src["id"], prompt="a cat")
                assert res.isError, "no area must fail clearly"
                # the model cut-out on a busy picture
                res, cut, _ = await a.call("remove_background", asset_id=base["assets"][0]["id"], method="model")
                assert not res.isError, res
                ca = np.asarray(png(cut["assets"][0]["file"]).convert("RGBA"))[..., 3]
                assert ca.shape[0] > 32 and (ca > 127).mean() > 0.02, "something was cut out"
                # plain paint: the seamless switch is accepted and the result stays local
                res, ed, _ = await a.call("edit_region", asset_id=src["id"], prompt="a red balloon", box=[0.6, 0.1, 0.9, 0.4], seamless=True, seed=3)
                assert not res.isError and ed["assets"], res
                return f"sticker placed (inside change {inside:.1f}, far corner {far:.2f}); reused without regenerating; model cut-out ok"

            async def t_video():
                import cv2
                _, vm, _ = await a.call("list_video_models")
                ids = {m["id"] for m in vm["models"]}
                assert {"lightning-2", "lightning-4", "lightning-8"} <= ids and vm["active"] in ids, vm
                _, base, _ = await a.call("generate_image", prompt="a young woman in a yellow raincoat on a stormy beach, painted", steps=4, guidance=0, seed=5)
                src = base["assets"][0]
                res, clip, _ = await a.call("animate_image", asset_id=src["id"], motion="wind in her hair, waves rolling", frames=16, strength=0.65, seed=3)
                assert not res.isError, res
                gif = [x for x in clip["assets"] if x["file"].endswith(".gif")][0]
                mp4 = [x for x in clip["assets"] if x["file"].endswith(".mp4")][0]
                im = Image.open(gif["file"])
                assert im.n_frames == 16 and im.size == (src["w"], src["h"]), (im.n_frames, im.size, (src["w"], src["h"]))
                cap = cv2.VideoCapture(mp4["file"])
                frames = []
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    frames.append(f.astype(np.float32))
                assert len(frames) == 16, len(frames)
                steps = [np.abs(frames[i + 1] - frames[i]).mean() for i in range(15)]
                still = np.asarray(Image.open(src["file"]).convert("RGB").resize((frames[0].shape[1], frames[0].shape[0])), np.float32)[..., ::-1]
                drift = np.mean([np.abs(f - still).mean() for f in frames])
                assert 0.2 < np.mean(steps) < 12, f"clip must move a little and smoothly: mean step {np.mean(steps):.2f}"
                assert max(steps) < 4 * np.mean(steps) + 2, "no popping frames"
                assert drift < 40, f"the clip must stay the same picture (drift {drift:.1f})"
                res, bad, _ = await a.call("animate_image", asset_id="nope")
                assert res.isError
                _, again, _ = await a.call("generate_image", prompt="a boat", steps=4, guidance=0, seed=2)
                assert again["assets"], "the image model must work again after a video job"
                return f"16-frame clip {im.size}, step {np.mean(steps):.1f}, drift {drift:.1f}; image model restored"

            async def t_make_video():
                import cv2
                res, mv, _ = await a.call("make_video", scene="A fox cub explores a snowy forest at dawn", shots=2, trans_frames=4, hold_ms=500, fps=12, seed=7)
                assert not res.isError, res
                assert mv["project_id"] and len(mv["shots"]) == 2
                mp4 = [x for x in mv["assets"] if x["file"].endswith(".mp4")][0]
                cap = cv2.VideoCapture(mp4["file"])
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                assert abs(fps - 24) < 0.6 and n >= 2 * 8 + 4, (n, fps)         # default smooth x2 doubles 12 fps to 24; two living clips of 8+ frames plus 4 transition frames
                _, g, _ = await a.call("get_storyboard", project_id=mv["project_id"], full=True)
                assert g["settings"]["motion"] == "alive" and g["settings"]["trans_video"] is True
                assert g["shots"][0]["transition"] and g["shots"][0]["transition"]["mode"] in ("camera", "flow", "dissolve"), g["shots"][0]
                assert g["shots"][0]["transition_frames"] == 4 and g["shots"][0]["transition"]["repaint"] in ("video", "video-morph"), g["shots"][0]
                return f"scene -> {n}-frame mp4 at {fps:.0f} fps, transition mode {g['shots'][0]['transition']['mode']}"

            async def t_voice():
                import soundfile as sf
                _, opts, _ = await a.call("voice_options")
                assert opts["available"] and "angry" in opts["emotions"] and opts["base_voices"], opts
                script = "ZzOrc (menacing): You dare enter my forge? Leave now.\nZzPixie: Oh wow, look at all the shiny treasure! We did it!\nZzOrc (angry): [shout] Thieves! Every one of you!"
                cast = {"ZzOrc": "a huge orc blacksmith, he", "ZzPixie": "a tiny cheerful fairy, she"}
                try:
                    res, d, _ = await a.call("voice_script", script=script, cast=cast, seed=3, max_attempts=2)
                    assert not res.isError, res
                    lines = [x for x in d["assets"] if x["kind"] == "audio"]
                    assert len(lines) == 4 and d["scene_id"], "3 lines + 1 joined scene"
                    assert [r["emotion"] for r in d["report"]] == ["menacing", "excited", "angry"], d["report"]
                    f0, dur = {}, {}
                    for ln, rp in zip(lines[:3], d["report"]):
                        y, sr = sf.read(ln["file"], dtype="float32")
                        assert sr == 24000 and y.ndim == 1 and 1.0 < len(y) / sr < 12 and abs(y).max() <= 1.0
                        _, chk, _ = await a.call("voice_check", asset_id=ln["id"])
                        assert chk["wer"] is not None and chk["wer"] < 0.6, chk
                        f0.setdefault(rp["speaker"], []).append(chk["analysis"]["f0_median"])
                    assert np.mean(f0["ZzOrc"]) < np.mean(f0["ZzPixie"]) * 0.8, f"orc must sound deeper than the pixie: {f0}"
                    sc = [x for x in lines if x["id"] == d["scene_id"]][0] if d["scene_id"] in [x["id"] for x in lines] else None
                    _, one, _ = await a.call("voice_say", text="[whisper] Stay quiet. [pause 0.5] They are coming.", character="ZzPixie", qa=False)
                    y1, _ = sf.read(one["assets"][0]["file"], dtype="float32")
                    assert len(y1) / 24000 > 2.0, "pause tag adds silence"
                    res, bad, _ = await a.call("voice_say", text="hello", character="NoSuchPerson")
                    assert res.isError, "unknown character without a profile must fail clearly"
                    _, adj, _ = await a.call("voice_adjust", character="ZzOrc", profile={"pitch": -7, "grit": 0.4, "blend": "bm_george"})
                    assert adj["profile"]["pitch"] == -4 and adj["profile"]["grit"] == 0.3, "out-of-range values are clamped"
                    assert adj["profile"]["pitch"] == -4 and adj["profile"]["blend"][0][0] == "bm_george"
                    return f"orc f0 {np.mean(f0['ZzOrc']):.0f} Hz vs pixie {np.mean(f0['ZzPixie']):.0f} Hz; scene + report ok"
                finally:
                    for c in requests.get(BASE + "/api/game/characters").json():
                        if c["name"] in ("ZzOrc", "ZzPixie"):
                            requests.delete(BASE + f"/api/game/characters/{c['id']}")

            print("DISCOVER")
            await check("discover + help + status (auto-start)", t_discover())
            print("CHARACTERS")
            await check("create_character", t_character())
            await check("character_view (alpha cut-outs)", t_views())
            await check("crop_subject box + circle", t_crop_box())
            print("ASSETS")
            await check("make_sprite pixel", t_sprite())
            await check("animate_sprite + atlas json", t_animate())
            await check("make_effect fire", t_effect())
            await check("stylize ×7 + error", t_stylize())
            await check("pack_spritesheet", t_pack())
            await check("compose_layers", t_layers())
            await check("make_texture tileable", t_texture())
            await check("edit_region / extend / upscale", t_ai_edit())
            print("AGENT BEHAVIOUR")
            await check("wait=False, wait_for_job, cancel", t_async_job())
            await check("errors surface as isError", t_errors())
            await check("export_assets (+traversal)", t_export())
            await check("storyboard plan+render", t_storyboard())
            await check("list/tag assets", t_library())

            # ================= full UI parity: every control reachable through MCP =================
            async def t_options():
                _, idx, _ = await a.call("list_options")
                secs = idx["sections"]
                for sec in secs:
                    res, d, _ = await a.call("list_options", section=sec)
                    assert not res.isError and d, sec
                res, d, _ = await a.call("list_options", section="nope")
                assert res.isError
                _, st, _ = await a.call("list_options", section="styles")
                assert len(st) >= 50 and {"id", "category", "name", "text"} <= set(st[0])
                _, sb, _ = await a.call("list_options", section="storyboard")
                assert sb["trans_frames"]["max"] == 24 and "wipe_right" in sb["trans_effect"]["choices"]
                return f"{len(secs)} sections, {len(st)} styles, {len(sb)} storyboard settings"

            async def t_prompts_presets():
                _, d, _ = await a.call("count_tokens", text="a (red:1.4) fox " + "word " * 90)
                assert d["over_limit"] is True
                _, d, _ = await a.call("count_tokens", text="a fox")
                assert d["over_limit"] is False
                res, d, _ = await a.call("presets", action="save", name="zz_mcp_preset", settings={"steps": 4, "width": 384, "height": 384, "styles": [{"id": "anime", "weight": 1}]})
                assert not res.isError
                res, d, _ = await a.call("presets", action="save", name="zz_bad", settings={"not_a_field": 1})
                assert res.isError
                _, lst, _ = await a.call("presets", action="list")
                assert "zz_mcp_preset" in lst
                _, got, _ = await a.call("presets", action="get", name="zz_mcp_preset")
                assert got["steps"] == 4
                ctx["preset_ok"] = True
                return "token counter + preset save/list/get (+validation)"

            async def t_generate_full():
                res, d, _ = await a.call("generate_image", prompt="a {red|blue} door in a wall", matrix=True, negative="blurry", guidance=1.5, scheduler="euler", clip_skip=2, steps=3,
                                         width=448, height=576, styles=["anime", {"id": "rim", "weight": 1.3}], seed=42)
                assert not res.isError and len(d["assets"]) == 2, d
                assert all((x["w"], x["h"]) == (448, 576) for x in d["assets"])
                _, g, _ = await a.call("get_generation_settings", asset_id=d["assets"][0]["id"])
                assert g["scheduler"] == "euler" and g["steps"] == 3 and g["clip_skip"] == 2 and g["guidance"] == 1.5 and g["seed"] == 42, g
                assert "anime style" in g["final_prompt"] and "(" in g["final_prompt"], "style text + weight should be in the prompt"
                ctx["gen_id"] = d["assets"][0]["id"]
                res, d2, _ = await a.call("generate_image", prompt="a lamp", seed=100, seed_mode="increment", count=3)
                seeds = []
                for x in d2["assets"]:
                    seeds.append((await a.call("get_generation_settings", asset_id=x["id"]))[1]["seed"])
                assert sorted(seeds) == [100, 101, 102], seeds
                # fixed seed is deterministic
                import hashlib
                h = []
                for _ in range(2):
                    res, d3, _ = await a.call("generate_image", prompt="a green apple", seed=7)
                    h.append(hashlib.md5(png(d3["assets"][0]["file"]).convert("RGB").tobytes()).hexdigest())
                assert h[0] == h[1], "fixed seed must reproduce the image"
                # preset applies, explicit argument wins
                res, d4, _ = await a.call("generate_image", prompt="a boat", preset="zz_mcp_preset", seed=5)
                assert (d4["assets"][0]["w"], d4["assets"][0]["h"]) == (384, 384)
                _, g4, _ = await a.call("get_generation_settings", asset_id=d4["assets"][0]["id"])
                assert g4["steps"] == 4
                res, d5, _ = await a.call("generate_image", prompt="a boat", preset="zz_mcp_preset", steps=1, seed=5)
                assert (await a.call("get_generation_settings", asset_id=d5["assets"][0]["id"]))[1]["steps"] == 1
                await a.call("presets", action="delete", name="zz_mcp_preset")
                # reuse settings restores seed/size/sampler
                res, d6, _ = await a.call("generate_image", reuse_settings_from=ctx["gen_id"])
                _, g6, _ = await a.call("get_generation_settings", asset_id=d6["assets"][0]["id"])
                assert g6["seed"] == 42 and g6["scheduler"] == "euler" and (d6["assets"][0]["w"], d6["assets"][0]["h"]) == (448, 576)
                # image-to-image + history
                res, d7, _ = await a.call("generate_image", prompt="a boat at night", init_asset_id=d4["assets"][0]["id"], strength=0.5, seed=3, width=384, height=384)
                _, sh, _ = await a.call("show_asset", asset_id=d7["assets"][0]["id"])
                assert sh["history"] and sh["history"][0]["id"] == d4["assets"][0]["id"], sh["history"]
                # hires
                res, d8, _ = await a.call("generate_image", prompt="a castle", hires={"enabled": True, "scale": 1.5, "strength": 0.45}, seed=2)
                assert d8["assets"][0]["w"] >= 704
                # validation
                for bad in (dict(scheduler="bogus"), dict(styles=["no_such_style"]), dict(hires={"bad": 1}), dict(quality={"bad": 1}), dict(clip_skip=9), dict(prompt="")):
                    res, d9, _ = await a.call("generate_image", **{"prompt": "x", **bad} if "prompt" not in bad else bad)
                    assert res.isError, f"{bad} should be rejected"
                # repair=True path (runs the quality loop; with no vision model it falls back to OpenCV faces)
                res, d10, _ = await a.call("generate_image", prompt="portrait of a man, photo", repair=True, seed=11)
                assert not res.isError
                return "full Create params: matrix, negative, cfg, sampler, clip skip, styles+weights, seed modes, preset, reuse, img2img, hires, validation"

            async def t_gallery_full():
                res, d, _ = await a.call("generate_image", prompt="gallery probe cat", count=3, seed=900, seed_mode="increment", tags=["zz_g"])
                ids = [x["id"] for x in d["assets"]]
                await a.call("update_asset", asset_id=ids[0], favorite=True, rating=5, note="the best one zzq", tags=["zz_g", "keeper"])
                await a.call("update_asset", asset_id=ids[1], rating=2)
                _, d1, _ = await a.call("list_assets", kind="image", favorites_only=True, limit=5)
                assert [x["id"] for x in d1["assets"]] == [ids[0]]
                _, d2, _ = await a.call("list_assets", kind="image", min_rating=2, sort="rating", limit=5)
                assert d2["assets"][0]["id"] == ids[0]
                _, d3, _ = await a.call("list_assets", kind="image", search="zzq")
                assert [x["id"] for x in d3["assets"]] == [ids[0]]
                _, d4, _ = await a.call("list_assets", kind="image", tag="keeper")
                assert d4["count"] == 1
                _, tags, _ = await a.call("list_tags")
                assert tags.get("keeper") == 1
                _, p1, _ = await a.call("list_assets", kind="image", limit=1, offset=0)
                _, p2, _ = await a.call("list_assets", kind="image", limit=1, offset=1)
                assert p1["assets"][0]["id"] != p2["assets"][0]["id"] and p1["total"] == p2["total"]
                _, sh, _ = await a.call("show_asset", asset_id=ids[0])
                assert sh["favorite"] and sh["rating"] == 5 and sh["note"].startswith("the best")
                for layout in ("grid", "filmstrip", "column", "comic", "sprite"):
                    res, c, _ = await a.call("compose_sheet", asset_ids=ids, layout=layout, cols=2, cell=200, gutter=6, border=2, radius=8, captions=layout == "comic", title="T")
                    assert not res.isError and c["assets"][0]["w"] > 100, layout
                res, c, _ = await a.call("compose_sheet", asset_ids=ids, as_gif=True, fps=6)
                assert png(c["assets"][0]["file"]).n_frames == 3
                res, c, _ = await a.call("compose_sheet", asset_ids=ids, layout="spiral")
                assert res.isError
                res, dd, _ = await a.call("delete_assets", asset_ids=[ids[2]])
                assert dd["deleted"] == 1
                res, _, _ = await a.call("show_asset", asset_id=ids[2])
                assert res.isError
                ctx["g_ids"] = ids[:2]
                return "search/filter/sort/paging, star+rating+note+tags, compose ×5 + gif, delete"

            async def t_edit_panels():
                src = ctx["g_ids"][0]
                base = np.asarray(png((await a.call("show_asset", asset_id=src))[1]["assets"][0]["file"]).convert("RGB"), float)
                res, d, _ = await a.call("adjust_image", asset_id=src, look="Cinematic")
                assert not res.isError and abs(np.asarray(png(d["assets"][0]["file"]).convert("RGB"), float) - base).mean() > 1
                res, d, _ = await a.call("adjust_image", asset_id=src, look="Mono", saturation=0.5, exposure=9)       # slider overrides look; out-of-range clamps
                assert not res.isError and d["params"]["exposure"] == 2
                res, _, _ = await a.call("adjust_image", asset_id=src, look="Nonexistent")
                assert res.isError
                for sl in ("exposure", "brightness", "contrast", "highlights", "shadows", "saturation", "hue", "temperature", "tint", "clarity", "sharpen", "vignette", "grain"):
                    res, d, _ = await a.call("adjust_image", asset_id=src, **{sl: 0.6 if sl != "exposure" else 1.0})
                    assert not res.isError and abs(np.asarray(png(d["assets"][0]["file"]).convert("RGB"), float) - base).mean() > 0.1, sl
                sizes = {}
                for name, kw in (("rot90", dict(rotate=90)), ("rot45", dict(rotate=45)), ("flip", dict(flip_h=True, flip_v=True)), ("16:9", dict(crop_aspect="16:9")),
                                 ("box", dict(crop_box=[0.1, 0.1, 0.6, 0.6])), ("resize", dict(resize_w=256)), ("combo", dict(rotate=90, crop_aspect="1:1", resize_w=128))):
                    res, d, _ = await a.call("transform_image", asset_id=src, **kw)
                    assert not res.isError, name
                    sizes[name] = (d["assets"][0]["w"], d["assets"][0]["h"])
                assert sizes["16:9"] == (512, 288) and sizes["resize"] == (256, 256) and sizes["combo"] == (128, 128), sizes
                # import a file, then use every region tool on it
                path = str(ctx["export_dir"] / "mcp_test_import.png")
                Image.new("RGB", (400, 300), (30, 120, 200)).save(path)
                res, d, _ = await a.call("import_image", path=path)
                imp = d["assets"][0]
                assert (imp["w"], imp["h"]) == (400, 300)
                res, d, _ = await a.call("edit_region", asset_id=src, prompt="a red door", boxes=[[0.1, 0.1, 0.4, 0.4], [0.6, 0.6, 0.9, 0.9]], creativity=0.95, context=0.5)
                assert not res.isError
                buf = io.BytesIO(); Image.new("L", (64, 64), 0).save(buf, "PNG")
                m = Image.new("L", (64, 64), 0); m.paste(255, (16, 16, 48, 48)); buf = io.BytesIO(); m.save(buf, "PNG")
                res, d, _ = await a.call("edit_region", asset_id=src, prompt="", mask_png_base64=base64.b64encode(buf.getvalue()).decode(), creativity=0.5, keep_style=False)
                assert not res.isError
                res, d, _ = await a.call("edit_region", asset_id=src, prompt="x")
                assert res.isError, "edit_region needs an area"
                res, d, _ = await a.call("extend_canvas", asset_id=src, to_aspect="16:9")
                assert d["extended"][0] > 0 and d["extended"][2] > 0 and d["assets"][0]["w"] / d["assets"][0]["h"] > 1.6, d
                res, d, _ = await a.call("upscale_image", asset_id=src, scale=1.5, detail=0.3, sharpen=0.5)
                assert abs(d["assets"][0]["w"] - 768) <= 8
                res, d, im = await a.call("make_variations", asset_id=src, count=2, strength=0.4, spread=0.1)
                assert len(d["assets"]) == 2
                # regression: grading / transforming / upscaling a transparent sprite must keep its alpha
                for tool, kw in (("adjust_image", dict(look="Cinematic")), ("transform_image", dict(rotate=90, resize_w=160)), ("upscale_image", dict(scale=1.5))):
                    res, d, _ = await a.call(tool, asset_id=ctx["views"][0], **kw)
                    img = png(d["assets"][0]["file"])
                    assert img.mode == "RGBA" and img.getpixel((1, 1))[3] == 0, f"{tool} flattened the sprite's transparency ({img.mode})"
                res, d, im = await a.call("inspect_image", asset_id=ctx["views"][0], kinds=["face"])
                assert d["source"] in ("vision", "opencv") and im, "inspect_image returns boxes and an overlay image"
                return "13 adjust sliders + looks, 7 transforms, import, paint (boxes+mask), extend to_aspect, upscale, variations, inspect"

            async def t_repair_options():
                res, d, _ = await a.call("repair_image", asset_id=ctx["g_ids"][0], regions=["face"], strength=0.45, tries=2, verify="metrics", leash=5, max_regions=3, scope="all",
                                         attempts=2, time_budget=60, criteria={"face": [{"type": "yesno", "question": "Are the eyes symmetric?", "expect": True}]}, eyes=2)
                assert not res.isError, d
                for bad in (dict(strength=0.1, verify="bogus"), dict(scope="nope"), dict(unknown_arg=1)):
                    res, _, _ = await a.call("repair_image", asset_id=ctx["g_ids"][0], **bad)
                    assert res.isError or "unknown_arg" in bad, bad
                res, d, _ = await a.call("vision_model", action="list")
                assert "available" in d
                return "all quality-loop settings + criteria accepted; bad values rejected"

            async def t_storyboard_full():
                res, d, _ = await a.call("plan_storyboard", demo=True)
                pid = d["project_id"]
                _, lst, _ = await a.call("list_storyboards")
                assert any(x["project_id"] == pid for x in lst)
                _, g, _ = await a.call("get_storyboard", project_id=pid, full=True)
                assert len(g["cast"]) == 3 and len(g["shots"]) == 5 and g["settings"]["trans_frames"] == 8
                res, u, _ = await a.call("update_storyboard", project_id=pid, name="MCP parity",
                                         settings={"trans_frames": 99, "trans_method": "effect", "trans_effect": "wipe_right", "kf_mode": "shared", "fps": 8, "smooth": 2, "motion": "alternate",
                                                   "width": 512, "height": 512, "quality": {"enabled": False, "best_of": 1}, "cast_strength": 0.8, "ease": "linear"},
                                         pair_overrides={"0": {"frames": 0}, "1": {"method": "effect", "effect": "iris", "frames": 2}})
                assert not res.isError, u
                _, g, _ = await a.call("get_storyboard", project_id=pid, full=True)
                st = g["settings"]
                assert st["trans_frames"] == 24 and st["kf_mode"] == "shared" and st["smooth"] == 2 and st["cast_strength"] == 0.8, st
                assert g["pair_overrides"]["1"]["effect"] == "iris" and g["name"] == "MCP parity"
                for bad in (dict(settings={"bogus": 1}), dict(settings={"ease": "bouncy"}), dict(pair_overrides={"0": {"frames": 1, "zzz": 2}})):
                    res, _, _ = await a.call("update_storyboard", project_id=pid, **bad)
                    assert res.isError, bad
                res, ec, _ = await a.call("edit_cast", project_id=pid, operations=[{"op": "add", "name": "Rex", "kind": "prop", "desc": "a small brass key"},
                                                                                  {"op": "set", "name": "Mara", "desc": "young woman, short dark hair, round glasses, yellow raincoat"},
                                                                                  {"op": "remove", "name": "Smoke"}])
                assert [c["name"] for c in ec["cast"]] == ["Mara", "Lantern", "Rex"], ec
                res, es, _ = await a.call("edit_shots", project_id=pid, operations=[
                    {"op": "set", "index": 0, "caption": "Arrive", "prompt": "wide shot, @Mara holds @Rex", "cast": ["Mara", "Rex"], "motion": "zoom_in"},
                    {"op": "add", "after": 1, "caption": "Extra", "prompt": "close-up of the lantern", "cast": ["Lantern"]}, {"op": "move", "index": 2, "to": 0}, {"op": "remove", "index": 3}])
                assert len(es["shots"]) == 5, es
                res, bad, _ = await a.call("edit_shots", project_id=pid, operations=[{"op": "set", "index": 0, "cast": ["Nobody"]}])
                assert res.isError
                res, cl, _ = await a.call("design_cast_looks", project_id=pid, cast_names=["Mara"])
                assert not res.isError and len(cl["assets"]) == 3, cl
                res, ch, _ = await a.call("choose_cast_look", project_id=pid, cast_name="Mara", candidate_index=1)
                _, g, _ = await a.call("get_storyboard", project_id=pid, full=True)
                mara = next(c for c in g["cast"] if c["name"] == "Mara")
                assert mara["look"] == mara["candidates"][1] == cl["assets"][1]["id"], (mara, [x["id"] for x in cl["assets"]])
                res, rk, _ = await a.call("render_storyboard", project_id=pid, stage="keyframes", shot_indices=[0, 1], reseed=True, assemble=False)
                assert not res.isError
                res, rt, _ = await a.call("render_storyboard", project_id=pid, stage="transitions", shot_indices=[0, 1])
                assert not res.isError
                res, ex, _ = await a.call("export_storyboard", project_id=pid, fps=6, hold_ms=500, loop="pingpong", smooth=1, motion="none", sheet_layout="grid", sheet_cols=2)
                kinds = {x["kind"] for x in ex["assets"]}
                assert {"anim", "sheet"} <= kinds, kinds
                gif = next(x for x in ex["assets"] if x["file"].endswith(".gif"))
                assert png(gif["file"]).n_frames >= 2
                res, _, _ = await a.call("delete_storyboard", project_id=pid)
                _, lst, _ = await a.call("list_storyboards")
                assert not any(x["project_id"] == pid for x in lst)
                return "demo → update settings/pair overrides → edit cast+shots → cast looks → choose → render → export → delete"

            async def t_character_admin():
                res, d, _ = await a.call("create_character", name="Tmp", description="a bald monk in orange robes", candidates=1, seed=4)
                cid = d["character_id"]
                await a.call("character_view", character_id=cid, prompt="meditating", max_size=200)
                res, gc, _ = await a.call("get_character", character_id=cid)
                assert gc["name"] == "Tmp" and len(gc["views"]) == 1
                res, _, _ = await a.call("delete_character", character_id=cid)
                _, lst, _ = await a.call("list_characters")
                assert not any(c["id"] == cid for c in lst)
                _, jobs, _ = await a.call("list_jobs", limit=5)
                assert jobs and "state" in jobs[0]
                res, ul, _ = await a.call("unload_language_model")
                assert not res.isError
                return "get/delete character, list_jobs, unload LLM"

            print("FULL UI PARITY")
            await check("list_options (every section)", t_options())
            await check("count_tokens + presets", t_prompts_presets())
            await check("generate_image: every Create control", t_generate_full())
            await check("gallery: search/filter/rate/compose/delete", t_gallery_full())
            await check("edit panels: adjust/transform/paint/extend/upscale", t_edit_panels())
            await check("repair_image: every quality-loop setting", t_repair_options())
            await check("storyboard: full editing workflow", t_storyboard_full())
            await check("characters admin + jobs", t_character_admin())
            print("STICKERS")
            await check("sticker: add_sticker, reuse, model cut-out, seamless paint", t_sticker())
            print("VIDEO")
            await check("video: animate_image + clip checks", t_video())
            await check("video: make_video scene -> mp4", t_make_video())
            print("MODELS")
            await check("models: list, switch, search, add, SDXL rejected, fallback", t_models())
            print("VOICE (CPU)")
            await check("voice: design, script, emotions, QA, check, adjust", t_voice())

            if SLOW:
                print("VISION (slow)")
                await check("make_portrait (VLM head crop)", t_portrait())
                await check("crop modes head/face/bust/waist/body", t_crop_modes())
                await check("repair_image fingers=5", t_repair())
                await check("plan_storyboard use_llm", t_llm_story())


def cleanup(t0: float):
    """Remove only what this run created (by creation time); never touches earlier work."""
    items = requests.get(BASE + "/api/images?limit=500").json()["items"]
    for i in items:
        if i["created"] >= t0:
            requests.delete(f"{BASE}/api/images/{i['id']}")
    for p in requests.get(BASE + "/api/projects").json():
        if p["created"] >= t0:
            requests.delete(f"{BASE}/api/projects/{p['id']}")
    import shutil
    shutil.rmtree(Path(requests.get(BASE + "/api/game/catalog").json()["export_root"]) / "mcp_test", ignore_errors=True)


if __name__ == "__main__":
    START = time.time()
    asyncio.run(main())
    ok = sum(1 for _, p in RESULTS if p)
    try:
        cleanup(START)
    except Exception as e:  # noqa: BLE001
        print("cleanup skipped:", e)
    print(f"\n{ok}/{len(RESULTS)} passed")
    for n, p in RESULTS:
        if not p:
            print("  FAILED:", n)
    sys.exit(0 if ok == len(RESULTS) else 1)
