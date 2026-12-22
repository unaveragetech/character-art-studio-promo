"""REST API for character voices: /api/voice/*. Audio results are library records of kind 'audio' (wav + waveform thumbnail)."""

from __future__ import annotations

import re
import time
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException
from PIL import Image

from . import voice as V
from . import voicefx as vx
from .engine import Cancelled
from .store import IMG_DIR, THUMB_DIR, new_id

LINE = re.compile(r"^\s*(?:(?P<who>[A-Za-z][\w .'-]{0,40}?)\s*(?:\((?P<emo1>[a-z]+)\))?\s*:\s*)?(?P<rest>.+)$")


def parse_script(text: str, default: str | None = None) -> list[dict]:
    """'Name (emotion): [tag] line' per row; '#' starts a comment; rows without a speaker use the default character."""
    out = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = LINE.match(raw)
        who, emo, rest = (m.group("who") or "").strip(), m.group("emo1"), m.group("rest").strip()
        if who and (len(who.split()) > 3 or re.search(r"[.!?]", who)):
            who, emo, rest = "", None, raw          # a sentence with a colon in it, not a speaker label
        out.append(dict(speaker=who or default or "", emotion=emo or "", text=rest))
    return out


def build_voice_router(studio, store, jobs, Job) -> APIRouter:
    r = APIRouter(prefix="/api/voice", tags=["voice"])
    eng = V.engine

    def need_engine():
        if not eng.available():
            raise HTTPException(503, "Voice engine not installed. Run: python setup_voice.py")

    def all_profiles(skip: str | None = None) -> list[dict]:
        return [c["data"]["voice"] for c in store.list_characters() if c["data"].get("voice") and c["id"] != skip]

    def character_for(ref: str | None, create: bool = False, description: str = ""):
        """Find a character by id or (case-insensitive) name; optionally create a voice-only one."""
        if not ref:
            return None
        c = store.get_character(ref)
        if c:
            return c
        for c in store.list_characters():
            if c["name"].lower() == ref.strip().lower():
                return c
        if create:
            cid = new_id()
            return store.save_character(cid, ref.strip(), {"description": description, "views": [], "candidates": []})
        return None

    def ensure_voice(c: dict, seed=None, save=True, gender: str = "") -> dict:
        v = c["data"].get("voice")
        if v:
            return V.clean_profile(v)
        v = V.design_profile(c["data"].get("description", ""), c["name"], seed, gender, existing=all_profiles(c["id"]))
        if save:
            c["data"]["voice"] = v
            store.save_character(c["id"], c["name"], c["data"])
        return V.clean_profile(v)

    def save_audio(path: Path, wave_png: Path | None, meta: dict, tags: list[str], parent: str | None = None) -> dict:
        import soundfile as sf
        y, sr = sf.read(str(path), dtype="float32")
        iid = new_id()
        fname = f"{time.strftime('%Y%m%d_%H%M%S')}_{iid}.wav"
        dest = IMG_DIR / fname
        Path(path).replace(dest)
        thumb = f"{iid}.webp"
        if not wave_png or not Path(wave_png).exists():
            vx.waveform_png(y if y.ndim == 1 else y.mean(1), THUMB_DIR / (iid + ".png"))
            wave_png = THUMB_DIR / (iid + ".png")
        Image.open(wave_png).convert("RGB").save(THUMB_DIR / thumb, quality=86)
        Path(wave_png).unlink(missing_ok=True)
        return store.add_image(id=iid, file=fname, thumb=thumb, w=640, h=200, kind="audio", prompt=meta.get("text", ""), tags=tags, parent=parent,
                               params={"tool": "voice", "duration": round(len(y) / sr, 2), "sample_rate": sr, **meta})

    # ---------------------------------------------------------------------------------------------- discovery
    @r.get("/status")
    def status():
        inst = eng.installed()
        out = {"installed": inst, "available": eng.available(), "tts_model": "Kokoro-82M (ONNX, CPU)", "listener_model": "Qwen3-ASR-0.6B (CPU)",
               "emotions": sorted(vx.EMOTIONS), "markup": "[angry] switches emotion, [pause 0.6], [breath], [sigh], *emphasis*"}
        if eng.available():
            try:
                out["voices"] = eng.voices()
            except Exception as e:  # noqa: BLE001
                out["error"] = str(e)
        return out

    @r.get("/emotions")
    def emotions():
        return {k: {kk: vv for kk, vv in v.items() if kk not in ("rate", "pstd")} for k, v in vx.EMOTIONS.items()}

    # ---------------------------------------------------------------------------------------------- voice design
    @r.post("/design")
    def design(body: dict = Body(...)):
        c = character_for(body.get("character_id") or body.get("character"))
        if body.get("character_id") and not c:
            raise HTTPException(404, "character not found")
        desc = body.get("description") or (c["data"].get("description", "") if c else "")
        name = body.get("name") or (c["name"] if c else "")
        prof = V.design_profile(desc, name, body.get("seed"), body.get("gender", ""), existing=all_profiles(c["id"] if c else None),
                                **{k: v for k, v in (body.get("overrides") or {}).items()})
        prof = {**V.clean_profile(prof), "summary": V.describe_profile(prof), "gender": prof.get("gender")}
        if c and body.get("save", True):
            c["data"]["voice"] = prof
            store.save_character(c["id"], c["name"], c["data"])
        return {"profile": prof, "character_id": c["id"] if c else None}

    @r.get("/profile/{cid}")
    def get_profile(cid: str):
        c = character_for(cid)
        if not c:
            raise HTTPException(404, "character not found")
        return {"profile": c["data"].get("voice"), "character_id": c["id"], "name": c["name"]}

    @r.put("/profile/{cid}")
    def set_profile(cid: str, body: dict = Body(...)):
        c = character_for(cid)
        if not c:
            raise HTTPException(404, "character not found")
        cur = dict(c["data"].get("voice") or V.design_profile(c["data"].get("description", ""), c["name"]))
        patch = body.get("profile", body)
        cur.update({k: v for k, v in patch.items() if v is not None})
        cur = V.clean_profile(cur)
        cur["summary"] = V.describe_profile(cur)
        c["data"]["voice"] = cur
        store.save_character(c["id"], c["name"], c["data"])
        return {"profile": cur}

    # ---------------------------------------------------------------------------------------------- speaking
    def run_say(job, spec):
        c = character_for(spec.get("character_id") or spec.get("character"))
        if spec.get("profile"):
            prof = V.clean_profile(spec["profile"])
        elif c:
            prof = ensure_voice(c)
        else:
            raise ValueError("give a character_id/character name or an inline profile")
        emo = spec.get("emotion") or (vx.guess_emotion(spec["text"]) if spec.get("auto_emotion", True) else "neutral")
        job.update(total=1, message=f"Voice: {(c or {}).get('name', 'voice')} ({emo})")
        wf = V.AUDIO_TMP / f"wf_{new_id()}.png"
        res = eng.speak(spec["text"], prof, emo, float(spec.get("intensity", 1.0)), spec.get("seed"), V.AUDIO_TMP / f"say_{new_id()}.wav",
                        wf, qa=bool(spec.get("qa", True)), max_attempts=int(spec.get("max_attempts", 3)),
                        on_progress=lambda m: job.update(message=m))
        rec = save_audio(Path(res["file"]), wf, {"text": spec["text"], "emotion": res["emotion"], "character": (c or {}).get("name"),
                                                                       "character_id": (c or {}).get("id"), "qa": res["qa"], "heard": res.get("heard"),
                                                                       "analysis": res["analysis"]},
                         ["voice", res["emotion"]] + ([c["name"]] if c else []))
        job.extra["qa"] = res["qa"]
        job.image(rec)
        job.update(done=1)

    @r.post("/say")
    def say(body: dict = Body(...)):
        need_engine()
        if not (body.get("text") or "").strip():
            raise HTTPException(400, "text is required")
        return jobs.submit(Job("voice", f"Voice line: {body['text'][:40]}", run_say, body)).view()

    def run_script(job, spec):
        default = character_for(spec.get("character_id") or spec.get("character"))
        lines = parse_script(spec["text"], default["name"] if default else None)
        if not lines:
            raise ValueError("the script has no lines")
        if any(not l["speaker"] for l in lines) and not default:
            raise ValueError("some lines have no speaker: prefix them with 'Name:' or pass a character")
        qa = bool(spec.get("qa", True))
        job.update(total=len(lines), message=f"{len(lines)} voice lines")
        files, ids, report = [], [], []
        for i, ln in enumerate(lines):
            if job.cancelled:
                raise Cancelled()
            cast = (spec.get("cast") or {}).get(ln["speaker"]) or next((v for k, v in (spec.get("cast") or {}).items() if k.lower() == ln["speaker"].lower()), None)
            cdesc, cgender = (cast, "") if isinstance(cast, str) else ((cast or {}).get("description", ""), (cast or {}).get("gender", ""))
            c = character_for(ln["speaker"], create=True, description=cdesc)
            if cdesc and not c["data"].get("description"):
                c["data"]["description"] = cdesc
                store.save_character(c["id"], c["name"], c["data"])
            prof = ensure_voice(c, gender=cgender)
            emo = ln["emotion"] or (vx.guess_emotion(ln["text"]) if spec.get("auto_emotion", True) else "neutral")
            job.update(message=f"{i + 1}/{len(lines)}  {c['name']} ({emo})")
            wf = V.AUDIO_TMP / f"wf_{new_id()}.png"
            res = eng.speak(ln["text"], prof, emo, float(spec.get("intensity", 1.0)), (spec.get("seed") or 0) + i, V.AUDIO_TMP / f"line_{new_id()}.wav",
                            wf, qa=qa, max_attempts=int(spec.get("max_attempts", 3)))
            keep = V.AUDIO_TMP / f"keep_{new_id()}.wav"
            Path(res["file"]).replace(keep)
            rec = save_audio(keep, wf, {"text": ln["text"], "emotion": res["emotion"], "character": c["name"], "character_id": c["id"],
                                                             "line": i + 1, "qa": res["qa"], "heard": res.get("heard"), "analysis": res["analysis"]},
                             ["voice", "script", res["emotion"], c["name"]])
            ids.append(rec["id"])
            files.append(IMG_DIR / rec["file"])
            report.append({"line": i + 1, "speaker": c["name"], "emotion": res["emotion"], "asset_id": rec["id"], "clean": res["qa"]["clean"],
                           "attempts": len(res["qa"]["attempts"]), "heard": res.get("heard")})
            job.image(rec)
            job.update(done=i + 1)
        if spec.get("join", True) and len(files) > 1:
            import numpy as np
            import soundfile as sf
            parts = []
            for f in files:
                y, sr = sf.read(str(f), dtype="float32")
                parts += [y if y.ndim == 1 else y.mean(1), np.zeros(int(sr * float(spec.get("gap", 0.35))), np.float32)]
            joined = V.AUDIO_TMP / f"scene_{new_id()}.wav"
            sf.write(str(joined), np.concatenate(parts[:-1]), 24000, subtype="PCM_16")
            rec = save_audio(joined, None, {"text": " / ".join(l["text"] for l in lines)[:300], "line_count": len(lines), "scene": True},
                             ["voice", "scene"], parent=ids[0])
            job.extra["scene_id"] = rec["id"]
            job.image(rec)
        job.extra["report"] = report

    @r.post("/script")
    def script(body: dict = Body(...)):
        need_engine()
        if not (body.get("text") or "").strip():
            raise HTTPException(400, "text is required")
        return jobs.submit(Job("voice", "Voice script", run_script, body)).view()

    @r.post("/parse")
    def parse(body: dict = Body(...)):
        return {"lines": parse_script(body.get("text", ""), body.get("character"))}

    @r.post("/check")
    def check(body: dict = Body(...)):
        """Listen to an existing voice asset: transcript, word error rate against the intended text, and acoustic measurements."""
        need_engine()
        rec = store.get_image(body.get("asset_id", ""))
        if not rec or rec["kind"] != "audio":
            raise HTTPException(404, "audio asset not found")
        text = body.get("text") or rec.get("prompt") or ""
        path = str(IMG_DIR / rec["file"])
        heard = eng.call({"cmd": "listen", "path": path})
        info = eng.call({"cmd": "analyze", "path": path})
        spoken = re.sub(r"\[[^\]]*\]|\*", " ", text)
        return {"heard": heard["text"], "wer": round(vx.word_error_rate(spoken, heard["text"]), 3) if spoken.strip() else None, "analysis": info,
                "listen_seconds": heard["seconds"]}

    @r.post("/stop")
    def stop():
        eng.stop()
        return {"ok": True}

    return r
