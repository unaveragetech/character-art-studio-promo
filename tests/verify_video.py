"""End-to-end video verification: builds a storyboard with the app defaults, renders it to MP4/GIF, then decodes the MP4 and checks it frame by frame.

    python tests/verify_video.py [--compare morph]

Checks (all on the decoded video, not on intermediate files):
  * the MP4 and GIF exist, decode, have the expected fps and a sensible frame count
  * every consecutive frame pair is motion-compensated (DIS flow): the residual error is the 'pop' measure; a coherent video has no spikes
  * keyframe cohesion: for each shot pair, the camera/flow tracker's mode and alignment error (low error = same place and subject)
  * transition progress is steady: distance to the previous shot grows and to the next shot shrinks (wobble, 0 = perfectly steady)
Writes a strip of consecutive output frames to tmp_verify/ for eyeballing.
"""
import glob
import json
import sys
import time
import urllib.request as u
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

B = "http://localhost:7865"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tmp_verify"


def req(m, p, b=None, t=900):
    r = u.Request(B + p, json.dumps(b).encode() if b is not None else None, {"Content-Type": "application/json"}, method=m)
    return json.load(u.urlopen(r, timeout=t))


def wait(j):
    while req("GET", "/api/jobs/" + j["id"])["state"] in ("queued", "running"):
        time.sleep(1.5)
    v = req("GET", "/api/jobs/" + j["id"])
    if v["state"] != "done":
        raise RuntimeError(v.get("error") or v["state"])
    return v


def path_of(iid):
    rec = req("GET", "/api/images/" + iid)
    return glob.glob(str(ROOT / "library" / "**" / rec["file"]), recursive=True)[0]


def decode(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


_dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def comp_error(a, b):
    """Residual after motion-compensating frame a onto frame b (0-255 scale). Low = b is a smooth continuation of a."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    flow = _dis.calc(gb, ga, None)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wa = cv2.remap(a, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return float(np.abs(wa.astype(np.float32) - b.astype(np.float32)).mean()), float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


DIFFERENT = [("Forest", "a quiet misty pine forest at dawn, soft light through the trees, painted landscape"),
             ("Starship", "the bridge of a futuristic starship, glowing blue consoles, wide cinematic interior"),
             ("Beach", "a sunny tropical beach with palm trees and turquoise water, bright midday")]


def build(method, different=False):
    p = req("POST", "/api/stitch/demo")
    d = p["data"]
    if different:                                                  # three shots with nothing in common: the hard case for any interpolation
        d["cast"] = []
        d["shots"] = [{"caption": c, "prompt": t, "seed": None, "image_id": None, "cast": []} for c, t in DIFFERENT]
        d["n"] = len(d["shots"])
        d["anchor"] = ""
        d["settings"].update(kf_mode="independent", continuity=False)
    d["settings"].update(trans_method=method, motion="zoom_in", motion_amount=0.10, smooth=2, fps=12, hold_ms=700, loop="once")
    req("PUT", "/api/projects", {"id": p["id"], "name": p["name"], "data": d})
    t0 = time.time()
    wait(req("POST", "/api/stitch/run", {"project_id": p["id"], "stage": "all", "assemble": True}))
    return p["id"], time.time() - t0


def variant(pid, label, settings, stages):
    """Change settings on an existing storyboard and re-run only what they affect (keyframes are kept, so variants are comparable)."""
    p = req("GET", "/api/projects/" + pid)
    d = p["data"]
    d["settings"].update(settings)
    req("PUT", "/api/projects", {"id": pid, "name": p["name"], "data": d})
    t0 = time.time()
    for st in stages:
        wait(req("POST", "/api/stitch/run", {"project_id": pid, "stage": st, "assemble": st == stages[-1]}))
    return time.time() - t0


def retransition(pid, method):
    p = req("GET", "/api/projects/" + pid)
    d = p["data"]
    d["settings"]["trans_method"] = method
    req("PUT", "/api/projects", {"id": pid, "name": p["name"], "data": d})
    wait(req("POST", "/api/stitch/run", {"project_id": pid, "stage": "transitions", "assemble": True}))


def analyze(pid, label):
    proj = req("GET", "/api/projects/" + pid)["data"]
    outs = proj["outputs"]
    report = {"label": label, "checks": {}}
    mp4, gif = path_of(outs["mp4"]), path_of(outs["gif"])
    frames, fps = decode(mp4)
    n_shots = len(proj["shots"])
    smooth = int(proj["settings"].get("smooth", 1))
    report["video"] = {"mp4_MB": round(Path(mp4).stat().st_size / 1e6, 2), "frames": len(frames), "fps": round(fps, 1), "seconds": round(len(frames) / fps, 1),
                       "size": f"{frames[0].shape[1]}x{frames[0].shape[0]}", "gif_frames": Image.open(gif).n_frames}
    report["checks"]["mp4 decodes with enough frames"] = len(frames) > n_shots * 4
    report["checks"]["fps matches settings"] = abs(fps - 12 * smooth) < 0.6
    report["checks"]["gif exists with frames"] = report["video"]["gif_frames"] > n_shots
    res, raw = [], []
    for i in range(len(frames) - 1):
        r, d0 = comp_error(frames[i], frames[i + 1])
        res.append(r)
        raw.append(d0)
    res, raw = np.array(res), np.array(raw)
    med = float(np.median(res))
    spikes = [(int(i), round(float(res[i]), 1)) for i in np.where(res > max(4 * med, 12.0))[0]]
    report["cohesion"] = {"median_residual": round(med, 2), "p95": round(float(np.percentile(res, 95)), 2), "max": round(float(res.max()), 2),
                          "spike_count": len(spikes), "spikes(frame,residual)": spikes[:8], "median_raw_diff": round(float(np.median(raw)), 2)}
    report["checks"]["no pops (at most 3 spikes)"] = len(spikes) <= 3
    info = proj.get("trans_info") or {}
    report["pairs"] = {k: (v["mode"], v["align_err"]) for k, v in info.items()}
    seq = []
    for i, s in enumerate(proj["shots"]):
        seq.append(("key", i, s["image_id"]))
        if i < n_shots - 1:
            for fid in proj["trans"].get(str(i), []):
                seq.append(("trans", i, fid))
    arr = [np.asarray(Image.open(path_of(fid)).convert("RGB").resize((64, 48)), np.float32) for _, _, fid in seq]
    wob = []
    for i in range(n_shots - 1):
        idx = [k for k, (kind, p, _) in enumerate(seq) if (kind == "key" and p in (i, i + 1)) or (kind == "trans" and p == i)]
        a, b = arr[idx[0]], arr[idx[-1]]
        dA = np.array([np.abs(arr[k] - a).mean() for k in idx])
        dB = np.array([np.abs(arr[k] - b).mean() for k in idx])
        net = abs(dA[-1] - dA[0]) + abs(dB[-1] - dB[0]) + 1e-6
        wob.append(float((np.abs(np.diff(dA)).sum() + np.abs(np.diff(dB)).sum()) / net - 1))
    report["cohesion"]["wobble_per_pair"] = [round(w, 2) for w in wob]
    report["cohesion"]["mean_wobble"] = round(float(np.mean(wob)), 3)
    OUT.mkdir(exist_ok=True)
    hold = max(3, round(0.7 * fps))
    start = max(0, hold - 2)
    pick = list(range(start, min(len(frames), start + 18)))
    W = 160
    strip = Image.new("RGB", (W * 9, int(W * 0.78) * 2))
    for k, fi in enumerate(pick):
        strip.paste(Image.fromarray(cv2.cvtColor(frames[fi], cv2.COLOR_BGR2RGB)).resize((W, int(W * 0.78))), ((k % 9) * W, (k // 9) * int(W * 0.78)))
    strip.save(OUT / f"strip_{label}.png")
    return report


def main():
    OUT.mkdir(exist_ok=True)
    compare = sys.argv[sys.argv.index("--compare") + 1] if "--compare" in sys.argv else None
    m = req("GET", "/api/models")
    print("model:", next(x["name"] for x in m["models"] if x["active"]))
    different = "--different" in sys.argv
    pid, el = build("flow", different)
    print(f"built the storyboard and rendered it in {el:.0f}s")
    variants = sys.argv[sys.argv.index("--variants") + 1].split(",") if "--variants" in sys.argv else []
    reports = []
    base = {"trans_video": False, "motion": "zoom_in"}
    if variants:
        variant(pid, "frame", base, ["transitions"])
        reports.append(analyze(pid, "frame_repaint"))
        if "video" in variants:
            el = variant(pid, "video", {"trans_video": True, "motion": "zoom_in"}, ["transitions"])
            r = analyze(pid, "video_repaint"); r["seconds"] = round(el, 1); reports.append(r)
        if "alive" in variants:
            el = variant(pid, "alive", {"trans_video": True, "motion": "alive"}, ["animate", "transitions"])
            r = analyze(pid, "alive_shots"); r["seconds"] = round(el, 1); reports.append(r)
    else:
        reports.append(analyze(pid, "flow"))
    if compare:
        retransition(pid, compare)
        reports.append(analyze(pid, compare))
    ok = True
    for r in reports:
        print(f"\n=== {r['label']} ===")
        print("video   :", r["video"])
        print("cohesion:", r["cohesion"])
        print("pairs   :", r["pairs"])
        for k, v in r["checks"].items():
            print("  PASS " if v else "  FAIL ", k)
        if r["label"] in ("flow", "alive_shots", "video_repaint"):
            ok &= all(r["checks"].values())
    (OUT / "report.json").write_text(json.dumps(reports, indent=1, default=str))
    print("\nOVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
