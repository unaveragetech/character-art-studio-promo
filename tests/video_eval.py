"""Video-coherence evaluation: renders one storyboard with several transition methods and scores the in-between frames.

    python tests/video_eval.py setup            # demo storyboard + keyframes with the active model
    python tests/video_eval.py run morph blend flow ...     # render transitions with each method, print metrics, write contact sheets
Metrics (lower is better unless noted): jerk = how uneven the frame-to-frame change is, ghost = double-exposure in the in-betweens,
offpalette = colour drift away from the two keyframes, sharp = sharpness relative to the keyframes (higher is better, 1.0 = as sharp).
"""
import glob
import json
import sys
import time
import urllib.request as u
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

B = "http://localhost:7865"
ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "tmp_models" / "video_eval.json"
OUT = ROOT / "tmp_models"


def req(m, p, b=None, t=600):
    r = u.Request(B + p, json.dumps(b).encode() if b is not None else None, {"Content-Type": "application/json"}, method=m)
    return json.load(u.urlopen(r, timeout=t))


def wait(j):
    while req("GET", "/api/jobs/" + j["id"])["state"] in ("queued", "running"):
        time.sleep(1)
    v = req("GET", "/api/jobs/" + j["id"])
    if v["state"] != "done":
        raise RuntimeError(v.get("error") or v["state"])
    return v


def load(iid):
    rec = req("GET", "/api/images/" + iid)
    return np.asarray(Image.open(glob.glob(str(ROOT / "library" / "**" / rec["file"]), recursive=True)[0]).convert("RGB"))


def sharp(a):
    return cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()


def small(a, n=64):
    return cv2.cvtColor(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)


def hist(a):
    h = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_RGB2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return (h / h.sum()).ravel()


def pair_metrics(A, mids, Bk):
    seq = [A] + mids + [Bk]
    sm = [small(x) for x in seq]
    d = np.array([np.abs(sm[i + 1] - sm[i]).mean() for i in range(len(sm) - 1)])
    jerk = float(d.std() / (d.mean() + 1e-6))
    # wobble: progress should move steadily from A to B. Distances to each keyframe must be monotone; total variation beyond the net
    # change means frames wander away and back (identity flips, flicker). 0 = perfectly steady.
    dA = np.array([np.abs(x - sm[0]).mean() for x in sm])
    dB = np.array([np.abs(x - sm[-1]).mean() for x in sm])
    tvA, tvB = np.abs(np.diff(dA)).sum(), np.abs(np.diff(dB)).sum()
    wobble = float((tvA + tvB) / (abs(dA[-1] - dA[0]) + abs(dB[-1] - dB[0]) + 1e-6) - 1)
    ha, hb = hist(A), hist(Bk)
    off, ghost, shp = [], [], []
    ref_sharp = (sharp(A) + sharp(Bk)) / 2
    ea, eb = cv2.Canny(cv2.cvtColor(A, cv2.COLOR_RGB2GRAY), 80, 160) > 0, cv2.Canny(cv2.cvtColor(Bk, cv2.COLOR_RGB2GRAY), 80, 160) > 0
    ea, eb = cv2.dilate(ea.astype(np.uint8), np.ones((5, 5))) > 0, cv2.dilate(eb.astype(np.uint8), np.ones((5, 5))) > 0
    for k, f in enumerate(mids, 1):
        t = k / (len(mids) + 1)
        h = hist(f)
        off.append(float(0.5 * np.abs(h - ((1 - t) * ha + t * hb)).sum()))
        e = cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 80, 160) > 0
        # double exposure: weak edges that coincide with BOTH keyframes' (differently placed) edges yet the frame is neither of them
        both = (e & ea & eb).sum() / max(1, e.sum())
        near_a = np.abs(small(f) - sm[0]).mean() < 4
        near_b = np.abs(small(f) - sm[-1]).mean() < 4
        ghost.append(float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() < 0.55 * ref_sharp))   # low-contrast mush
        shp.append(sharp(f) / ref_sharp)
    return dict(wobble=round(wobble, 3), jerk=round(jerk, 3), offpalette=round(float(np.mean(off)), 3), mush=round(float(np.mean(ghost)), 2), sharp=round(float(np.mean(shp)), 2))


def setup(steps=None, extra=None):
    m = req("GET", "/api/models")
    act = next(x for x in m["models"] if x["active"])
    p = req("POST", "/api/stitch/demo")
    d = p["data"]
    d["settings"].update(steps=steps or act["steps"], guidance=act["guidance"], scheduler=act["scheduler"], trans_frames=0, width=576, height=448, **(extra or {}))
    req("PUT", "/api/projects", {"id": p["id"], "name": p["name"], "data": d})
    wait(req("POST", "/api/stitch/run", {"project_id": p["id"], "stage": "all", "assemble": False}))
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"project": p["id"], "model": act["id"]}))
    print("setup done", p["id"], act["name"])


def run(methods, frames=8, extra=None):
    st = json.loads(STATE.read_text())
    pid = st["project"]
    rows = {}
    sheets = []
    for method in methods:
        p = req("GET", "/api/projects/" + pid)
        d = p["data"]
        d["settings"].update(trans_frames=frames, trans_method=method, **(extra or {}))
        req("PUT", "/api/projects", {"id": pid, "name": p["name"], "data": d})
        t0 = time.time()
        wait(req("POST", "/api/stitch/run", {"project_id": pid, "stage": "transitions", "assemble": False}))
        el = time.time() - t0
        d = req("GET", "/api/projects/" + pid)["data"]
        if method == "flow":
            print("  flow modes per pair:", {k: (v["mode"], v["align_err"]) for k, v in (d.get("trans_info") or {}).items()})
        ms = []
        strip = []
        for i in range(len(d["shots"]) - 1):
            A, Bk = load(d["shots"][i]["image_id"]), load(d["shots"][i + 1]["image_id"])
            mids = [load(x) for x in d["trans"][str(i)]]
            ms.append(pair_metrics(A, mids, Bk))
            if i in (0, 2, 3):
                strip.append([A] + mids + [Bk])
        agg = {k: round(float(np.mean([m[k] for m in ms])), 3) for k in ms[0]}
        rows[method] = dict(agg, sec_per_frame=round(el / (frames * (len(d["shots"]) - 1)), 2))
        W = 150
        sheet = Image.new("RGB", (W * (frames + 2), int(W * 0.78) * len(strip) + 18), (16, 16, 24))
        ImageDraw.Draw(sheet).text((4, 3), method, fill=(255, 255, 255))
        for r, seq in enumerate(strip):
            for c, f in enumerate(seq):
                sheet.paste(Image.fromarray(f).resize((W, int(W * 0.78))), (c * W, 18 + r * int(W * 0.78)))
        sheets.append(sheet)
        print(method, rows[method], flush=True)
    H = sum(s.height for s in sheets)
    big = Image.new("RGB", (sheets[0].width, H))
    y = 0
    for s in sheets:
        big.paste(s, (0, y))
        y += s.height
    OUT.mkdir(exist_ok=True)
    big.save(OUT / "video_eval.png")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(extra=json.loads(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        run([x for x in sys.argv[2:] if not x.startswith("--")])
