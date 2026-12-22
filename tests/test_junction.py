"""Camera-motion junction test: with a slow zoom on every shot, the frames around each transition must not pop.
Assembles the evaluation storyboard (tests/video_eval.py setup) with motion on and measures the largest frame-to-frame jump at the
shot/transition junctions against the typical step. Needs the studio running."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_eval as V  # noqa: E402

ROOT = V.ROOT


def gif_frames(path):
    im = Image.open(path)
    out = []
    for i in range(im.n_frames):
        im.seek(i)
        out.append(np.asarray(im.convert("RGB").resize((96, 72)), np.float32))
    return out


def main():
    if not V.STATE.exists():                                   # self-contained: build the storyboard (chained keyframes, the app default)
        V.setup(extra={"kf_mode": "chained", "kf_strength": 0.65, "chain_ref": "prev"})
    pid = json.loads(V.STATE.read_text())["project"]
    p = V.req("GET", "/api/projects/" + pid)
    d = p["data"]
    d["settings"].update(trans_method="flow", trans_frames=6, motion="zoom_in", motion_amount=0.16, hold_ms=900, fps=12, smooth=1, loop="once")
    V.req("PUT", "/api/projects", {"id": pid, "name": p["name"], "data": d})
    res = V.req("POST", "/api/stitch/assemble", {"project_id": pid})
    gid = res["gif"]
    rec = V.req("GET", "/api/images/" + gid)
    fr = gif_frames(glob.glob(str(ROOT / "library" / "**" / rec["file"]), recursive=True)[0])
    d = np.array([np.abs(fr[i + 1] - fr[i]).mean() for i in range(len(fr) - 1)])
    # junction = steps between the last hold/motion frame and the first transition frame (and back): the biggest jump should be a content change
    # inside a transition, not a camera pop; compare with the median step inside the slow-motion parts
    print(f"{len(fr)} frames; median step {np.median(d):.2f}; 95th percentile {np.percentile(d, 95):.2f}; max {d.max():.2f}")
    n_hold = int(0.9 * 12)
    pops = []
    # locate junctions: shot frames = n_hold, transition = 6
    for si in range(4):
        start = si * (n_hold + 6) + n_hold - 1          # last frame of the shot's slow move
        if start + 1 < len(d):
            pops.append(float(d[start]))
    print("step at shot->transition junctions:", [round(x, 2) for x in pops])
    ok = max(pops) < max(3 * np.median(d), 6.0)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
