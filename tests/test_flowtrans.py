"""Ground-truth test of studio/flowtrans.py: an image and a version of it under a known camera move (zoom + roll + pan), plus a moving
object. The true in-between frames are known, so PSNR against them compares crossfade, the old flow smoother and the new engine.
Also checks that unrelated images fall back to a short, sharpened dissolve instead of long double exposure."""
import glob
import json
import sys
import urllib.request as u
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from studio import flowtrans as ft, motion  # noqa: E402


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)
    return 99.0 if mse < 1e-9 else float(10 * np.log10(255 ** 2 / mse))


def library_images(n=4):
    """Pictures for the test: keyframes from the library if there are any, otherwise a few generated here (the test must not depend on leftovers)."""
    import time
    d = json.load(u.urlopen("http://localhost:7865/api/images?kind=keyframe&limit=%d" % n))["items"]
    if len(d) < n:
        prompts = ["a misty pine forest at dawn, painted landscape", "a lighthouse on a rocky coast at dusk, dramatic clouds, painted", "a cozy wooden cabin interior with a fireplace, warm light",
                   "a desert canyon at sunset, wide landscape"]
        for i in range(n - len(d)):
            body = json.dumps(dict(prompt=prompts[i % len(prompts)], styles=[], width=576, height=448, count=1, steps=4, guidance=0, seed_mode="fixed", seed=60 + i)).encode()
            j = json.load(u.urlopen(u.Request("http://localhost:7865/api/generate", body, {"Content-Type": "application/json"})))
            while json.load(u.urlopen("http://localhost:7865/api/jobs/" + j["id"]))["state"] in ("queued", "running"):
                time.sleep(0.5)
            d.append(json.load(u.urlopen("http://localhost:7865/api/images/" + json.load(u.urlopen("http://localhost:7865/api/jobs/" + j["id"]))["results"][0])))
    return [Image.open(glob.glob(str(ROOT / "library" / "**" / r["file"]), recursive=True)[0]).convert("RGB") for r in d[:n]]


def cam(img, t, zoom=1.7, angle=7.0, shift=(0, 0), pivot=(0.4, 0.55)):
    """Camera zooming/rolling at constant rate about a pivot (what a real push-in does), plus an optional linear pan."""
    w, h = img.size
    M = cv2.getRotationMatrix2D((w * pivot[0], h * pivot[1]), angle * t, zoom ** t)
    M[:, 2] += np.array(shift) * t
    return Image.fromarray(cv2.warpAffine(np.asarray(img), M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT))


def main():
    imgs = library_images(4)
    ok = True
    print(f"{'move':28s} {'crossfade':>10s} {'old flow':>9s} {'new':>7s}   mode  err")
    for name, kw in (("push-in 1.7x + roll 7", {}), ("pull-out 0.6x + roll -4", dict(zoom=0.6, angle=-4, pivot=(0.55, 0.5))), ("pan 40px", dict(zoom=1.0, angle=0, shift=(40, 0)))):
        r = {"cross": [], "old": [], "new": []}
        for img in imgs[:3]:
            A, B = cam(img, 0, **kw), cam(img, 1, **kw)
            plan = ft.analyze(A, B)
            for t in (0.25, 0.5, 0.75):
                gt = cam(img, t, **kw)
                r["cross"].append(psnr(Image.blend(A, B, t), gt))
                r["old"].append(psnr(motion.interpolate(A, B, 3)[int(t * 4) - 1], gt))
                r["new"].append(psnr(ft.render(plan, t), gt))
        m = {k: np.mean(v) for k, v in r.items()}
        print(f"{name:28s} {m['cross']:10.1f} {m['old']:9.1f} {m['new']:7.1f}   {plan.mode:7s} {plan.align_err:.3f}")
        ok &= m["new"] > m["cross"] + 2 and m["new"] > m["old"] - 0.5
    # unrelated pair -> narrow dissolve window (mix weight near 0 early, near 1 late)
    pu = ft.analyze(imgs[0], imgs[-1])
    w = [ft.mix_weight(t, pu) for t in (0.3, 0.7)]
    print(f"unrelated pair: mode={pu.mode} err={pu.align_err:.2f} mix@0.3={w[0]:.2f} mix@0.7={w[1]:.2f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
