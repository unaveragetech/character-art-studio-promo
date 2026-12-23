"""Assemble the single-file installer exe: compiled installer stub + zip64 payload appended.

    python build/pack.py [--consume] [--test DIR] [--out FILE] [--version X]

payload = build/dist/CharacterArtStudio/**   -> install root   (CharacterArtStudio.exe, _internal/...)
          build/stage/hf (HF cache)           -> hf/            (only refs + snapshots with real files; blobs skipped)
          build/stage/models/**               -> models/
--consume deletes each staged model file once it is in the archive (disk is tight: the payload is ~20+ GB).
--test DIR packs just that folder as the payload (to try the installer cheaply).
"""
import argparse
import os
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

B = Path(__file__).resolve().parent
ROOT = B.parent
CSC = r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
STORE_EXT = {".safetensors", ".onnx", ".bin", ".pth", ".pt", ".png", ".jpg", ".zip", ".gz", ".mp4", ".webp", ".whl", ".ckpt"}


def make_icon(path: Path):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for y in range(256):
        c = (int(40 + 120 * y / 255), int(60 + 60 * y / 255), int(200 - 40 * y / 255), 255)
        d.line([(0, y), (255, y)], fill=c)
    mask = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(mask).rounded_rectangle([8, 8, 248, 248], radius=52, fill=255)
    img.putalpha(mask)
    d = ImageDraw.Draw(img)
    d.ellipse([88, 52, 168, 132], fill=(255, 255, 255, 235))            # head
    d.pieslice([56, 128, 200, 272], 180, 360, fill=(255, 255, 255, 235))  # shoulders
    d.polygon([(196, 40), (206, 66), (232, 70), (212, 88), (218, 114), (196, 100), (174, 114), (180, 88), (160, 70), (186, 66)], fill=(255, 214, 90, 255))  # spark
    img.save(path, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])


def collect(test_dir: str | None):
    items = []   # (arcname, source Path, consume)
    if test_dir:
        base = Path(test_dir)
        for p in sorted(base.rglob("*")):
            if p.is_file():
                items.append((p.relative_to(base).as_posix(), p, False))
        return items
    dist = B / "dist" / "CharacterArtStudio"
    for p in sorted(dist.rglob("*")):
        if p.is_file():
            if p.relative_to(dist).parts[0] in ("models", "hf", "library", "vork"):
                continue            # test leftovers; models are added from their own sources below
            items.append((p.relative_to(dist).as_posix(), p, False))
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    keep = {"models--Lykon--dreamshaper-8": None, "models--ByteDance--Hyper-SD": {"Hyper-SD15-4steps-lora.safetensors"},
            "models--ByteDance--AnimateDiff-Lightning": {"animatediff_lightning_4step_diffusers.safetensors"}}
    for name, only in keep.items():
        repo = hub / name
        for sub in ("refs", "snapshots"):
            for p in sorted((repo / sub).rglob("*")):
                if not (p.is_file() or (p.is_symlink() and p.resolve().is_file())):
                    continue
                rel = p.relative_to(repo / sub).as_posix()
                if sub == "snapshots":
                    fn = p.name
                    if only is not None and fn not in only and fn != "config.json":
                        continue
                    if only is None and fn.endswith(".safetensors") and (".fp16." not in fn or "safety_checker" in rel):
                        continue      # fp16 weights only (the engine loads variant=fp16); no unused safety checker
                items.append(("hf/hub/" + name + "/" + sub + "/" + rel, p, False))
    stage_hub = B / "stage" / "hf" / "hub"
    for name in ("models--Qwen--Qwen3-ASR-0.6B",):          # voice listener, downloaded by build/stage_voice.py
        repo = stage_hub / name
        for sub in ("refs", "snapshots"):
            if (repo / sub).exists():
                for p in sorted((repo / sub).rglob("*")):
                    if p.is_file() or (p.is_symlink() and p.resolve().is_file()):
                        items.append(("hf/hub/" + name + "/" + sub + "/" + p.relative_to(repo / sub).as_posix(), p, False))
    vork = Path(os.environ.get("VORK_RUNTIME") or Path(os.environ.get("APPDATA", "")) / "npm/node_modules/@voyager-so/vork/node_modules/@voyager-so/vork-windows-x64/runtime")
    if not (vork / "vork.exe").is_file():
        sys.exit("vork runtime not found: npm install -g @voyager-so/vork, or set VORK_RUNTIME")
    for p in sorted(vork.rglob("*")):                       # GPU VFX engine, found by studio/vork.py in <app>/vork
        if p.is_file():
            items.append(("vork/" + p.relative_to(vork).as_posix(), p, False))
    for n in ("LICENSE", "NOTICE.md"):                      # the licence must travel with every distribution
        items.append((n, ROOT / n, False))
    for p in sorted((ROOT / "models").rglob("*")):
        if p.is_file():
            items.append(("models/" + p.relative_to(ROOT / "models").as_posix(), p, False))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consume", action="store_true")
    ap.add_argument("--test")
    ap.add_argument("--out", default=str(B / "release" / "CharacterArtStudio.pak"))
    ap.add_argument("--version", default=time.strftime("%Y.%m.%d"))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    items = collect(a.test)
    sizes = [os.path.getsize(s) for _, s, _ in items]      # follows symlinks
    total = sum(sizes)
    print(f"{len(items)} files, {total / 2**30:.2f} GiB uncompressed", flush=True)

    ico = B / "app.ico"
    if not ico.exists():
        make_icon(ico)
    info = B / "installer" / "payload.info"
    info.write_text(f"{uuid.uuid4()}\n{a.version}\n{total}\n{len(items)}\n", encoding="ascii")
    stub = B / "installer" / "stub.exe"
    cmd = [CSC, "/nologo", "/target:winexe", "/platform:x64", f"/out:{stub}", f"/win32icon:{ico}", f"/resource:{info},payload.info",
           "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
           "/optimize+", str(B / "installer" / "Installer.cs")]
    subprocess.check_call(cmd)

    if out.exists():
        out.unlink()
    out.write_bytes(stub.read_bytes())
    t0 = time.time()
    done = 0
    with zipfile.ZipFile(out, "a", zipfile.ZIP_STORED, allowZip64=True) as z:
        for (arc, src, consume), size in zip(items, sizes):
            ext = Path(arc).suffix.lower()
            ctype = zipfile.ZIP_STORED if (ext in STORE_EXT or size < 512) else zipfile.ZIP_DEFLATED
            zi = zipfile.ZipInfo.from_file(src.resolve(), arc)
            zi.compress_type = ctype
            if ctype == zipfile.ZIP_DEFLATED:
                zi._compresslevel = 4
            with open(src, "rb") as f, z.open(zi, "w", force_zip64=size > (1 << 30)) as w:
                while True:
                    chunk = f.read(8 << 20)
                    if not chunk:
                        break
                    w.write(chunk)
            done += size
            if consume:
                try:
                    real = src.resolve()
                    if src.is_symlink():
                        src.unlink()
                    if real.exists():
                        real.unlink()
                except OSError as e:
                    print("could not remove", src, e)
            if size > 50 << 20:
                print(f"  {done / total * 100:5.1f}%  {arc}  ({size / 2**20:.0f} MB)  {time.time() - t0:.0f}s  exe={out.stat().st_size / 2**30:.2f} GiB", flush=True)
    if out.suffix == ".pak":     # Windows will not run an .exe >= 4 GiB, so the payload ships beside a tiny setup exe
        import shutil
        shutil.copy2(stub, out.with_suffix(".exe"))
    print(f"DONE {out}  {out.stat().st_size / 2**30:.2f} GiB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
