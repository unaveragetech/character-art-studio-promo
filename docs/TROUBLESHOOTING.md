# Troubleshooting

- **Exe says payload missing** — `CharacterArtStudio.pak` must sit beside the exe with the same base name.
- **Won't start / blank page** — open `launcher.log` in the library folder; make sure nothing else uses port 7865.
- **Out of memory** — close other GPU apps; use smaller sizes; the studio offloads models when VRAM is tight.
- **Slow generation** — confirm the NVIDIA driver is current; CPU-only runs work but are much slower.
- **Voice says to run setup_voice.py** — the voice files are missing from the install; re-run setup to repair.
- **Antivirus warning** — the installer is unsigned; allow it or run from a trusted folder.
- **Uninstall** — run `Uninstall.cmd` in the install folder. Your library folder is only removed if you confirm.
