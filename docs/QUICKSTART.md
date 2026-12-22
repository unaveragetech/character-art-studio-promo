# Quick start

## Install
The easiest way is `Get-CAS.ps1` (see the README). By hand, first join the downloaded `.pak.001`–`.005` parts into `CharacterArtStudio.pak`. Then put `CharacterArtStudio.exe` and `CharacterArtStudio.pak` in the same folder and run the exe. Pages: Welcome →
Location (install folder, optional separate library folder, free-space check) → Review (what goes where) →
Install (live progress and details) → Done (launch). For unattended installs:

    CharacterArtStudio.exe --silent "D:\Apps\CAS" [--library "D:\CASLibrary"]

## Your first character
1. Open **Create**. Describe a character ("young knight, red scarf, short silver hair") and generate.
2. Pick the best result and save it as the character's canonical look.
3. Use the character views (front, side, back), portrait, sprite, icon, and animate tools — they all reuse that look.
4. Use **Edit** to paint changes, add stickers, extend the canvas, upscale, or adjust colour.
5. Use **Storyboard** to plan shots, keep the cast consistent, and export GIF/MP4.
6. Use **Voice** to give a character a line (pick a Kokoro voice) or transcribe speech.

## Where things live
- Install folder: app, models (`hf/`, `models/`), logs
- Library folder (default `library/` beside the install, or what you chose): your images, projects, exports
- `launcher.log` in the library folder shows start-up problems
