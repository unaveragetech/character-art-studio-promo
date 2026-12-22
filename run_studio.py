"""Launch Character Art Studio: starts the local server and opens the UI.

The server runs in a child process under a small supervisor. If the child dies from a native crash (an access violation inside a CUDA/torch
DLL kills the process before Python can log anything), the supervisor writes the exit code to library/crash.log and starts it again, so a crash
costs the running job and a few seconds instead of leaving a dead server. A normal stop (Ctrl+C, closing the window, Stop-Process) is never restarted.
Inside the child, Python's fault handler dumps every thread's stack into the same log at the moment of the crash.
"""

import faulthandler
import os
import subprocess
import sys
import threading
import time
import webbrowser

from studio.config import FROZEN, HOST, LIB, PORT, ROOT, setup_logging


def _open():
    time.sleep(1.5)
    webbrowser.open(f"http://{HOST}:{PORT}")


def _is_native_crash(rc: int) -> bool:
    """Windows NTSTATUS errors (0xC0000005 access violation, 0xC0000409 stack buffer overrun ...) or a fatal POSIX signal; not Ctrl+C (0xC000013A)."""
    if rc is None:
        return False
    if sys.platform == "win32":
        u = rc & 0xFFFFFFFF                      # the same code may arrive signed or unsigned
        return u >= 0xC0000000 and u != 0xC000013A
    if rc in (0, 1):
        return False
    return rc < 0 and rc not in (-2, -15)


_state = {"child": None, "quit": False}


def _go_offline_if_needed():
    """Every bundled model is local. If Hugging Face is unreachable, stop the libraries waiting on the network."""
    import socket
    try:
        socket.create_connection(("huggingface.co", 443), timeout=1.5).close()
    except OSError:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def serve():
    import uvicorn
    setup_logging()
    LIB.mkdir(parents=True, exist_ok=True)
    crash = open(LIB / "crash.log", "a", buffering=1)
    crash.write(f"\n=== server start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    faulthandler.enable(file=crash, all_threads=True)
    if FROZEN:
        _go_offline_if_needed()
        from studio.server import app
        uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
    else:
        uvicorn.run("studio.server:app", host=HOST, port=PORT, log_level="warning")


def supervise():
    args = [a for a in sys.argv[1:] if a != "--child"]
    crashes = []
    while True:
        cmd = [sys.executable, "--child", *args] if FROZEN else [sys.executable, __file__, "--child", *args]
        if FROZEN:      # no console: give the child real stdio handles so nothing fails on an invalid handle
            child = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=subprocess.STDOUT)
        else:
            child = subprocess.Popen(cmd)
        _state["child"] = child
        try:
            rc = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            return
        if _state["quit"] or not _is_native_crash(rc):
            return
        now = time.time()
        crashes = [t for t in crashes if now - t < 600] + [now]
        LIB.mkdir(parents=True, exist_ok=True)
        with open(LIB / "crash.log", "a") as f:
            f.write(f"\n!!! server process crashed: exit code {rc & 0xFFFFFFFF:#010x} at {time.strftime('%Y-%m-%d %H:%M:%S')} (crash {len(crashes)} in the last 10 minutes)\n")
        print(f"The server crashed (exit code {rc & 0xFFFFFFFF:#010x}); see library/crash.log. Restarting...", flush=True)
        if len(crashes) >= 5:
            print("Five crashes in ten minutes: not restarting again. Check library/crash.log and close other programs that use the GPU.", flush=True)
            return
        time.sleep(2)


def _control_window():
    """Small window for the frozen build (there is no console): shows the address, opens the studio, and quits it (also stops the server)."""
    import tkinter as tk
    from tkinter import ttk
    url = f"http://{HOST}:{PORT}"
    root = tk.Tk()
    root.title("Character Art Studio")
    root.geometry("380x150")
    root.resizable(False, False)
    ttk.Label(root, text="Character Art Studio is running", font=("Segoe UI", 12, "bold")).pack(pady=(16, 2))
    ttk.Label(root, text=url).pack()
    ttk.Label(root, text="Closing this window stops the studio.", foreground="#666").pack(pady=(2, 10))
    row = ttk.Frame(root)
    row.pack()
    ttk.Button(row, text="Open studio", command=lambda: webbrowser.open(url)).pack(side="left", padx=6)

    def quit_all():
        _state["quit"] = True
        c = _state["child"]
        if c and c.poll() is None:
            c.terminate()
        root.destroy()
    ttk.Button(row, text="Quit", command=quit_all).pack(side="left", padx=6)
    root.protocol("WM_DELETE_WINDOW", quit_all)
    root.mainloop()
    quit_all()


def _frozen_main():
    if "--voice-worker" in sys.argv:
        from studio import voice_worker
        voice_worker.main()
        return
    if "--child" in sys.argv:
        serve()
        return
    # supervisor: single instance, log to a file, drop the console, run the server child, show the control window
    import ctypes
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "CharacterArtStudioSingleInstance")
    if ctypes.windll.kernel32.GetLastError() == 183:          # already running: just open the browser
        webbrowser.open(f"http://{HOST}:{PORT}")
        return
    LIB.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(LIB / "launcher.log", "a", buffering=1, encoding="utf-8")
    ctypes.windll.kernel32.FreeConsole()
    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open, daemon=True).start()
    t = threading.Thread(target=supervise, daemon=True)
    t.start()
    _control_window()


if __name__ == "__main__":
    if FROZEN:
        import multiprocessing
        multiprocessing.freeze_support()
        _frozen_main()
    elif "--child" in sys.argv:
        serve()
    else:
        if "--no-browser" not in sys.argv:
            threading.Thread(target=_open, daemon=True).start()
        supervise()
