"""The supervisor in run_studio.py: a native crash (Windows NTSTATUS exit code) restarts the server, a normal or forced stop does not, and a crash loop gives up."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run_studio  # noqa: E402


def run_with_exit_codes(codes):
    """Drive supervise() with a fake child that exits with each code in turn; returns how many times the child was started."""
    d = Path(tempfile.mkdtemp())
    counter = d / "n.txt"
    counter.write_text("0")
    child = d / "fake_child.py"
    child.write_text(f"import os,sys\nn=int(open(r'{counter}').read());open(r'{counter}','w').write(str(n+1))\ncodes={[c if c < 2**31 else c - 2**32 for c in codes]!r}\nos._exit(codes[min(n,len(codes)-1)])\n")
    real_popen, real_file, real_sleep = subprocess.Popen, run_studio.__file__, run_studio.time.sleep
    run_studio.__file__ = str(child)
    run_studio.time.sleep = lambda s: None
    saved = list(sys.argv)
    sys.argv = [saved[0], "--no-browser"]
    try:
        run_studio.supervise()
    finally:
        run_studio.__file__, run_studio.time.sleep = real_file, real_sleep
        sys.argv = saved
    return int(counter.read_text())


def main():
    assert run_studio._is_native_crash(0xC0000005) and run_studio._is_native_crash(0xC0000409)
    assert not run_studio._is_native_crash(0) and not run_studio._is_native_crash(1) and not run_studio._is_native_crash(0xC000013A)
    log = ROOT / "library" / "crash.log"
    before = log.read_text() if log.exists() else ""
    assert run_with_exit_codes([0xC0000005, 0xC0000005, 0]) == 3, "two crashes are restarted, the clean exit ends it"
    assert run_with_exit_codes([1]) == 1, "a forced stop (exit code 1) is not restarted"
    assert run_with_exit_codes([0]) == 1, "a normal stop is not restarted"
    assert run_with_exit_codes([0xC0000005]) == 5, "a crash loop gives up after five"
    new = (log.read_text() if log.exists() else "")[len(before):]
    assert "0xc0000005" in new.lower() and "crashed" in new, "the crash and its exit code are written to library/crash.log"
    # tidy the entries this test wrote so the real log only holds real crashes
    log.write_text(before)
    print("PASS  supervisor restarts native crashes only, gives up on a loop, and logs the exit code")


if __name__ == "__main__":
    main()
