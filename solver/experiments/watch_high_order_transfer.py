"""Background report updater for long fixed-time Experiment 2 runs."""
from __future__ import annotations

import time
import ctypes
import json
import subprocess
import sys
from pathlib import Path

from solver.experiments.build_high_order_transfer_report import OUTPUT, ROOT, main

EXPECTED = [
    OUTPUT / "vortex" / f"vortex_{n}_{method}.json"
    for n in (64, 128, 256)
    for method in ("B_u", "D_u")
] + [OUTPUT / "case8" / f"case8_128_{method}.json" for method in ("B_u", "D_u")]
RUNNERS = OUTPUT / "runner_pids.json"


def alive(pid: int) -> bool:
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    process = kernel.OpenProcess(0x1000, False, int(pid))
    if not process:
        return False
    try:
        exit_code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(process, ctypes.byref(exit_code)):
            return False
        return exit_code.value == 259  # STILL_ACTIVE
    finally:
        kernel.CloseHandle(process)


def ensure_runners() -> None:
    if not RUNNERS.is_file():
        return
    runners = json.loads(RUNNERS.read_text(encoding="utf-8"))
    changed = False
    for method, q_at in (("B_u", "0"), ("D_u", "0.396")):
        result = OUTPUT / "vortex" / f"vortex_256_{method}.json"
        failure = result.with_suffix(".failure.txt")
        if result.is_file() or failure.is_file():
            continue
        entry = runners.get(method, {})
        if alive(entry.get("pid", 0)):
            continue
        if int(entry.get("restarts", 0)) >= 3:
            failure.write_text("Background process exited repeatedly without a numerical failure note; see interruption log.\n", encoding="utf-8")
            changed = True
            continue
        command = [sys.executable, "-m", "solver.experiments.high_order_transfer", "vortex", "--mesh", "256", "--q-at", q_at, "--output", "results/high_order_transfer", "--resume"]
        out = (OUTPUT / f"vortex_256_{method}.stdout.log").open("a", encoding="utf-8")
        err = (OUTPUT / f"vortex_256_{method}.stderr.log").open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
        finally:
            out.close()
            err.close()
        interruptions = OUTPUT / "vortex" / f"vortex_256_{method}.interruption.txt"
        with interruptions.open("a", encoding="utf-8") as stream:
            stream.write(f"Restarted from latest checkpoint at {time.strftime('%Y-%m-%d %H:%M:%S')} after PID {entry.get('pid')} exited without final result. New PID {process.pid}.\n")
        runners[method] = {"pid": process.pid, "restarts": int(entry.get("restarts", 0)) + 1}
        changed = True
    if changed:
        RUNNERS.write_text(json.dumps(runners, indent=2) + "\n", encoding="utf-8")
        main()


def status(path: Path) -> bool:
    return path.is_file() or path.with_suffix(".failure.txt").is_file()


def watch() -> None:
    previous = -1
    deadline = time.monotonic() + 72 * 3600
    while True:
        ensure_runners()
        completed = sum(status(path) for path in EXPECTED)
        if completed != previous:
            main()
            previous = completed
        if completed == len(EXPECTED):
            return
        if time.monotonic() >= deadline:
            (OUTPUT / "watcher.failure.txt").write_text("72-hour monitoring deadline reached; inspect run logs and incomplete validation report.\n", encoding="utf-8")
            main()
            return
        time.sleep(120)


if __name__ == "__main__":
    watch()
