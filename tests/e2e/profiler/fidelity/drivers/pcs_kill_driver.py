# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side steps of the PC-sampling interval case that need a background profiled process.

  pcs_kill_driver.py kill --rocprofv3 R --app OPT_APP --dir D
      Times a one-kernel opt_app start, runs opt_app many 4000000 under host-trap PC sampling at a 10 s interval in its
      own session, sends SIGKILL to that session after 2.5 s, then times the same one-kernel start again.
  pcs_kill_driver.py huge --rocprofv3 R --app OPT_APP --dir D --interval US
      Runs opt_app long under host-trap PC sampling at interval US in its own session; waits up to 120 s for it to end,
      else sends SIGKILL to the session and waits 10 s more. A process still there then is reported as stuck (with its
      state and kernel stack) and not waited for.

Each prints one JSON line (the run's log is <dir>.log).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

PCS = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]


def _no_core() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def timed(argv: list[str], log: Path, timeout: float = 600.0) -> tuple[float, int, str]:
    t = time.monotonic()
    with open(log, "w") as fh:
        try:
            rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    return round(time.monotonic() - t, 3), rc, log.read_text(errors="replace")[-4000:]


def state(pid: int) -> str:
    """Process state letter from /proc/<pid>/stat ('' when gone)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return ""


def alive(pid: int) -> bool:
    s = state(pid)
    return bool(s) and s != "Z"


def start(argv: list[str], log: Path) -> subprocess.Popen:
    fh = open(log, "w")  # noqa: SIM115 - kept open for the child's lifetime
    return subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_no_core)


def killpg(p: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        os.killpg(p.pid, signal.SIGKILL)


def cmd_kill(a) -> dict:
    d = Path(a.dir)
    sb, rb, tb = timed([a.app, "many", "1"], Path(f"{a.dir}_start_before.log"))
    p = start(
        [
            a.rocprofv3,
            *PCS,
            "--pc-sampling-interval",
            "10000000",
            "-f",
            "csv",
            "-d",
            str(d),
            "-o",
            "run",
            "--",
            a.app,
            "many",
            "4000000",
        ],
        Path(f"{a.dir}.log"),
    )
    time.sleep(2.5)
    killpg(p)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=600)
    sa, ra, ta = timed([a.app, "many", "1"], Path(f"{a.dir}_start_after.log"))
    return {
        "start_before_s": sb,
        "start_before_rc": rb,
        "start_before_out": tb,
        "start_after_s": sa,
        "start_after_rc": ra,
        "start_after_out": ta,
        "killed_rc": p.returncode,
    }


def cmd_huge(a) -> dict:
    d, log = Path(a.dir), Path(f"{a.dir}.log")
    t0 = time.monotonic()
    p = start(
        [
            a.rocprofv3,
            *PCS,
            "--pc-sampling-interval",
            str(a.interval),
            "-f",
            "csv",
            "-d",
            str(d),
            "-o",
            "run",
            "--",
            a.app,
            "long",
        ],
        log,
    )
    t = 0
    while alive(p.pid) and t < 120:
        time.sleep(1)
        t += 1
    if alive(p.pid):
        killpg(p)
        time.sleep(10)
    if alive(p.pid):
        try:
            stack = " ".join(Path(f"/proc/{p.pid}/stack").read_text().splitlines()[:3])
        except OSError:
            stack = ""
        return {"stuck": True, "pid": p.pid, "state": state(p.pid), "stack": stack}
    rc = p.wait()
    return {
        "stuck": False,
        "rc": rc,
        "wall_s": round(time.monotonic() - t0, 3),
        "log": log.read_text(errors="replace")[-20000:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("kill", "huge"))
    ap.add_argument("--rocprofv3", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--interval", type=int, default=0)
    a = ap.parse_args()
    print("PROFILER_NODE_RESULT " + json.dumps(cmd_kill(a) if a.step == "kill" else cmd_huge(a)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
