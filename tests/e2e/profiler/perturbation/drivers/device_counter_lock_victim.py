# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device-wide counter session next to an unprofiled victim (node side). Spec: pmc_fixed, opt_app.

The node must be idle (no other KFD process for 30 s, else idle_wait_left). Three cycles; each times the victim
(`opt_app many 100000`, wall seconds) 5 times alone, then starts a root rocprof-sys device-counter session
(ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES, takes the KFD device lock) around `pmc_fixed a 0 1 <barrier> 15`, which only
holds the GPU, and times the victim 5 times next to it. Result per cycle: the times, whether the session started,
the victim's HIPFAIL line with the session, the opt_app checks.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

SYSENV = {
    "ROCPROFSYS_TRACE": "0",
    "ROCPROFSYS_PROFILE": "0",
    "ROCPROFSYS_USE_SAMPLING": "0",
    "ROCPROFSYS_USE_ROCPD": "1",
    "ROCPROFSYS_USE_PROCESS_SAMPLING": "1",
    "ROCPROFSYS_PROCESS_SAMPLING_FREQ": "100",
    "ROCPROFSYS_GPU_PERF_COUNTERS": "SQ_WAVES",
}


def victim(s: dict, log_path: str) -> float:
    t0 = time.monotonic()
    n.run([s["opt_app"], "many", "100000"], log_path, 600, append=True)
    return round(time.monotonic() - t0, 3)


def node_idle(limit: float) -> list:
    end = time.monotonic() + limit
    while True:
        left = [p for p in n.kfd_sysfs_pids() if p != os.getpid()]
        if not left or time.monotonic() >= end:
            return left
        time.sleep(1)


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {"idle_wait_left": node_idle(30), "cycles": [], "opt_app": []}
    if out["idle_wait_left"]:
        n.emit(out)
        return
    for c in (1, 2, 3):
        a = [victim(s, f"{w}/victim_alone.log") for _ in range(5)]
        out["opt_app"].append(n.opt_app_check(f"{w}/victim_alone.log", "victim_alone"))
        bar = f"{w}/bar{c}"
        n.drop(bar)
        cmd, env = n.as_root(
            ["rocprof-sys-run", "--", s["pmc_fixed"], "a", "0", "1", bar, "15"],
            {**SYSENV, "ROCPROFSYS_OUTPUT_PATH": f"{w}/sys{c}"},
        )
        d = n.start(cmd, f"{w}/daemon{c}.log", env=env)
        if not n.wait_for(f"{w}/daemon{c}.log", r"READY", 30, d):
            n.wait(d, 5)
            out["cycles"].append({"session_started": False})
            break
        open(bar, "w").close()
        time.sleep(3)
        b = [victim(s, f"{w}/victim_with_session.log") for _ in range(5)]
        n.wait(d, 300)
        n.chown_back(f"{w}/sys{c}")
        cy = {"session_started": True, "alone": a, "with": b, "hipfail": n.hipfail(f"{w}/victim_with_session.log")}
        out["cycles"].append(cy)
        n.log(f"cycle {c}: {cy}")
        n.drop(f"{w}/sys{c}")
        if cy["hipfail"]:
            break
    n.emit(out)


if __name__ == "__main__":
    main()
