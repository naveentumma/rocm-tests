# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and the rest of the node (node side). Spec: bin (opt_app), gpus (first: sampled GPU; second: victim's).

A launch-heavy process (`opt_app many 20000000`) runs under host-trap PC sampling (1 ms) on the first GPU, then under
stochastic PC sampling at the largest interval rocprofv3-avail lists (skipped when the GPU offers no stochastic method);
an unprofiled victim on the second GPU runs a launch loop (`opt_app many 20000`) and a CPU-only copy loop. CPU bus locks
are counted system-wide with perf (event r0125, root) over 3 s. Result: victim times alone and per method, bus locks,
other GPU processes on the node, HIPFAIL lines, opt_app checks.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

COPY = "b = bytearray(256 << 20)\nfor _ in range(20):\n    c = bytes(b)\n"


def victim(s: dict, w: str, tag: str, g2: str) -> tuple:
    t0 = time.monotonic()
    n.run([s["bin"], "many", "20000"], f"{w}/{tag}.log", 600, env={"ROCR_VISIBLE_DEVICES": g2})
    a = time.monotonic() - t0
    t0 = time.monotonic()
    subprocess.run([sys.executable, "-c", COPY], check=False, timeout=600)
    return a, time.monotonic() - t0


def buslocks():
    pre = [] if os.geteuid() == 0 else ["sudo", "-n"]
    try:
        r = subprocess.run(
            [*pre, "perf", "stat", "-a", "-e", "r0125", "--", "sleep", "3"], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^\s*([\d,]+)\s+r0125", r.stdout + r.stderr, re.M)
    return int(m.group(1).replace(",", "")) if m else None


def stochastic_max_interval() -> str:
    try:
        text = subprocess.run(
            ["rocprofv3-avail", "info", "--pc-sampling"], capture_output=True, text=True, timeout=120
        ).stdout.replace("\t", "")
    except (OSError, subprocess.SubprocessError):
        return ""
    meth = ""
    for line in text.splitlines():
        m = re.match(r"^ *Method *:(.*)", line)
        if m:
            meth = m.group(1).replace(" ", "")
        m = re.match(r"^ *Max_Interval *:(.*)", line)
        if m and meth == "stochastic":
            v = m.group(1).replace(" ", "")
            return v if v.isdigit() else ""
    return ""


def main() -> None:
    s = n.spec()
    w, g2 = s["work"], s["gpus"][1]
    si = stochastic_max_interval() if s.get("stochastic") else ""
    l0, m0 = victim(s, w, "victim_alone", g2)
    out = {
        "alone": [l0, m0],
        "opt_app": [n.opt_app_check(f"{w}/victim_alone.log", "victim_alone")],
        "buslocks_idle": buslocks(),
        "stochastic_interval": si,
        "methods": {},
    }
    meths = {
        "host_trap": [
            "--pc-sampling-unit",
            "time",
            "--pc-sampling-method",
            "host_trap",
            "--pc-sampling-interval",
            "1000",
        ]
    }
    if si:
        meths["stochastic"] = [
            "--pc-sampling-unit",
            "cycles",
            "--pc-sampling-method",
            "stochastic",
            "--pc-sampling-interval",
            si,
        ]
    for meth, opts in meths.items():
        d = f"{w}/agg_{meth}"
        a = n.start(
            [
                s["rocprofv3"],
                "--pc-sampling-beta-enabled",
                *opts,
                "-d",
                d,
                "-o",
                "run",
                "--",
                s["bin"],
                "many",
                "20000000",
            ],
            f"{w}/agg_{meth}.log",
        )
        time.sleep(5)
        bl = buslocks()
        l1, m1 = victim(s, w, f"victim_next_to_{meth}", g2)
        tree = set(n.descendants(a.pid))
        others = [p for p in n.kfd_sysfs_pids() if p not in tree]
        for k in n.children(a.pid):
            n.signal_pid(k, signal.SIGTERM)
        n.signal_pid(a.pid, signal.SIGTERM)
        n.wait(a, 60)
        n.drop(d)
        r = {
            "victim": [l1, m1],
            "buslocks": bl,
            "other_gpu_processes": len(others),
            "hipfail": n.hipfail(f"{w}/victim_next_to_{meth}.log"),
            "agg_check": n.opt_app_check(f"{w}/agg_{meth}.log", f"agg_{meth}", s["bin"], ["many", "20000"]),
        }
        out["methods"][meth] = r
        n.log(f"{meth}: {r}")
        if r["hipfail"]:
            break
        time.sleep(3)
    n.emit(out)


if __name__ == "__main__":
    main()
