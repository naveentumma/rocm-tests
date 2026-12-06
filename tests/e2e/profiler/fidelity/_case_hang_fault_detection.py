# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harness check: a known hang is detected and its evidence captured (needs root or passwordless sudo).

The stream create/destroy reproducer (stream_cycle_repro 30 6000000 1, GPU_MAX_HW_QUEUES=64) runs under --sys-trace
with a stall watchdog (no output for 60 s, at most 600 s per run), up to 3 times. Oracle: when a run hangs, the
watchdog kills it and saves the thread stacks of the hung processes (gdb); the kernel-log lines added since the start
are counted. Passes when detection worked on a hang, or when every run finished (nothing to detect); a hang without
saved stacks fails.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "gdb thread stacks of a hung process and the kernel log")
    k0 = ctx.node.klog()
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    det, stacks = "none", 0
    for r in (1, 2, 3):
        cmd = [
            ctx.rocprofv3,
            "--sys-trace",
            "-d",
            ctx.path("t"),
            "-o",
            "run",
            "--",
            ctx.binaries["stream_cycle_repro"],
            "30",
            "6000000",
            "1",
        ]
        _, res = ctx.node.python_script(
            driver,
            [
                "watch",
                "--log",
                ctx.path(f"r{r}.log"),
                "--stall",
                "60",
                "--max",
                "600",
                "--set",
                "GPU_MAX_HW_QUEUES=64",
                "--",
                *cmd,
            ],
            timeout=900,
            label=f"r{r}",
            cwd=ctx.work,
        )
        if res.get("hung"):
            stacks = int(res.get("stack_files", 0))
            det = f"hang_detected_run{r}"
            break
    if k0.get("readable"):
        new = len(ctx.node.klog(since=k0["mark"]).get("lines", []))
    else:
        new = "not_checked_kernel_log_not_readable"
    ctx.rm(ctx.path("t"))
    ctx.log(f"detection={det} stacks={stacks} new_kernel_log_lines={new}")
    ev = {"detection": det, "stacks": stacks, "new_kernel_log_lines": new}
    if det != "none" and stacks == 0:
        return Verdict.from_findings(
            [Finding(det, "no_stacks", "a hang was detected but no thread stacks saved")], evidence=ev
        )
    return Verdict.from_findings([], evidence=ev)
