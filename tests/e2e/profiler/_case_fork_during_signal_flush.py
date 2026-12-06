# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""fork() right after a termination signal.

fork_flush raise: kernels, raise(SIGTERM) (the program has its own handler), then 8 threads fork 400 children that call
_exit(7) at once. Under rocprofv3 the handler returns at once and the signal worker flushes while the program keeps
running, then re-sends SIGTERM. After each run the case looks for children of the program that are still alive (and
whether they hold /dev/kfd), keeps the first one's stack and kills them. Runs: --kernel-trace ROCM_TEST_PROFILER_REPEATS
times (default 8, alternating 1,000 and 20,000 kernels: the hit rate depends on timing); controls: no profiler and
--kernel-trace --disable-signal-handlers, 2 runs each. Oracle: no child is left in any run, and every run reached the
fork step (finished runs: RESULT forks=400 fork_errors=0; profiled runs end by the re-sent SIGTERM after STEP; an
unprofiled run that does not fork: INFRA_ERROR).
"""

from __future__ import annotations

from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

WANT = 8 * 50


def conclude_runs(ctl_left: int, ctl_bad: list[str], runs: list[dict], n: int) -> Verdict:
    """Verdict from the control runs and the profiled runs (each: left, kfd, fork_step_ok,
    stack_in_sdk_fork_handler)."""
    if ctl_left > 0:
        return Verdict(INCONCLUSIVE, reason=f"children left in control runs (control_left={ctl_left})")
    if ctl_bad:
        return Verdict(INCONCLUSIVE, reason="control runs without fork step: " + ",".join(ctl_bad))
    left = sum(r["left"] for r in runs)
    with_left = sum(1 for r in runs if r["left"] > 0)
    no_fork = [f"kernel_trace_{i}" for i, r in enumerate(runs, 1) if not r["fork_step_ok"] and r["left"] == 0]
    ev = {
        "runs": n,
        "runs_with_child_left": with_left,
        "children_left": left,
        "holding_kfd": sum(r["kfd"] for r in runs),
        "stacks_in_sdk_fork_handler": sum(1 for r in runs if r.get("stack_in_sdk_fork_handler")),
        "control_left": 0,
    }
    if no_fork:
        ev["runs_without_fork_step"] = ",".join(no_fork)
    if left == 0 and no_fork:
        return Verdict(INCONCLUSIVE, reason="profiled runs ended before the fork step", evidence=ev)
    if left == 0:
        return Verdict.from_findings([], evidence=ev)
    return Verdict.from_findings(
        [
            Finding(
                "kernel_trace",
                "children_stuck_in_fork",
                f"{with_left} of {n} runs left {left} children ({ev['holding_kfd']} holding " "/dev/kfd)",
                "fork_during_signal_flush",
            )
        ],
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["fork_flush"]
    driver = f"{ctx.src}/fork_flush_driver.py"
    if ctx.node.python_script(driver, ["--bin", exe, "--check-only"], timeout=120, label="leftovers")[1]["left"]:
        return Verdict(BLOCKED, reason="fork_flush processes already running")
    out = ctx.path("out")
    prof = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", out, "-o", "run", "--"]

    def one(label: str, kernels: int, prefix: list[str]) -> dict:
        _, r = ctx.node.python_script(
            driver,
            [
                "--bin",
                exe,
                "--log",
                ctx.path(f"{label}.log"),
                "--kernels",
                str(kernels),
                "--want",
                str(WANT),
                "--",
                *prefix,
            ],
            timeout=600,
            stall=ctx.case.stall,
            label=label,
        )
        ctx.log(
            f"{label} kernels={kernels} rc={r['rc']} leftover_children={r['left']} holding_kfd={r['kfd']} "
            f"fork_step_ok={int(r['fork_step_ok'])} {r['result']}"
        )
        ctx.rm(out)
        return r

    ctl_left, ctl_bad = 0, []
    for i in (1, 2):
        r = one(f"none_{i}", 1000, [])
        ctl_left += r["left"]
        if not r["fork_step_ok"]:
            return Verdict(INFRA_ERROR, reason=f"the unprofiled run did not fork {WANT} children (none_{i})")
        r = one(f"no_handlers_{i}", 1000, [*prof[:2], "--disable-signal-handlers", *prof[2:]])
        ctl_left += r["left"]
        if not r["fork_step_ok"]:
            ctl_bad.append(f"no_handlers_{i}")
    if ctl_left or ctl_bad:
        return conclude_runs(ctl_left, ctl_bad, [], 0)
    n = repeats(8)
    runs = [one(f"kernel_trace_{i}", 20000 if i % 2 == 0 else 1000, prof) for i in range(1, n + 1)]
    return conclude_runs(0, [], runs, n)
