# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stream create/destroy cycles under the queue-replacement path (heavy).

stream_cycle_repro creates a stream, runs one kernel, polls for completion and destroys the stream, 30 times. Under
--sys-trace and --hip-runtime-trace the profiler replaces each new HIP queue; a queue created while a HIP completion
callback of the destroyed stream is pending can deadlock the process. A run counts as hung when its output stops for
60 s; the hung process's thread stacks are saved with gdb (needs gdb and root or passwordless sudo) and matched to the
known deadlock: ROCr's async-events thread blocked on a lock inside HIP while another thread waits in hipStreamCreate.
A hang with other stacks is new; one without stacks cannot be classified (it counts as the known deadlock only next to
a classified one). Modes: no profiler and --kernel-trace (2 runs each, controls), --sys-trace and --hip-runtime-trace
(ROCM_TEST_PROFILER_REPEATS runs each, default 20), --sys-trace with every stream kept alive (2 runs). Oracle: 0 hangs
under --sys-trace, --hip-runtime-trace and --kernel-trace, and every run there exits 0 with DONE; the unprofiled runs
must complete (else INFRA_ERROR).
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result

MODES = ("none", "kernel", "sys", "hip_runtime", "sys_keep")
KNOWN = "stream_cycle_deadlock"


def judge(res: dict) -> Verdict:
    runs = res.get("runs", [])
    h = {m: sum(1 for r in runs if r["mode"] == m and r.get("hung")) for m in MODES}
    x = {
        m: sum(1 for r in runs if r["mode"] == m and not r.get("hung") and (r.get("rc") != 0 or not r.get("done")))
        for m in MODES
    }
    nrun = {m: sum(1 for r in runs if r["mode"] == m) for m in MODES}
    ev = {f"hangs_{m}": f"{h[m]}/{nrun[m]}" for m in MODES}
    ev["failed_exits"] = ",".join(f"{m}:{x[m]}" for m in MODES)
    if h["none"]:
        return Verdict(INFRA_ERROR, reason="hangs without profiler", evidence=ev)
    if x["none"]:
        return Verdict(INFRA_ERROR, reason="the reproducer fails without profiler", evidence=ev)
    judged = ("kernel", "sys", "hip_runtime")
    if not any(h[m] for m in judged):
        if not any(x[m] for m in judged):
            return Verdict(PASS, evidence=ev)
        return Verdict.from_findings(
            [Finding(m, "runs_exit_without_DONE_under_profiler", f"{x[m]} runs (not a hang)") for m in judged if x[m]],
            evidence=ev,
        )
    hung = [r for r in runs if r.get("hung")]
    classes = [r.get("stacks") for r in hung]
    sa = classes.count("async_callback_deadlock")
    ev["hang_stacks"] = f"known:{sa},other:{classes.count('other_stack')},none:{classes.count('no_stack')}"
    findings = []
    for r in hung:
        where, c = f"{r['mode']}.{r['run']}", r.get("stacks")
        if c == "async_callback_deadlock":
            findings.append(Finding(where, "deadlock", r.get("detail", ""), KNOWN))
        elif c == "other_stack":
            findings.append(Finding(where, "hang_with_other_stacks", r.get("detail", "")))
        else:
            findings.append(
                Finding(
                    where,
                    "unclassified_hang",
                    "no gdb stacks (needs gdb and root or passwordless sudo)",
                    KNOWN if sa else None,
                )
            )
    return Verdict.from_findings(findings, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    n = repeats(20)
    res, tail = drive(
        ctx,
        "stream_deadlock.py",
        {"bin": ctx.binaries["stream_cycle_repro"], "runs": n},
        timeout=7200 + 700 * max(0, 2 * n - 40),
    )
    if res is None:
        return no_result("stream_deadlock.py", tail)
    return judge(res)
