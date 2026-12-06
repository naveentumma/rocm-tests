# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler started and stopped 20 times in a running training loop.

Each cycle: 5 steps before the start (the cycle's own baseline), 3 profiled steps, 3 recovery steps, then 5 measured
steps. Four process kinds alternate, ROCM_TEST_PROFILER_REPEATS (default 5) of each: prof (windows' results read only
after the loop: the profiler's own effect), ctrl (the same steps without the profiler), prof_read (results read right
after each stop, as many scripts do), ctrl_burst (no profiler; a pure-Python burst as long as prof_read's stop+read time
where the window ends). Oracle (prof vs ctrl): no hang; every window records GPU events; recovery: the median over
cycles of (measured / cycle baseline - 1) is within 10%; lasting cost: the profiled processes' median end step time is
within 10% of the control processes'. prof_read vs ctrl and ctrl_burst vs ctrl are reported only: any burst of Python
work between steps slows the next steps for a while without any profiler. Short launch-bound steps sit at one of two
speed levels per process, so profiled processes are compared with control processes, not with their own first steps.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, kv, median, no_result, torch_precondition

KINDS = ("prof", "ctrl", "prof_read", "ctrl_burst")


def pct(p: float, c: float) -> float:
    return round(100 * (p / c - 1), 1)


def judge(res: dict, clock_gap_s: float = 0.0) -> Verdict:
    end = {k: [] for k in KINDS}
    rec, stop, empty = [], [], 0
    for r in res.get("runs", []):
        k, line = r["kind"], r.get("line") or ""
        if r.get("hung"):
            return Verdict.from_findings([Finding(k, "hang", f"run {r['run']} mode {k}: no output for 300 s")])
        if not line:
            if k in ("prof", "prof_read"):
                return Verdict.from_findings([Finding(k, "no_result", f"run {r['run']} mode {k} rc {r.get('rc')}")])
            return Verdict(
                INFRA_ERROR, reason=f"run {r['run']} mode {k}: control run gave no result (rc {r.get('rc')})"
            )
        f = kv(line)
        end[k].append(fnum(f.get("end_ms")))
        if k == "prof":
            rec.append(fnum(f.get("median_after_stop_pct")))
            empty += int(f.get("empty_windows", 0))
        elif k == "prof_read":
            stop.append(fnum(f.get("stop_ms")))
            empty += int(f.get("empty_windows", 0))
    pe, ce, re_, be = (median(end[k]) for k in KINDS)
    rc = median(rec)
    if None in (pe, ce, rc):
        return Verdict(INFRA_ERROR, reason="no complete set of runs")
    lasting = pct(pe, ce)
    ev = {
        "recovery_median_pct": rc,
        "profiled_end_ms": pe,
        "control_end_ms": ce,
        "lasting_pct": lasting,
        "empty_windows": empty,
        "read_after_stop_pct": pct(re_, ce) if re_ else None,
        "python_burst_pct": pct(be, ce) if be else None,
        "stop_and_read_ms": median(stop),
    }
    metrics = {"tprof_recovery_median_pct": rc, "tprof_lasting_pct": lasting}
    if empty:
        known = "kineto_clock_gap" if clock_gap_s > 1.0 else None
        return Verdict.from_findings(
            [Finding("tprof", "windows_without_gpu_events", f"{empty} windows without GPU events", known)],
            evidence=ev,
            metrics=metrics,
        )
    if rc > 10:
        return Verdict.from_findings(
            [Finding("tprof", "step_time_not_recovered_within_3_steps", f"median {rc}% after stop")],
            evidence=ev,
            metrics=metrics,
        )
    if lasting > 10:
        return Verdict.from_findings(
            [Finding("tprof", "profiled_process_stays_slower_than_unprofiled_after_stop", f"{lasting}%")],
            evidence=ev,
            metrics=metrics,
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx)
    if v:
        return v
    n = repeats(5)
    res, tail = drive(
        ctx, "tprof_start_stop.py", {"python": ctx.torch_python, "repeats": n}, timeout=max(2400, 480 * n)
    )
    if res is None:
        return no_result("tprof_start_stop.py", tail)
    return judge(res, float(ctx.facts().get("clock_gap_s") or 0.0))
