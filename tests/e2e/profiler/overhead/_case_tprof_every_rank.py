# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler on every rank of a DDP job (drivers/ddp_bench.py under torchrun, every GPU up to 8).

Two jobs of 40 steps, each limited to 1,800 s: no profiler, and a torch.profiler window (CPU and GPU activity) over
steps 10-14 on every rank. Oracle: every rank records GPU events (the job's minimum over ranks above 0), and the
slowest rank's median step time over the run is within 15% of the job without the profiler. On a host that was
suspended since boot, a rank without GPU events is the known clock-domain defect (FAIL known). Needs at least 2 GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    gpu_count_check,
    num,
    ranks,
    torch_check,
    torchrun,
)

KNOWN_KEYS = ("kineto_clock_gap",)
LIMIT_FACTOR = 1.15
GAP_MIN_S = 1.0


def judge(n: int, a: dict, b: dict, gap: float) -> Verdict:
    s0, s1 = num(a["step"]), num(b["step"])
    e = num(b["events"])
    ev = {"ranks": n, "step_ms": s0, "step_ms_tprof": s1, "min_rank_gpu_events": e}
    if s0 is None or s1 is None:
        return Verdict(FAIL, findings=[Finding("", "run_failed", f"none rc={a['rc']} tprof rc={b['rc']}")], evidence=ev)
    metrics = {"step_ms": s0, "step_ms_tprof": s1, "tprof_pct": round(100 * (s1 / s0 - 1), 2)}
    if (e or 0) > 0 and s1 <= LIMIT_FACTOR * s0:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    if (e or 0) <= 0 and gap > GAP_MIN_S:
        f = Finding(
            "tprof",
            "gpu_events",
            f"a rank recorded no GPU events on a host suspended {gap:.1f} s since boot",
            "kineto_clock_gap",
        )
        return Verdict(FAIL, findings=[f], evidence=ev, metrics=metrics)
    bad = []
    if (e or 0) <= 0:
        bad.append(Finding("tprof", "rank_without_gpu_events", f"minimum GPU events over ranks {e}"))
    if s1 > LIMIT_FACTOR * s0:
        bad.append(Finding("tprof", "step_time", f"{s1} ms vs {s0} ms (limit +15%)"))
    return Verdict(FAIL, findings=bad, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    res = {}
    for tag, extra in (("none", []), ("tprof", ["--tprof"])):
        cmd = torchrun(ctx, n, [], [drivers(ctx, "ddp_bench.py"), "--steps", "40", *extra], (29500, 2000))
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, label=tag)
        line = first_line(rr.output, "DDP")
        ctx.log(f"{tag}: rc={rr.rc} {line}")
        res[tag] = {
            "rc": rr.rc,
            "step": field(line, "step_median_ms_max_rank"),
            "events": field(line, "tprof_gpu_events_min"),
        }
    return judge(n, res["none"], res["tprof"], float(ctx.facts().get("clock_gap_s") or 0.0))
