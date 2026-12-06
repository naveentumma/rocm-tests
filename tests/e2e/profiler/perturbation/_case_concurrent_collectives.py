# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concurrent collectives on several streams (heavy, 4 to 8 GPUs).

DDP training on every GPU of the node (at least 4, up to 8) with 3 extra all-reduces (64 MB) on separate streams per
step, without a profiler, under --kernel-trace --rccl-trace and under --sys-trace (per-rank output). Oracle: no hang or
failure; the slowest rank's median step time within 15% of the unprofiled run's.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, gpus, kv, no_result, torch_precondition

MODES = ("none", "kernel_rccl", "sys")


def judge(res: dict, ranks: int) -> Verdict:
    s = {m: fnum(kv((res.get(m) or {}).get("line")).get("step_median_ms_max_rank")) for m in MODES}
    bad = [
        Finding(m, f"rc={(res.get(m) or {}).get('rc')}", "torchrun job failed")
        for m in MODES
        if (res.get(m) or {}).get("rc") != 0
    ]
    if s["none"] is None:
        return Verdict(INFRA_ERROR, reason=f"baseline failed ({[f.check for f in bad]})")
    ev = {"ranks": ranks, **{f"step_ms_{m}": s[m] for m in MODES}}
    for m in MODES[1:]:
        if not (s[m] if s[m] is not None else 999999) <= 1.15 * s["none"]:
            bad.append(Finding(m, "slow", f"slowest rank {s[m]} ms vs {s['none']} ms unprofiled"))
    return Verdict.from_findings(bad, evidence=ev) if bad else Verdict(PASS, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx)
    if v:
        return v
    g = gpus(ctx)
    if len(g) < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs (gpus={len(g)})")
    ranks = min(len(g), 8)
    spec = {"python": ctx.torch_python, "workloads": ctx.staged["workloads"], "ranks": ranks}
    res, tail = drive(ctx, "concurrent_collectives.py", spec, timeout=5400)
    if res is None:
        return no_result("concurrent_collectives.py", tail)
    return judge(res, ranks)
