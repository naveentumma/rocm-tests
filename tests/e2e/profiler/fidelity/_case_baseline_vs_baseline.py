# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harness check: two identical unprofiled configurations in alternating rounds must not differ.

20 runs of api_overhead_bench launch 20000 1 (20,000 launches, one thread), alternately labelled A and B. Oracle: every
run gives a result, the median difference B/A - 1 is under 1% and the bootstrap 95% confidence interval (2,000
resamples, fixed seed) contains 0.
"""

from __future__ import annotations

import random
import re
import statistics

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

RUNS = 20
NS = re.compile(r"ns_per_op=([0-9.]+)")


def bootstrap(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """(median difference %, CI low, CI high) with the script's resampling (seed 0, 2,000 resamples)."""
    d = 100 * (statistics.median(b) / statistics.median(a) - 1)
    rng = random.Random(0)  # nosec B311 - reproducible resampling, not security
    bs = []
    for _ in range(2000):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        bs.append(100 * (statistics.median(rb) / statistics.median(ra) - 1))
    bs.sort()
    return float(f"{d:.2f}"), float(f"{bs[50]:.2f}"), float(f"{bs[1949]:.2f}")


def judge(d: float, lo: float, hi: float) -> bool:
    return -1 < d < 1 and lo <= 0 <= hi


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    vals: dict[int, list[float]] = {0: [], 1: []}
    for r in range(1, RUNS + 1):
        rr = ctx.run([exe, "launch", "20000", "1"], cwd=ctx.work, timeout=300, label=f"r{r}")
        m = NS.search(rr.output or "")
        if m:
            vals[r % 2].append(float(m.group(1)))
    n = len(vals[0]) + len(vals[1])
    if n != RUNS or not vals[0] or not vals[1]:
        return Verdict(INFRA_ERROR, reason=f"api_overhead_bench gave a result in {n} of {RUNS} runs")
    d, lo, hi = bootstrap(vals[0], vals[1])
    ev = {"diff_pct": d, "ci_lo": lo, "ci_hi": hi, "n": f"{len(vals[0])}+{len(vals[1])}"}
    ctx.log(str(ev))
    metrics = {"baseline_vs_baseline_diff_pct": d, "baseline_vs_baseline_ci_lo": lo, "baseline_vs_baseline_ci_hi": hi}
    if judge(d, lo, hi):
        return Verdict.from_findings([], evidence=ev, metrics=metrics)
    return Verdict.from_findings([Finding("", "baseline_differs", str(ev))], evidence=ev, metrics=metrics)
