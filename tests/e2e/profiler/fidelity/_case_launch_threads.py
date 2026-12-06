# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-launch cost against submitting threads (measurement).

api_overhead_bench launch 20000 with 1, 4, 16, 32 and 64 threads, without a profiler and under --kernel-trace. Passes
when it ran; ns per launch of each configuration is reported as a metric.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext

THREADS = (1, 4, 16, 32, 64)
NS = re.compile(r"ns_per_op=([0-9.]+)")


def ns(output: str) -> float | None:
    m = NS.search(output or "")
    return float(m.group(1)) if m else None


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    ev, metrics = {}, {}
    for t in THREADS:
        app = [exe, "launch", "20000", str(t)]
        a = ns(ctx.run(app, cwd=ctx.work, timeout=600, label=f"t{t}_none").output)
        d = ctx.path(f"t{t}")
        b = ns(
            ctx.run(
                [ctx.rocprofv3, "--kernel-trace", "-d", d, "-o", "run", "--", *app],
                cwd=ctx.work,
                timeout=600,
                label=f"t{t}_kt",
            ).output
        )
        ctx.rm(d)
        ctx.log(f"threads={t} ns_per_launch none={a} kernel_trace={b}")
        ev[f"t{t}_none"], ev[f"t{t}_kt"] = a, b
        for k, v in ((f"launch_ns_t{t}_none", a), (f"launch_ns_t{t}_kernel_trace", b)):
            if v is not None:
                metrics[k] = v
    return Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics)
