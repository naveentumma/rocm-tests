# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host memory growth with traced calls.

api_overhead_bench launch with 1, 4 and 16 million calls under --hip-runtime-trace; maximum resident set size (wait4, as
/usr/bin/time %M) against calls. Oracle: every run finishes with its result line; host memory grows by at most 1 GB
per million calls between 1 and 16 million (more is a per-call leak). MB per million calls is reported.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, tail

CALLS = (1000000, 4000000, 16000000)
LIMIT_MB_PER_MILLION = 1024


def per_million_mb(kb_1m: int, kb_16m: int) -> int:
    return round((kb_16m - kb_1m) / 15 / 1024)


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    kb, bad, ev = {}, [], {}
    for n in CALLS:
        d = ctx.path(f"t{n}")
        cmd = [ctx.rocprofv3, "--hip-runtime-trace", "-d", d, "-o", "run", "--", exe, "launch", str(n)]
        _, r = ctx.node.python_script(
            driver,
            ["maxrss", "--timeout", "3600", "--log", ctx.path(f"r{n}.log"), "--", *cmd],
            timeout=4000,
            label=f"calls_{n}",
            cwd=ctx.work,
        )
        kb[n] = int(r.get("maxrss_kb") or 0)
        ctx.log(f"calls={n} max_rss_mb={kb[n] // 1024} rc={r.get('rc')}")
        ev[f"calls_{n}_mb"] = kb[n] // 1024
        ctx.rm(d)
        if "ns_per_op=" not in (r.get("output") or "") or not kb[n]:
            bad.append(Finding(f"calls_{n}", "run_did_not_finish", f"rc {r.get('rc')}: {tail(r.get('output', ''))}"))
    if bad:
        return Verdict.from_findings(bad, evidence=ev)
    per = per_million_mb(kb[CALLS[0]], kb[CALLS[-1]])
    ev["mb_per_million_calls"] = per
    metrics = {"rss_growth_mb_per_million_calls": float(per)}
    if per <= LIMIT_MB_PER_MILLION:
        return Verdict.from_findings([], evidence=ev, metrics=metrics)
    return Verdict.from_findings(
        [Finding("", "host_memory_leak", f"{per} MB per million calls")], evidence=ev, metrics=metrics
    )
