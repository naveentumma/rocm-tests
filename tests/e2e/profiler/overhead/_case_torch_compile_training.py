# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.compile (Inductor, Triton kernels) training of a small transformer under the profiler.

drivers/trn_compile.py prints the median step time after compilation. Modes, 3 runs each, in this order: no profiler,
rocprofv3 --kernel-trace, rocprofv3 --sys-trace (CSV, per-process output ``-d .../%pid%``: Inductor's compile workers
run under the profiler too and must not overwrite the trainer's files). Every run has the same Inductor cache directory
and a 1,200 s limit. Medians (lower middle) of the step times are compared.
Oracle: kernel trace within 5% (window tier, kernel limit), system trace within 15%; every profiled run has kernel
records; a profiled mode without a step time fails; no unprofiled step time is INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import drivers, field, first_line, med, pct_slower, records, torch_check

RUNS = 3
LIMITS = {"kernel": 5.0, "sys": 15.0}


def judge(times: dict[str, list], krec: dict[str, list]) -> Verdict:
    b, k, s = med(times.get("none", [])), med(times.get("kernel", [])), med(times.get("sys", []))
    if b is None:
        return Verdict(INFRA_ERROR, reason="the unprofiled runs gave no step time")
    ev: dict = {"step_ms": b, "kernel_step_ms": k, "sys_step_ms": s}
    if k is None or s is None:
        return Verdict(FAIL, findings=[Finding("", "profiled_runs_gave_no_step_time", str(ev))], evidence=ev)
    pk, ps = pct_slower(b, k, 1), pct_slower(b, s, 1)
    ev.update(
        kernel_trace_pct=pk, sys_trace_pct=ps, kernel_records=krec.get("kernel"), sys_kernel_records=krec.get("sys")
    )
    metrics = {"step_ms": b, "kernel_trace_pct": pk, "sys_trace_pct": ps}
    for m in ("kernel", "sys"):
        for x in krec.get(m, []):
            if not (isinstance(x, int) and x > 0):
                f = Finding(m, "profiled_run_without_kernel_records", f"kernel records per run {krec.get(m)}")
                return Verdict(FAIL, findings=[f], evidence=ev, metrics=metrics)
    if pk <= LIMITS["kernel"] and ps <= LIMITS["sys"]:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    f = [
        Finding(m, "overhead", f"{p}% (limit {LIMITS[m]}%)") for m, p in (("kernel", pk), ("sys", ps)) if p > LIMITS[m]
    ]
    return Verdict(FAIL, findings=f, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    script = drivers(ctx, "trn_compile.py")
    env = {"TORCHINDUCTOR_CACHE_DIR": ctx.path("inductor")}
    times: dict[str, list] = {}
    krec: dict[str, list] = {}
    for m in ("none", "kernel", "sys"):
        for r in range(1, RUNS + 1):
            out = ctx.path(f"t_{m}")
            pre = (
                []
                if m == "none"
                else [ctx.rocprofv3, f"--{m}-trace", "-f", "csv", "-d", f"{out}/%pid%", "-o", "run", "--"]
            )
            rr = ctx.run([*pre, ctx.torch_python, script], cwd=ctx.work, timeout=1200, env=env, label=f"{m}_{r}")
            times.setdefault(m, []).append(field(first_line(rr.output, "TRN "), "median_ms"))
            if m != "none":
                krec.setdefault(m, []).append(records(ctx, "counts", out).get("csv", {}).get("kernel", 0))
                ctx.rm(out)
        ctx.log(f"mode={m} step_ms: {times[m]} kernel_records: {krec.get(m, '-')}")
    return judge(times, krec)
