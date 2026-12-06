# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Iterative-solver mini-apps under the profiler (hpc_solvers).

cg: conjugate gradient on the 2D Poisson matrix, 7 short dependent kernels per iteration. streams: the same independent
kernels on 1 stream and on 4; the time ratio is the concurrency the GPU delivers. Per app, ROCM_TEST_PROFILER_REPEATS
rounds (default 5) of an unprofiled, a ``--kernel-trace`` and a ``--sys-trace`` run (CSV), in that order; medians
(lower middle) are compared.
Oracle: identical results in every run (residual, checksum); cg iterations per second under kernel trace within 2% of
unprofiled (lightweight tier; INCONCLUSIVE when the excess over 2% is within the unprofiled runs' spread); stream
concurrency under kernel trace at least 90% of unprofiled (overlap kept). System trace is reported. An unprofiled run
without a result is INFRA_ERROR; a profiled one fails.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import field, first_line, med, nums, pct_fewer, round2, spread_pct

APPS = (("cg", "iter_per_s", "rel_residual"), ("streams", "concurrency", "checksum"))
MODES = ("none", "kernel", "sys")
LIMIT = 2.0
KEPT_MIN = 0.9


def judge(v: dict[str, list], res: dict[str, list], n: int) -> Verdict:
    cgb, cgk, cgs = med(v["cg.none"]), med(v["cg.kernel"]), med(v["cg.sys"])
    cg_pct, cg_sys_pct = pct_fewer(cgb, cgk), pct_fewer(cgb, cgs)
    cg_spread = spread_pct(v["cg.none"])
    cn, ck, cs = med(v["streams.none"]), med(v["streams.kernel"]), med(v["streams.sys"])
    kept = round2(ck / cn) if cn and ck is not None else None
    kept_sys = round2(cs / cn) if cn and cs is not None else None
    ev = {
        "cg_iter_per_s": cgb,
        "cg_kernel_overhead_pct": cg_pct,
        "cg_sys_overhead_pct": cg_sys_pct,
        "cg_base_spread_pct": cg_spread,
        "concurrency_none": cn,
        "concurrency_kernel": ck,
        "concurrency_sys": cs,
        "kept_kernel": kept,
        "kept_sys": kept_sys,
    }
    metrics = {k: float(x) for k, x in ev.items() if isinstance(x, (int, float))}
    bad: list[str] = []
    for app, *_ in APPS:
        if len(nums(v[f"{app}.none"])) != n:
            return Verdict(INFRA_ERROR, reason=f"unprofiled {app} runs without a result", evidence=ev)
        bad += [f"{app}_{m}_runs_without_a_result" for m in ("kernel", "sys") if len(nums(v[f"{app}.{m}"])) != n]
    differ = [app for app, *_ in APPS if len(set(res[app])) > 1]
    if differ:
        bad.append(f"results_differ_in:{','.join(differ)}")
    if kept is None or kept < KEPT_MIN:
        bad.append("stream_overlap_lost_under_kernel_trace")
    noisy = False
    if cg_pct is None or cg_pct > LIMIT:
        if cg_pct is not None and cg_pct <= LIMIT + cg_spread:
            noisy = True
        else:
            bad.append(f"cg_overhead_{cg_pct}pct")
    if bad:
        return Verdict(FAIL, findings=[Finding("", b, b) for b in bad], evidence=ev, metrics=metrics)
    if noisy:
        return Verdict(
            INCONCLUSIVE, reason="cg overhead above 2% within the baseline spread", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.binaries["hpc_solvers"]
    n = repeats(5)
    v: dict[str, list] = {f"{a}.{m}": [] for a, *_ in APPS for m in MODES}
    res: dict[str, list] = {a: [] for a, *_ in APPS}
    out = ctx.path("t")
    for app, key, chk in APPS:
        for r in range(1, n + 1):
            for m in MODES:
                pre = [] if m == "none" else [ctx.rocprofv3, f"--{m}-trace", "-f", "csv", "-d", out, "-o", "run", "--"]
                ctx.rm(out)
                line = first_line(
                    ctx.run([*pre, b, app], cwd=ctx.work, timeout=1200, label=f"{app}_{m}_{r}").output, "SOLVER"
                )
                v[f"{app}.{m}"].append(field(line, key))
                res[app].append(field(line, chk))
        ctx.rm(out)
        ctx.log(f"{app} {key} " + " ".join(f"{m}={v[f'{app}.{m}']}" for m in MODES))
    return judge(v, res, n)
