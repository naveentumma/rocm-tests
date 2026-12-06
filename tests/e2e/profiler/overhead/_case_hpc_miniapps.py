# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPC-style mini-apps with long kernels under kernel trace (hpc_miniapps).

A 2D Jacobi stencil (16384 x 16384, about 0.7 ms per kernel on MI325X; 200 steps) and XSBench-like Monte Carlo lookups
(about 20 ms per kernel; 50 steps), step counts scaled by CUs / 228 (at least 5). Per app: one uncounted unprofiled and
one uncounted kernel-trace run (warm-up), then ROCM_TEST_PROFILER_REPEATS rounds (default 5) of an unprofiled run and a
``rocprofv3 --kernel-trace`` run (CSV), alternating.
Oracle per app: the result (check value) is the same in every run; every kernel is recorded (steps + 3 warm-up kernels
of the app's kernel per traced run); time per step under kernel trace within 2% of unprofiled (lightweight tier;
INCONCLUSIVE when the excess over 2% is within the unprofiled runs' spread); the traced median kernel duration within 2%
(or 20 us) of the hipEvent median of the same run. An unprofiled run without a result is INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import field, first_line, med, num, nums, pct_slower, records, scaled, spread_pct

APPS = (("stencil", 200, "jacobi"), ("montecarlo", 50, "lookups"))
LIMIT = 2.0


def duration_ok(traced_ms: float, event_ms: float | None) -> bool:
    e = event_ms or 0.0
    lim = 0.02 * e if 0.02 * e > 0.02 else 0.02
    return abs(traced_ms - e) <= lim


def judge_app(app: str, n: int, base: list, prof: list, checks: list, missing: int, dur_errs: list) -> dict:
    """{'infra': reason} or {'bad': [...], 'noisy': bool, 'ev': {...}} for one app."""
    if len(nums(base)) != n:
        return {"infra": f"app {app}: unprofiled runs without a result (step_ms {base})"}
    bad = []
    if len(nums(prof)) != n:
        bad.append(f"{app}:profiled_runs_without_a_result_{n - len(nums(prof))}_of_{n}")
    mb, mp = med(base), med(prof)
    pct = pct_slower(mb, mp)
    spread = spread_pct(base)
    distinct = len({c for c in checks if c})
    derr = sum(1 for e in dur_errs if e != "ok")
    ev = {
        f"{app}_step_ms": mb,
        f"{app}_overhead_pct": pct,
        f"{app}_base_spread_pct": spread,
        f"{app}_duration_mismatch_runs": derr,
    }
    if distinct != 1:
        bad.append(f"{app}:results_differ")
    if missing:
        bad.append(f"{app}:kernel_records_missing_in_{missing}_runs")
    if derr:
        bad.append(f"{app}:traced_duration_off_in_{derr}_runs")
    noisy = False
    if pct is None or pct > LIMIT:
        if pct is not None and pct <= LIMIT + spread:
            noisy = True
        else:
            bad.append(f"{app}:overhead_{pct}pct")
    return {"bad": bad, "noisy": noisy, "ev": ev}


def judge(per_app: list[dict]) -> Verdict:
    ev, bad, noisy, metrics = {}, [], [], {}
    for app, r in per_app:
        if "infra" in r:
            return Verdict(INFRA_ERROR, reason=r["infra"], evidence=ev)
        ev.update(r["ev"])
        bad += r["bad"]
        if r["noisy"]:
            noisy.append(app)
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(
            FAIL, findings=[Finding(b.split(":")[0], b.split(":", 1)[1], b) for b in bad], evidence=ev, metrics=metrics
        )
    if noisy:
        return Verdict(
            INCONCLUSIVE,
            reason=f"overhead above 2% within the baseline spread in {','.join(noisy)}",
            evidence=ev,
            metrics=metrics,
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.binaries["hpc_miniapps"]
    n = repeats(5)
    cu = int(ctx.hw().get("cu_count") or 0)
    per_app = []
    for app, steps0, kname in APPS:
        steps = scaled(steps0, 5, cu)
        ctx.run([b, app, str(steps)], cwd=ctx.work, timeout=1200, label=f"{app}_warm_none")
        warm = ctx.path("warm")
        ctx.run(
            [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", warm, "-o", "run", "--", b, app, str(steps)],
            cwd=ctx.work,
            timeout=1200,
            label=f"{app}_warm_kernel",
        )
        ctx.rm(warm)
        base, prof, checks, errs, missing = [], [], [], [], 0
        for r in range(1, n + 1):
            line = first_line(
                ctx.run([b, app, str(steps)], cwd=ctx.work, timeout=1200, label=f"{app}_none_{r}").output, "HPC"
            )
            base.append(field(line, "step_ms"))
            checks.append(field(line, "check"))
            d = ctx.path(f"t_{app}_{r}")
            rr = ctx.run(
                [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", d, "-o", "run", "--", b, app, str(steps)],
                cwd=ctx.work,
                timeout=1200,
                label=f"{app}_kernel_{r}",
            )
            line = first_line(rr.output, "HPC")
            prof.append(field(line, "step_ms"))
            checks.append(field(line, "check"))
            dur = records(ctx, "durations", d, kname)
            if dur.get("n") != steps + 3:
                missing += 1
            evm = num(field(line, "event_ms_median"))
            tmed = float(dur.get("median_ms") or 0.0)
            errs.append("ok" if duration_ok(tmed, evm) else f"{tmed:.4f}/{evm or 0:.4f}")
            ctx.rm(d)
        ctx.log(f"{app}: steps={steps} base_step_ms={base} kernel_step_ms={prof} missing={missing} durations={errs}")
        per_app.append((app, judge_app(app, n, base, prof, checks, missing, errs)))
    return judge(per_app)
