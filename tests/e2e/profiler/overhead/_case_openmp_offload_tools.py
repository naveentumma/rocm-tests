# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""OpenMP-offload walker code on every GPU (up to 8 MPI ranks): omp_walkers (8 small target regions and a reduction per
step, an MPI_Allreduce per 10-step block), ROCM_TEST_PROFILER_OMP_STEPS steps (default 20,000, about 12 s), under
rocprofv3, OMPT tracing, rocprof-sys sampling and TAU.

Rank i uses the test's GPU i; ranks are spread evenly over the NUMA nodes when those divide the rank count. Jobs, each
limited to 2,400 s and run in their own output directory: unprofiled; every rank under rocprofv3 --kernel-trace (CSV);
under --kernel-trace --ompt-trace (OpenMP tool interface); under rocprof-sys-sample (call-stack sampling, rocpd output);
TAU (tau_exec -T rocm -rocm) when installed; unprofiled again. Score-P is reported (it needs an instrumented build).
Oracle: every job finishes with the unprofiled energy (relative difference below 1e-6); kernel records from every rank;
the median step time under rocprofv3 kernel trace within 5% of the two unprofiled jobs (INCONCLUSIVE within their
spread). A job whose target regions ran on the host (offloaded=0) without a profiler is INFRA_ERROR; under a tool it is
a FAIL. OpenMP tracing, rocprof-sys sampling and TAU are reported only. Needs omp_walkers (amdclang and MPI at build
time).
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import bind_ppr, mpirun_cmd, ov_time, topo, two_base, which
from tests.e2e.profiler.overhead._util import drivers, du_bytes, field, first_line, num, ranks, records, visible_gpus

LIMIT = 5.0
MPI_ENV = {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}


def judge(n: int, lines: dict[str, dict], other: list[str]) -> Verdict:  # noqa: C901 - per-job checks, then limits
    """lines[m] = {"rc", "line", "ranks_with_kernels"}; returns the verdict."""
    bad, hostfb, s, e0 = [], [], {}, None
    ev: dict = {"ranks": n}
    for m, r in lines.items():
        line = r["line"]
        if field(line, "offloaded") == "0":
            if m in ("none", "none2"):
                return Verdict(INFRA_ERROR, reason=f"OpenMP host fallback without a profiler ({m})", evidence=ev)
            hostfb.append(m)
            continue
        if r["rc"] != 0 or not field(line, "step_ms_median"):
            if m in ("none", "none2", "kernel"):
                bad.append(f"{m}:rc={r['rc']}")
            else:
                other.append(f"{m}=failed_rc={r['rc']}")
            continue
        s[m] = float(field(line, "step_ms_median"))
        e = num(field(line, "energy"))
        e0 = e if e0 is None else e0
        if e is None or e0 is None or abs(e - e0) > 1e-6 * abs(e0) + 1e-12:
            bad.append(f"{m}_energy_{field(line, 'energy')}_vs_{e0}")
        if m == "kernel" and not (r.get("ranks_with_kernels") or 0) >= n:
            bad.append(f"kernel_ranks_with_kernels={r.get('ranks_with_kernels')}")
    ev["other"] = " ".join(other)
    if hostfb:
        f = [Finding(m, "openmp_host_fallback_only_under_tool", "target regions ran on the host") for m in hostfb]
        return Verdict(FAIL, findings=f + [Finding("", "failed", b) for b in bad], evidence=ev)
    if "none" not in s or "none2" not in s:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev)
    b, sp = two_base(s["none"], s["none2"])
    pk, po, ps, pt = (ov_time(b, s.get(m)) for m in ("kernel", "ompt", "sample", "tau"))
    ev.update(
        step_ms=b,
        spread_pct=sp,
        kernel_overhead_pct=pk,
        ompt_overhead_pct=po,
        rocprof_sys_sample_overhead_pct=ps,
        tau_overhead_pct=pt,
        energy=e0,
    )
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    if pk <= LIMIT:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    if pk <= LIMIT + sp:
        return Verdict(INCONCLUSIVE, reason="excess within baseline spread", evidence=ev, metrics=metrics)
    return Verdict(FAIL, findings=[Finding("kernel", "overhead", f"{pk}% (limit 5%)")], evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.optional_program("omp_walkers")
    if not b:
        return Verdict(UNSUPPORTED, reason=ctx.program_skip_reason("omp_walkers"))
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="mpirun not found on the node")
    n = ranks(ctx)
    steps = os.environ.get("ROCM_TEST_PROFILER_OMP_STEPS", "20000")
    mpi = mpirun_cmd(mpirun, n, bind_ppr(n, int(topo(ctx).get("numa_nodes") or 0)))
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    sample = os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-sys-sample")
    modes = ["none", "kernel", "ompt", "sample"]
    other: list[str] = []
    tau = which(ctx, "tau_exec")
    if tau:
        modes.append("tau")
    else:
        other.append("tau=not_installed")
    other.append("scorep=installed_needs_an_instrumented_build" if which(ctx, "scorep") else "scorep=not_installed")
    lines: dict[str, dict] = {}
    for m in [*modes, "none2"]:
        t = ctx.path(f"t_{m}")
        ctx.rm(t)
        ctx.sh(f"mkdir -p {t}")
        pre: list[str] = []
        env = dict(MPI_ENV)
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "ompt":
            pre = [ctx.rocprofv3, "--kernel-trace", "--ompt-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "sample":
            pre = ["env", f"ROCPROFSYS_OUTPUT_PATH={t}", "ROCPROFSYS_USE_ROCPD=1", sample, "--"]
        elif m == "tau":
            pre = [tau, "-T", "rocm", "-rocm"]
        rr = ctx.run([*mpi, *rank, *pre, b, steps], cwd=t, timeout=2400, env=env, label=m)
        r = {"rc": rr.rc, "line": first_line(rr.output, "OMPW")}
        if m == "kernel":
            r["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if m == "ompt":
            r["ompt_dbs"] = ctx.sh(f"find {t} -name '*.db' | wc -l").stdout.strip()
        r["output_bytes"] = du_bytes(ctx, t)
        ctx.rm(t)
        ctx.log(f"{m}: {r}")
        lines[m] = r
    return judge(n, lines, other)
