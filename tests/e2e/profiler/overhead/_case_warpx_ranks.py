# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""WarpX (AMReX, particle-in-cell) on every GPU (up to 8 MPI ranks): uniform thermal plasma (input written by the
test, _inputs.warpx_plasma), ROCM_TEST_PROFILER_WARPX_STEPS steps (default 2,000; the median step after the first 20 is
the metric): many small kernels plus halo exchange through MPI.

ROCM_TEST_PROFILER_WARPX names a warpx.3d built for HIP on the node (not shipped: the case skips without it). Rank i
uses the test's GPU i. Jobs, each limited to 5,400 s: unprofiled; every rank under rocprofv3 --kernel-trace; under
--sys-trace (queue-replacement path); under the inline system trace (--sys-trace --hip-graph-trace False
--hip-event-trace False); HPCToolkit (hpcrun -e gpu=amd) when installed; unprofiled again. Traces are CSV, per rank.
Oracle: every job finishes with step times; kernel records from every rank; time per step under kernel trace within 5%
and under system trace within 15% of the two unprofiled jobs (INCONCLUSIVE within their spread). The inline system
trace and HPCToolkit are reported only.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._inputs import warpx_plasma, write
from tests.e2e.profiler.overhead._mpi import app_path, limits, mpirun_cmd, ov_time, two_base, which
from tests.e2e.profiler.overhead._util import drivers, ranks, records, visible_gpus

LIMITS = {"kernel": 5.0, "sys": 15.0}
MPI_ENV = {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}
STEP = re.compile(r"This step = ([0-9.e+-]+) s")


def step_s(text: str) -> str:
    """Lower-middle median of the per-step times after the first 20."""
    v = sorted(float(x) for x in STEP.findall(text)[20:])
    return str(v[(len(v) + 1) // 2 - 1]) if v else ""


def judge(n: int, res: dict[str, dict], ev: dict, hpctk: str) -> Verdict:
    bad, s = [], {}
    for m, r in res.items():
        if not (r["rc"] == 0 and r["step_s"]):
            if m == "hpctk":
                hpctk = f"failed_rc={r['rc']}"
            else:
                bad.append(f"{m}:rc={r['rc']}")
            continue
        s[m] = float(r["step_s"])
        if m in ("kernel", "sys", "sys_inline") and not (r.get("ranks_with_kernels") or 0) >= n:
            bad.append(f"{m}_ranks_with_kernels={r.get('ranks_with_kernels')}")
    if "none" not in s or "none2" not in s:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev)
    b, sp = two_base(s["none"], s["none2"])
    pk, ps, pi = ov_time(b, s.get("kernel")), ov_time(b, s.get("sys")), ov_time(b, s.get("sys_inline"))
    ph = hpctk or ov_time(b, s.get("hpctk"))
    ev.update(
        step_s=b,
        spread_pct=sp,
        kernel_overhead_pct=pk,
        sys_overhead_pct=ps,
        sys_inline_overhead_pct=pi,
        hpctoolkit_overhead_pct=ph,
    )
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    over, band = limits([("kernel", pk, LIMITS["kernel"]), ("sys", ps, LIMITS["sys"])], sp)
    if over:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in over], evidence=ev, metrics=metrics)
    if band:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(band)}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_WARPX")
    if not x:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_WARPX to a warpx.3d built for HIP on the node")
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="mpirun not found on the node")
    n = ranks(ctx)
    steps = os.environ.get("ROCM_TEST_PROFILER_WARPX_STEPS", "2000")
    inp = ctx.path("warpx_plasma.in")
    write(ctx, inp, warpx_plasma())
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    mpi = mpirun_cmd(mpirun, n, ["--bind-to", "none"])
    modes = ["none", "kernel", "sys", "sys_inline"]
    hpcrun = which(ctx, "hpcrun")
    hpctk = ""
    if hpcrun:
        modes.append("hpctk")
    else:
        hpctk = "not_installed"
    res: dict[str, dict] = {}
    for m in [*modes, "none2"]:
        t = ctx.path(f"t_{m}")
        pre: list[str] = []
        csv = ["--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", *csv]
        elif m == "sys":
            pre = [ctx.rocprofv3, "--sys-trace", *csv]
        elif m == "sys_inline":
            pre = [ctx.rocprofv3, "--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False", *csv]
        elif m == "hpctk":
            pre = [hpcrun, "-e", "gpu=amd", "-o", f"{t}/hpctoolkit"]
        app = [x, inp, f"max_step={steps}", "amrex.the_arena_is_managed=0"]
        rr = ctx.run([*mpi, *rank, *pre, *app], cwd=ctx.work, timeout=5400, env=MPI_ENV, label=m)
        r = {"rc": rr.rc, "step_s": step_s(rr.output)}
        if m in ("kernel", "sys", "sys_inline"):
            r["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        ctx.rm(t)
        ctx.log(f"{m}: {r}")
        res[m] = r
    return judge(n, res, {"ranks": n, "steps": steps}, hpctk)
