# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPCG on every GPU (up to 8 MPI ranks, rocHPCG): unprofiled, kernel trace on every rank, counters on rank 0.

ROCM_TEST_PROFILER_ROCHPCG names the rochpcg binary on the node (not shipped; the case skips without it);
ROCM_TEST_PROFILER_MPIRUN the launcher of the MPI it was built with (default mpirun; a UCX build of Open MPI runs
GPU-aware). Grid ROCM_TEST_PROFILER_HPCG_NX^3 per rank (default 192), timed phase ROCM_TEST_PROFILER_HPCG_SECONDS
(default 60). Ranks are spread evenly over the NUMA nodes when those divide the rank count. Jobs, in order, each limited
to 6 x seconds + 3,600 s: unprofiled; every rank under rocprofv3 --kernel-trace (CSV, ``-d .../%rank%``); rank 0 under
``rocprof-compute profile --set launch_stats`` (single-pass counters), the other ranks unprofiled; unprofiled again.
Oracle: every job passes HPCG's own validation (no "INVALID RUN") with a figure of merit (Total GFLOP/s); the kernel
trace has records from every rank; the counter job writes counter rows; GFLOP/s under kernel trace within 5% of the two
unprofiled jobs (INCONCLUSIVE within their spread). The counter job's slowdown is reported only.
"""

from __future__ import annotations

import json
import os
import re

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import (
    app_path,
    bind_ppr,
    mpi_transport,
    mpirun_cmd,
    ov_rate,
    topo,
    two_base,
    which,
)
from tests.e2e.profiler.overhead._util import drivers, ranks, records

LIMIT = 5.0


def figures(text: str) -> dict:
    tot = re.search(r"Total *= *([0-9.]+) GFlop", text)
    fin = re.search(r"Final *= *([0-9.]+) GFlop", text)
    return {
        "invalid": text.count("INVALID RUN"),
        "total_gflops": tot.group(1) if tot else "",
        "final_gflops": fin.group(1) if fin else "",
    }


def judge(n: int, res: dict[str, dict], ev: dict) -> Verdict:
    bad, g = [], {}
    for m, r in res.items():
        if not (r["rc"] == 0 and r["invalid"] == 0 and r["total_gflops"]):
            bad.append(f"{m}:rc={r['rc']},invalid={r['invalid']}")
            continue
        g[m] = float(r["total_gflops"])
        if m == "kernel" and not (r.get("ranks_with_kernels") or 0) >= n:
            bad.append(f"kernel_ranks_with_kernels={r.get('ranks_with_kernels')}")
        if m == "counters" and not (r.get("counter_rows") or 0) > 0:
            bad.append("no_counter_rows")
    if "none" not in g or "none2" not in g:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev)
    b, sp = two_base(g["none"], g["none2"])
    pk, pc = ov_rate(b, g.get("kernel")), ov_rate(b, g.get("counters"))
    ev.update(gflops=b, spread_pct=sp, kernel_overhead_pct=pk, counters_rank0_overhead_pct=pc)
    metrics = {"gflops": b, "spread_pct": sp, "kernel_overhead_pct": pk, "counters_rank0_overhead_pct": pc}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    if pk <= LIMIT:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    if pk <= LIMIT + sp:
        return Verdict(INCONCLUSIVE, reason="excess within baseline spread", evidence=ev, metrics=metrics)
    return Verdict(FAIL, findings=[Finding("kernel", "overhead", f"{pk}% (limit 5%)")], evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_ROCHPCG")
    if not x:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_ROCHPCG to a rochpcg binary on the node")
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="the MPI launcher was not found on the node")
    n = ranks(ctx)
    sec = os.environ.get("ROCM_TEST_PROFILER_HPCG_SECONDS", "60")
    nx = os.environ.get("ROCM_TEST_PROFILER_HPCG_NX", "192")
    aware, margs, menv = mpi_transport(ctx, mpirun)
    rock = ctx.node.rock_dir
    env = {**menv, "ROCM_PATH": rock, "PYTHONPATH": f"{rock}/share/amd_smi"}
    mpi = mpirun_cmd(
        mpirun, n, [*margs, *bind_ppr(n, int(topo(ctx).get("numa_nodes") or 0))], ("ROCM_PATH", "PYTHONPATH")
    )
    rc_dir = ctx.path("rc")
    rank0 = json.dumps(
        [
            os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-compute"),
            "profile",
            "-n",
            "hpcg",
            "--no-roof",
            "--set",
            "launch_stats",
            "--",
        ]
    )
    res: dict[str, dict] = {}
    for m in ("none", "kernel", "counters", "none2"):
        t = ctx.path(f"t_{m}")
        if m == "counters":
            ctx.rm(rc_dir)
        pre: list[str] = []
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "counters":
            pre = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--rank0", rank0, "--rank0-cwd", rc_dir, "--"]
        rr = ctx.run([*mpi, *pre, x, nx, nx, nx, sec], cwd=ctx.work, timeout=int(sec) * 6 + 3600, env=env, label=m)
        r = {"rc": rr.rc, **figures(rr.output)}
        if m == "kernel":
            r["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if m == "counters":
            r["counter_rows"] = records(ctx, "counter_rows", rc_dir).get("rows")
        ctx.rm(t)
        ctx.log(f"{m}: {r}")
        res[m] = r
    ev = {"ranks": n, "grid": f"{nx}^3", "seconds": sec, "gpu_aware_mpi": aware}
    return judge(n, res, ev)
