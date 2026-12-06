# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPL on every GPU (rocHPL, up to 8 ranks, P x Q grid, NB 512, N filling ROCM_TEST_PROFILER_HPL_FRAC of the GPU memory,
default 0.65, lowered in steps of 0.1 down to 0.3 while rocHPL cannot allocate the matrix).

ROCM_TEST_PROFILER_ROCHPL names rocHPL's build directory on the node (run_rochpl and mpirun_rochpl; not shipped: the
case skips without it). The profiler wraps the rochpl binary only, not the run_rochpl shell script (a patched copy of
run_rochpl in the work directory). Jobs, each limited to 3,600 s: unprofiled (also the size probe); every rank under
rocprofv3 --kernel-trace (CSV, per rank); rank 0 under rocprofv3 --pmc SQ_WAVES GRBM_GUI_ACTIVE, the other ranks
unprofiled; site telemetry only (every GPU's gpu_metrics read every 0.1 s); unprofiled again.
Oracle: every job passes HPL's residual check with a score; the kernel trace has records from every rank; the counter
job writes counter rows; GFLOPS under kernel trace within 5% and under telemetry within 0.5% of the two unprofiled jobs
(INCONCLUSIVE within their spread). The rank-0 counter job's GFLOPS is reported only. An "HPL ERROR" is INFRA_ERROR.
"""

from __future__ import annotations

import json
import math
import os
import posixpath
import re

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import limits, mpirun_cmd, ompi_ucx, ov_rate, topo, two_base, which
from tests.e2e.profiler.overhead._util import drivers, ranks, records, tool_json

NB = 512
GRIDS = {8: (2, 4), 4: (2, 2), 2: (1, 2)}
LIMITS = {"kernel": 5.0, "telemetry": 0.5}


def n_for(frac: float, n: int, vram: int) -> int:
    x = math.sqrt(frac * n * vram / 8)
    return int(x / NB) * NB


def result(text: str, rc: int) -> dict:
    g = re.search(r"Final Score: *([0-9.e+]+) GFLOPS", text)
    return {
        "rc": rc,
        "passed": text.count("Residual Check: PASSED"),
        "failed": text.count("Residual Check: FAILED"),
        "gflops": g.group(1) if g else "",
    }


def judge(n: int, res: dict[str, dict], ev: dict) -> Verdict:
    bad, g = [], {}
    for m, r in res.items():
        if not (r["rc"] == 0 and r["passed"] >= 1 and r["failed"] == 0 and r["gflops"]):
            bad.append(f"{m}:rc={r['rc']},passed={r['passed']}")
            continue
        g[m] = float(r["gflops"])
        if m == "kernel" and not (r.get("ranks_with_kernels") or 0) >= n:
            bad.append(f"kernel_ranks_with_kernels={r.get('ranks_with_kernels')}")
        if m == "counters" and not (r.get("counter_rows") or 0) > 0:
            bad.append("no_counter_rows")
    if "none" not in g or "none2" not in g:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev)
    b, sp = two_base(g["none"], g["none2"])
    pk, pc, pt = ov_rate(b, g.get("kernel")), ov_rate(b, g.get("counters")), ov_rate(b, g.get("telemetry"))
    ev.update(
        gflops=b, spread_pct=sp, kernel_overhead_pct=pk, telemetry_overhead_pct=pt, counters_rank0_overhead_pct=pc
    )
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    over, band = limits([("kernel", pk, LIMITS["kernel"]), ("telemetry", pt, LIMITS["telemetry"])], sp)
    if over:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in over], evidence=ev, metrics=metrics)
    if band:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(band)}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - size probe, then the jobs
    d = os.environ.get("ROCM_TEST_PROFILER_ROCHPL", "")
    if not d or not ctx.sh(f"test -x {d}/run_rochpl").ok:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_ROCHPL to the rocHPL build directory on the node")
    mpi = tool_json(ctx, "hpl_tools.py", "mpi", f"{d}/mpirun_rochpl").get("mpi", "")
    if not mpi or not ctx.sh(f"test -x {mpi}").ok:
        mpi = which(ctx, "mpiexec")
    n = ranks(ctx)
    p, q = GRIDS.get(n, (1, 1))
    if n not in GRIDS:
        n = 1
    tp = topo(ctx)
    vram = min((x["mem_bank_bytes"] for x in tp.get("gpus", []) if x["mem_bank_bytes"] > 0), default=0)
    vram = vram or min(tp.get("vram_total") or [0])
    if not vram:
        return Verdict(INFRA_ERROR, reason="no GPU memory size in the KFD topology or mem_info_vram_total")
    frac = float(os.environ.get("ROCM_TEST_PROFILER_HPL_FRAC", "0.65"))
    big_n = n_for(frac, n, vram)
    args = ["--map-by", "node", "--rank-by", "slot", "--bind-to", "none"]
    if ctx.sh(f"{mpi} --version 2>/dev/null | grep -q open-mpi").ok and ompi_ucx(ctx, mpi):
        args = ["--mca", "pml", "ucx", "--mca", "btl", "^vader,tcp,openib,uct", *args]
    script = ctx.path("run_rochpl")
    if not tool_json(ctx, "hpl_tools.py", "patch", f"{d}/run_rochpl", script).get("patched"):
        return Verdict(INFRA_ERROR, reason="run_rochpl launch line not found")
    pmc_dir = ctx.path("pmc")
    pmc_prefix = f"{ctx.rocprofv3} --pmc SQ_WAVES GRBM_GUI_ACTIVE --output-format csv -d {pmc_dir} -o run --"
    res: dict[str, dict] = {}

    def job(m: str) -> dict:
        t = ctx.path(f"t_{m}")
        ctx.rm(t, pmc_dir)
        env = {"PROFILER_TEST_PROF_PREFIX": ""}
        wrap: list[str] = []
        if m == "kernel":
            env["PROFILER_TEST_PROF_PREFIX"] = (
                f"{ctx.rocprofv3} --kernel-trace --output-format csv -d {t}/%rank% -o run --"
            )
        elif m == "counters":
            wrap = [
                ctx.node.python,
                drivers(ctx, "rank_exec.py"),
                "--rank0-env",
                f"PROFILER_TEST_PROF_PREFIX={pmc_prefix}",
                "--",
            ]
        cmd = [
            *mpirun_cmd(mpi, n, args, ("PROFILER_TEST_PROF_PREFIX",)),
            *wrap,
            script,
            "-P",
            str(p),
            "-Q",
            str(q),
            "-N",
            str(big_n),
            "--NB",
            str(NB),
        ]
        if m == "telemetry":
            cmd = [ctx.node.python, drivers(ctx, "hpl_tools.py"), "telemetry", "--", *cmd]
        rr = ctx.run(cmd, cwd=ctx.work, timeout=3600, env=env, label=m)
        r = result(rr.output, rr.rc)
        r["hpl_error"] = re.search(r"HPL ERROR[^>]*>>>[^<]*", rr.output)
        r["alloc_failed"] = "Device memory allocation failed" in rr.output
        if m == "kernel":
            r["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if m == "counters":
            r["counter_rows"] = records(ctx, "counter_rows", pmc_dir).get("rows")
        ctx.rm(t)
        return r

    while True:
        r = job("none")
        if not r["alloc_failed"]:
            break
        ctx.log(f"N={big_n} (fill {frac}) does not fit")
        frac = round(frac - 0.1, 2)
        if frac < 0.3:
            return Verdict(INFRA_ERROR, reason="rocHPL cannot allocate even at fill 0.3", evidence={"ranks": n})
        big_n = n_for(frac, n, vram)
    res["none"] = r
    for m in ("none", "kernel", "counters", "telemetry", "none2"):
        if m != "none":
            res[m] = job(m.rstrip("2"))
        r = res[m]
        ctx.log(f"{m}: {json.dumps({k: v for k, v in r.items() if k != 'hpl_error'})}")
        if r["hpl_error"]:
            err = re.sub(r"[^A-Za-z0-9.]", "_", r["hpl_error"].group(0))[:120]
            return Verdict(INFRA_ERROR, reason=f"rocHPL error: {err}", evidence={"ranks": n, "N": big_n})
    ev = {"ranks": n, "grid": f"{p}x{q}", "N": big_n, "NB": NB, "hbm_fill": frac, "mpi": posixpath.basename(mpi)}
    return judge(n, res, ev)
