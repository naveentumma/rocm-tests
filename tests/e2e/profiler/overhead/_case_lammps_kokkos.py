# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LAMMPS with Kokkos (HIP) on every GPU (up to 8 MPI ranks): Lennard-Jones melt with about 2 million atoms per GPU
(input written by the test, _inputs.lammps_lj, scaled to the rank count), ROCM_TEST_PROFILER_LAMMPS_STEPS steps
(default 6,000, about 10 minutes on MI325X).

ROCM_TEST_PROFILER_LAMMPS names an lmp built with KOKKOS for HIP on the node (not shipped: the case skips without it);
ROCM_TEST_PROFILER_MPIRUN the MPI launcher (default mpirun; a UCX build of Open MPI runs GPU-aware). Rank i uses the
test's GPU i. Jobs, each limited to 7,200 s: unprofiled; every rank under rocprofv3 --kernel-trace (CSV, per rank);
every rank under --kernel-trace with --collection-period 90:30:100 (30 s windows every 2 minutes); rank 0 alone under
--kernel-trace, the other ranks unprofiled; unprofiled again.
Oracle: every job finishes with a performance line; kernel records from every profiled rank; timesteps per second under
kernel trace within 5% and with the periodic windows within 1% over the run (window tier) of the two unprofiled jobs
(INCONCLUSIVE within their spread). For the one-rank variant, the unprofiled ranks' MPI time (LAMMPS "Comm" average and
maximum) against the unprofiled job is reported. A failed periodic job also reports the profiler's teardown warnings
about omitted records (a known candidate cause, not judged as known).
"""

from __future__ import annotations

import json
import os
import re

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._inputs import lammps_lj, write
from tests.e2e.profiler.overhead._mpi import app_path, limits, mpi_transport, mpirun_cmd, ov_rate, two_base, which
from tests.e2e.profiler.overhead._util import drivers, ranks, records, visible_gpus

XYZ = {8: ("8", "8", "16"), 4: ("8", "8", "8"), 2: ("8", "8", "4")}
LIMITS = {"kernel": 5.0, "period": 1.0}
TEARDOWN = re.compile(r"queue_interposition\.cpp:1033|Completion monitor retired")


def parse_log(text: str) -> dict:
    out = {"timesteps_per_s": "", "loop_s": "", "comm_avg_s": "", "comm_max_s": "", "atoms": ""}
    for line in text.splitlines():
        f = line.split()
        if line.startswith("Performance:"):
            for i in range(2, len(f)):
                if f[i].startswith("timesteps/s"):
                    out["timesteps_per_s"] = f[i - 1]
        elif line.startswith("Loop time of") and len(f) > 3:
            out["loop_s"] = f[3]
        elif line.startswith("Comm ") and len(f) > 6:
            out["comm_avg_s"], out["comm_max_s"] = f[4], f[6]
        elif not out["atoms"] and re.match(r"^Created [0-9]+ atoms", line):
            out["atoms"] = f[1]
    return out


def judge(n: int, res: dict[str, dict], ev: dict, period_warnings: int | None) -> Verdict:
    bad, m_ = [], {}
    for m, r in res.items():
        if not (r["rc"] == 0 and r["timesteps_per_s"]):
            bad.append(f"{m}:rc={r['rc']}")
            continue
        m_[m] = float(r["timesteps_per_s"])
        need = 1 if m == "one" else n
        if m in ("kernel", "period", "one") and not (r.get("ranks_with_kernels") or 0) >= need:
            bad.append(f"{m}_ranks_with_kernels={r.get('ranks_with_kernels')}")
    if any(b.startswith(("period:", "period_ranks_with_kernels=")) for b in bad):
        ev["period_teardown_warnings"] = period_warnings or 0
        ev["period_note"] = "a lost launch under collection periods can hang collectives (candidate cause)"
    if "none" not in m_ or "none2" not in m_:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev)
    b, sp = two_base(m_["none"], m_["none2"])
    pk, pp, po = ov_rate(b, m_.get("kernel")), ov_rate(b, m_.get("period")), ov_rate(b, m_.get("one"))
    ev.update(
        timesteps_per_s=b, spread_pct=sp, kernel_overhead_pct=pk, period_overhead_pct=pp, one_rank_overhead_pct=po
    )
    ev["comm_avg_max_s_none"] = f"{res['none'].get('comm_avg_s')}/{res['none'].get('comm_max_s')}"
    if "one" in res:
        ev["comm_avg_max_s_one_rank"] = f"{res['one'].get('comm_avg_s')}/{res['one'].get('comm_max_s')}"
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    over, band = limits([("kernel", pk, LIMITS["kernel"]), ("period", pp, LIMITS["period"])], sp)
    if over:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in over], evidence=ev, metrics=metrics)
    if band:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(band)}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_LAMMPS")
    if not x:
        return Verdict(
            UNSUPPORTED, reason="set ROCM_TEST_PROFILER_LAMMPS to an lmp built with KOKKOS for HIP on the node"
        )
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="the MPI launcher was not found on the node")
    n = ranks(ctx)
    steps = os.environ.get("ROCM_TEST_PROFILER_LAMMPS_STEPS", "6000")
    xx, yy, zz = XYZ.get(n, ("8", "4", "4"))
    aware, margs, menv = mpi_transport(ctx, mpirun)
    deck = ctx.path("lj.in")
    write(ctx, deck, lammps_lj())
    gpus = ",".join(visible_gpus(ctx)[:n])
    mpi = mpirun_cmd(mpirun, n, [*margs, "--bind-to", "none"])
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", gpus]
    res: dict[str, dict] = {}
    warnings = None
    for m in ("none", "kernel", "period", "one", "none2"):
        mm = m.rstrip("2")
        t = ctx.path("t_one" if mm == "one" else f"t_{m}")
        wrap = [*rank, "--"]
        if mm == "kernel":
            wrap += [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif mm == "period":
            wrap += [
                ctx.rocprofv3,
                "--kernel-trace",
                "--collection-period",
                "90:30:100",
                "--output-format",
                "csv",
                "-d",
                f"{t}/%rank%",
                "-o",
                "run",
                "--",
            ]
        elif mm == "one":
            r0 = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/0", "-o", "run", "--"]
            wrap = [*rank, "--rank0", json.dumps(r0), "--"]
        log = ctx.path(f"{m}.lammps.log")
        app = [
            x,
            "-k",
            "on",
            "g",
            "1",
            "-sf",
            "kk",
            "-pk",
            "kokkos",
            "neigh",
            "half",
            "newton",
            "on",
            "gpu/aware",
            aware,
            "-in",
            deck,
            "-var",
            "x",
            xx,
            "-var",
            "y",
            yy,
            "-var",
            "z",
            zz,
            "-var",
            "steps",
            steps,
            "-log",
            log,
        ]
        rr = ctx.run([*mpi, *wrap, *app], cwd=ctx.work, timeout=7200, env=menv, label=m)
        r = {"rc": rr.rc, **parse_log(ctx.sh(f"cat {log} 2>/dev/null").stdout)}
        if mm != "none":
            r["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if mm == "period":
            warnings = len([ln for ln in rr.output.splitlines() if TEARDOWN.search(ln)])
        ctx.rm(t)
        ctx.log(f"{m}: {r}")
        res[m] = r
    atoms = next((r["atoms"] for r in res.values() if r.get("atoms")), "?")
    ev = {"ranks": n, "atoms": atoms, "steps": steps, "gpu_aware_mpi": aware}
    return judge(n, res, ev, warnings)
