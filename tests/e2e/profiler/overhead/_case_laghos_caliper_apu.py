# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Laghos (MFEM, Lagrangian hydrodynamics) with Caliper built in, on every APU of an MI300A node with unified memory
(MFEM device hip:uvm, HSA_XNACK=1): Sedov blast 3D, ROCM_TEST_PROFILER_LAGHOS_RS serial refinements (default 2),
t_final 0.6, partial assembly. The metric is Laghos's own "Major kernels total time" (the timed solver work).

ROCM_TEST_PROFILER_LAGHOS names a Laghos built with Caliper on the node (its data/cube01_hex.mesh next to it; not
shipped: the case skips without it, and on GPUs other than MI300A). Rank i runs on APU i, bound to its NUMA node when
there are as many NUMA nodes as ranks. Modes, ROCM_TEST_PROFILER_REPEATS rounds (default 2) of: unprofiled (Caliper
compiled in, CALI_CONFIG unset); Caliper on (runtime-report with call counts); all three of the scenario (Caliper on and
forwarding its regions as ROCTx ranges, every rank under rocprofv3 --marker-trace, every GPU's gpu_metrics read every
0.1 s); two rocprofiler-sdk clients in one process (rocprofv3 --kernel-trace --memory-copy-trace and Caliper's GPU
activity tracing, rocm.gputime); Caliper's GPU activity tracing alone; plus one closing unprofiled run. Each job is
limited to 1,800 s.
Oracle: every run ends with the same energy as the first; Caliper's report is present (with GPU time where asked) and
its calls agree over ranks; rocprofv3 records from every rank; the ROCTx ranges per rank and region equal Caliper's call
counts (the loop region is one range); Caliper's activity records on rank 0 equal rocprofv3's kernel and copy records on
rank 0, and equal what Caliper records without rocprofv3. Time against unprofiled (medians): Caliper on within 2%, all
three within 5%, INCONCLUSIVE within the unprofiled spread; the two-client and Caliper-GPU modes are reported only.
"""

from __future__ import annotations

import os
import posixpath
import re
import statistics

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import app_path, limits, mpirun_cmd, topo, which
from tests.e2e.profiler.overhead._util import drivers, nums, ranks, round2, tool_json, visible_gpus

MODES = ("none", "cali", "all3", "two_sdk", "cali_gpu")
CALI = {
    "cali": "runtime-report(region.count)",
    "all3": "runtime-report(region.count),roctx",
    "two_sdk": "runtime-report(rocm.gputime)",
    "cali_gpu": "runtime-report(rocm.gputime)",
}


def median(values) -> float | None:
    """Median with the mean of the two middle values for an even count (this case's definition)."""
    v = nums(values)
    return statistics.median(v) if v else None


def solver(text: str) -> tuple[str, str]:
    """(Major kernels total time, |e| of the last step line)."""
    tt = re.search(r"^Major kernels total time \(seconds\): *([0-9.]*)", text, re.M)
    steps = [x for x in text.splitlines() if x.startswith("step")]
    e = re.search(r"\|e\| = *([0-9.e+-]*)", steps[-1]) if steps else None
    return (tt.group(1) if tt else ""), (e.group(1) if e else "")


def judge_run(m: str, tag: str, r: dict, n: int, state: dict) -> list[str]:  # noqa: C901 - the per-mode checks
    """Checks of one job (state carries the first energy and Caliper's rank-0 record count)."""
    bad: list[str] = []
    if not (r["rc"] == 0 and r["tt"]):
        return [f"{tag}:rc={r['rc']}"]
    state.setdefault("times", {}).setdefault(m, []).append(r["tt"])
    if state.get("energy") is None:
        state["energy"] = r["energy"]
    elif r["energy"] != state["energy"]:
        bad.append(f"{tag}_energy_{r['energy']}_vs_{state['energy']}")
    if m == "none":
        return bad
    c = r.get("check", {})
    if c.get("report") != 1:
        bad.append(f"{tag}_no_caliper_report")
    if c.get("calls_differ_by_rank"):
        bad.append(f"{tag}_caliper_calls_differ_by_rank:{c['calls_differ_by_rank']}")
    if m in ("all3", "two_sdk") and c.get("ranks") != n:
        bad.append(f"{tag}_rocprofv3_ranks={c.get('ranks')}_of_{n}")
    if m == "all3" and not (c.get("marker_mismatch") == "none" and (c.get("regions") or 0) > 0):
        bad.append(f"{tag}_marker_ranges_vs_caliper_calls:{c.get('marker_mismatch')}")
    if m == "two_sdk":
        if c.get("ranks_with_kernels") != n:
            bad.append(f"{tag}_ranks_with_kernels={c.get('ranks_with_kernels')}")
        if str(c.get("cali_records_r0")) != str(c.get("rocprofv3_records_r0")):
            bad.append(f"{tag}_caliper_{c.get('cali_records_r0')}_vs_rocprofv3_{c.get('rocprofv3_records_r0')}")
    if m in ("two_sdk", "cali_gpu"):
        if not float(c.get("cali_gpu_s") or 0) > 0:
            bad.append(f"{tag}_caliper_gpu_time_0")
        if state.get("r0") is None:
            state["r0"] = c.get("cali_records_r0")
        elif c.get("cali_records_r0") != state["r0"]:
            bad.append(f"{tag}_caliper_records_r0_{c.get('cali_records_r0')}_vs_{state['r0']}")
    return bad


def conclude(bad: list[str], state: dict, ev: dict) -> Verdict:
    t = state.get("times", {})
    b = median(t.get("none", []))
    if b is None:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev)
    base = nums(t.get("none", []))
    sp = round2(100 * (max(base) - min(base)) / b)

    def ov(m: str) -> float:
        v = median(t.get(m, []))
        return round2(100 * (v / b - 1)) if v and v > 0 else -1.0

    pc, pa, pk, pg = ov("cali"), ov("all3"), ov("two_sdk"), ov("cali_gpu")
    ev.update(solver_s=b, spread_pct=sp, caliper_pct=pc, all_three_pct=pa, two_sdk_clients_pct=pk, caliper_gpu_pct=pg)
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", x) for x in bad], evidence=ev, metrics=metrics)
    over, band = limits([("caliper", pc, 2.0), ("all_three", pa, 5.0)], sp)
    if over:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in over], evidence=ev, metrics=metrics)
    if band:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(band)}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - rounds of five modes and their settings
    lag = app_path(ctx, "ROCM_TEST_PROFILER_LAGHOS")
    if not lag:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_LAGHOS to a Laghos built with Caliper on the node")
    if not ctx.sh("rocminfo 2>/dev/null | grep -q 'Marketing Name:.*MI300A'").ok:
        return Verdict(UNSUPPORTED, reason="needs an APU (MI300A) for unified memory")
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="the MPI launcher was not found on the node")
    mesh = posixpath.join(posixpath.dirname(lag), "data", "cube01_hex.mesh")
    if not ctx.sh(f"test -f {mesh}").ok:
        return Verdict(INFRA_ERROR, reason=f"no {mesh}")
    n = ranks(ctx)
    rs = os.environ.get("ROCM_TEST_PROFILER_LAGHOS_RS", "2")
    rep = repeats(2)
    numa_nodes = int(topo(ctx).get("numa_nodes") or 0)
    bind = ["--map-by", "numa", "--bind-to", "numa"] if numa_nodes >= n else ["--bind-to", "none"]
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    state: dict = {}
    bad: list[str] = []
    ev: dict = {"ranks": n, "rs": rs, "rounds": rep, "bind": bind[-1]}
    for r in [*(str(i) for i in range(1, rep + 1)), "end"]:
        for m in MODES:
            if r == "end" and m != "none":
                continue
            tag = f"{m}_{r}"
            t = ctx.path(f"t_{tag}")
            env = {"HSA_XNACK": "1"}
            exports = ["HSA_XNACK"]
            if os.environ.get("DEBUG_CLR_AQL_DEV_QUEUE"):
                env["DEBUG_CLR_AQL_DEV_QUEUE"] = os.environ["DEBUG_CLR_AQL_DEV_QUEUE"]
                exports.append("DEBUG_CLR_AQL_DEV_QUEUE")
            if m in CALI:
                env.update(CALI_CONFIG=CALI[m], CALI_LOG_VERBOSITY="1")
                exports += ["CALI_CONFIG", "CALI_LOG_VERBOSITY"]
            pre: list[str] = []
            if m == "all3":
                pre = [ctx.rocprofv3, "--marker-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
            elif m == "two_sdk":
                pre = [ctx.rocprofv3, "--kernel-trace", "--memory-copy-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
            cmd = [
                *mpirun_cmd(mpirun, n, bind, tuple(exports)),
                *rank,
                *pre,
                lag,
                "-p",
                "1",
                "-dim",
                "3",
                "-m",
                mesh,
                "-rs",
                rs,
                "-tf",
                "0.6",
                "-pa",
                "-d",
                "hip:uvm",
                "-f",
            ]
            if m == "all3":
                cmd = [ctx.node.python, drivers(ctx, "hpl_tools.py"), "telemetry", "--", *cmd]
            log = ctx.path(f"{tag}.log")
            rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, env=env, log=log, label=tag)
            tt, energy = solver(rr.output)
            res = {"rc": rr.rc, "tt": tt, "energy": energy}
            if m in CALI:
                res["check"] = tool_json(ctx, "caliper_check.py", log, t if pre else "-", "1" if m == "all3" else "0")
            ctx.rm(t)
            ctx.log(f"{m} round {r}: {res}")
            bad += judge_run(m, tag, res, n, state)
            if m == "all3" and r == "1":
                ev["regions"] = res.get("check", {}).get("regions")
            if m == "two_sdk" and r == "1":
                c = res.get("check", {})
                ev["kernel_records_r0"], ev["caliper_records_r0"] = c.get("rocprofv3_records_r0"), c.get(
                    "cali_records_r0"
                )
    ev["energy"] = state.get("energy")
    return conclude(bad, state, ev)
