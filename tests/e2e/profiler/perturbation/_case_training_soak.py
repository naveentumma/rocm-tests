# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long pre-training run with periodic profiling windows (heavy: 8 hours by default, 2 to 8 GPUs).

workloads/llm_soak.py (a 7B model built from its config, FSDP2) on every GPU (up to 8) for
ROCM_TEST_PROFILER_SOAK_HOURS (default 8), every rank under rocprofv3 --kernel-trace --marker-trace --selected-regions.
Every ROCM_TEST_PROFILER_WINDOW_EVERY steps (default 1,000) a torch.profiler window (5 steps) and, half a period later,
a ROCTx window (5 steps, the only time rocprofv3 records). Model: ROCM_TEST_PROFILER_FSDP_MODEL (default Qwen/Qwen2-7B,
config only, no weights). Oracle: the run finishes with a finite loss and no hang; every window is reported; each
torch.profiler window wrote a trace file (its GPU kernels are reported only: torch.profiler inside rocprofv3 records
none, a known registration defect another case checks); rocprofv3 wrote kernel records for every rank; the step time
recovers after each window (median of steps 3 to 50 after it within 1% of the 40 steps before it); the last hour's step
time (outside windows) within 1% of the first hour's; rank 0 host memory grows by less than 100 MB per window. In-window
cost, trace size per window and memory are reported. Needs at least 100 GB of GPU memory over the GPUs used.
"""

from __future__ import annotations

import os
import statistics as st

from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, gpus, kv, no_result, torch_precondition

MIN_EVERY = 130  # the ROCTx window's 60-step report delay must end before the next torch.profiler window opens


def summarize(win_lines: list[str], soak_lines: list[str]) -> dict:
    """The soak summary from rank 0's WIN and SOAK lines."""
    w = [kv(x) for x in win_lines]
    s = [kv(x) for x in soak_lines]
    if not s or not w:
        return {"soak_line": len(s), "windows": 0}
    s0 = s[0]
    rec = [100 * (float(x["post_ms"]) / float(x["pre_ms"]) - 1) for x in w]
    inside = {
        k: [100 * (float(x["in_ms"]) / float(x["pre_ms"]) - 1) for x in w if x["kind"] == k] for k in ("tprof", "roctx")
    }
    tb = [int(x["trace_bytes"]) for x in w if x["kind"] == "tprof"]
    rss = [int(x["rss_mb"]) for x in w]
    return {
        "soak_line": 1,
        "steps": s0.get("steps"),
        "seconds": s0.get("seconds"),
        "windows": len(w),
        "finite": s0.get("finite"),
        "worst_recovery_pct": round(max(rec), 2),
        "slow_recoveries": sum(1 for r in rec if r > 1),
        "tprof_inside_pct": round(st.median(inside["tprof"]), 1) if inside["tprof"] else -1,
        "roctx_inside_pct": round(st.median(inside["roctx"]), 1) if inside["roctx"] else -1,
        "tprof_windows_without_trace": sum(1 for b in tb if b <= 0),
        "tprof_trace_bytes_median": int(st.median(tb)) if tb else 0,
        "drift_pct": round(100 * (float(s0["last_hour_ms"]) / float(s0["first_hour_ms"]) - 1), 2),
        "rss_mb_first": rss[0],
        "rss_mb_last": rss[-1],
        "rss_growth_mb_per_window": round((rss[-1] - rss[0]) / max(1, len(rss) - 1), 1),
    }


def judge(res: dict, n: int) -> Verdict:
    sm = summarize(res.get("win", []), res.get("soak", []))
    tr = kv(res.get("traces"))
    ev = {
        "world": n,
        "rc": res.get("rc"),
        "ranks_with_kernels": res.get("ranks_with_kernels"),
        "first_tprof_window_gpu_kernels": tr.get("kernels"),
        "tprof_unreadable_files": tr.get("unreadable"),
        **sm,
    }
    if sm.get("soak_line") != 1:
        return Verdict.from_findings([Finding("soak", "no_soak_summary", f"rc {res.get('rc')}")], evidence=ev)
    bad = []
    if res.get("rc") != 0:
        bad.append(Finding("soak", f"exit_{res.get('rc')}", "torchrun job failed"))
    if sm.get("finite") != "True":
        bad.append(Finding("soak", "loss_not_finite", str(sm.get("finite"))))
    if (res.get("ranks_with_kernels") or 0) < n:
        bad.append(Finding("rocprofv3", "records_from_too_few_ranks", f"{res.get('ranks_with_kernels')} of {n}"))
    if sm["tprof_windows_without_trace"]:
        bad.append(Finding("tprof", "windows_without_trace", str(sm["tprof_windows_without_trace"])))
    if sm["slow_recoveries"]:
        bad.append(
            Finding("windows", "slow_recoveries", f"{sm['slow_recoveries']} (worst {sm['worst_recovery_pct']}%)")
        )
    if not sm["drift_pct"] <= 1:
        bad.append(Finding("soak", "residual_slowdown", f"{sm['drift_pct']}%"))
    if not sm["rss_growth_mb_per_window"] < 100:
        bad.append(Finding("soak", "host_memory_growth", f"{sm['rss_growth_mb_per_window']} MB per window"))
    metrics = {k: float(sm[k]) for k in ("worst_recovery_pct", "drift_pct", "rss_growth_mb_per_window")}
    return (
        Verdict.from_findings(bad, evidence=ev, metrics=metrics) if bad else Verdict(PASS, evidence=ev, metrics=metrics)
    )


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import transformers; from torch.distributed.fsdp import fully_shard")
    if v:
        return v
    g = gpus(ctx)
    n = min(len(g), 8)
    mem = fnum(ctx.hw().get("mem_gb")) or 0.0
    if n < 2 or mem * n < 100:
        return Verdict(
            UNSUPPORTED,
            reason=f"hardware tier too small: needs 2 GPUs and 100 GB over them (gpus={n}, " f"{mem} GB per GPU)",
        )
    hours = float(os.environ.get("ROCM_TEST_PROFILER_SOAK_HOURS") or 8)
    every = int(os.environ.get("ROCM_TEST_PROFILER_WINDOW_EVERY") or 1000)
    if every < MIN_EVERY:
        return Verdict(
            INFRA_ERROR,
            reason=f"ROCM_TEST_PROFILER_WINDOW_EVERY={every} is below {MIN_EVERY} steps: each "
            "window is reported 60 steps after it ends, and the run ends only when none is pending",
        )
    spec = {
        "python": ctx.torch_python,
        "workloads": ctx.staged["workloads"],
        "ranks": n,
        "seconds": int(hours * 3600),
        "model": os.environ.get("ROCM_TEST_PROFILER_FSDP_MODEL") or "Qwen/Qwen2-7B",
        "every": every,
    }
    res, tail = drive(ctx, "training_soak.py", spec, timeout=hours * 3600 + 7200)
    if res is None:
        return no_result("training_soak.py", tail)
    return judge(res, n)
