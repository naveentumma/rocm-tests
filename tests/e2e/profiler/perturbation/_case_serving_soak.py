# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Serving soak with periodic profiling windows (heavy: 8 hours by default, up to 8 GPUs).

A vLLM server (ROCM_TEST_PROFILER_VLLM_TP_MODEL, default RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8, must be in the
Hugging Face cache; tensor parallel 8 or less; GPU graphs) with the engine's torch.profiler configured (stack recording
off), for ROCM_TEST_PROFILER_SOAK_HOURS (default 8). Load runs in one-minute rounds (1,024 input and 256 output tokens,
streaming) whose concurrency follows one daily curve over the run (8 at the start and end, 64 at the middle). Every
ROCM_TEST_PROFILER_WINDOW_EVERY_S seconds (default 900) a 30 s window is opened through /start_profile and
/stop_profile. vLLM documents its engine profiler as developer-only ("only send a few requests through vLLM when
profiling"); this load is far above that guidance, so a slow /stop_profile, the serving stall it causes, server memory
growth per window (the soak stops early once the server passes ROCM_TEST_PROFILER_SOAK_MAX_RSS_PCT of host memory,
default 50) and a /stop_profile the client gives up on after 600 s are reported, not judged. Oracle: no request errors
and the server stays up; every window whose /stop_profile returns does so with HTTP 200 and writes traces with GPU
kernels from as many processes as the TP size (unreadable trace files: INCONCLUSIVE); inter-token latency in the last
hour within 1% of the first hour (both at the low end of the curve; INCONCLUSIVE within the first hour's spread). The
server runs with the environment's queue path; ROCM_TEST_PROFILER_VLLM_INLINE=1 unsets ROCPROFILER_QUEUE_INTERPOSITION
(inline path). On a host that was suspended since boot, windows without GPU kernels are the known clock-gap defect.
"""

from __future__ import annotations

import math
import os
import statistics as st

from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, kv, no_result, torch_precondition
from tests.e2e.profiler.perturbation._vllm_ctl import vllm_setup


def _med(values) -> float:
    return st.median(values) if values else float("nan")


def summarize(minutes: list[str], windows: list[str], tp: int) -> dict:
    m = [kv(x) for x in minutes]
    w = [kv(x) for x in windows]
    errors = sum(int(x.get("errors", 1)) for x in m)
    dur = max((int(x["at_s"]) for x in m), default=0)
    out = [x for x in m if x["window"] == "0" and "itl_p50_ms" in x]
    e2e_out = _med([float(x["e2e_p99_ms"]) for x in out]) if out else 0
    e2e_win = max([float(x["e2e_p99_ms"]) for x in m if x["window"] == "1" and "e2e_p99_ms" in x] or [0])
    first = [float(x["itl_p50_ms"]) for x in out if int(x["at_s"]) <= 3600]
    last = [float(x["itl_p50_ms"]) for x in out if int(x["at_s"]) >= dur - 3600]
    f1, l1 = _med(first), _med(last)
    q = sorted(first)
    spread = 100 * (q[3 * len(q) // 4] - q[len(q) // 4]) / f1 if len(q) >= 4 else 0
    rss = [int(x["rss_mb"]) for x in w]

    def short(x):
        return int(x.get("files_with_kernels", 0)) < tp

    unread = sum(1 for x in w if x.get("stop_http") == "200" and short(x) and int(x.get("unreadable", 0)) > 0)
    return {
        "minutes": len(m),
        "errors": errors,
        "windows": len(w),
        "windows_stop_http_error": sum(1 for x in w if x.get("stop_http") not in ("200", "000")),
        "torch_trace_windows_without_kernels": sum(1 for x in w if x.get("stop_http") == "200" and short(x)) - unread,
        "windows_stop_client_timeout": sum(1 for x in w if x.get("stop_http") == "000"),
        "windows_unreadable": unread,
        "itl_first_hour_ms": f1,
        "itl_last_hour_ms": l1,
        "drift_pct": 100 * (l1 / f1 - 1) if f1 else float("nan"),
        "spread_pct": spread,
        "stall_s": max(0, e2e_win - e2e_out) / 1e3,
        "rss_growth_mb_per_window": (rss[-1] - rss[0]) / max(1, len(rss) - 1) if rss else 0,
    }


def judge(res: dict, tp: int, clock_gap_s: float = 0.0) -> Verdict:  # noqa: C901 - the checks in their order
    if res.get("server_failed"):
        return Verdict(INFRA_ERROR, reason="the server did not start")
    sm = summarize(res.get("minutes", []), res.get("windows", []), tp)
    ev = {"tp": tp, "server_alive_at_end": res.get("alive"), "rss_mb_before_windows": res.get("rss_before"), **sm}
    rep = []
    if not sm["stall_s"] <= 60:
        rep.append(f"serving stalled {sm['stall_s']:.1f} s during windows")
    if not sm["rss_growth_mb_per_window"] < 100:
        rep.append(f"server memory growth {sm['rss_growth_mb_per_window']:.1f} MB per window")
    if res.get("early"):
        rep.append(f"stopped early: {res['early']}")
    if sm["windows_stop_client_timeout"]:
        rep.append(f"/stop_profile over 600 s in {sm['windows_stop_client_timeout']} windows")
    rep = [f"{x} (vLLM's engine profiler is documented as developer-only; not judged)" for x in rep]
    bad = []
    if not res.get("alive"):
        bad.append(Finding("server", "server_died", "server not alive at the end"))
    if sm["errors"]:
        bad.append(Finding("load", "request_errors", str(sm["errors"])))
    if sm["windows"] < 1:
        bad.append(Finding("windows", "no_windows", "no window ran"))
    if sm["windows_stop_http_error"]:
        bad.append(Finding("windows", "stop_profile_http_errors", str(sm["windows_stop_http_error"])))
    if sm["torch_trace_windows_without_kernels"]:
        known = "kineto_clock_gap" if clock_gap_s > 1.0 else None
        bad.append(
            Finding(
                "windows", "torch_trace_windows_without_kernels", str(sm["torch_trace_windows_without_kernels"]), known
            )
        )
    metrics = {"itl_drift_pct": sm["drift_pct"]} if math.isfinite(sm["drift_pct"]) else {}
    if bad:
        return Verdict.from_findings(bad, reported=rep, evidence=ev, metrics=metrics)
    if sm["windows_unreadable"]:
        return Verdict(
            INCONCLUSIVE,
            reason=f"not judged: windows with unreadable trace files " f"({sm['windows_unreadable']})",
            reported=rep,
            evidence=ev,
            metrics=metrics,
        )
    d, s = sm["drift_pct"], sm["spread_pct"]
    if d <= 1:
        return Verdict(PASS, reported=rep, evidence=ev, metrics=metrics)
    if d <= 1 + s:
        return Verdict(
            INCONCLUSIVE, reason="ITL drift within the first hour's spread", reported=rep, evidence=ev, metrics=metrics
        )
    return Verdict.from_findings(
        [Finding("itl", "residual_slowdown", f"{d:.2f}%")], reported=rep, evidence=ev, metrics=metrics
    )


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import vllm, aiohttp")
    if v:
        return v
    g = gpus(ctx)
    model = os.environ.get("ROCM_TEST_PROFILER_VLLM_TP_MODEL") or "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8"
    setup = vllm_setup(ctx, model, len(g), mx=8, util=0.85)
    if isinstance(setup, Verdict):
        return setup
    hours = float(os.environ.get("ROCM_TEST_PROFILER_SOAK_HOURS") or 8)
    spec = {
        **setup,
        "workloads": ctx.staged["workloads"],
        "seconds": int(hours * 3600),
        "window_every_s": int(os.environ.get("ROCM_TEST_PROFILER_WINDOW_EVERY_S") or 900),
        "port": int(os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT") or 18500),
        "inline": os.environ.get("ROCM_TEST_PROFILER_VLLM_INLINE") == "1",
        "max_rss_pct": float(os.environ.get("ROCM_TEST_PROFILER_SOAK_MAX_RSS_PCT") or 50),
    }
    res, tail = drive(ctx, "serving_soak.py", spec, timeout=hours * 3600 + 7200)
    if res is None:
        return no_result("serving_soak.py", tail)
    return judge(res, setup["tp"], float(ctx.facts().get("clock_gap_s") or 0.0))
