# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM serving a 70B FP8 model with tensor parallel 8 on one node (fewer GPUs: the largest fitting power of two), GPU
graphs on (vLLM default), streaming load (drivers/vllm_stream_load.py), one of two load profiles:

  chat  1,024 input and 1,024 output tokens at concurrency 64, 90 s rounds
  long  8K and 32K prompts with chunked prefill, 512 output tokens, concurrency 16, 120 s rounds

Model ROCM_TEST_PROFILER_VLLM_TP_MODEL (default RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8) from the local Hugging Face
cache (ROCM_TEST_PROFILER_HF_HUB names it; the case skips when the model is not cached). Each server first gets one full
discarded round (warm-up). Server launches (drivers/vllm_session.py; offline hub, every GPU of the test): unprofiled
(two measured rounds give the run-to-run spread); under a rocprofv3 --kernel-trace prefix (CSV, one trace directory per
process) on the environment's queue path and, when the environment turns the inline path off
(ROCPROFILER_QUEUE_INTERPOSITION=0), once more on the inline path; with the engine's torch.profiler configured (stack
recording off) and driven by /start_profile and /stop_profile: a round before the window (profiler loaded, not
collecting), a round inside it, and a round after it.
Oracle: no request errors; kernel records from at least TP worker processes; a torch.profiler trace with GPU kernels
from at least TP workers (unreadable trace files are not judged as empty: INCONCLUSIVE); decode latency (median
inter-token latency) under kernel trace within 5% and before the window within 1% of the unprofiled rounds
(INCONCLUSIVE within their spread). Throughput is reported only (requests of equal length finish in waves). Inside the
window, TTFT, ITL and the stop time are reported. The round after the window is reported, not judged: vLLM documents
its engine profiler as a developer tool for a few requests. On a host that was suspended since boot, torch.profiler
traces without kernels are the known clock-domain defect. Every GPU of the test must be idle at the start.
"""

from __future__ import annotations

import contextlib
import json
import os

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    du_bytes,
    field,
    log_tails,
    qi_env,
    qi_label,
    qi_mode,
    qi_paths,
    qi_unset,
    records,
    tool_json,
    torch_check,
    tprof_known,
    visible_gpus,
    win_eval,
)

KNOWN_KEYS = ("kineto_clock_gap",)
PROFILES = {
    "chat": {"load": ["128", "64", "1024", "1024"], "round_s": "90", "maxlen": "4096", "window_s": "60"},
    "long": {"load": ["32", "16", "8192,32768", "512"], "round_s": "120", "maxlen": "34816", "window_s": "90"},
}
CHECKS = (("kernel", 5.0), ("kernel_inline", 5.0), ("before", 1.0), ("inside", 1000.0), ("after", 1.0))


def judge_itl(rounds: dict[str, str], ev: dict) -> tuple[list[str], list[str], list[str]]:
    """(over, band, invalid) of the ITL checks; 'after' is reported only."""
    over, band, invalid = [], [], []
    for nm, lim in CHECKS:
        line = rounds.get(nm)
        if not line:
            continue
        r = win_eval(
            lim, field(rounds["none1"], "itl_p50_ms"), field(rounds["none2"], "itl_p50_ms"), field(line, "itl_p50_ms")
        )
        ev[f"{nm}_itl_overhead_pct"] = r["pct"]
        if nm == "kernel":
            ev["itl_spread_pct"] = r["spread"]
        if nm == "after":
            if r["state"] == "over" and not r.get("invalid"):
                ev["documented"] = (
                    "ITL after the engine-profiler window over 1% (vLLM's engine profiler is developer-only)"
                )
            continue
        if r.get("invalid"):
            invalid.append(nm)
        elif r["state"] == "band":
            band.append(nm)
        elif r["state"] == "over":
            over.append(f"{nm}_itl_{r['pct']}pct")
    return over, band, invalid


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - three server sessions and their checks
    bad = torch_check(ctx, "import vllm, aiohttp", "vllm or aiohttp")
    if bad:
        return bad
    profile = ctx.case.args[0]
    prof = PROFILES[profile]
    busy = busy_pids(ctx, 30)
    if busy:
        return Verdict(INFRA_ERROR, reason=f"other processes on the GPUs of the test: {busy}")
    model = os.environ.get("ROCM_TEST_PROFILER_VLLM_TP_MODEL", "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8")
    gpus = visible_gpus(ctx)
    hw = ctx.hw()
    m = tool_json(
        ctx,
        "vllm_model.py",
        model,
        "8",
        "0.85",
        str(len(gpus)),
        str(hw.get("mem_gb") or 0),
        os.environ.get("ROCM_TEST_PROFILER_TP", ""),
        os.environ.get("ROCM_TEST_PROFILER_HF_HUB", ""),
    )
    if not m.get("cached"):
        return Verdict(UNSUPPORTED, reason=f"model not cached: {model}")
    tp = m.get("tp")
    if not tp:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: {m.get('info')}")
    qi = qi_env(ctx)
    port = os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT", "18200")
    env = {"HF_HUB_OFFLINE": "1", "TMPDIR": ctx.path("tmp"), **({"HF_HUB_CACHE": m["hub"]} if m.get("hub") else {})}
    ctx.sh(f"mkdir -p {ctx.path('tmp')}")
    vllm = os.path.join(os.path.dirname(ctx.torch_python), "vllm")
    if not ctx.sh(f"test -x {vllm}").ok:
        vllm = "vllm"
    serve = [
        vllm,
        "serve",
        model,
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        prof["maxlen"],
        "--enable-chunked-prefill",
        "--port",
        port,
    ]
    load = [ctx.torch_python, drivers(ctx, "vllm_stream_load.py"), model, port, *prof["load"]]
    warm = {"tag": "warmup", "run": load, "timeout": 3600}

    def rnd(tag: str, seconds: str | None = None) -> dict:
        return {"tag": tag, "run": [*load, seconds or prof["round_s"]], "timeout": 3600}

    def session(tag: str, prefix: list[str], extra: list[str], steps: list[dict], unset=(), start_s=1800) -> dict:
        spec = {
            "servers": [
                {
                    "argv": [*prefix, *serve, *extra],
                    "env": env,
                    "unset": list(unset),
                    "log": ctx.path(f"{tag}_server.log"),
                    "port": int(port),
                }
            ],
            "start_timeout": start_s,
            "steps": steps,
            "stop_timeout": 300,
        }
        r = ctx.run(
            [ctx.torch_python, drivers(ctx, "vllm_session.py"), "--spec", json.dumps(spec)],
            cwd=ctx.work,
            timeout=start_s + 4 * 3600 + 600,
            env=env,
            unset=unset,
            label=tag,
        )
        res = {"started": False, "steps": {}}
        for line in reversed(r.output.splitlines()):
            if line.startswith("{"):
                with contextlib.suppress(ValueError):
                    res = json.loads(line)
                break
        if not res.get("started"):
            tails = log_tails(ctx, ctx.path(f"{tag}_server.log"), 60)
            ctx.log(f"{tag} server log:\n{tails}")
            ev.setdefault("server_log_tails", {})[tag] = tails
        return res

    ev: dict = {"profile": profile, "tp": tp, "model": model.split("/")[-1], "queue_interposition_env": qi}
    fails: list[str] = []
    rounds: dict[str, str] = {}

    def take(res: dict, tags: list[str]) -> None:
        for t in tags:
            line = res.get("steps", {}).get(t, {}).get("load", "")
            rounds[t] = line
            ctx.log(f"{t}: {line}")
            if field(line, "errors") != "0":
                fails.append(f"{t}_errors={field(line, 'errors')}")

    s = session("none", [], [], [warm, rnd("none1"), rnd("none2")])
    if not s.get("started"):
        return Verdict(INFRA_ERROR, reason="the unprofiled server did not start (see none_server.log)", evidence=ev)
    take(s, ["none1", "none2"])
    t1, t2 = (float(field(rounds[x], "out_tok_per_s") or 0) for x in ("none1", "none2"))
    b = (t1 + t2) / 2
    ev.update(
        none_tok_per_s=b,
        tok_spread_pct=round(100 * abs(t1 - t2) / b, 2) if b else None,
        none_ttft_p99_ms=field(rounds["none2"], "ttft_p99_ms"),
        none_itl_p50_ms=field(rounds["none2"], "itl_p50_ms"),
    )
    for q in qi_paths(qi):
        km = qi_mode("kernel", q)
        kt = ctx.path(f"kt_{km}")
        pre = [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{kt}/%pid%", "-o", "run", "--"]
        s = session(km, pre, [], [warm, rnd(km)], unset=qi_unset(q), start_s=2400)
        if not s.get("started"):
            fails.append(f"{km}_server_did_not_start")
            ctx.rm(kt)
            continue
        take(s, [km])
        kp = sum(1 for v in records(ctx, "by_pid", kt).values() if sum(v.values()) > 0)
        ev.update(
            {
                f"queue_path_{km}": qi_label(q, qi),
                f"{km}_tok_per_s": field(rounds[km], "out_tok_per_s"),
                f"{km}_itl_p50_ms": field(rounds[km], "itl_p50_ms"),
                f"{km}_processes_with_records": kp,
                f"{km}_trace_bytes": du_bytes(ctx, kt),
            }
        )
        if kp < tp:
            fails.append(f"{km}_records_from_{kp}_of_{tp}_workers")
        ctx.rm(kt)
    tpd = ctx.path("tp")
    ctx.sh(f"mkdir -p {tpd}")
    cfg = json.dumps({"profiler": "torch", "torch_profiler_dir": tpd, "torch_profiler_with_stack": False})
    url = f"http://127.0.0.1:{port}"
    steps = [
        warm,
        rnd("before"),
        {"tag": "start_profile", "post": f"{url}/start_profile"},
        rnd("inside", prof["window_s"]),
        {"tag": "stop_profile", "post": f"{url}/stop_profile"},
        rnd("after"),
    ]
    s = session("tprof", [], ["--profiler-config", cfg], steps)
    unread = ""
    if s.get("started"):
        take(s, ["before", "inside", "after"])
        sp = s.get("steps", {}).get("stop_profile", {})
        tr = records(ctx, "torch_traces", tpd)
        ev.update(
            before_tok_per_s=field(rounds["before"], "out_tok_per_s"),
            inside_tok_per_s=field(rounds["inside"], "out_tok_per_s"),
            after_tok_per_s=field(rounds["after"], "out_tok_per_s"),
            inside_ttft_p99_ms=field(rounds["inside"], "ttft_p99_ms"),
            inside_itl_p50_ms=field(rounds["inside"], "itl_p50_ms"),
            stop_profile_http=sp.get("http"),
            stop_profile_s=sp.get("seconds"),
            torch_trace_files_with_kernels=tr.get("files_with_kernels"),
            torch_trace_kernels=tr.get("kernels"),
            torch_trace_bytes=tr.get("bytes"),
        )
        if not (tr.get("files_with_kernels") or 0) >= tp:
            if (tr.get("unreadable") or 0) > 0:
                fk = tr.get("files_with_kernels")
                unread = f"torch_traces_with_kernels_{fk}_of_{tp}_with_{tr['unreadable']}_unreadable"
            else:
                fails.append(f"torch_traces_with_kernels_{tr.get('files_with_kernels')}_of_{tp}")
    else:
        fails.append("tprof_server_did_not_start")
    ctx.rm(tpd)
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if fails:
        return Verdict(
            FAIL, findings=[Finding("", "failed", f, tprof_known(f, gap)) for f in fails], evidence=ev, metrics=metrics
        )
    over, band, invalid = judge_itl(rounds, ev)
    metrics.update(
        {k: float(v) for k, v in ev.items() if k.endswith("_itl_overhead_pct") and isinstance(v, (int, float))}
    )
    if over:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in over], evidence=ev, metrics=metrics)
    for items, why in (
        ([unread] if unread else [], "not judged"),
        (invalid, "not judged, missing or invalid ITL"),
        (band, "within the unprofiled spread"),
    ):
        if items:
            return Verdict(INCONCLUSIVE, reason=f"{why}: {','.join(items)}", evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics)
