# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Independent single-GPU vLLM replicas, one per GPU (up to 8), behind a client-side round-robin router with a
coding-trace-like load (short outputs, drivers/vllm_replica_load.py).

Model ROCM_TEST_PROFILER_VLLM_REPLICA_MODEL (default Qwen/Qwen2-7B-Instruct, the 7-8B class), 480 requests at
concurrency 64 (ROCM_TEST_PROFILER_REQUESTS, ROCM_TEST_PROFILER_CONCURRENCY) after 64 warm-up requests. Sessions
(drivers/vllm_session.py; up to 900 s for every replica to answer /health; SIGINT then SIGKILL after 120 s): unprofiled
replicas; replicas each under its own rocprofv3 --kernel-trace (CSV, one trace directory per process) on the
environment's queue path and, when the environment turns the inline path off (ROCPROFILER_QUEUE_INTERPOSITION=0), on the
inline path too. Every GPU of the test must be idle before each start.
Oracle: no request errors; one trace with kernel records per replica; throughput under kernel trace within 5% of
unprofiled. Overall and per-replica p99 latency are reported. Needs vllm and aiohttp and at least 2 GPUs.
"""

from __future__ import annotations

import json
import os

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    log_tails,
    num,
    qi_env,
    qi_label,
    qi_mode,
    qi_paths,
    qi_unset,
    records,
    round2,
    torch_check,
    visible_gpus,
)

LIMIT = 5.0


def overhead(rb: str, rk: str) -> float:
    b, k = num(rb) or 0.0, num(rk) or 0.0
    return round2(100 * (b / k - 1)) if k > 0 else -1.0


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - one session per mode and its checks
    bad = torch_check(ctx, "import vllm, aiohttp", "vllm or aiohttp")
    if bad:
        return bad
    model = os.environ.get("ROCM_TEST_PROFILER_VLLM_REPLICA_MODEL", "Qwen/Qwen2-7B-Instruct")
    gpus = visible_gpus(ctx)[:8]
    n = len(gpus)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    port = int(os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT", "18100"))
    nreq = os.environ.get("ROCM_TEST_PROFILER_REQUESTS", "480")
    conc = os.environ.get("ROCM_TEST_PROFILER_CONCURRENCY", "64")
    qi = qi_env(ctx)
    vllm = os.path.join(os.path.dirname(ctx.torch_python), "vllm")
    if not ctx.sh(f"test -x {vllm}").ok:
        vllm = "vllm"
    load = [ctx.torch_python, drivers(ctx, "vllm_replica_load.py"), model, str(port), str(n)]
    ev: dict = {
        "replicas": n,
        "model": model.replace("/", "_"),
        "requests": nreq,
        "concurrency": conc,
        "queue_interposition_env": qi,
        "queue_path_kernel": qi_label("image", qi),
    }
    if "inline" in qi_paths(qi):
        ev["queue_path_kernel_inline"] = "inline"
    modes = [("none", None)] + [(qi_mode("kernel", q), q) for q in qi_paths(qi)]
    lines: dict[str, str] = {}
    fails: list[str] = []
    t = ctx.path("t")
    for mode, q in modes:
        ctx.rm(t)
        busy = busy_pids(ctx, 60, gpus)
        if busy:
            return Verdict(INFRA_ERROR, reason=f"other processes on the GPUs of the test: {busy}", evidence=ev)
        servers = []
        for i, g in enumerate(gpus):
            pre = []
            if q is not None:
                pre = [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{t}/r{g}/%pid%", "-o", "run", "--"]
            servers.append(
                {
                    "argv": [
                        *pre,
                        vllm,
                        "serve",
                        model,
                        "--port",
                        str(port + i),
                        "--gpu-memory-utilization",
                        "0.6",
                        "--max-model-len",
                        "4096",
                    ],
                    "env": {"ROCR_VISIBLE_DEVICES": g},
                    "unset": list(qi_unset(q or "")),
                    "log": ctx.path(f"{mode}_server{g}.log"),
                    "port": port + i,
                }
            )
        steps = [
            {"tag": "warmup", "run": [*load, "64", "16"], "timeout": 3600},
            {"tag": "load", "run": [*load, nreq, conc], "timeout": 3600},
        ]
        spec = {"servers": servers, "start_timeout": 900, "steps": steps, "stop_timeout": 120}
        rr = ctx.run(
            [ctx.torch_python, drivers(ctx, "vllm_session.py"), "--spec", json.dumps(spec)],
            cwd=ctx.work,
            timeout=900 + 2 * 3600 + 600,
            label=mode,
        )
        res = next((json.loads(x) for x in reversed(rr.output.splitlines()) if x.startswith("{")), {})
        if not res.get("started"):
            tails = log_tails(ctx, ctx.path(f"{mode}_server*.log"))
            ctx.log(f"{mode} server logs:\n{tails}")
            ev["server_log_tails"] = tails
            return Verdict(INFRA_ERROR, reason=f"{mode} replicas did not start (see {mode}_server*.log)", evidence=ev)
        line = res.get("steps", {}).get("load", {}).get("load", "")
        lines[mode] = line
        ctx.log(f"{mode}: {line}")
        ev.update(
            {
                f"{mode}_req_per_s": field(line, "req_per_s"),
                f"{mode}_p99_ms": field(line, "p99_ms"),
                f"{mode}_errors": field(line, "errors"),
            }
        )
        if field(line, "errors") != "0":
            fails.append(f"{mode}_errors={field(line, 'errors')}")
        if q is not None:
            missing = 0
            for g in gpus:
                k = sum(sum(v.values()) for v in records(ctx, "by_pid", f"{t}/r{g}").values())
                missing += int(k <= 0)
            ev[f"{mode}_replicas_without_kernel_records"] = missing
            if missing:
                fails.append(f"{mode}_replicas_without_traces={missing}")
    ctx.rm(t)
    rb = field(lines.get("none"), "req_per_s")
    ev["none_replica_p99_ms"] = field(lines.get("none"), "replica_p99_ms")
    metrics: dict[str, float] = {}
    for mode, _ in modes[1:]:
        pct = overhead(rb, field(lines.get(mode), "req_per_s"))
        ev[f"{mode}_throughput_overhead_pct"] = pct
        ev[f"{mode}_replica_p99_ms"] = field(lines.get(mode), "replica_p99_ms")
        metrics[f"{mode}_throughput_overhead_pct"] = pct
        if pct > LIMIT:
            fails.append(f"{mode}_throughput_overhead_{pct}pct")
    return Verdict(
        FAIL if fails else PASS, findings=[Finding("", "failed", f) for f in fails], evidence=ev, metrics=metrics
    )
