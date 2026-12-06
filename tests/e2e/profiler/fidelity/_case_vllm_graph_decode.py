# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decode through large GPU graphs: vLLM serving a 70B FP8 model with tensor parallel 8 (or what fits the node).

80 layers, so each decode-step graph has on the order of 1,000 kernel nodes. Batches of 64 and 256 requests that start
together, 128 input tokens, 64 and 192 output tokens. Rounds run against an unprofiled server (twice), then against a
server under a rocprofv3 --kernel-trace prefix (CSV, one directory per process). Each worker's kernels are counted
inside each round's time window (client CLOCK_BOOTTIME stamps, the SDK's clock); the extra kernels of the 192-token
round over the 64-token round, divided by the 128 extra decode steps, give the kernels per decode step. The profiled
server runs with the environment's queue path and, when the environment turns the inline path off
(ROCPROFILER_QUEUE_INTERPOSITION=0), once more on the inline path (evidence keys inline_*).
Oracle: no request errors; every profiled server starts; kernel records from at least TP workers; per batch size every
worker records the same kernels per decode step (within 1% of the median worker: tensor-parallel ranks replay the same
graphs). Inter-token latency overhead over 5% (the kernel-trace limit) is a failure, within 5% plus the unprofiled
spread INCONCLUSIVE. Model ROCM_TEST_PROFILER_VLLM_MODEL (default RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8), found
offline in ROCM_TEST_PROFILER_HF_HUB or the default Hugging Face cache; port ROCM_TEST_PROFILER_VLLM_PORT (18300);
ROCM_TEST_PROFILER_VLLM_TP forces the tensor-parallel size.
"""

from __future__ import annotations

import json
import os

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS, wait_idle

MODEL = "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8"
QI = "ROCPROFILER_QUEUE_INTERPOSITION"
LIMIT_PCT = 5.0


def qi_paths(qi_env: str | None) -> list[str]:
    off = (qi_env or "").lower() in ("0", "false", "off", "no")
    return ["image", "inline"] if off else ["image"]


def errors(rounds: dict, mode: str) -> list[str]:
    bad = []
    for b, n, line in rounds.get(mode, []):
        e = next((x.split("=", 1)[1] for x in (line or "").split() if x.startswith("errors=")), "")
        if e != "0":
            bad.append(f"{mode}_B{b}_N{n}_errors={e or 'no_result'}")
    return bad


def judge_paths(res: dict[str, dict], tp: int) -> list[str]:
    """res: {mode: analysis with its key prefix} -> failures of the record checks."""
    bad = []
    for km, r in res.items():
        px = "inline_" if km.endswith("_inline") else ""
        w = int(r.get(f"{px}workers_with_kernels", 0))
        if w < tp:
            bad.append(f"{km}_records_from_{w}_of_{tp}_workers")
        if float(r.get(f"{px}worst_worker_dev_pct", 100.0)) > 1:
            bad.append(f"{km}_workers_disagree_on_kernels_per_step")
    return bad


def judge_itl(res: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(over the limit, within the unprofiled spread) per profiled path and batch size."""
    over, band = [], []
    for km, r in res.items():
        px = "inline_" if km.endswith("_inline") else ""
        for b in (64, 256):
            o, s = float(r[f"{px}B{b}_itl_overhead_pct"]), float(r[f"B{b}_spread_pct"])
            if o <= LIMIT_PCT:
                continue
            (band if o <= LIMIT_PCT + s else over).append(f"{km}_B{b}" + ("" if o <= LIMIT_PCT + s else f"_itl_{o}pct"))
    return over, band


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's steps in order
    v = torch_preconditions(ctx)
    if v:
        return v
    py = ctx.torch_python
    if ctx.run([py, "-c", "import vllm, aiohttp"], cwd=ctx.work, timeout=600, no_core=False, label="probe").rc != 0:
        return Verdict(UNSUPPORTED, reason="vllm or aiohttp not importable in the PyTorch environment")
    others, _state = wait_idle(ctx, 30)
    if others:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {others})")
    driver = ctx.staged_path(DRIVERS, "vllm_decode_driver.py")
    model = os.environ.get("ROCM_TEST_PROFILER_VLLM_MODEL") or MODEL
    hub = os.environ.get("ROCM_TEST_PROFILER_HF_HUB", "")
    port = os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT") or "18300"

    def call(args: list[str], timeout: float, label: str) -> dict:
        return ctx.node.call("exec", ["--", py, driver, *args], timeout=timeout, label=label, cwd=ctx.work)[1]

    c = call(["cached", "--model", model, *(["--hub", hub] if hub else [])], 600, "cached")
    if not c.get("cached"):
        return Verdict(UNSUPPORTED, reason=f"model not cached: {model}")
    hubarg = ["--hub", c["hub"]] if c.get("hub") else []
    hw = ctx.hw()
    t = call(
        [
            "pick-tp",
            "--model",
            model,
            "--max",
            "8",
            "--ngpu",
            str(hw.get("gpu_count") or 0),
            "--mem-gb",
            str(hw.get("mem_gb") or 0),
            *hubarg,
        ],
        600,
        "pick_tp",
    )
    if not t.get("tp"):
        return Verdict(
            UNSUPPORTED,
            reason=f"hardware tier too small ({t.get('why')}) gfx={hw.get('gfx')} "
            f"gpus={hw.get('gpu_count')} mem_gb_per_gpu={hw.get('mem_gb')}",
        )
    tp = int(t["tp"])
    ctx.log(f"tensor parallel {tp} ({t.get('info')})")
    serve = [
        model,
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "256",
    ]
    qi_env = (ctx.facts().get("profiler_env") or {}).get(QI)
    ev: dict = {"tp": tp, "model": model.rsplit("/", 1)[-1], "queue_interposition_env": qi_env or "unset"}

    def serve_rounds(tag: str, rounds: str, prefix: list[str], wait_s: int) -> dict:
        return call(
            [
                "serve",
                "--tag",
                tag,
                "--port",
                port,
                "--out",
                ctx.work,
                "--model",
                model,
                "--rounds",
                rounds,
                "--prefix",
                json.dumps(prefix),
                "--wait-s",
                str(wait_s),
                *hubarg,
                "--",
                *serve,
            ],
            wait_s + 7200,
            tag,
        )

    base = serve_rounds("none", "none,none2", [], 1800)
    if not base.get("up"):
        return Verdict(INFRA_ERROR, reason="the unprofiled server did not start", evidence=ev)
    rounds = dict(base["rounds"])
    bad = errors(rounds, "none") + errors(rounds, "none2")
    ev["graph_capture_logs"] = base.get("graph_capture_logs")
    res: dict[str, dict] = {}
    for q in qi_paths(qi_env):
        km = "kernel_inline" if q == "inline" else "kernel"
        d = ctx.path(f"kt_{km}")
        prefix = (["env", "-u", QI] if q == "inline" else []) + [
            ctx.rocprofv3,
            "--kernel-trace",
            "-f",
            "csv",
            "-d",
            f"{d}/%pid%",
            "-o",
            "run",
            "--",
        ]
        r = serve_rounds(km, km, prefix, 2400)
        if not r.get("up"):
            bad.append(f"{km}_server_did_not_start")
            ctx.rm(d)
            continue
        rounds.update(r["rounds"])
        bad += errors(rounds, km)
        rf = ctx.path(f"{km}_rounds.json")
        ctx.sh(f"printf %s {join([json.dumps(rounds)])} > {join([rf])}")
        res[km] = call(
            [
                "analyze",
                "--out",
                ctx.work,
                "--tp",
                str(tp),
                "--mode",
                km,
                "--prefix",
                "inline_" if q == "inline" else "",
                "--rounds-file",
                rf,
            ],
            1800,
            f"analyze_{km}",
        )
        legacy = q == "image" and len(qi_paths(qi_env)) == 2
        ev[f"queue_path_{km}"] = f"legacy({QI}={qi_env})" if legacy else "inline"
        ev.update(res[km])
        ctx.log(f"{km}: {res[km]}")
        ctx.rm(d)
    bad += judge_paths(res, tp)
    if bad:
        return Verdict.from_findings([Finding("", "graph_decode", b) for b in bad], evidence=ev)
    over, band = judge_itl(res)
    if over:
        return Verdict.from_findings([Finding("", "itl_overhead_over_limit", o) for o in over], evidence=ev)
    if band:
        return Verdict(INCONCLUSIVE, reason=f"ITL overhead within the unprofiled spread: {','.join(band)}", evidence=ev)
    return Verdict.from_findings([], evidence=ev)
