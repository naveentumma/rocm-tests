# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Real Hugging Face models under the profiler (drivers/hf_bench.py).

A BERT sequence-classification fine-tune (ROCM_TEST_PROFILER_HF_BERT, default bert-base-uncased) and a Llama-class
causal-LM fine-tune (ROCM_TEST_PROFILER_HF_LLAMA, default TinyLlama-1.1B, bf16) on synthetic tokens. Per model,
ROCM_TEST_PROFILER_REPEATS rounds (default 3) of an unprofiled, a ``--kernel-trace`` and a ``--sys-trace`` run (default
output), in that order, each limited to 1,200 s; medians (lower middle) of samples per second are compared.
Oracle: every run finishes with finite losses; kernel trace within 5% and system trace within 15% of unprofiled.
Needs PyTorch with transformers and the checkpoints in the Hugging Face cache (ROCM_TEST_PROFILER_HF_HUB sets
HF_HUB_CACHE for every run) or reachable; a checkpoint that cannot be loaded skips the case.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.verdict import FAIL, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import drivers, field, first_line, med, pct_fewer, torch_check

MODELS = ("bert", "llama")
MODES = ("none", "kernel", "sys")
LIMITS = {"kernel": 5.0, "sys": 15.0}
CHECKPOINT_MISSING = re.compile(r"OSError|HTTPError|not a valid model|couldn.t connect")


def model_env() -> dict[str, str]:
    env = {}
    for src, dst in (
        ("ROCM_TEST_PROFILER_HF_BERT", "PROFILER_TEST_HF_BERT"),
        ("ROCM_TEST_PROFILER_HF_LLAMA", "PROFILER_TEST_HF_LLAMA"),
        ("ROCM_TEST_PROFILER_HF_HUB", "HF_HUB_CACHE"),
    ):
        if os.environ.get(src):
            env[dst] = os.environ[src]
    return env


def judge_model(m: str, v: dict[str, list]) -> tuple[dict, list[str]]:
    b, k, s = med(v["none"]), med(v["kernel"]), med(v["sys"])
    pk = pct_fewer(b or 0.0, k) if k else -1.0
    ps = pct_fewer(b or 0.0, s) if s else -1.0
    ev = {f"{m}_samples_per_s": b, f"{m}_kernel_overhead_pct": pk, f"{m}_sys_overhead_pct": ps}
    bad = []
    if k is not None and pk > LIMITS["kernel"]:
        bad.append(f"{m}_kernel_overhead_{pk}pct")
    if s is not None and ps > LIMITS["sys"]:
        bad.append(f"{m}_sys_overhead_{ps}pct")
    return ev, bad


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import transformers", "transformers")
    if bad:
        return bad
    script = drivers(ctx, "hf_bench.py")
    n = repeats(3)
    env = model_env()
    out = ctx.path("t")
    ev, fails = {}, []
    for m in MODELS:
        v: dict[str, list] = {x: [] for x in MODES}
        for r in range(1, n + 1):
            for mode in MODES:
                pre = [] if mode == "none" else [ctx.rocprofv3, f"--{mode}-trace", "-d", out, "-o", "run", "--"]
                ctx.rm(out)
                rr = ctx.run(
                    [*pre, ctx.torch_python, script, m], cwd=ctx.work, timeout=1200, env=env, label=f"{m}_{mode}_{r}"
                )
                line = first_line(rr.output, "HF ")
                if not line and CHECKPOINT_MISSING.search(rr.output):
                    return Verdict(
                        UNSUPPORTED, reason=f"checkpoint not available for {m} (Hugging Face cache or network)"
                    )
                if rr.rc != 0 or not line or field(line, "loss_finite") != "True":
                    fails.append(f"{m}_{mode}_run{r}:rc={rr.rc},loss_finite={field(line, 'loss_finite')}")
                else:
                    v[mode].append(field(line, "samples_per_s"))
        ctx.rm(out)
        ctx.log(f"{m} samples_per_s " + " ".join(f"{x}={v[x]}" for x in MODES))
        e, b = judge_model(m, v)
        ev.update(e)
        fails += b
    metrics = {k: float(x) for k, x in ev.items() if isinstance(x, (int, float))}
    if fails:
        return Verdict(FAIL, findings=[Finding("", f, f) for f in fails], evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics)
