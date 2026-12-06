# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM prefill of long prompts under kernel trace (drivers/vllm_prefill.py).

Time to first token for 8 distinct prompts of about 8K tokens (prefix cache off), without a profiler and under
``rocprofv3 --kernel-trace`` (per-process output), 2 runs each. Profiled runs use the environment's queue path and,
when the environment turns the inline path off (ROCPROFILER_QUEUE_INTERPOSITION=0, as some framework images set), also
the inline path (variable removed); each number names its path. Each run is limited to 1,200 s, runs in its own process
group (the engine core is killed with it) and starts only when no other process holds memory or queues on the GPU
under test (else INFRA_ERROR). Model: ROCM_TEST_PROFILER_VLLM_MODEL (default Qwen/Qwen2.5-0.5B-Instruct).
Oracle: within 5% on every path (medians, lower middle); a path whose runs wrote no kernel records is not judged on
time and fails. No unprofiled prefill time: INFRA_ERROR.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    first_line,
    hf_env,
    med,
    pct_slower,
    qi_env,
    qi_label,
    qi_mode,
    qi_paths,
    qi_unset,
    records,
    torch_check,
)

LIMIT = 5.0
RUNS = 2


def vllm_env() -> dict[str, str]:
    env = hf_env()
    if os.environ.get("ROCM_TEST_PROFILER_VLLM_MODEL"):
        env["PROFILER_TEST_VLLM_MODEL"] = os.environ["ROCM_TEST_PROFILER_VLLM_MODEL"]
    return env


def judge(times: dict[str, list], nk: dict[str, list], ev: dict) -> Verdict:
    a = med(times.get("none", []))
    if a is None:
        return Verdict(INFRA_ERROR, reason="no unprofiled prefill time (model missing?)", evidence=ev)
    ev.update(prefill_s=a, limit_pct=LIMIT)
    untraced = [m for m, ks in nk.items() if 0 in ks]
    findings, metrics = [], {"prefill_s": a}
    for m in nk:
        if m in untraced:
            continue
        b = med(times.get(m, []))
        pct = pct_slower(a, b, 1)
        ev[f"{m}_trace_s"], ev[f"{m}_pct"] = b, pct
        if pct is not None:
            metrics[f"{m}_pct"] = pct
        if pct is None or pct > LIMIT:
            findings.append(Finding(m, "overhead", f"{pct}% (limit {LIMIT}%)"))
    findings += [
        Finding(m, "no_kernel_records_under_kernel_trace", f"kernel records per run {nk[m]}") for m in untraced
    ]
    return Verdict.from_findings(findings, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import vllm", "vllm")
    if bad:
        return bad
    qi = qi_env(ctx)
    script = drivers(ctx, "vllm_prefill.py")
    env = vllm_env()
    ev: dict = {"queue_interposition_env": qi}
    times: dict[str, list] = {"none": []}
    nk: dict[str, list] = {}
    out = ctx.path("t")
    modes = [("none", None)] + [(qi_mode("kernel", q), q) for q in qi_paths(qi)]
    for m, q in modes:
        if q:
            ev[f"queue_path_{m}"] = qi_label(q, qi)
        for r in range(1, RUNS + 1):
            busy = busy_pids(ctx, 60)
            if busy:
                return Verdict(INFRA_ERROR, reason=f"other processes on the GPU under test: {busy}", evidence=ev)
            pre = [] if q is None else [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "--"]
            rr = ctx.run(
                [*pre, ctx.torch_python, script],
                cwd=ctx.work,
                timeout=1200,
                env=env,
                unset=qi_unset(q or ""),
                label=f"{m}_{r}",
            )
            times.setdefault(m, []).append(field(first_line(rr.output, "PREFILL "), "seconds"))
            if q is not None:
                nk.setdefault(m, []).append(int(records(ctx, "trace_kernels", out).get("kernels", 0)))
                ctx.rm(out)
        ctx.log(f"mode={m} seconds={times[m]} kernel_records={nk.get(m, '-')}")
        if m in nk:
            ev[f"{m}_kernel_records"] = nk[m]
    return judge(times, nk, ev)
