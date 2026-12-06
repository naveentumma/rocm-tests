# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM offline serving throughput with HIP graphs on and off under kernel trace (drivers/vllm_serve.py).

Small model on one GPU (ROCM_TEST_PROFILER_VLLM_MODEL), generated tokens per second. Per graph mode (graphs, eager),
ROCM_TEST_PROFILER_REPEATS rounds (default 3) of an unprofiled run and a ``rocprofv3 --kernel-trace`` run (per-process
output) on each queue path: the environment's, and the inline path too when the environment turns it off
(ROCPROFILER_QUEUE_INTERPOSITION=0); each number names its path. Each run is limited to 1,200 s, has its own process
group (killed with whatever is left when it ends) and starts only when no other process holds memory or queues on the
GPU under test (else INFRA_ERROR). Medians are the lower middle value.
Oracle: throughput under kernel trace at least unprofiled / 1.05 (5% limit) in both graph modes on every path;
INCONCLUSIVE when every graph mode below the limit has unprofiled runs that spread by more than 5%. A profiled mode
whose runs wrote no kernel records measured an untraced program: not judged on throughput, and the case fails.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._case_vllm_prefill import vllm_env
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    first_line,
    med,
    nums,
    qi_env,
    qi_label,
    qi_mode,
    qi_paths,
    qi_unset,
    records,
    torch_check,
)

LIMIT = 5
GRAPHS = ("graphs", "eager")


def spread_int(values) -> int | None:
    """100 * (max / min - 1) rounded to an integer (None without a positive minimum)."""
    v = nums(values)
    if not v or min(v) <= 0:
        return None
    return int(f"{100 * (max(v) / min(v) - 1):.0f}")


def judge(per_g: dict[str, dict], ev: dict) -> Verdict:
    """per_g[g] = {"none": [...], "prof": {mode: [...]}, "nk": {mode: [...]}}."""
    bad, noisy, untraced, metrics = [], [], [], {}
    for g in GRAPHS:
        d = per_g[g]
        prof = dict(d["prof"])
        for k, ks in d["nk"].items():
            ev[f"{g}_{k}_kernel_records"] = ks
            if 0 in ks:
                untraced.append(f"{g}_{k}")
                prof.pop(k, None)
        a = med(d["none"])
        spread = spread_int(d["none"])
        ev[f"{g}_none"], ev[f"{g}_none_spread_pct"] = a, spread
        for k, vals in prof.items():
            b = med(vals)
            ev[f"{g}_{k}"] = b
            if a and b is not None:
                metrics[f"{g}_{k}_loss_pct"] = round(100 * (1 - b / a), 2)
            if a is None or b is None or not b >= a / (1 + LIMIT / 100):
                bad.append(f"{g}_{k}")
        if spread is not None and spread > LIMIT:
            noisy.append(g)
    if untraced:
        ev["no_kernel_records_under_kernel_trace"] = untraced
    if not bad and not untraced:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    findings = [
        Finding(x, "no_kernel_records_under_kernel_trace", "profiled runs wrote no kernel records") for x in untraced
    ]
    solid = [x for x in bad if x.split("_")[0] not in noisy]
    if bad and noisy and not solid and not untraced:
        return Verdict(
            INCONCLUSIVE,
            reason=f"below the limit: {','.join(bad)}; unprofiled runs spread over {LIMIT}% in {','.join(noisy)}",
            evidence=ev,
            metrics=metrics,
        )
    findings += [
        Finding(x, "throughput_below_limit", f"{ev.get(x)} tokens/s vs {ev.get(x.split('_')[0] + '_none')}")
        for x in bad
    ]
    if noisy:
        ev["noisy_unprofiled"] = noisy
    return Verdict(FAIL, findings=findings, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import vllm", "vllm")
    if bad:
        return bad
    qi = qi_env(ctx)
    script = drivers(ctx, "vllm_serve.py")
    env = vllm_env()
    n = repeats(3)
    ev: dict = {"queue_interposition_env": qi, "queue_path_kernel": qi_label("image", qi), "limit_pct": LIMIT}
    paths = qi_paths(qi)
    if "inline" in paths:
        ev["queue_path_kernel_inline"] = "inline"
    per_g: dict[str, dict] = {}

    def one(tag: str, g: str, pre: list[str], unset: tuple[str, ...]) -> str:
        busy = busy_pids(ctx, 60)
        if busy:
            raise RuntimeError(f"other processes on the GPU under test: {busy}")
        rr = ctx.run([*pre, ctx.torch_python, script, g], cwd=ctx.work, timeout=1200, env=env, unset=unset, label=tag)
        return field(first_line(rr.output, "SERVE "), "tokens_per_s")

    try:
        for g in GRAPHS:
            d: dict = {"none": [], "prof": {}, "nk": {}}
            out = ctx.path(f"t_{g}")
            for r in range(1, n + 1):
                d["none"].append(one(f"none_{g}_{r}", g, [], ()))
                for q in paths:
                    k = qi_mode("kernel", q)
                    pre = [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "--"]
                    d["prof"].setdefault(k, []).append(one(f"{k}_{g}_{r}", g, pre, qi_unset(q)))
                    d["nk"].setdefault(k, []).append(int(records(ctx, "trace_kernels", out).get("kernels", 0)))
                    ctx.rm(out)
            ctx.log(f"mode={g} tokens_per_s none={d['none']} " + " ".join(f"{k}={v}" for k, v in d["prof"].items()))
            per_g[g] = d
    except RuntimeError as e:
        return Verdict(INFRA_ERROR, reason=str(e), evidence=ev)
    return judge(per_g, ev)
