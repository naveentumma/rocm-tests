# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LLM pre-training with FSDP2 on every GPU (up to 8) under the profiler and in profiling windows (drivers/llm_fsdp.py).

Model ROCM_TEST_PROFILER_FSDP_MODEL (default Qwen/Qwen2-7B; weights initialised from its config, synthetic tokens),
bf16, sequence 8,192, global batch 16 (ROCM_TEST_PROFILER_FSDP_PER_GPU sets the per-GPU batch), activation
checkpointing, ROCM_TEST_PROFILER_STEPS steps (default 30), with torch.compile off and on. Jobs per compile setting,
in order, each limited to 2,400 s: unprofiled; rocprofv3 --kernel-trace wrapping every rank; a torch.profiler schedule
window in the script (steps 7-11); a ROCTx window with rocprofv3 --kernel-trace --selected-regions (the same steps); a
second unprofiled job last (the spread).
Oracle: every job exits 0 with a finite loss; the kernel-trace job and the ROCTx window hold kernel records; median
step time under kernel trace within 5% of the unprofiled jobs; inside each window (median of steps 7-11 against the
same steps unprofiled) ROCTx window 5% and torch.profiler window 15%; before the window (rocprofv3 loaded but paused)
at most 1%; from step 15 on (3 or more after the window) at most 1% (no residual slowdown); INCONCLUSIVE when an excess
is within the two unprofiled jobs' spread or a time is missing. Needs 2 GPUs and 100 GB of device memory over them.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    hf_env,
    ranks,
    records,
    torch_check,
    torchrun,
    win_eval,
)

MODES = ("none", "kernel", "tprof", "roctx", "none2")
# check name, result key, limit (percent); the mode is the name up to its last '_' ("kernel" is its own mode)
CHECKS = (
    ("kernel", "step_ms_median", 5),
    ("tprof", "win_ms", 15),
    ("tprof_before", "pre_ms", 1),
    ("tprof_after", "post_ms", 1),
    ("roctx", "win_ms", 5),
    ("roctx_before", "pre_ms", 1),
    ("roctx_after", "post_ms", 1),
)
MEM_GB_NEEDED = 100


def check_mode(name: str) -> str:
    return name.rsplit("_", 1)[0] if "_" in name else name


def window_checks(tag: str, lines: dict[str, str], ev: dict, out: dict[str, list]) -> None:
    """Apply CHECKS to one setting's result lines (tag: evidence prefix); fills out['over'|'band'|'invalid']."""
    for nm, key, lim in CHECKS:
        v = field(lines.get(check_mode(nm), ""), key)
        if not v:
            continue
        r = win_eval(lim, field(lines["none"], key), field(lines["none2"], key), v)
        ev[f"{tag}_{nm}_pct"] = r["pct"]
        if nm == "kernel":
            ev[f"{tag}_spread_pct"] = r["spread"]
        if r.get("invalid"):
            out["invalid"].append(f"{tag}_{nm}")
        elif r["state"] == "band":
            out["band"].append(f"{tag}_{nm}")
        elif r["state"] == "over":
            out["over"].append(f"{tag}_{nm}_{r['pct']}pct")


def conclude(bad: list[str], out: dict[str, list], ev: dict) -> Verdict:
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float)) and k.endswith("_pct")}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev, metrics=metrics)
    if out["over"]:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in out["over"]], evidence=ev, metrics=metrics)
    if out["invalid"]:
        return Verdict(
            INCONCLUSIVE,
            reason=f"not judged, missing or invalid times: {','.join(out['invalid'])}",
            evidence=ev,
            metrics=metrics,
        )
    if out["band"]:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(out['band'])}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the jobs and their per-job checks, as the oracle lists them
    bad = torch_check(
        ctx, "import transformers; from torch.distributed.fsdp import fully_shard", "transformers or FSDP2"
    )
    if bad:
        return bad
    model = os.environ.get("ROCM_TEST_PROFILER_FSDP_MODEL", "Qwen/Qwen2-7B")
    steps = os.environ.get("ROCM_TEST_PROFILER_STEPS", "30")
    n = ranks(ctx)
    hw = ctx.hw()
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: needs 2 GPUs, has {n}")
    if float(hw.get("mem_gb") or 0) * n < MEM_GB_NEEDED:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: needs {MEM_GB_NEEDED} GB on {n} GPUs")
    env = hf_env()
    if os.environ.get("ROCM_TEST_PROFILER_FSDP_PER_GPU"):
        env["PROFILER_TEST_FSDP_PER_GPU"] = os.environ["ROCM_TEST_PROFILER_FSDP_PER_GPU"]
    out_dir = ctx.path("t")
    ev: dict = {"world": n, "model": model.replace("/", "_"), "steps": steps}
    fails: list[str] = []
    res: dict[str, list] = {"over": [], "band": [], "invalid": []}
    for c in ("0", "1"):
        lines: dict[str, str] = {}
        for mode in MODES:
            pre, w = [], "none"
            if mode == "kernel":
                pre = [ctx.rocprofv3, "--kernel-trace", "-d", f"{out_dir}/%pid%", "-o", "run", "--"]
            elif mode == "tprof":
                w = "tprof"
            elif mode == "roctx":
                pre = [
                    ctx.rocprofv3,
                    "--kernel-trace",
                    "--selected-regions",
                    "-d",
                    f"{out_dir}/%pid%",
                    "-o",
                    "run",
                    "--",
                ]
                w = "roctx"
            ctx.rm(out_dir)
            cmd = torchrun(ctx, n, pre, [drivers(ctx, "llm_fsdp.py"), model, c, w, steps, "8192"], (29900, 90))
            rr = ctx.run(cmd, cwd=ctx.work, timeout=2400, env=env, label=f"c{c}_{mode}")
            line = first_line(rr.output, "LLM")
            kr = None
            if pre:
                kr = sum(v.get("kernel", 0) for v in records(ctx, "counts", out_dir).values())
            ctx.log(f"compile={c} {mode}: rc={rr.rc} {line[4:]} kernel_records={kr}")
            ctx.rm(out_dir)
            if rr.rc != 0 or field(line, "finite") != "True":
                fails.append(f"c{c}_{mode}:rc={rr.rc}")
                continue
            if pre:
                ev[f"c{c}_{mode}_kernel_records"] = kr
                if not kr:
                    fails.append(f"c{c}_{mode}_no_kernel_records({kr})")
            lines[mode] = line
            if mode == "none":
                ev[f"c{c}_tokens_per_s_per_gpu"] = field(line, "tokens_per_s_per_gpu")
                ev[f"c{c}_step_ms_p99"] = field(line, "step_ms_p99")
        if "none" in lines and "none2" in lines:
            window_checks(f"c{c}", lines, ev, res)
    return conclude(fails, res, ev)
