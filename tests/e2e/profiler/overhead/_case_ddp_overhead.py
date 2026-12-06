# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DDP training on every GPU (up to 8) with the profiler on every rank (drivers/ddp_bench.py under torchrun).

Per-rank output with the rank taken from torchrun (``--mpi-world-rank-variable RANK --mpi-world-size-variable
WORLD_SIZE``, ``-d .../%rank%``); 40 steps of a small transformer. One job each: no profiler, rocprofv3 --kernel-trace,
rocprofv3 --sys-trace (each limited to 1,800 s). Measurement: the slowest rank's median step time.
Oracle: kernel trace within 5% and system trace within 15%; the loss is the same in all three jobs; every job exits 0.
The unprofiled job without a step time is INFRA_ERROR. Needs at least 2 GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    gpu_count_check,
    num,
    pct_slower,
    ranks,
    torch_check,
    torchrun,
)

RANK_VARS = ("--mpi-world-rank-variable", "RANK", "--mpi-world-size-variable", "WORLD_SIZE", "-o", "run")
LIMITS = {"kernel": 5.0, "sys": 15.0}


def judge(n: int, res: dict[str, dict]) -> Verdict:
    """res[mode] = {"rc": int, "step": str, "loss": str}."""
    s = {m: num(r["step"]) for m, r in res.items()}
    if s.get("none") is None:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled DDP job failed (rc {res['none']['rc']})")
    pk = pct_slower(s["none"], s.get("kernel") or 0.0, 1)
    ps = pct_slower(s["none"], s.get("sys") or 0.0, 1)
    loss = {m: r["loss"] for m, r in res.items()}
    same = loss["none"] == loss.get("kernel") and loss["none"] == loss.get("sys")
    ev = {"ranks": n, "step_ms": s["none"], "kernel_pct": pk, "sys_pct": ps, "loss_same": "yes" if same else "no"}
    bad = [Finding(m, "exit", f"rc={r['rc']}") for m, r in res.items() if r["rc"] != 0]
    if not (pk <= LIMITS["kernel"] and ps <= LIMITS["sys"]):
        bad.append(Finding("", "over_limit", f"kernel {pk}% (limit 5%), sys {ps}% (limit 15%)"))
    if not same:
        bad.append(Finding("", "loss_changed", str(loss)))
    metrics = {"step_ms": s["none"], "kernel_pct": pk, "sys_pct": ps}
    return Verdict(FAIL if bad else PASS, findings=bad, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    res: dict[str, dict] = {}
    for m in ("none", "kernel", "sys"):
        out = ctx.path(f"t_{m}")
        pre = [] if m == "none" else [ctx.rocprofv3, f"--{m}-trace", *RANK_VARS, "-d", f"{out}/%rank%", "--"]
        cmd = torchrun(ctx, n, pre, [drivers(ctx, "ddp_bench.py"), "--steps", "40"], (29500, 2000))
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, label=m)
        line = first_line(rr.output, "DDP")
        res[m] = {"rc": rr.rc, "step": field(line, "step_median_ms_max_rank"), "loss": field(line, "loss")}
        ctx.log(f"mode={m} rc={rr.rc} {line}")
        if m != "none":
            ctx.log(f"  per-rank trace directories: {ctx.sh(f'ls -d {out}/* 2>/dev/null | wc -l').stdout.strip()}")
        ctx.rm(out)
    return judge(n, res)
