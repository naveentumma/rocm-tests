# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Distributed 2D FFT with MPI (hpc_fft_mpi, rocFFT): 8192 x 8192 complex grid, one slab per rank and GPU, transpose
through MPI_Alltoall staged in pinned host buffers, 40 transforms.

ROCM_TEST_PROFILER_MPI_RANKS ranks (default: every GPU of the test, at most 8); ranks are bound to their GPU's NUMA node
when the GPUs come in equal NUMA blocks in index order (unbound ranks cross sockets and make the transform time vary by
tens of percent). ROCM_TEST_PROFILER_REPEATS rounds (default 5) of an unprofiled run and a ``rocprofv3 --kernel-trace``
run (CSV, one trace directory per rank ``-d .../%rank%``), each limited to 900 s.
Oracle: the FFT result is correct in every run; every profiled run writes one trace per rank, all with the same number
of kernel records; time per transform under kernel trace within 2% of unprofiled (lightweight tier; INCONCLUSIVE when
the excess over 2% is within the unprofiled runs' spread). Rank skew and the wall time added by trace writing are
reported. Needs hpc_fft_mpi (MPI and rocFFT at build time) and at least 2 GPUs.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import bind_blocks, mpirun_cmd, topo, which
from tests.e2e.profiler.overhead._util import (
    field,
    first_line,
    med,
    num,
    pct_slower,
    records,
    round2,
    spread_pct,
    visible_gpus,
)

LIMIT = 2.0


def trace_ok(per_dir: dict, np: int) -> bool:
    counts = set(per_dir.values())
    return len(per_dir) == np and len(counts) == 1 and next(iter(counts)) > 0


def judge(np: int, base: list, prof: list, bad: list[str], extra: dict) -> Verdict:
    mb, mp = med(base), med(prof)
    pct = pct_slower(mb or 0.0, mp or 0.0) if mb else -1.0
    spread = spread_pct(base)
    ev = {"ranks": np, "ms_per_transform": mb, "kernel_overhead_pct": pct, "base_spread_pct": spread, **extra}
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))}
    if bad:
        return Verdict(FAIL, findings=[Finding("", "failed", b) for b in bad], evidence=ev, metrics=metrics)
    if pct <= LIMIT:
        return Verdict(PASS, evidence=ev, metrics=metrics)
    if pct <= LIMIT + spread:
        return Verdict(
            INCONCLUSIVE, reason="overhead above 2% within the baseline spread", evidence=ev, metrics=metrics
        )
    return Verdict(FAIL, findings=[Finding("", "kernel_overhead", f"{pct}% (limit 2%)")], evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.optional_program("hpc_fft_mpi")
    if not b:
        return Verdict(UNSUPPORTED, reason=ctx.program_skip_reason("hpc_fft_mpi"))
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return Verdict(UNSUPPORTED, reason="mpirun not found on the node")
    gpus = visible_gpus(ctx)
    np = int(os.environ.get("ROCM_TEST_PROFILER_MPI_RANKS") or min(len(gpus), 8))
    if np < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {len(gpus)}")
    numa = {g["index"]: g["numa"] for g in topo(ctx).get("gpus", [])}
    bind = bind_blocks([numa.get(int(g), -1) for g in gpus[:np]])
    mpi = mpirun_cmd(mpirun, np, bind)
    n = repeats(5)
    base, prof, skb, skp, wb, wp, bad = [], [], [], [], [], [], []
    for r in range(1, n + 1):
        rr = ctx.run([*mpi, b, "8192", "40"], cwd=ctx.work, timeout=900, label=f"none_{r}")
        line = first_line(rr.output, "FFT")
        wb.append(rr.duration)
        base.append(field(line, "ms_per_transform"))
        skb.append(field(line, "skew_pct"))
        if field(line, "check") != "ok":
            bad.append(f"unprofiled_run{r}:check={field(line, 'check')}")
        d = ctx.path(f"t{r}")
        pre = [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{d}/%rank%", "-o", "run", "--"]
        rr = ctx.run([*mpi, *pre, b, "8192", "40"], cwd=ctx.work, timeout=900, label=f"kernel_{r}")
        line = first_line(rr.output, "FFT")
        wp.append(rr.duration)
        prof.append(field(line, "ms_per_transform"))
        skp.append(field(line, "skew_pct"))
        if field(line, "check") != "ok":
            bad.append(f"profiled_run{r}:check={field(line, 'check')}")
        per = records(ctx, "per_dir_kernels", d)
        ctx.log(f"run {r}: ranks={np} trace_dirs={len(per)} kernel_counts_per_rank={sorted(set(per.values()))}")
        if not trace_ok(per, np):
            bad.append(f"run{r}:trace_dirs={len(per)},counts={','.join(map(str, sorted(set(per.values()))))}")
        ctx.rm(d)
    ctx.log(f"ms_per_transform none={base} kernel={prof} skew_pct none={skb} kernel={skp}")
    wadd = round2((med(wp) or 0.0) - (med(wb) or 0.0))
    extra = {
        "binding": "_".join(bind),
        "skew_pct_none": med(skb),
        "skew_pct_kernel": med(skp),
        "wall_added_s": wadd,
        "kernel_ms_per_transform": num(med(prof)),
    }
    return judge(np, base, prof, bad, extra)
