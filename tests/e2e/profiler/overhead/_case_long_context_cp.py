# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long-context training with context parallelism over every GPU (up to 8): drivers/cp_attn.py (Qwen2-7B layer shape,
4 layers, all-gather context parallelism with load-balanced chunks, activation checkpointing) at 64K and 131K tokens,
20 steps (0-4 warm-up), under the profiler and in profiling windows.

Per length, each job limited to 2,400 s: unprofiled (2 jobs, the spread); every rank under rocprofv3 --kernel-trace
(CSV); a torch.profiler window over steps 10-11; a ROCTx window (--selected-regions) over steps 10-11.
Oracle: every job exits 0 with a finite loss; traces with kernels from every rank (unreadable torch.profiler files are
not judged as empty: INCONCLUSIVE); median step time under kernel trace within 5% of the unprofiled jobs; inside each
window (median of steps 10-11 against the same steps unprofiled) ROCTx 5% and torch.profiler 15%; before the window
(steps 5-9, rocprofv3 loaded but paused) at most 1%; from 3 steps after the window (15-19) at most 1%; INCONCLUSIVE
within the two unprofiled jobs' spread or for a missing time. Trace sizes per length are reported. On a host that was
suspended since boot, torch.profiler traces without kernels are the known clock-domain defect. Needs 2 GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._case_moe_expert_parallel import conclude
from tests.e2e.profiler.overhead._util import (
    drivers,
    du_bytes,
    field,
    first_line,
    ranks,
    records,
    torch_check,
    torchrun,
    win_eval,
)

KNOWN_KEYS = ("kineto_clock_gap",)
LENGTHS = (65536, 131072)
MODES = ("none", "none2", "kernel", "tprof", "roctx")
CHECKS = (
    ("kernel", "kernel", "step_ms_median", 5),
    ("tprof", "tprof", "win_ms", 15),
    ("tprof_before", "tprof", "pre_ms", 1),
    ("tprof_after", "tprof", "post_ms", 1),
    ("roctx", "roctx", "win_ms", 5),
    ("roctx_before", "roctx", "pre_ms", 1),
    ("roctx_after", "roctx", "post_ms", 1),
)


def windows(k: str, lines: dict[str, str], ev: dict, out: dict[str, list]) -> None:
    for nm, mode, key, lim in CHECKS:
        r = win_eval(lim, field(lines["none"], key), field(lines["none2"], key), field(lines[mode], key))
        ev[f"{k}_{nm}_pct"], ev[f"{k}_{nm}_spread_pct"] = r["pct"], r["spread"]
        if r.get("invalid"):
            out["invalid"].append(f"{k}_{nm}")
        elif r["state"] == "band":
            out["band"].append(f"{k}_{nm}")
        elif r["state"] == "over":
            out["over"].append(f"{k}_{nm}_{r['pct']}pct")


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the jobs and their per-job checks, as the oracle lists them
    bad = torch_check(ctx, "from torch.nn.attention.bias import causal_lower_right", "causal_lower_right in torch")
    if bad:
        return bad
    n = ranks(ctx)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    fails, unread = [], []
    w: dict[str, list] = {"over": [], "band": [], "invalid": []}
    ev: dict = {"world": n}
    for sq in LENGTHS:
        k = f"{sq // 1024}k"
        lines: dict[str, str] = {}
        extra: dict[str, dict] = {}
        for m in MODES:
            mm = m.rstrip("2")
            tag = f"{k}_{m}"
            t, tp = ctx.path(f"t_{tag}"), ctx.path(f"tp_{tag}")
            pre, env = [], {}
            if mm == "kernel":
                pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%pid%", "-o", "run", "--"]
            elif mm == "roctx":
                pre = [
                    ctx.rocprofv3,
                    "--kernel-trace",
                    "--marker-trace",
                    "--selected-regions",
                    "--output-format",
                    "csv",
                    "-d",
                    f"{t}/%pid%",
                    "-o",
                    "run",
                    "--",
                ]
                env = {"PROFILER_TEST_WINDOW": "roctx:10:12"}
            elif mm == "tprof":
                ctx.sh(f"mkdir -p {tp}")
                env = {"PROFILER_TEST_WINDOW": "tprof:10:12", "PROFILER_TEST_TPROF_DIR": tp}
            rr = ctx.run(
                torchrun(ctx, n, pre, [drivers(ctx, "cp_attn.py"), str(sq), "20"], (29600, 300)),
                cwd=ctx.work,
                timeout=2400,
                env=env,
                label=tag,
            )
            line = first_line(rr.output, "CP ")
            x: dict = {}
            if mm in ("kernel", "roctx"):
                x = {
                    "ranks_with_kernels": records(ctx, "ranks_with_kernels", t).get("ranks"),
                    "trace_bytes": du_bytes(ctx, t),
                }
            elif mm == "tprof":
                tt = records(ctx, "torch_traces", tp)
                x = {
                    "ranks_with_kernels": tt.get("files_with_kernels"),
                    "tprof_unreadable": tt.get("unreadable"),
                    "trace_bytes": tt.get("bytes"),
                }
            ctx.rm(t, tp)
            extra[m] = x
            ctx.log(f"{k} {m}: rc={rr.rc} {x} {line}")
            if rr.rc != 0 or field(line, "finite") != "True":
                fails.append(f"{k}_{m}:rc={rr.rc}")
                continue
            lines[m] = line
            if mm != "none" and not (x.get("ranks_with_kernels") or 0) >= n:
                if (x.get("tprof_unreadable") or 0) > 0:
                    unread.append(
                        f"{k}_{m}_ranks_with_kernels_{x.get('ranks_with_kernels')}_with_"
                        f"{x['tprof_unreadable']}_unreadable"
                    )
                else:
                    fails.append(f"{k}_{m}_ranks_with_kernels={x.get('ranks_with_kernels')}")
        if fails:
            continue
        ev.update(
            {
                f"{k}_tokens_per_s": field(lines["none"], "tokens_per_s"),
                f"{k}_step_ms": field(lines["none"], "step_ms_median"),
                **{f"{k}_{m}_trace_bytes": extra.get(m, {}).get("trace_bytes") for m in ("kernel", "tprof", "roctx")},
            }
        )
        windows(k, lines, ev, w)
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    return conclude(fails, unread, w if not fails else {"over": [], "band": [], "invalid": []}, ev, gap)
