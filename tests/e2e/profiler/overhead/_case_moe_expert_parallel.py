# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MoE training with 8-way expert parallelism (4-way on a 4-GPU node) and all-to-all dispatch (drivers/moe_ep.py:
Qwen3-30B-A3B layer shape, 128 experts, top-8, 40 steps) under the profiler and in profiling windows.

Jobs, 2 rounds, each limited to 1,800 s: unprofiled; rocprofv3 --kernel-trace wrapping every rank (CSV); a
torch.profiler window over steps 20-24 (one trace per rank); a ROCTx window (rocprofv3 --kernel-trace --marker-trace
--selected-regions, steps 20-24).
Oracle: every job exits 0 with a finite loss and the same first loss (relative 1e-3); kernel traces and the ROCTx window
hold kernels from every rank; the torch.profiler window writes a trace with kernels per rank (unreadable trace files are
not judged as empty: INCONCLUSIVE); median step time under kernel trace within 5% of the unprofiled jobs; inside each
window (mean of the window steps' medians) ROCTx 5% and torch.profiler 15%; before and after it (rocprofv3 loaded but
paused, recovery from 3 steps after) at most 1%; INCONCLUSIVE within the unprofiled jobs' spread or for a missing time.
On a host that was suspended since boot, torch.profiler traces without kernels are the known clock-domain defect.
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    mean,
    med,
    num,
    records,
    torch_check,
    torchrun,
    tprof_known,
    visible_gpus,
    win_eval,
)

KNOWN_KEYS = ("kineto_clock_gap",)
MODES = ("none", "kernel", "tprof", "roctx")
CHECKS = (
    ("kernel", "kernel", "step_ms_median", 5),
    ("tprof", "tprof", "win_ms", 15),
    ("tprof_before", "tprof", "pre_ms", 1),
    ("tprof_after", "tprof", "post_ms", 1),
    ("roctx", "roctx", "win_ms", 5),
    ("roctx_before", "roctx", "pre_ms", 1),
    ("roctx_after", "roctx", "post_ms", 1),
)


def windows(vals: dict[str, dict[str, list]], ev: dict) -> dict[str, list]:
    """CHECKS on the per-mode lists of result fields: the first two unprofiled jobs against the mean of the mode's."""
    out: dict[str, list] = {"over": [], "band": [], "invalid": []}
    for nm, mode, key, lim in CHECKS:
        base = vals.get("none", {}).get(key, [])
        v = vals.get(mode, {}).get(key, [])
        if len(base) < 2 or not v:
            continue
        r = win_eval(lim, base[0], base[1], mean(v))
        ev[f"{nm}_pct"], ev[f"{nm}_spread_pct"] = r["pct"], r["spread"]
        if r.get("invalid"):
            out["invalid"].append(nm)
        elif r["state"] == "band":
            out["band"].append(nm)
        elif r["state"] == "over":
            out["over"].append(f"{nm}_{r['pct']}pct")
    return out


def conclude(bad: list[str], unread: list[str], w: dict[str, list], ev: dict, gap: float) -> Verdict:
    metrics = {k: float(v) for k, v in ev.items() if isinstance(v, (int, float)) and k.endswith("_pct")}
    if bad:
        return Verdict(
            FAIL, findings=[Finding("", "failed", b, tprof_known(b, gap)) for b in bad], evidence=ev, metrics=metrics
        )
    if w["over"]:
        return Verdict(FAIL, findings=[Finding("", "over_limit", o) for o in w["over"]], evidence=ev, metrics=metrics)
    for items, why in (
        (unread, "not judged"),
        (w["invalid"], "not judged, missing or invalid times"),
        (w["band"], "excess within baseline spread"),
    ):
        if items:
            return Verdict(INCONCLUSIVE, reason=f"{why}: {','.join(items)}", evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the jobs and their per-job checks, as the oracle lists them
    bad = torch_check(ctx)
    if bad:
        return bad
    ngpu = len(visible_gpus(ctx))
    n = 8 if ngpu >= 8 else 4
    if ngpu < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs, this test has {ngpu}")
    vals: dict[str, dict[str, list]] = {}
    fails, unread, a2a, a2ak = [], [], [], []
    loss0 = None
    for r in (1, 2):
        for m in MODES:
            tag = f"{m}_{r}"
            t, tp = ctx.path(f"t_{tag}"), ctx.path(f"tp_{tag}")
            pre, env = [], {}
            if m == "kernel":
                pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%pid%", "-o", "run", "--"]
            elif m == "roctx":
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
                env = {"PROFILER_TEST_WINDOW": "roctx:20:25"}
            elif m == "tprof":
                ctx.sh(f"mkdir -p {tp}")
                env = {"PROFILER_TEST_WINDOW": "tprof:20:25", "PROFILER_TEST_TPROF_DIR": tp}
            rr = ctx.run(
                torchrun(ctx, n, pre, [drivers(ctx, "moe_ep.py"), "40"], (29600, 300)),
                cwd=ctx.work,
                timeout=1800,
                env=env,
                label=tag,
            )
            line = first_line(rr.output, "MOE")
            rk = records(ctx, "ranks_with_kernels", t).get("ranks") if m in ("kernel", "roctx") else None
            tt = records(ctx, "torch_traces", tp) if m == "tprof" else {}
            ctx.rm(t, tp)
            ctx.log(f"{m} run {r}: rc={rr.rc} ranks_with_kernels={rk} tprof={tt} {line}")
            if rr.rc != 0 or field(line, "finite") != "True":
                fails.append(f"{m}_run{r}:rc={rr.rc}")
                continue
            l0 = num(field(line, "loss0"))
            loss0 = loss0 if loss0 is not None else l0
            if l0 is None or loss0 is None or abs(l0 - loss0) > 1e-3 * abs(loss0) + 1e-9:
                fails.append(f"{m}_run{r}_first_loss_{field(line, 'loss0')}_vs_{loss0}")
            if m in ("kernel", "roctx") and not (rk or 0) >= n:
                fails.append(f"{m}_run{r}_ranks_with_kernels={rk}")
            if m == "tprof" and not tt.get("files_with_kernels", 0) >= n:
                if tt.get("unreadable", 0) > 0:
                    unread.append(
                        f"tprof_run{r}_traces_{tt.get('files_with_kernels')}_with_{tt['unreadable']}_unreadable"
                    )
                else:
                    fails.append(f"tprof_run{r}_traces={tt.get('files_with_kernels')}")
            d = vals.setdefault(m, {})
            for key in ("tokens_per_s_per_gpu", "step_ms_median", "win_ms", "pre_ms", "post_ms"):
                d.setdefault(key, []).append(field(line, key))
            if m == "none":
                a2a.append(field(line, "a2a_ms_median"))
            if m == "kernel":
                a2ak.append(field(line, "a2a_ms_median"))
    ev = {
        "world": n,
        "tokens_per_s_per_gpu": med(vals.get("none", {}).get("tokens_per_s_per_gpu", [])),
        "a2a_ms": med(a2a),
        "kernel_a2a_ms": med(a2ak),
        "first_loss": loss0,
    }
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    if fails:
        return conclude(fails, unread, {"over": [], "band": [], "invalid": []}, ev, gap)
    return conclude([], unread, windows(vals, ev), ev, gap)
