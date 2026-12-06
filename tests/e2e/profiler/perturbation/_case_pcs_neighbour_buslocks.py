# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and the rest of the node: bus locks and neighbours.

A launch-heavy process under host-trap PC sampling (1 ms) on one GPU, then under stochastic PC sampling at the largest
interval rocprofv3-avail lists for that GPU (skipped when it offers no stochastic method); an unprofiled victim on
another GPU runs a launch loop and a CPU-only copy loop. CPU bus locks are counted system-wide with perf (event r0125,
needs root or passwordless sudo). Oracle: the victim's times stay within 5% of its times without the sampled neighbour,
for each method. Other GPU processes on the node are counted (the effect is node-wide): run it on an otherwise idle
node.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, need_feature, no_result, opt_app_verdict

TAG = {"host_trap": "pc_sampling", "stochastic": "stochastic"}


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    l0, m0 = res["alone"]
    ev: dict = {"buslocks_3s_idle": res.get("buslocks_idle")}
    if not res.get("stochastic_interval"):
        ev["stochastic"] = "not_offered"
    bad, metrics = [], {}
    for meth, r in (res.get("methods") or {}).items():
        if r.get("hipfail"):
            return Verdict.from_findings(
                [Finding("victim", f"unprofiled_victim_hip_call_fails_next_to_pc_sampling_{meth}", r["hipfail"])]
            )
        v = opt_app_verdict([r.get("agg_check")])
        if v:
            return v
        l1, m1 = r["victim"]
        pl, pm = round(100 * (l1 / l0 - 1), 1), round(100 * (m1 / m0 - 1), 1)
        t = TAG[meth]
        ev.update(
            {
                f"buslocks_3s_with_{t}": r.get("buslocks"),
                f"victim_launch_slowdown_pct_{t}": pl,
                f"victim_memcpy_slowdown_pct_{t}": pm,
                f"other_gpu_processes_{t}": r.get("other_gpu_processes"),
            }
        )
        metrics.update({f"victim_launch_slowdown_pct_{t}": pl, f"victim_memcpy_slowdown_pct_{t}": pm})
        if not (pl <= 5 and pm <= 5):
            bad.append(
                Finding(meth, "neighbour_slowed", f"victim launch +{pl}%, copy +{pm}%", "pcs_neighbour_bus_locks")
            )
    if not res.get("methods"):
        return Verdict(INFRA_ERROR, reason="no PC-sampling method ran", evidence=ev)
    return (
        Verdict(PASS, evidence=ev, metrics=metrics)
        if not bad
        else Verdict.from_findings(bad, evidence=ev, metrics=metrics)
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "perf counts CPU bus locks system-wide")
    if not ctx.sh("command -v perf").ok:
        return Verdict(BLOCKED, reason="perf (linux-tools) not found on the test node")
    spec = {"bin": ctx.binaries["opt_app"], "gpus": gpus(ctx), "stochastic": not need_feature(ctx, "pcs_stochastic")}
    res, tail = drive(ctx, "pcs_neighbour_buslocks.py", spec, timeout=1800)
    if res is None:
        return no_result("pcs_neighbour_buslocks.py", tail)
    return judge(res)
