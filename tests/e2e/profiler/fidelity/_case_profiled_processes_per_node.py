# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""N profiled processes on the node (measurement; whole node).

1, 2, 4 and 8 processes (one per GPU, as many as the node has) under --kernel-trace at the same time, each running
20,000 tiny kernels (opt_app many 20000). The node must have no other GPU processes (else INFRA_ERROR). The wall time of
each step is reported (contention in the profiler or the driver). Passes when every step ran.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, opt_app_ok, wait_idle


def run(ctx: CaseContext) -> Verdict:
    others, state = wait_idle(ctx, 30)
    if others:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {others})", evidence={"idle": state})
    hw = ctx.hw()
    ng = int(hw.get("gpu_count") or 0)
    vis = [g for g in (ctx.facts().get("rocr_visible_devices") or "").split(",") if g]
    gpus = vis if vis else [str(i) for i in range(ng)]
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    ev, metrics = {"idle_check": state}, {}
    for n in (1, 2, 4, 8):
        if n > min(ng, len(gpus)):
            continue
        d = ctx.path(f"n{n}")
        cmd = [ctx.rocprofv3, "--kernel-trace", "-d", f"{d}/{{gpu}}", "-o", "run", "--", exe, "many", "20000"]
        _, r = ctx.node.python_script(
            driver,
            ["parallel", "--log-prefix", ctx.path(f"n{n}"), "--gpus", ",".join(gpus[:n]), "--", *cmd],
            timeout=1500,
            label=f"n{n}",
            cwd=ctx.work,
        )
        for g, out in (r.get("outputs") or {}).items():
            v = opt_app_ok(ctx, out, f"n{n}_{g}", ["many", "20000"])
            if v:
                return v
        ctx.log(f"processes={n} wall_s={r.get('wall_s')} rcs={r.get('rcs')}")
        ev[f"n{n}_s"] = r.get("wall_s")
        metrics[f"profiled_processes_{n}_wall_s"] = float(r.get("wall_s") or 0)
        ctx.rm(d)
    return Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics)
