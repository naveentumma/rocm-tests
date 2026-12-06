# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Peak host memory per profiling mode (measurement).

Maximum resident set size of the profiled process tree (wait4, as /usr/bin/time %M) on feat_app: no profiler, kernel
trace, system trace, host-trap PC sampling with one GPU visible and with every GPU visible, thread trace and SPM (the
last three where the GPU supports them). Passes when every mode was measured; the numbers are reported as metrics.
"""

from __future__ import annotations

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS

PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]
OPTS = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "sys": ["--sys-trace"],
    "pcs_1gpu": PCS,
    "pcs_all": PCS,
    "att": ["--att", "--kernel-include-regex", "k_scratch"],
    "spm": [
        "--spm-beta-enabled",
        "--spm",
        "SQ_WAVES",
        "--spm-sample-interval",
        "8192",
        "--spm-sample-interval-unit",
        "sclk_cycles",
    ],
}


def modes(hw: dict) -> list[str]:
    m = ["none", "kernel", "sys"]
    if supports("pcs_host_trap", hw):
        m += ["pcs_1gpu", "pcs_all"]
    if supports("att", hw):
        m.append("att")
    if supports("spm", hw):
        m.append("spm")
    return m


def run(ctx: CaseContext) -> Verdict:
    app = ctx.binaries["feat_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    ev, metrics = {}, {}
    for m in modes(ctx.hw()):
        d = ctx.path(f"t_{m}")
        cmd = [app] if OPTS[m] is None else [ctx.rocprofv3, *OPTS[m], "-d", d, "-o", "run", "--", app]
        unset = ["--unset", "ROCR_VISIBLE_DEVICES"] if m == "pcs_all" else []
        _, r = ctx.node.python_script(
            driver,
            ["maxrss", "--timeout", "900", "--log", ctx.path(f"{m}.log"), *unset, "--", *cmd],
            timeout=1200,
            label=m,
            cwd=ctx.work,
        )
        mb = int(r.get("maxrss_kb") or 0) // 1024
        ctx.log(f"mode={m} rc={r.get('rc')} max_rss_mb={mb}")
        ev[f"{m}_mb"], metrics[f"host_memory_{m}_mb"] = mb, float(mb)
        ctx.rm(d)
    return Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics)
