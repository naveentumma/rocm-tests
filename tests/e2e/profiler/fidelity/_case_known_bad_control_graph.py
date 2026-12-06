# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Known-bad control for the torch.profiler HIP-graph completeness check.

In a ROCm 7.2.0 PyTorch environment, whose HIP-graph replay path loses torch.profiler kernel records (fixed later in
the HIP runtime), the graph completeness check must report the loss. It runs the check's sessions (graph replay at 4
to 2,048 nodes in several processes against the expected kernel counts, and a 20 ms stop-delay control) under a stall
watchdog (no output for 300 s, at most 1,800 s). Oracle: the check fails in this environment, by lost records or by a
hang, which proves it detects the defect; this case fails when the check passes. TEST PLATFORM skip outside a ROCm
7.2.0 environment (the version file of /opt/rocm, else of --rock-dir).
"""

from __future__ import annotations

import collections
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS

LINE = re.compile(
    r"TORCH_GRAPH mode=(graph|eager) nodes=(\d+) replays=\d+ expected=(\d+) got=(\d+)(?: delay_ms=(\d+))?"
)


def graph_check(text: str) -> tuple[str, dict]:
    """The graph completeness check on TORCH_GRAPH lines: ('PASS' | 'FAIL' | 'NONE', evidence). A short no-delay graph
    session that lost at most one replay's kernels is the stop/flush race; a loss with the delay, a larger loss or a
    short eager session is another loss; both are failures of the check."""
    m = LINE.findall(text or "")
    if not m:
        return "NONE", {}
    sess: dict = collections.defaultdict(lambda: [0, 0])
    race, new = [], []
    for mode, n, e, g, d in m:
        n, e, g, d = int(n), int(e), int(g), int(d or 0)
        key = f"{mode}_{n}" + ("_delay" if d else "")
        sess[key][1] += 1
        if g == e:
            continue
        sess[key][0] += 1
        item = f"{key}:{g}/{e}"
        (race if mode == "graph" and not d and 0 <= e - g <= n else new).append(item)
    ev: dict = {f"short_{k}": f"{s}/{t}" for k, (s, t) in sorted(sess.items()) if s or k.startswith("graph_")}
    ev["sessions"] = len(m)
    if new:
        ev["lost"] = ",".join(new[:6])
    if race:
        ev["lost_last_replay"] = ",".join(race[:6])
    return ("PASS" if not race and not new else "FAIL"), ev


def rocm_version(ctx: CaseContext) -> str:
    for f in ("/opt/rocm/.info/version", f"{ctx.node.rock_dir}/.info/version"):
        r = ctx.sh(f"cat {join([f])}")
        if r.ok and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
    return ""


def run(ctx: CaseContext) -> Verdict:
    v = torch_preconditions(ctx)
    if v:
        return v
    ver = rocm_version(ctx)
    if not ver.startswith("7.2.0"):
        return Verdict(UNSUPPORTED, reason=f"needs a ROCm 7.2.0 PyTorch environment (ROCm {ver or 'unknown'})")
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    sessions = [ctx.torch_python, ctx.staged_path(DRIVERS, "graph_profile_sessions.py")]
    _, r = ctx.node.python_script(
        driver,
        ["watch", "--log", ctx.path("graph.log"), "--stall", "300", "--max", "1800", "--", *sessions],
        timeout=2400,
        label="graph_check",
        cwd=ctx.work,
    )
    ev = {"rocm": ver}
    if r.get("hung"):
        ev.update(graph_check="hang", stacks=r.get("stack_files", 0))
        ctx.log(f"rocm={ver} graph check hung (no output for 300 s); stacks saved: {r.get('stack_files')}")
        return Verdict.from_findings([], evidence={**ev, "note": "the check fails by a hang in graph replay"})
    status, gev = graph_check(r.get("output", ""))
    ev.update(gev)
    ctx.log(f"rocm={ver} graph check: {status} {gev}")
    if status == "FAIL":
        return Verdict.from_findings([], evidence={**ev, "note": "the check detects the known loss"})
    if status == "PASS":
        return Verdict.from_findings([Finding("", "check_passes_on_a_known_bad_build", str(gev))], evidence=ev)
    return Verdict(INFRA_ERROR, reason="the graph check gave no usable result (no TORCH_GRAPH lines)", evidence=ev)
