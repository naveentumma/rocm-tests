# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one profiler case and turn its verdict into the test outcome."""

from __future__ import annotations

import importlib

from tests.common.profiler import gpu_idle
from tests.common.profiler.verdict import INCONCLUSIVE, PASS, Verdict, conclude
from tests.e2e.profiler._constants import KNOWN_DEFECTS, LEFTOVER_WAIT_S
from tests.e2e.profiler._context import CaseContext


def run_case(ctx: CaseContext) -> None:
    """Case verdict, then the GPU-process checks: a PASS whose own processes still held the GPU after the test is
    INCONCLUSIVE (the PASS may hide a hang); other new GPU processes on the node are recorded as evidence."""
    module = importlib.import_module(f"tests.e2e.profiler.{ctx.case.module}")
    v: Verdict = module.run(ctx)
    v.evidence["idle_check"] = ctx.idle_before.get("idle_check", "")
    if ctx.idle_before.get("pids"):
        v.evidence["gpu_processes_at_start"] = ctx.idle_before["pids"]
    new = gpu_idle.leftovers(ctx.node, ctx.idle_before, wait_s=LEFTOVER_WAIT_S if ctx.node.kfd_leftovers else 10.0)
    if new:
        v.evidence["gpu_processes_after_test"] = new
    if ctx.node.kfd_leftovers:
        v.evidence["runs_whose_processes_kept_the_gpu"] = ctx.node.kfd_leftovers
        if v.status == PASS:
            v = Verdict(
                INCONCLUSIVE,
                reason=f"processes of the test still held the GPU after their run: " f"{ctx.node.kfd_leftovers}",
                reported=v.reported,
                evidence=v.evidence,
            )
    conclude(v, KNOWN_DEFECTS)
