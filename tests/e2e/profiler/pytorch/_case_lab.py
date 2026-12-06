# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A lab case: preconditions, the (shared) lab command on the node, the case's oracle, the verdict (``_lab``)."""

from __future__ import annotations

import pytest

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.pytorch._lab import apply_clock_gap, judge, lab_output, to_verdict
from tests.e2e.profiler.pytorch._torch_check import torch_precondition

MIN_GPUS = {"com01b": 4, "s06b": 4}


def run(ctx: CaseContext) -> Verdict:
    case = ctx.case
    why = torch_precondition(ctx, case.py_modules)
    if why:
        return Verdict(UNSUPPORTED, reason=why)
    facts = ctx.facts()
    if case.root:
        require_root_or_sudo(facts, f"{case.scenario} attaches to a running process")
    n = len([g for g in str(facts.get("rocr_visible_devices", "")).split(",") if g])
    if n < MIN_GPUS.get(case.scenario, 0):
        return Verdict(UNSUPPORTED, reason=f"needs {MIN_GPUS[case.scenario]} GPUs, the test has {n}")
    rc, text, reused = lab_output(ctx, case)
    if rc == 124 and not text.strip():
        pytest.fail(f"HUNG: {case.scenario}: the lab command reached its {case.lab_timeout:.0f} s limit")
    v, ev = judge(case, text, rc)
    ev = apply_clock_gap(case, v, ev, float(facts.get("clock_gap_s") or 0.0))
    verdict = to_verdict(case, v, ev)
    verdict.evidence["lab_command"] = " ".join(case.lab)
    verdict.evidence["reused_output_of_this_session"] = reused
    ctx.log(f"{case.scenario}: {v} {ev}")
    return verdict
