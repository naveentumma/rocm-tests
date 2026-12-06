# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch preconditions of the sub-area's cases (cached per session): the modules import and see a GPU, and torch
runs on the same HIP as the profiler under test (``tests/e2e/profiler/_torch_env.py``)."""

from __future__ import annotations

from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import probe, stack_mismatch

_SEEN: dict[tuple, str] = {}


def torch_precondition(ctx: CaseContext, modules: tuple[str, ...]) -> str:
    """'' when the case can run, else why it is not applicable here."""
    facts = ctx.facts()
    key = (facts.get("hostname"), facts.get("rocr_visible_devices"), ctx.torch_python, modules)
    if key not in _SEEN:
        code = "import " + ", ".join(modules) + "; assert torch.cuda.is_available()"
        rc, out = probe(ctx, code)
        if rc != 0:
            last = out.strip().splitlines()[-1][:200] if out.strip() else f"exit {rc}"
            _SEEN[key] = f"Python modules {','.join(modules)} not importable with a GPU in {ctx.torch_python}: {last}"
        else:
            _SEEN[key] = stack_mismatch(ctx, out)
    return _SEEN[key]
