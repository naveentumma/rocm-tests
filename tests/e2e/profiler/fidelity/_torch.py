# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Preconditions of the fidelity sub-area's PyTorch cases: PyTorch with a GPU in the provisioned environment, built for
the ROCm of the profiler under test."""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import probe, stack_mismatch

GPU_PROBE = (
    "import torch; print('TORCH_STATE', 'gpu' if torch.cuda.is_available() else 'rocm_no_gpu' if torch.version.hip "
    "else 'other')"
)


def torch_preconditions(ctx: CaseContext) -> Verdict | None:
    """None when the PyTorch environment can run the case; else UNSUPPORTED (no PyTorch with ROCm, or another ROCm than
    the profiler's) or INFRA_ERROR (a ROCm PyTorch that sees no GPU)."""
    rc, out = probe(ctx, GPU_PROBE)
    if "TORCH_STATE rocm_no_gpu" in out:
        return Verdict(INFRA_ERROR, reason=f"PyTorch with ROCm sees no GPU ({ctx.torch_python})")
    if rc != 0 or "TORCH_STATE gpu" not in out:
        return Verdict(UNSUPPORTED, reason=f"PyTorch with a GPU not available ({ctx.torch_python})")
    why = stack_mismatch(ctx, out)
    if why:
        return Verdict(UNSUPPORTED, reason=why)
    return None
