# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Preconditions of the PyTorch cases: PyTorch usable on the GPU, and built for the same ROCm as the profiler.

rocprofv3 and rocprofiler-sdk must belong to the ROCm the application runs on. A PyTorch wheel that brings its own ROCm
runtime (and preloads it) runs on that runtime, so a --rock-dir of another ROCm release cannot profile it.
"""

from __future__ import annotations

import re

from tests.e2e.profiler._context import CaseContext

VERSION_PRINT = "; import torch as _t; print('TORCH_HIP', _t.version.hip, 'TORCH', _t.__version__)"


def probe(ctx: CaseContext, code: str) -> tuple[int, str]:
    """Run the case's import probe in the PyTorch environment; its output includes torch's HIP version."""
    rr = ctx.run(
        [ctx.torch_python, "-c", code + VERSION_PRINT],
        cwd=ctx.work,
        timeout=300,
        no_core=False,
        stderr_after=True,
        label="probe",
    )
    return rr.rc, rr.output


def stack_mismatch(ctx: CaseContext, probe_output: str) -> str:
    """'' when torch's HIP version (major.minor) equals the --rock-dir HIP version or either cannot be read, else why
    the profiler of --rock-dir cannot profile this PyTorch."""
    m = re.search(r"TORCH_HIP (\d+)\.(\d+)\S* TORCH (\S+)", probe_output)
    rr = ctx.run(
        [f"{ctx.node.rock_dir}/bin/hipconfig", "--version"], cwd=ctx.work, timeout=120, no_core=False, label="hipconfig"
    )
    r = re.search(r"^(\d+)\.(\d+)", rr.output.strip().splitlines()[-1] if rr.output.strip() else "")
    if not m or not r or (m.group(1), m.group(2)) == (r.group(1), r.group(2)):
        return ""
    return (
        f"the PyTorch environment (torch {m.group(3)}) runs HIP {m.group(1)}.{m.group(2)}, the profiler under test "
        f"(--rock-dir) belongs to HIP {r.group(1)}.{r.group(2)}; a profiler must match the application's ROCm"
    )
