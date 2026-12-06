# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_overhead.py -- What profiling costs real workloads: rocprofv3, torch.profiler, rocprof-sys and rocprof-compute
on PyTorch, vLLM and HPC workloads, measured baseline against profiled.

Validates:
    1. Each rocprofv3 mode's cost on tiny-kernel launches, HIP graph replay and copies is measured, and the SDK
       loaded but not collecting costs at most 1% (rpo_01, rpo_02, rpo_03, rpo_30).
    2. A GPU-bound GEMM and a decoder training step stay within the tier limits: SDK loaded but not collecting 1%,
       kernel trace 5%, HIP runtime and system trace 15% (rpo_04, rpo_05); counters and PC sampling are measured
       (rpo_06).
    3. Kernel trace cost with host-memory queue buffers, on the forced queue-replacement path and with HIP debug
       logging in every run is measured (rpo_07, rpo_08, rpo_09).

Measurement rules shared by every case: the baseline and the profiled runs differ only in the profiler prefix (or the
in-process profiler measured); each process run is one sample; runs are interleaved; times come from the workload's
own steady-state phase, start-up and teardown are reported separately; a profiled run without trace records is not
judged on time and fails. Numbers are reported as metrics and attached as JSON; a result inside the run-to-run noise
is INCONCLUSIVE (skipped with the numbers), never PASS or FAIL.

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): api_overhead_bench,
    opt_app, hpc_miniapps, hpc_solvers, and hpc_fft_mpi and omp_walkers where MPI, rocFFT and the ROCm C compiler
    are installed. The PyTorch and vLLM workloads and the measurement drivers are staged from
    tests/e2e/profiler/overhead/drivers/. External applications (HPL, HPCG, LAMMPS, WarpX, Laghos with Caliper,
    vLLM, Hugging Face models) are used only when installed or named by their ROCM_TEST_PROFILER_* variables; the
    tests write the application inputs themselves (_inputs.py).

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.medium / soak, ci.nightly (unprivileged single-GPU cases of a few minutes), hw.multi_gpu + gpu_count
    (cases on every GPU of the node)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import ProfilerCase
from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.overhead._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_overhead(case: ProfilerCase, risky_gate, profiler_ctx) -> None:
    """One overhead case with the area's test programs or a host application."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_overhead_torch(
    case: ProfilerCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """One overhead case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)
