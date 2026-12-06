# tests/e2e/profiler

End-to-end tests of the ROCm profiling stack (rocprofv3 and rocprofiler-sdk, rocprof-sys, rocprof-compute,
torch.profiler and Triton Proton on ROCm): overhead, perturbation, fidelity of the recorded data, data loss, hangs and
defect regressions. Each test item is one case with a fixed scenario number in its id (`rpo_<n>_<name>`).

## Layout

| Path | What |
|---|---|
| `conftest.py` | build fixture (`_profiler_build_dir`), `profiler_subarea`, `risky_gate`, `profiler_ctx` |
| `_constants.py` | `ProfilerCase`, the defect-regression case table, `KNOWN_DEFECTS`, shared settings |
| `_context.py` | `CaseContext`: what a case gets (node helper, work directory, staged directories, programs) |
| `_runner.py` | `run_case(ctx)`: runs the case module, GPU-process checks, verdict to pytest outcome |
| `_subarea.py` | `SubArea`, `case_param` / `case_params`, `cmake_programs` / `shared_programs` |
| `_case_*.py` | the defect-regression cases (`run(ctx) -> Verdict`) |
| `src/` | every C/C++/HIP test program (one CMake project, built once per session) and node-side Python tools |
| `<sub>/` | sub-areas: feature combinations, feature coverage, fidelity, perturbation and stability, PyTorch, overhead |

Shared helpers (verdict mapping, node-side run wrapper with process-group kill and stall watcher, GPU-idle check,
hardware profile, privilege and risky gates, output readers) live in `tests/common/profiler/`.

## Running

```bash
python -m pytest tests/e2e/profiler --rock-dir <ROCm install> --gpu-arch gfx942 -v
```

`--gpu-arch` is required (the programs are compiled for it). Environment variables:

| Variable | Effect |
|---|---|
| `ROCM_TEST_PROFILER_ALLOW_RISKY` | comma list of case ids (or `all`) allowed to run the risky cases; they also need `--gpu-state-mutations=allow` |
| `ROCM_TEST_PROFILER_KEEP_OUTPUTS=1` | keep the node work directories and bulky profiler outputs |
| `ROCM_TEST_PROFILER_REPEATS` | runs per repeated configuration (overrides each case's default) |
| `ROCM_TEST_PROFILER_REQUIRE_IDLE=1` | skip instead of warn when other GPU processes are on the node at the start |
| `ROCM_TEST_PROFILER_TRACE_PROCESSOR` | Perfetto `trace_processor_shell` for the cases that read Perfetto traces |

## Programs (`src/CMakeLists.txt`)

One CMake project builds every program for `--gpu-arch` into the session build directory (`ctx.build_dir` on the
node). A program that fails to compile is left out without stopping the build; a case that lists it in
`binaries` then fails, a case that lists it in `optional` decides itself. Programs whose libraries a ROCm install may
lack are built only when CMake finds them; each one left out gets a line in `<build>/skipped_programs.txt`, which
`ctx.program_skip_reason(<program>)` returns for a skip message.

| Programs | Built when |
|---|---|
| attach and fork targets, thread-trace, counter, SPM, module-unload programs of the defect regressions | always |
| `feat_app`, `opt_app`, `api_overhead_bench`, `combo_mgpu`, `thread_regions` (link the SDK's ROCTx) | always |
| `cumask_filter_bench`, `stream_cycle_repro`, `mp_children`, `event_wait_bench`, `graph_nodes`, `s07_pending`, `hip_mem_probe`, `attach_probe`, `gpu_visibility`, `c08_codependent`, `s06_lcount`, `self_time`, `hpc_miniapps`, `hpc_solvers`, `um_app`, `vram_evict`, `graph_bench`, `hyp_copy_timing`, `hyp_ext_event_timing`, `hyp_startup`, `hyp_module_load` | always |
| `libdiscard_client.so` (rocprofiler-sdk tool library, `ROCP_TOOL_LIBRARIES`), `libpreload_probe.so` (`LD_PRELOAD` probe) | always |
| `unload_wait_module.hsaco`, `interaction_module.hsaco`, `k200.hsaco` (200 kernels `k0`..`k199`) | always (`hipcc --genco`) |
| `solver_big` | rocSOLVER and rocBLAS found |
| `rccl_allreduce`, `s06_sweep` | RCCL found |
| `hipfile_roundtrip` | `include/hipfile.h` and `libhipfile` in the ROCm install |
| `hpc_fft_mpi` | MPI (C++) and rocFFT found |
| `omp_app` | the ROCm C compiler `lib/llvm/bin/amdclang` (OpenMP offload) |
| `omp_walkers` | amdclang and MPI (C) found |
| `rocshmem-demo` | rocprofiler-sdk's rocSHMEM demo source in the ROCm install, rocSHMEM and MPI (C++) found |

The usage of each program is in the comment block at the top of its source. Node-side Python tools (`src/*.py`) are
staged with the sources (`ctx.src`) and run with `ctx.tool(<script>, *args)`.

## Sub-areas

A layer of cases that is not a defect regression lives in its own sub-area `tests/e2e/profiler/<sub>/` and adds only
its own files there (plus its offline tests `tests/dry_run/test_profiler_<sub>*.py`). The parent fixtures are inherited
through pytest's conftest chain; the sub-area's `conftest.py` overrides one fixture, `profiler_subarea`, with a
`SubArea`. That makes the parent fixtures and `run_case`:

- import each case's `module` from the sub-area's package (`tests.e2e.profiler.<sub>.<module>`);
- judge findings against the area's `KNOWN_DEFECTS` plus the sub-area's own (a key the area already uses with another
  text is an error; reuse the area's key when it is the same defect);
- stage the sub-area directories named in `stage` on the node (`ctx.staged["<dir>"]`, `ctx.staged_path(...)`);
- forward the variables named in `forward_env` from the controller to every node command;
- look up `case.binaries` and `case.optional` in the sub-area's own CMake project first (`cmake="src"`, only for
  programs no other layer needs; `cmake_artifact` names one program it always builds), then in the shared build.

Example (`tests/e2e/profiler/combinations/`):

```python
# combinations/__init__.py: empty

# combinations/_cases.py
from tests.e2e.profiler._constants import ProfilerCase

CASES = (
    ProfilerCase(
        "rpo_310_feature_combinations_multi_gpu",
        "_case_combinations_multi_gpu",  # module in this package with run(ctx) -> Verdict
        "rocprofv3 feature pairs on a known-count workload spread over several GPUs",
        binaries=("combo_mgpu",),  # shared program, path in ctx.binaries["combo_mgpu"]
        optional=("rccl_allreduce",),  # ctx.optional_program("rccl_allreduce") is None when not built
        gpus=2,  # hw.multi_gpu + gpu_count(2)
        runtime="medium",
        stall=900.0,  # seconds without output before a run counts as hung
    ),
)
KNOWN_DEFECTS = {"combo_lost_records": "plain-English description of the product defect, no tracker ids"}

# combinations/conftest.py
import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.combinations._cases import KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",), forward_env=("ROCM_TEST_PROFILER_SEED",))

# combinations/drivers/combo_check.py: node-side Python, run by the case through ctx.tool(..., base=ctx.staged["drivers"])

# combinations/_case_combinations_multi_gpu.py
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext


def run(ctx: CaseContext) -> Verdict:
    app = [ctx.binaries["combo_mgpu"], "2432", "2000", "0"]
    ref = ctx.run(app, cwd=ctx.work, timeout=600, label="no_profiler")
    if ref.rc != 0:
        return Verdict(INFRA_ERROR, reason=f"workload fails without a profiler (rc {ref.rc})")
    out = ctx.path("kt")
    rr = ctx.run([ctx.rocprofv3, "--kernel-trace", "-d", out, "-o", "run", "--", *app], cwd=ctx.work, timeout=600,
                 label="kernel_trace")
    summary = ctx.tool("combo_check.py", out, base=ctx.staged["drivers"])
    findings = [] if rr.rc == 0 and "ok=1" in summary else [Finding("kernel_trace", "records", summary, "combo_lost_records")]
    return Verdict.from_findings(findings, evidence={"summary": summary})

# combinations/test_combinations.py  (module docstring in the new-test header style)
import pytest

from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.combinations._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_combination(case, risky_gate, profiler_ctx) -> None:
    run_case(profiler_ctx)
```

A PyTorch case sets `torch=True` and its test also takes `require_torch` and `torch_python` (see
`test_defect_regressions.py`); `ctx.torch_python` is the provisioned interpreter. `case_param` gives every case its
markers from the table (`runtime.*`; `hw.multi_gpu` + `gpu_count` for `gpus` other than 1; `ci.nightly`;
`gpu_state.mutating` for `risky`); the directory profile adds `hw.gpu`, `layer.debug_stack`, `ci.weekly`, `e2e.stack`,
`os.linux`. A case table may subclass `ProfilerCase` for fields of its own; the fixtures use only the base fields.
Offline checks for a layer: `cmake_programs(<dir>)` / `shared_programs()` list the programs a case table may name, and
`SubArea.here(<conftest path>, ...)` raises on a known-defect key clash or a missing staged directory.
