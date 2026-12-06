# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MPI launch settings and the two-unprofiled-runs judgment of the one-node HPC application cases.

Applications (rocHPCG, rocHPL, LAMMPS, WarpX, Laghos) are located on the node through ROCM_TEST_PROFILER_* variables and
never shipped with the tests; a case whose application is not set or not executable is a TEST PLATFORM skip.

Judgment against two unprofiled runs a and z: base = (a + z) / 2, spread = 100 * |a - z| / base; a mode's overhead
(time: 100 * (v / base - 1); rate: 100 * (base / v - 1); -1 when the mode gave no value) passes within its limit,
is INCONCLUSIVE within limit + spread, and fails above.
"""

from __future__ import annotations

import os
import posixpath

from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import round2, tool_json


def app_path(ctx: CaseContext, var: str) -> str:
    """Node path of an application from the controller variable *var*, or '' when unset or not executable there."""
    p = os.environ.get(var, "")
    return p if p and ctx.sh(f"test -x {p}").ok else ""


def which(ctx: CaseContext, name: str) -> str:
    r = ctx.sh(f"command -v {name}")
    return r.stdout.strip().splitlines()[-1] if r.ok and r.stdout.strip() else ""


def ompi_ucx(ctx: CaseContext, mpirun: str) -> bool:
    """True when the Open MPI next to *mpirun* has the UCX PML (then it runs GPU-aware)."""
    info = posixpath.join(posixpath.dirname(mpirun), "ompi_info")
    return ctx.sh(f"{info} 2>/dev/null | grep -q 'MCA pml: ucx'").ok


def mpi_transport(ctx: CaseContext, mpirun: str) -> tuple[str, list[str], dict[str, str]]:
    """(gpu_aware on/off, mpirun arguments, environment): UCX when available, else shared memory with ob1."""
    if ompi_ucx(ctx, mpirun):
        return "on", ["--mca", "pml", "ucx", "--mca", "btl", "^vader,tcp,openib,uct"], {}
    return "off", [], {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}


def topo(ctx: CaseContext) -> dict:
    return tool_json(ctx, "node_topo.py", "topo")


def bind_ppr(n: int, numa_nodes: int) -> list[str]:
    """Ranks spread evenly over the NUMA nodes when they divide the rank count, else unbound."""
    if numa_nodes and n % numa_nodes == 0:
        return ["--map-by", f"ppr:{n // numa_nodes}:numa", "--bind-to", "numa"]
    return ["--bind-to", "none"]


def bind_blocks(numas: list[int]) -> list[str]:
    """Bind rank r to GPU r's NUMA node when the GPUs come in equal NUMA blocks in index order, else unbound."""
    blocks: list[tuple[int, int]] = []
    for x in numas:
        if blocks and blocks[-1][0] == x:
            blocks[-1] = (x, blocks[-1][1] + 1)
        else:
            blocks.append((x, 1))
    sizes = {c for _, c in blocks}
    distinct = [b for b, _ in blocks]
    if numas and len(sizes) == 1 and len(distinct) == len(set(distinct)) and numas[0] != -1:
        return ["--map-by", f"ppr:{sizes.pop()}:numa", "--bind-to", "numa"]
    return ["--bind-to", "none"]


def mpirun_cmd(mpirun: str, n: int, args: list[str], exports: tuple[str, ...] = ()) -> list[str]:
    x = [y for k in ("PATH", "LD_LIBRARY_PATH", "HSA_DISABLE_COREDUMP_ON_EXCEPTION", *exports) for y in ("-x", k)]
    return [mpirun, "-np", str(n), *args, *x]


def two_base(a: float, z: float) -> tuple[float, float]:
    m = (a + z) / 2
    return m, round2(100 * abs(a - z) / m)


def ov_time(base: float, v: float | None) -> float:
    return round2(100 * (v / base - 1)) if v and v > 0 else -1.0


def ov_rate(base: float, v: float | None) -> float:
    return round2(100 * (base / v - 1)) if v and v > 0 else -1.0


def limits(checks: list[tuple[str, float, float]], spread: float) -> tuple[list[str], list[str]]:
    """(over, band) of (name, pct, limit) checks."""
    over, band = [], []
    for name, p, lim in checks:
        if p <= lim:
            continue
        if p <= lim + spread:
            band.append(name)
        else:
            over.append(f"{name}_{p}pct")
    return over, band
