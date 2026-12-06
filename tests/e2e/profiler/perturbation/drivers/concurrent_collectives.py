# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concurrent collectives on several streams, DDP on every given GPU (node side). Spec: python, workloads, ranks.

workloads/ddp_bench.py --streams 4 --steps 30 under torchrun (one process per GPU; the profiler prefix wraps every
worker, not torchrun) without a profiler, under --kernel-trace --rccl-trace and under --sys-trace (per-rank output,
rank from RANK / WORLD_SIZE), 1800 s each. Result per mode: exit code and rank 0's DDP line.
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

RANKVARS = ["--mpi-world-rank-variable", "RANK", "--mpi-world-size-variable", "WORLD_SIZE"]


def main() -> None:
    s = n.spec()
    w, nr = s["work"], int(s["ranks"])
    out = {}
    for m, opts in (("none", None), ("kernel_rccl", ["--kernel-trace", "--rccl-trace"]), ("sys", ["--sys-trace"])):
        pre = [] if opts is None else [s["rocprofv3"], *opts, *RANKVARS, "-d", f"{w}/t_{m}/%rank%", "-o", "run", "--"]
        port = str(29500 + random.randrange(2000))  # nosec B311 - a free port, not security
        cmd = [
            s["python"],
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(nr),
            "--master_port",
            port,
            "--no-python",
            *pre,
            s["python"],
            f"{s['workloads']}/ddp_bench.py",
            "--streams",
            "4",
            "--steps",
            "30",
        ]
        rc = n.run(cmd, f"{w}/{m}.log", 1800)
        out[m] = {"rc": rc, "line": n.first_line(f"{w}/{m}.log", r"^DDP")}
        n.log(f"mode={m} {out[m]}")
        n.drop(f"{w}/t_{m}")
    n.emit(out)


if __name__ == "__main__":
    main()
