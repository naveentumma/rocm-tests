# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Output writing cost per short process (measurement).

A one-kernel program (opt_app many 1) without a profiler, then under --kernel-trace with rocpd and with CSV output, to
the test's work directory and to /dev/shm; with strace on the node, the fsync and fdatasync calls of each profiled run
are counted too. Passes when every configuration ran; seconds per process and fsync counts are reported as metrics.
"""

from __future__ import annotations

import posixpath
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import opt_app_ok

SHM = "/dev/shm"  # nosec B108 - the tmpfs output target this case measures


def fsync_calls(strace_summary: str) -> int:
    """Calls (4th column) of the fsync and fdatasync rows of an `strace -c` summary."""
    n = 0
    for line in (strace_summary or "").splitlines():
        if re.search(r"fsync|fdatasync", line):
            f = line.split()
            if len(f) >= 4 and f[3].isdigit():
                n += int(f[3])
    return n


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    app = [exe, "many", "1"]
    base = ctx.run(app, cwd=ctx.work, timeout=300, label="none")
    v = opt_app_ok(ctx, base.output, "none")
    if v:
        return v
    has_strace = ctx.sh("command -v strace").ok
    ev, metrics = {"no_profiler_s": base.duration}, {"output_write_no_profiler_s": base.duration}
    for f in ("rocpd", "csv"):
        for where in ("disk", "shm"):
            o = ctx.path(f"o_{f}") if where == "disk" else f"{SHM}/{posixpath.basename(ctx.work)}_{f}"
            ctx.sh(f"rm -rf {join([o, o + '_s'])}")
            rr = ctx.run(
                [ctx.rocprofv3, "--kernel-trace", "-f", f, "-d", o, "-o", "run", "--", *app],
                cwd=ctx.work,
                timeout=300,
                label=f"{f}_{where}",
            )
            v = opt_app_ok(ctx, rr.output, f"{f}_{where}", ["many", "1"])
            if v:
                ctx.sh(f"rm -rf {join([o])}")
                return v
            fs: int | str = "na"
            if has_strace:
                st = ctx.path(f"st_{f}_{where}.txt")
                ctx.run(
                    [
                        "strace",
                        "-f",
                        "-c",
                        "-e",
                        "trace=fsync,fdatasync",
                        "-o",
                        st,
                        ctx.rocprofv3,
                        "--kernel-trace",
                        "-f",
                        f,
                        "-d",
                        o + "_s",
                        "-o",
                        "run",
                        "--",
                        *app,
                    ],
                    cwd=ctx.work,
                    timeout=300,
                    label=f"strace_{f}_{where}",
                )
                r = ctx.sh(f"cat {join([st])}")
                fs = fsync_calls(r.stdout if r.ok else "")
            ctx.log(f"format={f} fs={where} seconds={rr.duration} fsyncs={fs}")
            ev[f"{f}_{where}_s"], ev[f"{f}_{where}_fsync"] = rr.duration, fs
            metrics[f"output_write_{f}_{where}_s"] = rr.duration
            if isinstance(fs, int):
                metrics[f"output_write_{f}_{where}_fsyncs"] = float(fs)
            ctx.sh(f"rm -rf {join([o, o + '_s'])}")
    return Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics)
