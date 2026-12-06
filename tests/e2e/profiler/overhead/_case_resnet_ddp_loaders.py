# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Vision training with a heavy input pipeline: ResNet-50 DDP on every GPU (up to 8), 8 data-loader workers per GPU
with CPU augmentation (drivers/resnet_ddp.py), with fork and with forkserver workers.

Configurations, 2 rounds, 60 steps each, each job limited to 1,200 s: unprofiled (fork, forkserver); rocprofv3
--kernel-trace wrapping every rank (fork, forkserver; per-process output); a torch.profiler schedule window in the
script (fork). Oracle: every configuration exits 0 with a finite loss; images per second under kernel trace within 5%
of unprofiled (fork); the torch.profiler window costs at most 1% over the run; INCONCLUSIVE when an excess is within
the unprofiled runs' spread. Data-loader wait and node CPU seconds are reported. forkserver workers under rocprofv3
are a known defect (they abort).
"""

from __future__ import annotations

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    judge_limit,
    med,
    pct_fewer,
    ranks,
    spread_pct,
    torch_check,
    torchrun,
)

KNOWN_KEYS = ("forkserver_workers_abort",)
CONFIGS = (
    ("none_fork", "fork", "0", False),
    ("none_forkserver", "forkserver", "0", False),
    ("kernel_fork", "fork", "0", True),
    ("kernel_forkserver", "forkserver", "0", True),
    ("tprof_fork", "fork", "1", False),
)
LIMITS = {"kernel": 5.0, "tprof": 1.0}


def judge(n: int, ips: dict[str, list], bad: list[str], extra: dict) -> Verdict:
    b, k, t = med(ips.get("none_fork", [])), med(ips.get("kernel_fork", [])), med(ips.get("tprof_fork", []))
    spread = spread_pct(ips.get("none_fork", []))
    pk = pct_fewer(b or 0.0, k) if k else -1.0
    pt = pct_fewer(b or 0.0, t) if t else -1.0
    ev = {"world": n, "images_per_s": b, "kernel_overhead_pct": pk, "tprof_overhead_pct": pt, "base_spread_pct": spread}
    ev.update(extra)
    metrics = {key: float(v) for key, v in ev.items() if isinstance(v, (int, float))}
    bad = list(bad)
    noisy = []
    for name, val, p in (("kernel", k, pk), ("tprof", t, pt)):
        if val is None:
            continue
        state = judge_limit(p, LIMITS[name], spread)
        if state == "band":
            noisy.append(name)
        elif state == "over":
            bad.append(f"{name}_overhead_{p}pct" if name == "kernel" else f"tprof_window_{p}pct")
    if bad:
        findings = [
            Finding(
                x.split(":")[0],
                "failed",
                x,
                "forkserver_workers_abort" if x.startswith("kernel_forkserver_run") else None,
            )
            for x in bad
        ]
        return Verdict(FAIL, findings=findings, evidence=ev, metrics=metrics)
    if noisy:
        return Verdict(
            INCONCLUSIVE, reason=f"excess within baseline spread: {','.join(noisy)}", evidence=ev, metrics=metrics
        )
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import torchvision", "torchvision")
    if bad:
        return bad
    n = ranks(ctx)
    ips: dict[str, list] = {}
    fails: list[str] = []
    waits, cpus, pyv = [], [], ""
    for r in (1, 2):
        for tag, method, tp, prof in CONFIGS:
            out = ctx.path(f"t_{tag}_{r}")
            pre = [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "-o", "run", "--"] if prof else []
            cmd = torchrun(ctx, n, pre, [drivers(ctx, "resnet_ddp.py"), method, tp, "60"], (29600, 300))
            rr = ctx.run(cmd, cwd=ctx.work, timeout=1200, label=f"{tag}_{r}")
            line = first_line(rr.output, "RESNET")
            ctx.log(f"{tag} run {r}: rc={rr.rc} {line}")
            if field(line, "finite") != "True" or rr.rc != 0:
                fails.append(f"{tag}_run{r}:rc={rr.rc}")
            else:
                ips.setdefault(tag, []).append(field(line, "images_per_s"))
                if tag == "none_fork":
                    waits.append(field(line, "loader_wait_ms"))
                    cpus.append(field(line, "cpu_s"))
            pyv = pyv or field(line, "python")
            ctx.rm(out)
    return judge(n, ips, fails, {"python": pyv or "?", "loader_wait_ms": med(waits), "cpu_s": med(cpus)})
