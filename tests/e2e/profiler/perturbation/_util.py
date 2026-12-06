# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side helpers of the perturbation and stability cases: run a node-side driver, read its result, pick
the GPUs a case was given."""

from __future__ import annotations

import json
import re

from tests.common.profiler.hw_profile import counter, supports
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import probe, stack_mismatch

RESULT_MARK = "PERTURBATION_RESULT "


def parse_result(output: str) -> dict | None:
    """The driver's last PERTURBATION_RESULT line as a dict, None without one."""
    i = output.rfind(RESULT_MARK)
    if i < 0:
        return None
    try:
        return json.loads(output[i + len(RESULT_MARK) :].split("\n", 1)[0])
    except ValueError:
        return None


def drive(
    ctx: CaseContext,
    script: str,
    spec: dict,
    *,
    timeout: float,
    label: str | None = None,
    env: dict | None = None,
    kfd_wait: float = 60.0,
) -> tuple[dict | None, str]:
    """Run drivers/<script> on the node under the area's run wrapper with the spec as its JSON argument; returns
    (result dict or None, output tail)."""
    full = {"work": ctx.work, "rocprofv3": ctx.rocprofv3, "rock_dir": ctx.node.rock_dir, **spec}
    rr = ctx.run(
        [ctx.node.python, ctx.staged_path("drivers", script), json.dumps(full)],
        cwd=ctx.work,
        timeout=timeout,
        env=env,
        kfd_wait=kfd_wait,
        label=label or script.removesuffix(".py"),
    )
    res = parse_result(rr.output)
    if res is not None:
        res.setdefault("_driver_rc", rr.rc)
        res.setdefault("_driver_timed_out", rr.timed_out)
    return res, rr.output[-3000:]


def no_result(script: str, tail: str) -> Verdict:
    return Verdict(INFRA_ERROR, reason=f"driver {script} gave no result; output tail:\n{tail}")


def gpus(ctx: CaseContext) -> list[str]:
    """ROCr indices of the GPUs the framework gave this case (ROCR_VISIBLE_DEVICES on the node)."""
    v = ctx.facts().get("rocr_visible_devices") or "0"
    return [x.strip() for x in v.split(",") if x.strip()]


def hw_counter(ctx: CaseContext, name: str) -> str:
    return counter(name, ctx.hw())


def need_feature(ctx: CaseContext, feature: str) -> Verdict | None:
    """INFRA_ERROR when rocprofv3-avail failed for a feature it lists, UNSUPPORTED when this GPU lacks it."""
    hw = ctx.hw()
    if feature.startswith(("pcs", "spm")) and hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports(feature, hw):
        return Verdict(UNSUPPORTED, reason=f"{feature.replace('_', ' ')} not supported on {hw.get('gfx')}")
    return None


def opt_app_verdict(checks) -> Verdict | None:
    """Verdict of the first opt_app HIPFAIL check that failed (the drivers' opt_app_check, in run order): an unprofiled
    run that fails, or a profiled one that fails without the profiler too, means the workload is broken here
    (INFRA_ERROR); a profiled run that fails only under the profiler is a new failure. None when every check passed."""
    for c in checks or ():
        if not c:
            continue
        if c.get("unprofiled"):
            return Verdict(INFRA_ERROR, reason=f"opt_app HIP call failed unprofiled ({c['label']}: {c['hipfail']})")
        if c.get("noprof_rc") == 0:
            return Verdict(
                FAIL,
                findings=[
                    Finding(c["label"], "opt_app_hip_call_fails_only_under_the_profiler", c["hipfail"]),
                ],
            )
        return Verdict(
            INFRA_ERROR,
            reason=f"opt_app HIP call fails without profiler too ({c['label']}: {c['hipfail']}, "
            f"unprofiled rc {c.get('noprof_rc')})",
        )
    return None


TORCH_PROBE = (
    "import torch; print('TORCH_GPU', 'gpu' if torch.cuda.is_available() else 'rocm_no_gpu' if torch.version.hip "
    "else 'other')"
)


def torch_precondition(ctx: CaseContext, extra: str = "") -> Verdict | None:
    """No PyTorch, or one without ROCm: not applicable; a ROCm PyTorch that sees no GPU: INFRA_ERROR; a PyTorch built
    for another ROCm than --rock-dir: not applicable (a profiler must match the application's ROCm). `extra` is more
    import-time code whose failure also makes the case not applicable."""
    rc, out = probe(ctx, TORCH_PROBE + (f"; {extra}" if extra else ""))
    if "TORCH_GPU rocm_no_gpu" in out:
        return Verdict(INFRA_ERROR, reason="PyTorch built for ROCm sees no GPU")
    if rc or "TORCH_GPU gpu" not in out:
        last = (out.strip().splitlines() or ["no output"])[-1][:200]
        return Verdict(UNSUPPORTED, reason=f"PyTorch with a GPU not available: {last}")
    mismatch = stack_mismatch(ctx, out)
    return Verdict(UNSUPPORTED, reason=mismatch) if mismatch else None


def fnum(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def kv(line: str) -> dict[str, str]:
    """key=value pairs of a program's result line."""
    return dict(re.findall(r"(\w+)=([^\s]+)", line or ""))


def median(values) -> float | None:
    """The lower middle value, as a shell median takes it (`sort -n | awk a[int((NR+1)/2)]`)."""
    v = sorted(float(x) for x in values if x is not None)
    return v[(len(v) + 1) // 2 - 1] if v else None
