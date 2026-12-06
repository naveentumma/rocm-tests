# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared helpers of the overhead cases: the statistics every case uses (same definitions in every case, so numbers
from different cases compare), result-line parsing, node-side trace readers and PyTorch / multi-GPU preconditions.

Statistics, as the cases' oracles define them:

- ``med``: the median of a run list, taking the lower middle value of an even count (2 runs: the smaller one).
- ``spread_pct``: 100 * (max / min - 1) over the unprofiled runs (the run-to-run noise an excess is judged against).
- ``pct_slower``: 100 * (profiled / unprofiled - 1) for a time; ``pct_fewer``: 100 * (unprofiled / profiled - 1) for
  a rate (throughput, iterations per second); both positive when profiling costs.
- ``win_eval``: a profiled time against two unprofiled runs: ok within the limit, band (INCONCLUSIVE) within the limit
  plus the two runs' spread, over above both; a missing or non-positive time cannot be judged (invalid).

Every percentage is rounded as the case reports it before it is compared with its limit.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import math
import os
import random
import re

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import probe, stack_mismatch


def num(v) -> float | None:
    """A finite float from a result field, else None."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def nums(values: Iterable) -> list[float]:
    return [x for x in (num(v) for v in values) if x is not None]


def med(values: Iterable) -> float | None:
    """Median as the oracles define it: the lower middle value of an even count; None without values."""
    v = sorted(nums(values))
    return v[(len(v) + 1) // 2 - 1] if v else None


def mean(values: Iterable) -> float | None:
    v = nums(values)
    return round(sum(v) / len(v), 3) if v else None


def spread_pct(values: Iterable, nd: int = 2) -> float:
    """100 * (max / min - 1), rounded; 0 for fewer than one positive value."""
    v = nums(values)
    if not v or min(v) <= 0:
        return 0.0
    return round2(100 * (max(v) / min(v) - 1), nd)


def round2(x: float, nd: int = 2) -> float:
    """x rounded as printf("%.<nd>f") prints it."""
    return float(f"{x:.{nd}f}")


def pct_slower(base: float | None, prof: float | None, nd: int = 2) -> float | None:
    """Time metric: 100 * (prof / base - 1), rounded; None when either is missing or base is not positive."""
    if base is None or prof is None or base <= 0:
        return None
    return round2(100 * (prof / base - 1), nd)


def pct_fewer(base: float | None, prof: float | None, nd: int = 2) -> float | None:
    """Rate metric: 100 * (base / prof - 1), rounded; None when either is missing or prof is not positive."""
    if base is None or prof is None or prof <= 0:
        return None
    return round2(100 * (base / prof - 1), nd)


def win_eval(limit: float, base1, base2, value) -> dict:
    """{pct, spread, state}: state ok (pct <= limit), band (pct <= limit + spread), over; invalid input -> state band
    with ``invalid`` set (neither pass nor fail)."""
    a, b, v = num(base1), num(base2), num(value)
    if a is None or b is None or v is None or min(a, b, v) <= 0:
        return {"pct": None, "spread": None, "invalid": f"{base1},{base2},{value}", "state": "band"}
    m = (a + b) / 2
    pct, sp = round2(100 * (v / m - 1)), round2(100 * abs(a - b) / m)
    return {"pct": pct, "spread": sp, "state": "ok" if pct <= limit else "band" if pct <= limit + sp else "over"}


def judge_limit(pct: float | None, limit: float, spread: float) -> str:
    """ok / band / over for an overhead against its limit and the unprofiled spread (None: over)."""
    if pct is None:
        return "over"
    if pct <= limit:
        return "ok"
    return "band" if pct <= limit + spread else "over"


_FIELD_CACHE: dict[str, re.Pattern] = {}


def field(line: str | None, key: str) -> str:
    """Value of ``key=`` in a result line (the last occurrence, after a space or at the start), else ''."""
    if not line:
        return ""
    pat = _FIELD_CACHE.setdefault(key, re.compile(rf"(?:^|\s){re.escape(key)}=(\S*)"))
    m = pat.findall(line)
    return m[-1] if m else ""


def first_line(text: str, prefix: str) -> str:
    """First output line starting with prefix (as grep -m1 '^prefix'), else ''."""
    for line in text.splitlines():
        if line.startswith(prefix):
            return line
    return ""


def master_port(base: int, span: int) -> int:
    """A rendezvous port as the launchers pick one: base + a random offset below span."""
    return base + random.randrange(span)  # nosec B311 - a port number, not a secret


# ---------------------------------------------------------------- node side


def drivers(ctx: CaseContext, *parts: str) -> str:
    """Node path inside the staged drivers directory."""
    return ctx.staged_path("drivers", *parts)


def log_tails(ctx: CaseContext, pattern: str, lines: int = 40) -> str:
    """The last lines of every node file matching the shell glob *pattern* (server logs of a failed start)."""
    r = ctx.sh(f'for f in {pattern}; do [ -f "$f" ] && {{ echo "== $f"; tail -n {lines} "$f"; }}; done')
    return r.stdout[-8000:] if r.ok else ""


def tool_json(ctx: CaseContext, script: str, *args: str, timeout: float = 600.0) -> dict:
    """The last JSON line a drivers/ script printed, as a dict; {} when it printed none."""
    out = ctx.tool(
        script,
        *args,
        base=ctx.staged["drivers"],
        timeout=timeout,
        label=f"{script.split('.')[0]}_{args[0] if args else ''}",
    )
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {}


def records(ctx: CaseContext, *args: str) -> dict:
    """Output of drivers/records.py (trace readers) as a dict; {} when it printed no JSON."""
    return tool_json(ctx, "records.py", *args)


def visible_gpus(ctx: CaseContext) -> list[str]:
    """ROCr indices of the GPUs this test may use: the framework's ROCR_VISIBLE_DEVICES, else every GPU of the node."""
    v = (ctx.facts().get("rocr_visible_devices") or "").strip()
    if v:
        return [x for x in v.split(",") if x]
    return [str(i) for i in range(int(ctx.hw().get("gpu_count") or 1))]


def ranks(ctx: CaseContext, cap: int = 8) -> int:
    """Ranks of a one-node job: one per usable GPU, at most cap."""
    return min(cap, len(visible_gpus(ctx)))


def app_library_path(ctx: CaseContext) -> str:
    """Give the case's node commands the node's own LD_LIBRARY_PATH behind ``<rock>/lib``, as a framework application
    environment has it. The area's default also puts the compiler runtime directory (``lib/llvm/lib``) in front, which
    some framework images do not survive under rocprofv3 (the profiled process crashes before the workload starts)."""
    r = ctx.node.executor.run("printenv LD_LIBRARY_PATH", timeout=60)
    own = r.stdout.strip().splitlines()[-1] if r.ok and r.stdout.strip() else ""
    rock_lib = f"{ctx.node.rock_dir}/lib"
    parts = [rock_lib] + [p for p in own.split(":") if p and p != rock_lib]
    ctx.node.base_env["LD_LIBRARY_PATH"] = ":".join(parts)
    return ctx.node.base_env["LD_LIBRARY_PATH"]


def torch_check(ctx: CaseContext, extra_import: str = "", what: str = "") -> Verdict | None:
    """None when the PyTorch environment can run the case, else the verdict: PyTorch without ROCm or without the
    imports the case needs is a platform without the feature (UNSUPPORTED); a ROCm PyTorch that sees no GPU is the
    environment (INFRA_ERROR); a PyTorch built for another ROCm than the profiler under test cannot be profiled by it
    (UNSUPPORTED)."""
    app_library_path(ctx)
    code = (
        "import torch\n"
        "print('TORCH_STATE', 'gpu' if torch.cuda.is_available() else 'rocm_no_gpu' if torch.version.hip else 'other')"
    )
    rc, out = probe(ctx, code)
    state = first_line(out, "TORCH_STATE ").split(" ")[-1] if rc == 0 else ""
    if state == "rocm_no_gpu":
        return Verdict(INFRA_ERROR, reason=f"the ROCm PyTorch sees no GPU ({ctx.torch_python})")
    if state != "gpu":
        return Verdict(UNSUPPORTED, reason=f"PyTorch with a GPU is not available ({ctx.torch_python})")
    mismatch = stack_mismatch(ctx, out)
    if mismatch:
        return Verdict(UNSUPPORTED, reason=mismatch)
    if extra_import:
        rr = ctx.run(
            [ctx.torch_python, "-c", extra_import], cwd=ctx.work, timeout=600, no_core=False, label="import_probe"
        )
        if rr.rc != 0:
            return Verdict(UNSUPPORTED, reason=f"{what or extra_import} not importable in {ctx.torch_python}")
    return None


def busy_pids(ctx: CaseContext, max_s: float, gpus: Sequence[str] | None = None) -> list[int]:
    """Processes still holding device memory or a queue on the test's GPUs (or *gpus*) after waiting up to max_s."""
    idx = ",".join(gpus if gpus is not None else visible_gpus(ctx))
    out = ctx.tool("gpu_busy.py", str(max_s), idx, base=ctx.staged["drivers"], timeout=max_s + 120, label="gpu_busy")
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            try:
                return list(json.loads(line).get("pids", []))
            except ValueError:
                break
    return []


# Queue path of profiled runs. A framework image may set ROCPROFILER_QUEUE_INTERPOSITION=0 (a documented setting), which
# puts every profiled process on the queue-replacement path; without it a kernel trace uses the inline path, where
# results can differ. Cases run the environment's setting and, when it turns the inline path off, the same profiled
# mode again with the variable unset ("<mode>_inline"), and name the path of each number.


def qi_env(ctx: CaseContext) -> str:
    return (ctx.facts().get("profiler_env") or {}).get("ROCPROFILER_QUEUE_INTERPOSITION", "unset")


def qi_off(value: str) -> bool:
    return value.lower() in ("0", "false", "off", "no")


def qi_paths(value: str) -> list[str]:
    return ["image", "inline"] if qi_off(value) else ["image"]


def qi_label(path: str, value: str) -> str:
    if path == "inline" or not qi_off(value):
        return "inline"
    return f"legacy(ROCPROFILER_QUEUE_INTERPOSITION={value})"


def qi_mode(mode: str, path: str) -> str:
    return f"{mode}_inline" if path == "inline" else mode


def qi_unset(path: str) -> tuple[str, ...]:
    """Variables a run on this path removes from the environment."""
    return ("ROCPROFILER_QUEUE_INTERPOSITION",) if path == "inline" else ()


def hf_env() -> dict[str, str]:
    """HF_HUB_CACHE from ROCM_TEST_PROFILER_HF_HUB (the node's Hugging Face cache with the test models), if set."""
    v = os.environ.get("ROCM_TEST_PROFILER_HF_HUB", "")
    return {"HF_HUB_CACHE": v} if v else {}


def work_scale(cu_count: int) -> float:
    """CUs / 228 (the smallest validated Instinct part), clamped to 0.05..1; 1 when the CU count is unknown. Proxy and
    micro workloads scale their step counts by it so a run takes about as long on a small GPU; shapes stay."""
    return min(1.0, max(0.05, cu_count / 228)) if cu_count else 1.0


def scaled(n: int, floor: int, cu_count: int, power: float = 1.0) -> int:
    """n * work_scale ** power, at least floor."""
    return max(floor, int(n * work_scale(cu_count) ** power))


def torchrun(ctx: CaseContext, n: int, prefix: Sequence[str], args: Sequence[str], port: tuple[int, int]) -> list[str]:
    """A one-node torchrun command line (``python -m torch.distributed.run``) whose workers each run under *prefix*
    (``rocprofv3 ... --``; the prefix wraps every worker, not the launcher, so each rank sees RANK and WORLD_SIZE)."""
    return [
        ctx.torch_python,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(n),
        "--master_port",
        str(master_port(*port)),
        "--no-python",
        *prefix,
        ctx.torch_python,
        *args,
    ]


TPROF_TRACE_ITEMS = re.compile(r"tprof_trace|torch_trace|tprof_run.*_traces|tprof_ranks_with_kernels")
GAP_MIN_S = 1.0


def tprof_known(item: str, gap: float) -> str | None:
    """'kineto_clock_gap' for a failed item about torch.profiler traces without GPU kernels on a host that was suspended
    since boot (CLOCK_BOOTTIME more than 1 s ahead of CLOCK_MONOTONIC), else None."""
    return "kineto_clock_gap" if gap > GAP_MIN_S and TPROF_TRACE_ITEMS.search(item) else None


def du_bytes(ctx: CaseContext, path: str) -> int | None:
    r = ctx.sh(f"du -sb {path} 2>/dev/null | cut -f1")
    return int(r.stdout.strip()) if r.ok and r.stdout.strip().isdigit() else None


def gpu_count_check(ctx: CaseContext, n: int, need: int) -> Verdict | None:
    if n < need:
        return Verdict(UNSUPPORTED, reason=f"needs {need} GPUs, this test has {n}")
    return None


def evidence_line(**kv) -> str:
    return " ".join(f"{k}={v}" for k, v in kv.items())


def bad_list(items: Sequence[str]) -> str:
    return ",".join(items)
