# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side access to the node-side helper (``node_helper/profiler_node.py``) through the test's executor.

``ProfilerNode`` stages the helper on the execution node (SSH: ``upload_tree``; local: in place), runs each command
under the helper's ``run`` wrapper (own session, group kill on timeout, KFD wait) with the environment and working
directory as quoted prefixes, and parses the helper's ``PROFILER_NODE_RESULT`` line.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import pathlib
import re
import shlex

import pytest

from framework.common.helpers import ExecutionResult
from tests.common.profiler.command import cd_prefix, env_prefix, join
from tests.common.profiler.run import run_watched

MARKER = "PROFILER_NODE_RESULT "
HELPER_DIR = pathlib.Path(__file__).resolve().parent / "node_helper"
# HIP applies these on top of ROCR_VISIBLE_DEVICES, so any value but 0 would hide the GPU the framework selected
GPU_SELECTION_UNSET = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def parse_result(stdout: str) -> tuple[str, dict | None]:
    """(command output, result dict) split at the helper's last result line; dict is None without one."""
    i = stdout.rfind("\n" + MARKER)
    if i < 0 and stdout.startswith(MARKER):
        i = -1
    elif i < 0:
        return stdout, None
    line = stdout[i + 1 :].split("\n", 1)[0]
    try:
        return stdout[: max(i, 0)], json.loads(line[len(MARKER) :])
    except ValueError:
        return stdout, None


def stage_dir(target_executor, local_dir: str | pathlib.Path) -> str:
    """Path of *local_dir* on the execution node: uploaded for SSH executors, the local path otherwise."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(local_dir)))
    return str(local_dir)


@dataclass(frozen=True)
class RunResult:
    """One command run under the node-side wrapper."""

    rc: int
    output: str
    timed_out: bool
    duration: float
    scan: dict | None = None
    kfd_leftover: tuple[int, ...] = ()
    pids: tuple[int, ...] = ()
    raw: dict = field(default_factory=dict)


class ProfilerNode:
    """Runs helper subcommands and wrapped commands on the test's GPU node."""

    def __init__(
        self,
        target_executor,
        *,
        rock_dir: str,
        ld_library_path: str,
        log_dir: str | pathlib.Path,
        python: str = "python3",
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.executor = target_executor
        self.rock_dir = rock_dir
        self.python = python
        self.helper = stage_dir(target_executor, HELPER_DIR) + "/profiler_node.py"
        self.base_env = {
            "LD_LIBRARY_PATH": ld_library_path,
            "ROCM_PATH": rock_dir,
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
            **(extra_env or {}),
        }
        self.path_prepend = [f"{rock_dir}/bin"]
        self.log_dir = pathlib.Path(log_dir)
        self.rocprofv3 = f"{rock_dir}/bin/rocprofv3"
        self._facts: dict | None = None
        self._n = 0
        self.kfd_leftovers: list[tuple[str, tuple[int, ...]]] = []  # (label, pids) of runs whose processes kept the GPU

    # ------------------------------------------------------------ plumbing

    def prefix(
        self,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        make_cwd: bool = False,
    ) -> str:
        env = dict(env or {})
        merged = {**self.base_env, **env}
        drop = [k for k in (*GPU_SELECTION_UNSET, *unset) if k not in env]
        for k in drop:
            merged.pop(k, None)
        mk = f"mkdir -p {shlex.quote(cwd)} && " if cwd and make_cwd else ""
        return mk + (cd_prefix(cwd) if cwd else "") + "exec " + env_prefix(merged, drop)

    def helper_cmd(self, sub: str, args: Sequence[str], **prefix_kw) -> str:
        pp = [x for d in self.path_prepend for x in ("--path-prepend", d)]
        return self.prefix(**prefix_kw) + join([self.python, self.helper, *pp, sub, *args])

    def _label(self, label: str | None) -> str:
        self._n += 1
        return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{self._n:03d}_{label or 'cmd'}")

    def _exec(self, command: str, *, timeout: float, stall: float | None, label: str) -> ExecutionResult:
        if stall:
            w = run_watched(
                self.executor,
                command,
                timeout=timeout,
                stall=stall,
                log_path=str(self.log_dir / f"{label}.log"),
                label=label,
            )
            if w.stopped:
                pytest.fail(
                    f"HUNG: {label}: {w.stopped} (the command's process group was killed)\n"
                    f"last output:\n{w.result.stdout[-3000:]}"
                )
            return w.result
        return self.executor.run(command, timeout=timeout)

    def call(
        self,
        sub: str,
        args: Sequence[str] = (),
        *,
        timeout: float = 300.0,
        stall: float | None = None,
        label: str | None = None,
        **prefix_kw,
    ) -> tuple[str, dict]:
        """Run a helper subcommand; returns (its other output, result dict). A missing result line fails the test."""
        lbl = self._label(label or sub)
        r = self._exec(self.helper_cmd(sub, args, **prefix_kw), timeout=timeout, stall=stall, label=lbl)
        out, res = parse_result(r.stdout)
        if res is None:
            pytest.fail(
                f"profiler node helper '{sub}' gave no result (exit={r.exit_code}):\n"
                f"stdout: {r.stdout[-3000:]}\nstderr: {r.stderr[-2000:]}"
            )
        return out, res

    # ------------------------------------------------------------ commands

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        timeout: float,
        env: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        no_core: bool = True,
        scan: str | None = None,
        scan_opts: dict | None = None,
        rm: Iterable[str] = (),
        log: str | None = None,
        kfd_wait: float = 30.0,
        stall: float | None = None,
        label: str | None = None,
        stderr_after: bool = False,
        make_cwd: bool = False,
        keep_stragglers: bool = False,
    ) -> RunResult:
        """Run argv in cwd under the wrapper: wall *timeout* (rc 124, process group killed), optional stall watcher,
        then scan an output directory and remove paths on the node (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1).
        stderr_after: the output is the command's stdout followed by its stderr instead of the two interleaved;
        make_cwd: create cwd first; keep_stragglers: leave processes the command left behind running (the caller
        inspects and removes them)."""
        args = ["--timeout", str(timeout), "--kfd-wait", str(kfd_wait)]
        if keep_stragglers:
            args.append("--keep-stragglers")
        if no_core:
            args.append("--no-core")
        if stderr_after:
            args.append("--stderr-after")
        if log:
            args += ["--log", log]
        if scan:
            args += ["--scan", scan, "--scan-opts", json.dumps(scan_opts or {})]
        for p in rm:
            args += ["--rm", p]
        out, res = self.call(
            "run",
            [*args, "--", *argv],
            timeout=timeout + kfd_wait + 180,
            stall=stall,
            label=label,
            cwd=cwd,
            env=env,
            unset=unset,
            make_cwd=make_cwd,
        )
        if "error" in res and "rc" not in res:
            pytest.fail(f"profiler node helper could not run {argv[0]}: {res['error']}")
        if res.get("kfd_leftover"):
            self.kfd_leftovers.append((label or str(argv[0]), tuple(res["kfd_leftover"])))
        return RunResult(
            rc=int(res.get("rc", -1)),
            output=out,
            timed_out=bool(res.get("timed_out")),
            duration=float(res.get("duration", 0.0)),
            scan=res.get("scan"),
            kfd_leftover=tuple(res.get("kfd_leftover", ())),
            pids=tuple(res.get("pids", ())),
            raw=res,
        )

    def sh(self, command: str, *, timeout: float = 300.0, cwd: str | None = None) -> ExecutionResult:
        """A plain shell command with the base environment (for mkdir, chmod, cleanup)."""
        pre = (cd_prefix(cwd) if cwd else "") + env_prefix(self.base_env, GPU_SELECTION_UNSET)
        return self.executor.run(pre + "sh -c " + shlex.quote(command), timeout=timeout)

    def mkdtemp(self, tag: str) -> str:
        """A fresh directory on the node for one test (removed by the caller)."""
        r = self.executor.run(f"mktemp -d -t {shlex.quote('rocm-test-profiler-' + tag + '.XXXXXX')}", timeout=60)
        if not r.ok or not r.stdout.strip():
            pytest.fail(f"cannot create a work directory on the node: {r.stderr[-500:]}")
        return r.stdout.strip().splitlines()[-1]

    def facts(self) -> dict:
        """euid, glibc, clock gap, kernel, sudo_n, hostname, ROCR_VISIBLE_DEVICES, rocprofv3 paths (cached)."""
        if self._facts is None:
            self._facts = self.call("facts", timeout=180)[1]
        return self._facts

    def klog(self, since: float | None = None) -> dict:
        """Kernel log: {readable, mark (time stamp of the last line)} and, with since, the lines logged after it."""
        return self.call("klog", [] if since is None else ["--since", str(since)], timeout=300)[1]

    def refresh_facts(self) -> dict:
        """facts() read again (after a step that changes them, such as a host suspend)."""
        self._facts = None
        return self.facts()

    def gpu_procs(self, exclude: Iterable[int] = ()) -> dict:
        return self.call("gpu-procs", [x for p in exclude for x in ("--exclude", str(p))], timeout=300)[1]

    def attach_session(
        self, spec: dict, *, timeout: float, stall: float | None = None, label: str | None = None
    ) -> dict:
        """Node-side attach session (attach_session.run_with_attach); spec: cmd, dir, opts, env_set, env_unset, ..."""
        spec = {"rocprofv3": self.rocprofv3, **spec, "timeout": timeout}
        return self.call(
            "attach-session", ["--spec", json.dumps(spec)], timeout=timeout + 600, stall=stall, label=label or "attach"
        )[1]

    def python_script(
        self,
        script: str,
        args: Sequence[str],
        *,
        timeout: float,
        stall: float | None = None,
        label: str | None = None,
        cwd: str | None = None,
    ) -> tuple[str, dict]:
        """Run a staged node-side driver script (with the ROCm bin directory first on PATH) that prints a
        PROFILER_NODE_RESULT line."""
        return self.call(
            "exec",
            ["--", self.python, script, *args],
            timeout=timeout,
            stall=stall,
            label=label or pathlib.Path(script).stem,
            cwd=cwd,
        )
