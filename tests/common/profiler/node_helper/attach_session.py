# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a workload under a live rocprofv3 attach session that starts at a point the workload chooses (node side).

The workload, started attach-ready (ROCP_TOOL_ATTACH=1) with PROFILER_TEST_ATTACH_GATE=<file>, prints "GATE pid=<pid>"
once its GPU runtime is up (the attach thread only exists after HSA initialization) and waits for <file>. The driver
attaches rocprofv3 to that pid, waits for success or refusal, creates the file and lets the workload go on;
when the workload then prints "DETACH pid=<pid>" and waits for <file>.detached, the driver sends Enter to the attacher
(detach from the live process), creates <file>.detached and lets the workload exit. detach_ok is None when the target
ended before the detach. A detach counts as done only when rocprofv3 printed "Detaching from PID ... :: success" with no
"returned non-zero status" or "Detachment failed" line in its detach output and the target is still alive afterwards:
rocprofv3 can print ":: success" after a failed injected detach, and the session's records are then lost.
Output goes to <d>/rp/<pid>/ (-d rp/%pid%) and only the target's own folder is counted: processes the target starts
during the session can load the tool and write the same file names; their folders are listed in other_process_outputs.
Attach needs root under ptrace_scope=1, so outside a root shell the workload and the attacher both run with sudo (a root
attacher must not attach to a user's process). Both run in <d>: the profiler keeps temporary files in <cwd>/.rocprofv3,
and a root-owned one left in a shared directory makes later non-root runs from there abort.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

GATE_VAR = "PROFILER_TEST_ATTACH_GATE"
# ROCPROFILER_QUEUE_INTERPOSITION is passed whenever the caller's env has it, so a target run with sudo sees the same
# queue path as one run as root (callers that must not inherit it remove it from env)
PASS_ENV = (
    "PATH",
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "PYTHONPATH",
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
    "DEBUG_HIP_IGNORE_STREAM_PRIORITY",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "PYTHONDONTWRITEBYTECODE",
    "HF_HUB_OFFLINE",
    "ROCPROFILER_QUEUE_INTERPOSITION",
)
DETACH_ERROR = re.compile(r"returned non-zero status|Detachment failed|Traceback")
ATTACHER_ENV = ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH", "HOME", "PYTHONPATH")


def norm_kernel(name: str) -> str:
    """Kernel name without arguments and without the code-object descriptor suffix (.kd, ' [clone .kd]')."""
    return re.sub(r"(\.kd| \[clone \.kd\])$", "", name.split("(")[0])


def kernel_records(d) -> collections.Counter:
    """Kernel names (normalized) over every *kernel_trace.csv below d; a file that cannot be read to the end counts up
    to that point."""
    c: collections.Counter = collections.Counter()
    for f in Path(d).rglob("*kernel_trace.csv"):
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Kernel_Name") is None:
                        raise KeyError("Kernel_Name")
                    c[norm_kernel(r["Kernel_Name"])] += 1
        except (OSError, KeyError, csv.Error):
            pass
    return c


class _Reader(threading.Thread):
    def __init__(self, pipe):
        super().__init__(daemon=True)
        self.pipe, self.buf, self.lock = pipe, "", threading.Lock()
        self.start()

    def run(self):
        for chunk in iter(lambda: self.pipe.read(1), ""):
            with self.lock:
                self.buf += chunk

    def text(self):
        with self.lock:
            return self.buf

    def wait_for(self, pattern, timeout, done=None):
        rx, end = re.compile(pattern, re.M), time.time() + timeout
        while time.time() < end:
            m = rx.search(self.text())
            if m:
                return m
            if done is not None and done():
                self.join(2)  # the process ended: read what is still in the pipe
                return rx.search(self.text())
            time.sleep(0.05)
        return None


def need_sudo() -> bool:
    return os.geteuid() != 0


def _wrap(cmd, env, sudo):
    if not sudo:
        return cmd
    keep = {k: env[k] for k in PASS_ENV if k in env}
    keep.update(
        {
            k: v
            for k, v in env.items()
            if k.startswith(("PROFILER_TEST_", "ROCP_TOOL_ATTACH", "PYTORCH_", "TORCHINDUCTOR_"))
        }
    )
    keep.update({k: v for k, v in env.items() if os.environ.get(k) != v})  # everything the caller set or changed
    return ["sudo", "-n", "env"] + [f"{k}={v}" for k, v in keep.items()] + cmd


def _kill(p, sudo):
    if sudo:
        subprocess.run(["sudo", "-n", "pkill", "-9", "-s", str(p.pid)], capture_output=True)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=30)


def detach_console(attacher_txt):
    """(ok, reason) from rocprofv3's console of its detach: everything after its last "Detaching. Please wait" line (or,
    without it, after the attach's success line). A failed injected detach is logged there ("returned non-zero status")
    just before rocprofv3's own "Detaching from PID ... :: success", so the success line alone proves nothing."""
    i = attacher_txt.rfind("Detaching. Please wait")
    if i < 0:
        m = list(re.finditer(r"Attaching to PID \d+ .*:: success", attacher_txt))
        i = m[-1].end() if m else 0
    seg = attacher_txt[i:]
    if "Detaching from PID" not in seg:
        return False, "no_detach_line"
    err = DETACH_ERROR.search(seg)
    if err:
        return False, "error_line:" + err.group(0).replace(" ", "_")
    if not re.search(r"Detaching from PID .*:: success", seg):
        return False, "no_success_line"
    return True, ""


def detach_result(attacher_txt, alive_after, records, expect_records=True):
    """(ok, reason) of a detach from a live target: detach_console, the target alive afterwards and (expect_records)
    session records written."""
    ok, why = detach_console(attacher_txt)
    if not ok:
        return ok, why
    if not alive_after:
        return False, "target_ended_at_detach"
    if expect_records and not records:
        return False, "no_session_records_after_detach"
    return True, ""


def _owner_fix(d, sudo):
    if sudo:
        subprocess.run(["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], capture_output=True)


def run_with_attach(  # noqa: C901 - one timed attach/detach sequence, kept in order
    cmd,
    env,
    d,
    rocprofv3,
    rp_opts=("--kernel-trace",),
    timeout=900,
    sudo=None,
    preexec_fn=None,
    settle=0.0,
    expect_records=False,
):
    """Returns dict(rc, wall, txt, attach_status (0 = attached, >0 refused/failed, None = never reached the gate),
    attach_s, attach_msg, detach_ok (None if the target ended first), detach_error, detach_s, target_alive_at_detach,
    kernels (Counter of the target's own output), other_process_outputs, records_at_detach, attacher_txt)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    sudo = need_sudo() if sudo is None else sudo
    gate = d / "attach_gate"
    gate.unlink(missing_ok=True)
    env = dict(env, ROCP_TOOL_ATTACH="1", **{GATE_VAR: str(gate)})
    t0 = time.time()
    p = subprocess.Popen(
        _wrap(cmd, env, sudo),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        preexec_fn=preexec_fn,
        cwd=str(d),
    )
    out = _Reader(p.stdout)
    res = dict(attach_status=None, attach_s=None, attach_msg="", detach_ok=None, kernels=collections.Counter())
    m = out.wait_for(r"^GATE pid=(\d+)", 300, done=lambda: p.poll() is not None)
    a, pid = None, None
    if m:
        pid = int(m.group(1))
        acmd = [
            rocprofv3,
            "--attach",
            str(pid),
            "--attach-children=false",
            "-d",
            str(d / "rp" / "%pid%"),
            "-o",
            "run",
            "--output-format",
            "csv",
            "--attach-sync-output",
            *list(rp_opts),
        ]
        ta = time.time()
        aenv = {k: os.environ[k] for k in ATTACHER_ENV if k in os.environ}
        a = subprocess.Popen(
            _wrap(acmd, aenv, sudo),
            env=aenv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            cwd=str(d),
        )
        aout = _Reader(a.stdout)
        ok_rx = r"Attaching to PID \d+ .*:: success"
        am = aout.wait_for(
            ok_rx + r"|returned non-zero status (\d+)|Traceback|Error", 90, done=lambda: a.poll() is not None
        )
        if am and "success" not in am.group(0) and "status" not in am.group(0):
            # an error line may be a warning printed before the attach completes: refused only without success soon
            am = aout.wait_for(ok_rx, 5, done=lambda: a.poll() is not None) or am
        res["attach_s"] = round(time.time() - ta, 2)
        if am and "success" in am.group(0):
            res["attach_status"] = 0
        else:
            s = re.search(r"returned non-zero status (\d+)", aout.text())
            res["attach_status"] = int(s.group(1)) if s else -1
            lines = [x for x in aout.text().strip().splitlines() if x.strip()]
            res["attach_msg"] = (lines[-1] if lines else "")[:160]
        res["_aout"] = aout
    detached = Path(str(gate) + ".detached")
    detached.unlink(missing_ok=True)
    if res["attach_status"] != 0:
        detached.touch()
    elif settle:
        time.sleep(settle)
    gate.touch()
    end = t0 + timeout
    if a is not None and res["attach_status"] == 0:
        dm = out.wait_for(r"^DETACH pid=", max(1, end - time.time()), done=lambda: p.poll() is not None)
        res["target_alive_at_detach"] = bool(dm) and p.poll() is None
        td = time.time()
        try:
            a.stdin.write("\n")
            a.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            a.wait(timeout=180)
        except subprocess.TimeoutExpired:
            _kill(a, sudo)
        res["detach_s"] = round(time.time() - td, 2)
        if res["target_alive_at_detach"]:
            alive_after = p.poll() is None
            _owner_fix(d / "rp", sudo)
            n = sum(kernel_records(d / "rp" / str(pid)).values())
            ok, why = detach_result(res["_aout"].text(), alive_after, n, expect_records)
            res.update(detach_ok=ok, detach_error=why, records_at_detach=n)
        detached.touch()
    try:
        p.wait(timeout=max(10, end - time.time()))
        rc = p.returncode
    except subprocess.TimeoutExpired:
        _kill(p, sudo)
        rc = 124
    res["wall"] = time.time() - t0
    if a is not None and a.poll() is None:
        try:
            a.stdin.write("\n")
            a.stdin.flush()
            a.wait(timeout=120)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            _kill(a, sudo)
    _owner_fix(d, sudo)  # the target also ran as root in d (its .rocprofv3 too), attached or not
    rp = d / "rp"
    res["rp_dirs"] = sorted(x.name for x in rp.iterdir() if x.is_dir()) if rp.is_dir() else []
    if a is not None:
        res["kernels"] = kernel_records(rp / str(pid))
        res["other_process_outputs"] = [x for x in res["rp_dirs"] if x != str(pid)]
    if "_aout" in res:
        res["attacher_txt"] = res.pop("_aout").text()
    time.sleep(0.2)
    res.update(rc=rc, txt=out.text(), target_pid=pid)
    return res
