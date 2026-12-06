# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One run of fork_flush raise for the fork-during-signal-flush case (node side, standard library only).

  fork_flush_driver.py --bin B --log L --kernels K --want N [--check-only] [-- PREFIX...]

Runs PREFIX + [B, raise, K] in its own session (SIGKILL to the session after 180 s), waits 5 s, then looks for
fork_flush processes of this binary that are still alive (children stuck after the run) and whether they hold
/dev/kfd, keeps the first one's thread stacks (gdb through sudo -n, else as this user), kills them. --check-only only
reports leftovers already running. Prints ``PROFILER_NODE_RESULT <json>``: rc, leftover count, holding_kfd,
fork_step_ok, the RESULT line, the stack file.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def leftovers(binary):
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if (d / "comm").read_text().strip() == "fork_flush" and os.readlink(d / "exe") == binary:
                out.append(int(d.name))
        except OSError:
            pass
    return sorted(out)


def holds_kfd(pid):
    try:
        return any(os.readlink(f"/proc/{pid}/fd/{fd}") == "/dev/kfd" for fd in os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return False


def run_group(cmd, log, limit):
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            for k in (["kill", "-KILL", "--", f"-{p.pid}"], ["sudo", "-n", "kill", "-KILL", "--", f"-{p.pid}"]):
                subprocess.run(k, capture_output=True)
            p.wait()
            return p.returncode


def one(a, prefix):
    binary = os.path.realpath(a.bin)
    rc = run_group([*prefix, binary, "raise", str(a.kernels)], a.log, 180)
    rc = 128 - rc if rc < 0 else rc  # as the shell reports a signal (143 = SIGTERM)
    time.sleep(5)
    left = leftovers(binary)
    kfd = sum(1 for p in left if holds_kfd(p))
    txt = Path(a.log).read_text(errors="replace")
    res_line = next(iter(re.findall(r"^RESULT.*$", txt, re.M)), "")
    ok = False
    if res_line:
        ok = f" forks={a.want} " in f" {res_line} " and " fork_errors=0 " in f" {res_line} "
    elif rc == 143 and re.search(r"^STEP raised SIGTERM", txt, re.M):
        ok = True
    stack = ""
    if left:
        stack = f"{a.log[:-4] if a.log.endswith('.log') else a.log}_child_{left[0]}_stack.txt"
        bt = ["gdb", "-p", str(left[0]), "-batch", "-ex", "thread apply all bt"]
        r = subprocess.run(["sudo", "-n", *bt], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            r = subprocess.run(bt, capture_output=True, text=True, timeout=120)
        Path(stack).write_text(r.stdout + r.stderr)
        for p in left:
            with contextlib.suppress(OSError):
                os.kill(p, signal.SIGKILL)
        time.sleep(1)
    sdk_fork = bool(stack) and "create_forked_callback_threads" in Path(stack).read_text(errors="replace")
    return {
        "rc": rc,
        "left": len(left),
        "kfd": kfd,
        "fork_step_ok": ok,
        "result": res_line,
        "stack_in_sdk_fork_handler": sdk_fork,
        "stack_file": stack,
    }


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--kernels", type=int, default=1000)
    ap.add_argument("--want", type=int, default=400)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("prefix", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    prefix = a.prefix[1:] if a.prefix[:1] == ["--"] else a.prefix
    res = {"left": len(leftovers(os.path.realpath(a.bin)))} if a.check_only else one(a, prefix)
    sys.stdout.write("\nPROFILER_NODE_RESULT " + json.dumps(res, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
