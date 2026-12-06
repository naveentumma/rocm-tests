# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side process orchestration of the fidelity cases. Each subcommand prints one PROFILER_NODE_RESULT JSON line.

fidelity_driver.py iv --seconds S --log L -- CMD...
    Counts amdgpu_iv tracepoint hits per (client, source) with bpftrace (root or sudo -n) for S seconds around CMD
    (started once bpftrace attached; CMD limited to 120 s). Result: ready, counts {"client,source": n}, rc, output.
fidelity_driver.py fault --seconds S --go G --log L -- CMD...
    Starts CMD (with HSA_XNACK=1 in its environment) gated on file G, so its pid is known before the probe: counts
    kfd_smi_event_page_fault_start calls of that process with bpftrace when root or sudo -n and bpftrace exist, then
    releases the gate and waits up to 300 s for CMD. Result: probe (attached / why not), ref, rc, output.
fidelity_driver.py churn --neighbour-log NL --log L [--neighbour] -- CMD... -- NEIGHBOUR...
    Runs CMD (limit 900 s); with --neighbour, NEIGHBOUR is started again 100 ms after each exit until CMD ends.
    Result: rc, output, neighbour_runs, neighbour_output (last part).
fidelity_driver.py parallel --log-prefix P --gpus 0,1,.. -- CMD...
    Runs CMD once per GPU at the same time (ROCR_VISIBLE_DEVICES=<gpu> each). Result: wall_s, rcs, outputs.
  fidelity_driver.py maxrss --timeout T --log L [--unset VAR]... -- CMD...
      Runs CMD and reports the maximum resident set size of it and its waited-for descendants (wait4), as
      /usr/bin/time %M does. Result: rc, maxrss_kb, wall_s, output.
  fidelity_driver.py watch --log L --stall S --max M [--set VAR=VALUE]... -- CMD...
      Runs CMD; when L stops growing for S seconds (hung) or after M seconds it is killed with every descendant, a hung
      one after gdb saved each descendant's thread stacks (L.gdb_<pid>.txt; root or sudo -n and gdb). Result: rc (124
      when killed), hung, stack_files, output.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import threading
import time

MARKER = "PROFILER_NODE_RESULT "
NEIGHBOUR_SEP = "::neighbour::"
IV_BT = """tracepoint:amdgpu:amdgpu_iv { @iv[args->client_id, args->src_id] = count(); }
interval:ms:200 /@ready == 0/ { printf("READY\\n"); @ready = 1; }
interval:s:1 /@ready == 1/ { @secs = @secs + 1; if (@secs >= $1) { exit(); } }
"""
FAULT_BT = """#include <linux/sched.h>
kprobe:kfd_smi_event_page_fault_start /((struct task_struct *)arg1)->tgid == $2/ { @f = count(); }
interval:ms:200 /@r == 0/ { printf("READY\\n"); @r = 1; }
interval:s:1 /@r == 1/ { @s = @s + 1; if (@s >= $1) { exit(); } }
"""


def emit(res: dict) -> None:
    print(MARKER + json.dumps(res), flush=True)


def no_core() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def sudo() -> list[str] | None:
    """[] for root, ["sudo", "-n"] with passwordless sudo, None otherwise."""
    if os.geteuid() == 0:
        return []
    try:
        ok = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    return ["sudo", "-n"] if ok else None


def read(path: Path, n: int = 200000) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except OSError:
        return ""


def wait_ready(log: Path, limit_s: float) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if "READY" in read(log):
            return True
        time.sleep(0.1)
    return "READY" in read(log)


def run_logged(cmd: list[str], log: Path, timeout: float, env: dict | None = None) -> int:
    with open(log, "w") as fh:
        p = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=no_core, env=env
        )
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return 124


def bpftrace_start(script: str, args: list[str], out: Path) -> tuple[subprocess.Popen | None, str]:
    pre = sudo()
    bt = shutil.which("bpftrace")
    if pre is None:
        return None, "no root or passwordless sudo"
    if not bt:
        return None, "bpftrace not found"
    f = out.with_suffix(".bt")
    f.write_text(script)
    fh = open(out, "w")  # noqa: SIM115 - kept open for bpftrace's lifetime
    return subprocess.Popen([*pre, bt, str(f), *args], stdout=fh, stderr=subprocess.STDOUT), ""


def cmd_iv(a) -> dict:
    log, bt_out = Path(a.log), Path(a.log + ".bt.txt")
    bt, why = bpftrace_start(IV_BT, [str(a.seconds)], bt_out)
    if bt is None:
        return {"ready": False, "why": why}
    if not wait_ready(bt_out, 40):
        bt.kill()
        return {"ready": False, "why": " ".join(read(bt_out)[:120].split())}
    rc = run_logged(a.cmd, log, 120)
    bt.wait()
    counts = {f"{c},{s}": int(n) for c, s, n in re.findall(r"^@iv\[(\d+), (\d+)\]: (\d+)", read(bt_out), re.M)}
    return {"ready": True, "rc": rc, "counts": counts, "output": read(log)}


def cmd_fault(a) -> dict:
    log, bt_out, go = Path(a.log), Path(a.log + ".bt.txt"), Path(a.go)
    go.unlink(missing_ok=True)
    env = {**os.environ, "HSA_XNACK": "1"}
    fh = open(log, "w")  # noqa: SIM115 - kept open for the application's lifetime
    gate = 'while [ ! -e "$0" ]; do sleep 0.1; done; exec "$@"'
    p = subprocess.Popen(
        ["sh", "-c", gate, str(go), *a.cmd],
        stdout=fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        preexec_fn=no_core,
    )
    bt, why = bpftrace_start(FAULT_BT, [str(a.seconds), str(p.pid)], bt_out)
    if bt is not None and not wait_ready(bt_out, 60):
        why = "bpftrace did not attach: " + " ".join(read(bt_out)[:200].split())
        bt.kill()
        bt = None
    go.touch()
    for _ in range(300):
        if p.poll() is not None:
            break
        time.sleep(1)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
    rc = p.wait()
    ref = None
    if bt is not None:
        bt.wait()
        m = re.search(r"^@f: (\d+)", read(bt_out), re.M)
        ref = int(m.group(1)) if m else 0
    return {"pid": p.pid, "probe": "attached" if bt is not None else why, "ref": ref, "rc": rc, "output": read(log)}


def cmd_churn(a) -> dict:
    main, nb = a.cmd, a.neighbour_cmd
    stop = threading.Event()
    runs = [0]
    nlog = Path(a.neighbour_log)

    def neighbour() -> None:
        with open(nlog, "a") as fh:
            while not stop.is_set():
                subprocess.run(nb, stdout=fh, stderr=subprocess.STDOUT, check=False, preexec_fn=no_core)
                runs[0] += 1
                time.sleep(0.1)

    t = threading.Thread(target=neighbour) if a.neighbour else None
    if t:
        t.start()
    rc = run_logged(main, Path(a.log), 900)
    stop.set()
    if t:
        t.join()
    return {"rc": rc, "output": read(Path(a.log)), "neighbour_runs": runs[0], "neighbour_output": read(nlog, 20000)}


def cmd_parallel(a) -> dict:
    gpus = [g for g in a.gpus.split(",") if g]
    t0 = time.monotonic()
    procs = []
    for g in gpus:
        env = {**os.environ, "ROCR_VISIBLE_DEVICES": g}
        fh = open(f"{a.log_prefix}_{g}.log", "w")  # noqa: SIM115 - closed after wait
        cmd = [x.replace("{gpu}", g) for x in a.cmd]
        procs.append((g, fh, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core)))
    rcs = {}
    for g, fh, p in procs:
        rcs[g] = p.wait()
        fh.close()
    wall = round(time.monotonic() - t0, 3)
    return {"wall_s": wall, "rcs": rcs, "outputs": {g: read(Path(f"{a.log_prefix}_{g}.log"), 4000) for g in gpus}}


def cmd_maxrss(a) -> dict:
    env = dict(os.environ)
    for k in a.unset or []:
        env.pop(k, None)
    t0 = time.monotonic()
    with open(a.log, "w") as fh:
        p = subprocess.Popen(a.cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core)
        timer = threading.Timer(a.timeout, lambda: p.kill())
        timer.start()
        _, status, ru = os.wait4(p.pid, 0)
        timer.cancel()
    rc = os.waitstatus_to_exitcode(status)
    return {"rc": rc, "maxrss_kb": ru.ru_maxrss, "wall_s": round(time.monotonic() - t0, 3), "output": read(Path(a.log))}


def descendants(root: int) -> list[int]:
    """root and every process below it (from /proc/<pid>/stat ppid fields)."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def cmd_watch(a) -> dict:
    """Run CMD with its output in LOG; when LOG stops growing for STALL s (or after MAX s) kill it, after saving every
    descendant's thread stacks with gdb (root or sudo -n) when it hung."""
    log = Path(a.log)
    env = dict(os.environ, **dict(kv.split("=", 1) for kv in a.set or []))
    with open(log, "w") as fh:
        p = subprocess.Popen(a.cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core)
        last, still, t, hung, killed = -1, 0, 0, False, False
        while p.poll() is None:
            time.sleep(1)
            t += 1
            sz = log.stat().st_size if log.exists() else 0
            still, last = (still + 1, last) if sz == last else (0, sz)
            if still >= a.stall or t >= a.max:
                if p.poll() is not None:
                    break
                hung = still >= a.stall
                victims = descendants(p.pid)
                pre, gdb = sudo(), shutil.which("gdb")
                if hung and gdb and pre is not None:
                    for v in victims:
                        with open(f"{a.log}.gdb_{v}.txt", "w") as g:
                            subprocess.run(
                                [*pre, "timeout", "60", gdb, "-p", str(v), "-batch", "-ex", "thread apply all bt"],
                                stdout=g,
                                stderr=subprocess.STDOUT,
                                check=False,
                            )
                for v in victims:
                    try:
                        os.kill(v, signal.SIGKILL)
                    except PermissionError:
                        if pre is not None:
                            subprocess.run([*pre, "kill", "-KILL", str(v)], capture_output=True, check=False)
                    except OSError:
                        pass
                killed = True
                break
        rc = p.wait()
    stacks = sorted(str(f) for f in log.parent.glob(log.name + ".gdb_*.txt"))
    return {"rc": 124 if killed else rc, "hung": hung, "stack_files": len(stacks), "output": read(log, 20000)}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("watch")
    s.add_argument("--log", required=True)
    s.add_argument("--stall", type=int, required=True)
    s.add_argument("--max", type=int, required=True)
    s.add_argument("--set", action="append", help="VAR=VALUE for the command's environment")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("iv")
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--log", required=True)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("fault")
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--go", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("churn")
    s.add_argument("--log", required=True)
    s.add_argument("--neighbour-log", required=True)
    s.add_argument("--neighbour", action="store_true")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("parallel")
    s.add_argument("--log-prefix", required=True)
    s.add_argument("--gpus", required=True)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("maxrss")
    s.add_argument("--timeout", type=float, required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--unset", action="append")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if a.step == "churn":
        i = cmd.index(NEIGHBOUR_SEP)
        cmd, a.neighbour_cmd = cmd[:i], cmd[i + 1 :]
    a.cmd = cmd
    steps = {"iv": cmd_iv, "fault": cmd_fault, "churn": cmd_churn, "parallel": cmd_parallel, "maxrss": cmd_maxrss}
    steps["watch"] = cmd_watch
    emit(steps[a.step](a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
