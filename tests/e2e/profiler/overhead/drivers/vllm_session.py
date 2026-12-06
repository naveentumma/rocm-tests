#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One vLLM serving session: start servers, wait for /health, run the steps, stop the servers; prints one JSON line.

  vllm_session.py --spec '<json>'

spec: {"servers": [{"argv": [...], "env": {...}, "unset": [...], "log": path, "port": p}], "start_timeout": s,
       "steps": [{"tag": t, "run": [...], "timeout": s} | {"tag": t, "post": url}], "stop_timeout": s}
Each server runs in its own session (setsid). Steps run only when every server answered /health with 200; a step's
"run" output is kept in <log of server 0>.<tag>.log and its first LOAD line returned. Stop: SIGINT to each server's
process group (profilers write their output), then after stop_timeout SIGKILL to the group and to every process left
in its session. Result: {"started", "start_s", "steps": {tag: {...}}, "stop_s", "left": [pids], "exited": [server
indices that exited during start-up]}.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def http(url: str, method: str = "GET", timeout: float = 600.0) -> int:
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - a local test server URL
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def session_pids(sid: int) -> list[int]:
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[3]) == sid and fields[0] != "Z":
            out.append(int(d))
    return out


def start(servers: list[dict]) -> list[subprocess.Popen]:
    procs = []
    for s in servers:
        env = {k: v for k, v in os.environ.items() if k not in set(s.get("unset", []))}
        env.update(s.get("env", {}))
        with open(s["log"], "w") as log:
            procs.append(
                subprocess.Popen(s["argv"], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            )
    return procs


def wait_up(servers: list[dict], procs: list[subprocess.Popen], limit: float) -> tuple[bool, list[int]]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        exited = [i for i, p in enumerate(procs) if p.poll() is not None]
        if exited:
            return False, exited
        up = sum(1 for s in servers if http(f"http://127.0.0.1:{s['port']}/health", timeout=10) == 200)
        if up == len(servers):
            return True, []
        print(f"[vllm_session] {up} of {len(servers)} servers up after {time.monotonic() - t0:.0f} s", flush=True)
        time.sleep(10)
    return False, []


def stop(procs: list[subprocess.Popen], limit: float) -> list[int]:
    for p in procs:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGINT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit and any(session_pids(p.pid) for p in procs):
        time.sleep(1)
    for p in procs:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        for pid in session_pids(p.pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(30)
    time.sleep(2)
    return sorted({pid for p in procs for pid in session_pids(p.pid)})


def run_steps(spec: dict) -> dict:
    res: dict = {}
    base = spec["servers"][0]["log"]
    for st in spec.get("steps", []):
        tag = st["tag"]
        t0 = time.monotonic()
        if "post" in st:
            res[tag] = {"http": http(st["post"], "POST", st.get("timeout", 3600)), "seconds": 0.0}
        else:
            log = f"{base}.{tag}.log"
            with open(log, "w") as fh:
                try:
                    rc = subprocess.call(
                        st["run"], stdout=fh, stderr=subprocess.STDOUT, timeout=st.get("timeout", 3600)
                    )
                except subprocess.TimeoutExpired:
                    rc = 124
            with open(log, errors="replace") as fh:
                line = next((x.strip() for x in fh if x.startswith("LOAD")), "")
            res[tag] = {"rc": rc, "load": line}
        res[tag]["seconds"] = round(time.monotonic() - t0, 1)
        print(f"[vllm_session] {tag}: {res[tag]}", flush=True)
    return res


def main(argv: list[str]) -> int:
    spec = json.loads(argv[argv.index("--spec") + 1])
    servers = spec["servers"]
    out: dict = {"started": False, "steps": {}, "exited": []}
    t0 = time.monotonic()
    procs = start(servers)
    try:
        ok, exited = wait_up(servers, procs, float(spec.get("start_timeout", 1800)))
        out.update(started=ok, exited=exited, start_s=round(time.monotonic() - t0, 1))
        print(f"[vllm_session] started={ok} after {out['start_s']} s exited={exited}", flush=True)
        if ok:
            out["steps"] = run_steps(spec)
    finally:
        t1 = time.monotonic()
        out["left"] = stop(procs, float(spec.get("stop_timeout", 300)))
        out["stop_s"] = round(time.monotonic() - t1, 1)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
