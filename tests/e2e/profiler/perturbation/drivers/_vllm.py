# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM server helpers of the serving drivers (node side, standard library only).

Server.start(): `vllm serve` in its own session with every given GPU visible, HF_HUB_OFFLINE=1 and TMPDIR behind a
short link (vLLM's IPC sockets live in TMPDIR and a socket path may not exceed 107 characters); wait(): /health until
200 (fails when the server exits); stop(): SIGINT to the group (profilers write), then SIGKILL of the session after
`stop_s`.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import tempfile
import time
import urllib.request

import _node as n


def hub_env(hub: str) -> dict:
    return {"HF_HUB_CACHE": hub} if hub else {}


class Server:
    def __init__(self, work: str, tag: str, port: int, hub: str) -> None:
        self.work, self.tag, self.port, self.hub = work, tag, port, hub
        self.proc = None
        self.link = ""
        self.log = f"{work}/{tag}_server.log"

    def start(self, vllm: list, serve_args: list, prefix=(), env=None, unset=()) -> None:
        tmp = f"{self.work}/vllm_tmpdir"
        os.makedirs(tmp, exist_ok=True)
        link = tempfile.mkdtemp(prefix="rtv")  # a short path: vLLM's IPC sockets live in TMPDIR
        os.rmdir(link)
        os.symlink(tmp, link)
        self.link = link
        e = {"HF_HUB_OFFLINE": "1", "TMPDIR": link, **hub_env(self.hub), **(env or {})}
        self.proc = n.start(
            [*prefix, *vllm, "serve", *serve_args, "--port", str(self.port)], self.log, env=e, unset=unset
        )

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=10) as r:  # nosec B310
                return r.status == 200
        except OSError:
            return False

    def wait(self, limit: float = 1800.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            if self.healthy():
                n.log(f"{self.tag}: up after {round(time.monotonic() - t0)} s")
                return True
            if self.proc.poll() is not None:
                n.log(f"{self.tag}: server exited during start-up")
                return False
            time.sleep(10)
        return False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def group_pids(self) -> list:
        if self.proc is None:
            return []
        try:
            out = subprocess.run(["pgrep", "-s", str(self.proc.pid)], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [int(x) for x in out.split()]

    def rss_mb(self) -> int:
        tot = 0
        for p in self.group_pids():
            for line in n.read(f"/proc/{p}/status").splitlines():
                if line.startswith("VmRSS:"):
                    tot += int(line.split()[1])
        return tot // 1024

    def gpu_pids(self) -> list:
        out = []
        for p in self.group_pids():
            with contextlib.suppress(OSError):
                if any(os.readlink(f"/proc/{p}/fd/{fd}") == "/dev/kfd" for fd in os.listdir(f"/proc/{p}/fd")):
                    out.append(p)
        return out

    def stop(self, stop_s: float = 300.0) -> None:
        if self.proc is None:
            return
        t0 = time.monotonic()
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGINT)
        while time.monotonic() - t0 < stop_s and any(n.alive(p) for p in self.group_pids()):
            time.sleep(1)
        for p in self.group_pids():
            n.signal_pid(p, signal.SIGKILL)
        n.wait(self.proc, 60)
        n.log(f"{self.tag}: stopped after {round(time.monotonic() - t0)} s")
        self.proc = None
        if self.link:
            with contextlib.suppress(OSError):
                os.unlink(self.link)
