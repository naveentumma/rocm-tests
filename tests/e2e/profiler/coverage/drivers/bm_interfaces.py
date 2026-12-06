# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Interface map per profiler mode: system calls, KFD ioctls, threads, file descriptors, libraries, queues and driver
tracepoints, node side (strace; root or passwordless sudo for tracefs and debugfs).

  bm_interfaces.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [modes...]

Per mode prints ``== <mode> rc= wall_ms= launch_sync_ns=`` and the interface lines.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import os
from pathlib import Path
import re
import subprocess
import time

import labcommon as lc

TR = "/sys/kernel/tracing"
EVENTS = [
    "amdgpu/amdgpu_iv",
    "amdgpu/amdgpu_vm_flush",
    "amdgpu/amdgpu_device_wreg",
    "amdgpu/amdgpu_vm_bo_map",
    "amdkfd/kfd_evict_process_worker_start",
    "amdkfd/kfd_restore_process_worker_start",
    "amdkfd/kfd_map_memory_to_gpu_start",
]
KFD_IOCTL = {
    0x01: "GET_VERSION",
    0x02: "CREATE_QUEUE",
    0x03: "DESTROY_QUEUE",
    0x04: "SET_MEMORY_POLICY",
    0x05: "GET_CLOCK_COUNTERS",
    0x06: "GET_PROCESS_APERTURES",
    0x07: "UPDATE_QUEUE",
    0x08: "CREATE_EVENT",
    0x09: "DESTROY_EVENT",
    0x0A: "SET_EVENT",
    0x0B: "RESET_EVENT",
    0x0C: "WAIT_EVENTS",
    0x11: "SET_SCRATCH_BACKING_VA",
    0x12: "GET_TILE_CONFIG",
    0x13: "SET_TRAP_HANDLER",
    0x14: "GET_PROCESS_APERTURES_NEW",
    0x15: "ACQUIRE_VM",
    0x16: "ALLOC_MEMORY_OF_GPU",
    0x17: "FREE_MEMORY_OF_GPU",
    0x18: "MAP_MEMORY_TO_GPU",
    0x19: "UNMAP_MEMORY_FROM_GPU",
    0x1A: "SET_CU_MASK",
    0x1B: "GET_QUEUE_WAVE_STATE",
    0x1C: "GET_DMABUF_INFO",
    0x1D: "IMPORT_DMABUF",
    0x1E: "ALLOC_QUEUE_GWS",
    0x1F: "SMI_EVENTS",
    0x21: "SET_XNACK_MODE",
    0x22: "CRIU_OP",
    0x23: "AVAILABLE_MEMORY",
    0x24: "EXPORT_DMABUF",
    0x25: "RUNTIME_ENABLE",
    0x26: "DBG_TRAP",
    0x27: "CREATE_PROCESS",
    0x28: "PROFILER",
    0x80: "IPC_IMPORT_HANDLE",
    0x81: "IPC_EXPORT_HANDLE",
    0x84: "RLC_SPM",
    0x85: "PC_SAMPLE",
    0x87: "AIS_OP",
}


def prefix(v3: str, m: str, d: Path) -> tuple[list[str], dict]:
    o = ["-d", str(d), "-o", "run", "--"]
    pcs = ["--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap", "--pc-sampling-interval", "1000"]
    return {
        "bare": ([], {}),
        "kernel": ([v3, "--kernel-trace", *o], {}),
        "hip_runtime": ([v3, "--hip-runtime-trace", *o], {}),
        "sys_inline": ([v3, "--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False", *o], {}),
        "sys": ([v3, "--sys-trace", *o], {}),
        "pmc": ([v3, "--pmc", "SQ_WAVES", *o], {}),
        "pcs": ([v3, *pcs, *o], {"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"}),
        "att": ([v3, "--att", *o], {}),
        "spm": ([v3, "--spm-beta-enabled", "--spm", "SQ_WAVES", *o], {}),
    }[m]


def tee(path: str, value: str, env: dict) -> None:
    subprocess.run([*lc.sudo_prefix(), "tee", path], input=value, text=True, capture_output=True, env=env, check=False)


def ioctl_counts(path: Path) -> list[str]:
    c: collections.Counter = collections.Counter()
    for line in lc.read(path).splitlines():
        r = re.search(r"ioctl\(\d+, (0x[0-9a-f]+)", line)
        if not r:
            continue
        req = int(r.group(1), 16)
        typ, nr = (req >> 8) & 0xFF, req & 0xFF
        c[KFD_IOCTL.get(nr, hex(nr)) if typ == 0x4B else f"type{hex(typ)}_nr{hex(nr)}"] += 1
    return [f"{v} {k}" for k, v in c.most_common()]


def main() -> int:  # noqa: C901 - one section per interface
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("modes", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3, bench = f"{a.rocm}/bin/rocprofv3", f"{a.bin}/api_overhead_bench"
    strace = lc.which("strace", env) or "strace"
    if not os.access(bench, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={bench}")
        return 1
    hw = lc.Hw(a.hw)
    for mode in a.modes or ["bare", "kernel", "hip_runtime", "sys_inline", "sys", "pmc", "pcs", "att"]:
        if mode in ("pcs", "att", "spm") and not hw.modes(mode):
            lc.log(f"== {mode} skipped=unsupported({mode}_not_on_this_gpu)")
            continue
        d = lc.fresh_dir(out / mode)
        n = 200 if mode == "att" else 20000
        pre, extra = prefix(v3, mode, d / "t1")
        e = dict(env, **extra)
        lc.run(
            [strace, "-f", "-qq", "-c", "-o", str(d / "strace_summary.txt"), *pre, bench, "launch_sync", str(n // 10)],
            env=e,
            timeout=1800,
            out=d / "run_strace_c.log",
        )
        pre, extra = prefix(v3, mode, d / "t2")
        lc.run(
            [
                strace,
                "-f",
                "-qq",
                "-X",
                "raw",
                "-e",
                "trace=ioctl",
                "-o",
                str(d / "strace_ioctl.txt"),
                *pre,
                bench,
                "launch_sync",
                str(n // 10),
            ],
            env=e,
            timeout=1800,
            out=d / "run_strace_i.log",
        )
        for ev in EVENTS:
            tee(f"{TR}/events/{ev}/enable", "1", env)
        tee(f"{TR}/trace", "", env)
        tee(f"{TR}/tracing_on", "1", env)
        pre, extra = prefix(v3, mode, d / "t3")
        t0 = time.time()
        lf = open(d / "run.log", "w")  # noqa: SIM115 - closed below
        w = subprocess.Popen(
            [*pre, bench, "launch_sync", str(n)],
            env=dict(env, **extra),
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        lf.close()
        time.sleep(1.0)
        pid = w.pid if w.poll() is None else None
        threads = fds = libs = status = queues = ""
        if pid and Path(f"/proc/{pid}").is_dir():
            tc = collections.Counter(lc.read(t / "comm").strip() for t in Path(f"/proc/{pid}/task").glob("*"))
            threads = " ".join(f"{k}x{v}" for k, v in tc.most_common())
            fc: collections.Counter = collections.Counter()
            for fd in Path(f"/proc/{pid}/fd").glob("*"):
                with contextlib.suppress(OSError):
                    fc[re.sub(r"[0-9]+", "N", os.readlink(fd))] += 1
            fds = " ".join(f"{k}x{v}" for k, v in fc.most_common())
            maps = {x.split()[-1] for x in lc.read(f"/proc/{pid}/maps").splitlines() if len(x.split()) >= 6}
            libs = " ".join(
                sorted(
                    os.path.basename(x)
                    for x in maps
                    if re.search(r"rocprof|roctx|roctracer|aqlprofile|hsa-runtime|amdhip|register", x)
                )
            )
            status = " ".join(x for x in lc.read(f"/proc/{pid}/status").splitlines() if re.match(r"VmRSS|Threads", x))
            _rc, mq, _ = lc.capture([*lc.sudo_prefix(), "cat", "/sys/kernel/debug/kfd/mqds"], env=env, timeout=60)
            qc: collections.Counter = collections.Counter()
            cur = None
            for x in mq.splitlines():
                if x.startswith("Process "):
                    cur = x.split()[1]
                elif "queue on device" in x and cur == str(pid):
                    qc[" ".join(x.split()[:2])] += 1
            queues = " ".join(f"{v} {k}" for k, v in qc.items())
        rc = lc.shell_rc(w.wait())
        t1 = time.time()
        tee(f"{TR}/tracing_on", "0", env)
        _rc, tr, _ = lc.capture([*lc.sudo_prefix(), "cat", f"{TR}/trace"], env=env, timeout=120)
        tpc: collections.Counter = collections.Counter()
        for x in tr.splitlines():
            if x.startswith("#"):
                continue
            m = next((f[:-1] for f in x.split() if re.match(r"^[a-z_0-9]+:$", f)), None)
            if m:
                tpc[m] += 1
        for ev in EVENTS:
            tee(f"{TR}/events/{ev}/enable", "0", env)
        b = re.search(r"ns_per_op=([0-9.]*)", lc.read(d / "run.log"))
        lc.log(f"== {mode} rc={rc} wall_ms={int((t1 - t0) * 1000)} launch_sync_ns={b.group(1) if b else 'NA'}")
        lc.log(f"   ioctls: {';'.join(ioctl_counts(d / 'strace_ioctl.txt')[:8])}")
        sc = [x.split() for x in lc.read(d / "strace_summary.txt").splitlines()[2:]]
        lc.log(f"   syscalls(top): {' '.join(f'{p[-1]}={p[3]}' for p in sc if len(p) >= 5 and p[-1] != 'total')[:400]}")
        lc.log(f"   threads: {threads}")
        lc.log(f"   fds: {fds}")
        lc.log(f"   libs: {libs}")
        lc.log(f"   queues: {queues} {status}")
        lc.log(f"   tracepoints: {';'.join(f'{v} {k}' for k, v in tpc.most_common(8))}")
        for t in ("t1", "t2", "t3"):
            lc.rm(d / t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
