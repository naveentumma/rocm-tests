# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side helper of the profiler tests: bounded runs, output scans, GPU process checks, hardware facts.

Runs on the GPU node with the system Python (3.8 or newer, standard library only). The controller stages this
directory and calls one subcommand per step; every subcommand prints ``PROFILER_NODE_RESULT <json>`` as its last line.

  profiler_node.py [--path-prepend DIR] run --timeout S [--no-core] [--kfd-wait S] [--log F] [--scan DIR]
                   [--scan-opts JSON] [--rm PATH ...] -- CMD ...
  profiler_node.py scan DIR [--scan-opts JSON]
  profiler_node.py gpu-procs [--exclude PID ...]
  profiler_node.py hw-profile
  profiler_node.py facts
  profiler_node.py attach-session --spec JSON

``run`` starts CMD in its own session, echoes its output, kills the whole process group (and every descendant it saw)
on timeout or when it is itself terminated, then waits until none of those processes is listed as a GPU (KFD) process.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

MARKER = "PROFILER_NODE_RESULT "
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
INIT_PIDNS_INO = 0xEFFFFFFC
DEFAULT_IGNORED_PROCS = "gpuagent"  # a site monitoring agent that keeps the driver open
PROFILER_ENV = re.compile(
    r"^(LD_PRELOAD|HSA_TOOLS_LIB|ROCP_TOOL_LIBRARIES|ROCP_TOOL_ATTACH|ROCPROF\w*|ROCPROFILER\w*|"
    r"KINETO\w*|AMD_LOG_LEVEL)$"
)


def emit(result: dict) -> None:
    """Print the result line the controller parses (on a line of its own)."""
    sys.stdout.write("\n" + MARKER + json.dumps(result, sort_keys=True) + "\n")
    sys.stdout.flush()


def no_core() -> None:
    """preexec_fn: no core files (a GPU fault core is several GB)."""
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


# ---------------------------------------------------------------- processes


def _stat(pid: int) -> tuple[int, int, int] | None:
    """(ppid, pgrp, session) of pid, or None."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[1]), int(fields[2]), int(fields[3])
    except (OSError, IndexError, ValueError):
        return None


def descendants(root: int, known: set[int]) -> set[int]:
    """Processes in root's session or below root or below an already known descendant."""
    table = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            st = _stat(int(d.name))
            if st:
                table[int(d.name)] = st
    found = {root} | {p for p in known if p in table}
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _pgrp, sess) in table.items():
            if pid not in found and (ppid in found or sess == root):
                found.add(pid)
                changed = True
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return Path(f"/proc/{pid}").exists() and not _zombie(pid)


def _zombie(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return False


def kill_tree(pgid: int, pids: set[int]) -> list[int]:
    """SIGKILL the process group and every listed pid; returns the pids it could not signal (other users)."""
    denied = []
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    for pid in sorted(pids):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            denied.append(pid)
    return denied


def kfd_sysfs_pids() -> set[int]:
    return {int(p.name) for p in KFD_PROC.glob("*") if p.name.isdigit()} if KFD_PROC.exists() else set()


def wait_kfd_clear(pids: set[int], limit: float) -> list[int]:
    """Wait until none of pids is a KFD process (or alive with that entry); returns those still listed."""
    end = time.monotonic() + limit
    while True:
        left = sorted(p for p in kfd_sysfs_pids() & pids)
        if not left or time.monotonic() >= end:
            return left
        time.sleep(0.5)


# ---------------------------------------------------------------- run


def cmd_run(a: argparse.Namespace) -> int:  # noqa: C901 - start, watch, kill, report
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        emit({"error": "no command"})
        return 2
    log = open(a.log, "wb") if a.log else None  # noqa: SIM115 - closed below, also on the signal path
    t0 = time.monotonic()
    try:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if a.stderr_after else subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=no_core if a.no_core else None,
        )
    except OSError as e:
        emit({"rc": 127, "error": f"{e.__class__.__name__}: {e}", "timed_out": False, "duration": 0.0})
        return 0
    seen: set[int] = {p.pid}
    state = {"terminated": False}
    err_chunks: list[bytes] = []

    def pump() -> None:
        assert p.stdout is not None
        for chunk in iter(lambda: p.stdout.read1(65536), b""):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            if log:
                log.write(chunk)

    def pump_err() -> None:
        assert p.stderr is not None
        for chunk in iter(lambda: p.stderr.read1(65536), b""):
            err_chunks.append(chunk)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    th_err = threading.Thread(target=pump_err, daemon=True)
    if a.stderr_after:
        th_err.start()

    def finish(rc: int, timed_out: bool, kfd_wait: float) -> None:
        th.join(5)
        if a.stderr_after:
            th_err.join(5)
            err = b"".join(err_chunks)  # the command's stdout, then its stderr (as stdout + stderr of capture_output)
            sys.stdout.buffer.write(err)
            sys.stdout.buffer.flush()
            if log:
                log.write(err)
        if log:
            log.close()
        left = wait_kfd_clear(seen, kfd_wait)
        res = {
            "rc": rc,
            "timed_out": timed_out,
            "terminated": state["terminated"],
            "duration": round(time.monotonic() - t0, 2),
            "pids": sorted(seen),
            "kfd_leftover": left,
        }
        if a.scan and not state["terminated"]:
            res["scan"] = scan(Path(a.scan), json.loads(a.scan_opts or "{}"))
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            for path in a.rm or []:
                rm_tree(Path(path))
        emit(res)

    def on_signal(signum, _frame) -> None:
        state["terminated"] = True
        kill_tree(p.pid, descendants(p.pid, seen))
        finish(128 + signum, False, 0.0)
        os._exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)
    timed_out = False
    end = t0 + a.timeout
    while p.poll() is None:
        seen |= descendants(p.pid, seen)
        if time.monotonic() > end:
            timed_out = True
            break
        time.sleep(0.2)
    seen |= descendants(p.pid, seen)
    if timed_out:
        kill_tree(p.pid, seen)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=60)
        rc = 124
    else:
        rc = p.returncode
        # the leader exited: processes it left in its group (or below it) are killed as well, unless the test inspects
        # them itself (--keep-stragglers)
        stragglers = {x for x in seen if x != p.pid and alive(x)}
        if stragglers and not a.keep_stragglers:
            kill_tree(p.pid, stragglers)
    finish(rc, timed_out, a.kfd_wait)
    return 0


def rm_tree(path: Path) -> None:
    """Remove path; directories left read-only by a test are made writable first."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        for d in [path, *path.rglob("*")]:
            if d.is_dir() and not d.is_symlink():
                with contextlib.suppress(OSError):
                    d.chmod(0o755)
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


# ---------------------------------------------------------------- scan


def kernel_names(files: list[Path]) -> tuple[dict, list[str]]:
    """Raw Kernel_Name counts over rocprofv3 kernel-trace CSV files. A file that cannot be read to the end counts up to
    that point and is listed in the second value."""
    c: collections.Counter = collections.Counter()
    bad = []
    for f in files:
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Kernel_Name") is None:
                        raise KeyError("Kernel_Name")
                    c[r["Kernel_Name"]] += 1
        except (OSError, KeyError, csv.Error) as e:
            bad.append(f"{f}: {e.__class__.__name__}: {e}")
    return dict(c), bad


def start_timestamps(f: Path) -> list[int]:
    with open(f, newline="", errors="replace") as fh:
        return [int(x["Start_Timestamp"]) for x in csv.DictReader(fh) if x.get("Start_Timestamp", "").isdigit()]


def rocpd_counts(db: Path, tables) -> dict:
    out = {}
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            for t in tables:
                try:
                    out[t] = c.execute(f"select count(*) from {t}").fetchone()[0]  # nosec B608 - fixed table names
                except sqlite3.Error as e:
                    out[t] = f"error: {e}"
    except sqlite3.Error as e:
        out = {t: f"error: {e}" for t in tables}
    return out


def att_waves(d: Path, kernel: str) -> tuple[int | None, int | None]:
    """Hit counts of the kernel's first instruction (waves started on the traced CUs) and of its s_endpgm (waves seen to
    the end) in the thread-trace decoder's stats CSVs; None when nothing was decoded."""
    started = ended = None
    for f in d.rglob("stats_ui_output_agent_*_dispatch_*.csv"):
        take = first = False
        with open(f, errors="replace") as fh:
            for r in csv.DictReader(fh):
                ins = r.get("Instruction", "")
                if ins.startswith("; "):
                    take, first = kernel in r.get("Source", ""), True
                    continue
                if not take:
                    continue
                if first:
                    started, first = (started or 0) + int(r.get("Hitcount") or 0), False
                if ins.startswith("s_endpgm"):
                    ended = (ended or 0) + int(r.get("Hitcount") or 0)
    return started, ended


def scan(d: Path, opts: dict) -> dict:
    """What a test needs from a profiler output directory, read on the node. opts: kernel_names (default true),
    csv_lines (lines minus the header of every CSV whose name ends with one of the given suffixes), rocpd_tables
    (count(*) per table of every .db), timestamps (Start_Timestamp lists of CSVs with these suffixes), att_kernel, sizes
    (bytes per file)."""
    if not d.exists():
        return {"exists": False}
    files = sorted(p for p in d.rglob("*") if p.is_file())
    rel = [str(p.relative_to(d)) for p in files]
    res: dict = {"exists": True, "files": rel[:5000], "subdirs": sorted(p.name for p in d.iterdir() if p.is_dir())}
    if opts.get("sizes"):
        res["sizes"] = {r: p.stat().st_size for r, p in zip(rel, files, strict=True)}
    if opts.get("kernel_names", True):
        ktrace = [p for p in files if p.name.endswith("kernel_trace.csv")]
        res["kernel_names"], res["unreadable"] = kernel_names(ktrace)
    res["csv_lines"] = {}
    for suffix in opts.get("csv_lines", []):
        for p in files:
            if p.name.endswith(suffix):
                with open(p, errors="replace") as fh:
                    res["csv_lines"][str(p.relative_to(d))] = max(0, sum(1 for _ in fh) - 1)
    tables = opts.get("rocpd_tables", [])
    res["rocpd"] = (
        {str(p.relative_to(d)): rocpd_counts(p, tables) for p in files if p.suffix == ".db"} if tables else {}
    )
    res["timestamps"] = {}
    for suffix in opts.get("timestamps", []):
        for p in files:
            if p.name.endswith(suffix):
                res["timestamps"][str(p.relative_to(d))] = start_timestamps(p)
    if opts.get("att_kernel"):
        res["att_sizes"] = [p.stat().st_size for p in files if p.suffix == ".att"]
        res["att_waves"] = list(att_waves(d, opts["att_kernel"]))
    return res


def cmd_scan(a: argparse.Namespace) -> int:
    emit(scan(Path(a.dir), json.loads(a.scan_opts or "{}")))
    return 0


# ---------------------------------------------------------------- GPU processes and facts


def sudo_n_ok() -> bool:
    if os.geteuid() == 0:
        return True
    try:
        return subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def in_child_pidns() -> bool:
    """True in a container's pid namespace: KFD sysfs names processes by host pid, which are not in /proc."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino != INIT_PIDNS_INO
    except OSError:
        return False


def kernel_at_least(major: int, minor: int) -> bool:
    m = re.match(r"(\d+)\.(\d+)", os.uname().release)
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (major, minor)


def kfd_fd_holders() -> tuple[set[int], str]:
    """(pids, gap): processes of this pid namespace with /dev/kfd open, and '' when every process was looked at, else
    why not."""
    pids, denied = set(), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if any(os.readlink(d / "fd" / fd) == "/dev/kfd" for fd in os.listdir(d / "fd")):
                pids.add(int(d.name))
        except PermissionError:
            denied.append(d.name)
        except OSError:
            pass
    gap = ""
    if denied:
        if sudo_n_ok():
            try:
                r = subprocess.run(
                    ["sudo", "-n", "find", *[f"/proc/{p}/fd" for p in denied], "-maxdepth", "1", "-lname", "/dev/kfd"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                pids |= {int(m.group(1)) for m in re.finditer(r"/(\d+)/fd/[^/\n]+$", r.stdout, re.M)}
            except (OSError, subprocess.SubprocessError):
                gap = "fd_tables_of_other_users_unreadable"
        else:
            gap = "fd_tables_of_other_users_unreadable"
    if in_child_pidns():
        gap = "child_pid_namespace" + (f"+{gap}" if gap else "")
    return pids, gap


def proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def gpu_processes(exclude=()) -> dict:
    """Other GPU processes on the node. Linux 6.17 and later can run a GPU process without a KFD sysfs entry, so there
    an empty sysfs list is confirmed from the /dev/kfd holders of every process; idle_check says how far it holds."""
    ign_names = set(
        os.environ.get("ROCM_TEST_PROFILER_IGNORE_GPU_PROCS", DEFAULT_IGNORED_PROCS).replace(",", " ").split()
    )
    skip = {int(x) for x in exclude} | {os.getpid(), os.getppid()}

    def keep(pid: int) -> bool:
        c = proc_comm(pid)
        return pid not in skip and not (c and c in ign_names)

    sysfs = kfd_sysfs_pids()
    pids = sorted(p for p in sysfs if keep(p))
    state, fd_only = "verified_by_sysfs(kernel<6.17)", []
    if kernel_at_least(6, 17):
        holders, gap = kfd_fd_holders()
        if not (gap.startswith("child_pid_namespace") and pids):
            fd_only = sorted(p for p in holders - sysfs if keep(p))
        state = "verified" if not gap else f"unverified(kernel>=6.17,{gap})"
    return {
        "pids": sorted(set(pids) | set(fd_only)),
        "fd_only": fd_only,
        "idle_check": state,
        "comm": {str(p): proc_comm(p) for p in sorted(set(pids) | set(fd_only))},
    }


def cmd_gpu_procs(a: argparse.Namespace) -> int:
    emit(gpu_processes(a.exclude or ()))
    return 0


def glibc_version() -> tuple[int, int]:
    try:
        m = re.search(r"glibc (\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
    except (ValueError, OSError):
        m = None
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def clock_gap_s() -> float:
    """CLOCK_BOOTTIME minus CLOCK_MONOTONIC: the time this host spent suspended since boot."""
    v = os.environ.get("ROCM_TEST_PROFILER_CLOCK_GAP_S")
    if v:
        return float(v)
    return (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - time.clock_gettime_ns(time.CLOCK_MONOTONIC)) / 1e9


def cmd_facts(_a: argparse.Namespace) -> int:
    emit(
        {
            "euid": os.geteuid(),
            "uid": os.getuid(),
            "gid": os.getgid(),
            "glibc": list(glibc_version()),
            "clock_gap_s": clock_gap_s(),
            "kernel": os.uname().release,
            "sudo_n": sudo_n_ok(),
            "hostname": os.uname().nodename,
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
            "child_pidns": in_child_pidns(),
            "python": sys.version.split()[0],
            "rocprofv3": shutil.which("rocprofv3") or "",
            "rocprofv3_avail": shutil.which("rocprofv3-avail") or "",
            "rtcwake": shutil.which("rtcwake") or "",
            # variables of the node's environment that load or configure a profiler (every test inherits them)
            "profiler_env": {k: v for k, v in os.environ.items() if PROFILER_ENV.match(k)},
        }
    )
    return 0


# ---------------------------------------------------------------- hardware profile


def _props(node: Path) -> dict:
    out = {}
    try:
        for line in (node / "properties").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        pass
    return out


def gpu_nodes() -> list[tuple[Path, dict]]:
    nodes = sorted((p for p in KFD_TOPOLOGY.glob("*") if p.name.isdigit()), key=lambda p: int(p.name))
    return [(n, _props(n)) for n in nodes if _props(n).get("simd_count", 0) > 0]


def _gfx(v: int) -> str:
    return f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}" if v else ""


def _read_int(path: Path) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def _avail_run(args: list[str]) -> tuple[str, str]:
    tool = shutil.which("rocprofv3-avail") or ""
    if not tool:
        return "", "rocprofv3-avail_not_found"
    try:
        r = subprocess.run([tool, *args], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "", f"rocprofv3-avail_{args[-1].lstrip('-')}_timeout"
    except OSError as e:
        return "", f"rocprofv3-avail_{e.__class__.__name__}"
    return r.stdout, "" if r.returncode == 0 else f"rocprofv3-avail_{args[-1].lstrip('-')}_rc{r.returncode}"


def _mem(p: dict, family: str) -> tuple[int, int, bool]:
    dev = Path(f"/sys/class/drm/renderD{p.get('drm_render_minor', 0)}/device")
    vram, vram_used = _read_int(dev / "mem_info_vram_total"), _read_int(dev / "mem_info_vram_used")
    gtt, gtt_used = _read_int(dev / "mem_info_gtt_total"), _read_int(dev / "mem_info_gtt_used")
    apu = not vram or (gtt is not None and vram < gtt and family == "rdna" and vram <= 32 << 30)
    if vram and not (apu and gtt and gtt > vram):
        return vram, vram_used or 0, bool(apu)
    return (gtt or vram or 0), (gtt_used or vram_used or 0), bool(apu)


def _gpu_id(node: Path) -> int | None:
    return _read_int(node / "gpu_id")


def _procs_on_gpu(node: Path) -> list[int]:
    """Other processes with device memory or a queue on this GPU (KFD proc/<pid>/vram_<gpu_id>, queues/*/gpuid)."""
    gid = _gpu_id(node)
    out = []
    for pid in gpu_processes()["pids"]:
        d = KFD_PROC / str(pid)
        if gid is None or not d.exists():
            out.append(pid)
            continue
        vram = _read_int(d / f"vram_{gid}") or 0
        queues = [_read_int(q) for q in d.glob("queues/*/gpuid")]
        if vram > 0 or gid in queues:
            out.append(pid)
    return out


def hw_profile() -> dict:
    """GPU under test (first ROCR_VISIBLE_DEVICES index, KFD node order): topology, counters, profiling features."""
    nodes = gpu_nodes()
    first = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
    idx = int(first) if first.isdigit() and int(first) < len(nodes) else 0
    prof: dict = {
        "version": 5,
        "gpu_index": idx,
        "gpu_count": len(nodes),
        "avail_tool": shutil.which("rocprofv3-avail") or "",
    }
    if first.isdigit() and int(first) >= len(nodes):
        prof["gpu_index_error"] = f"ROCR_VISIBLE_DEVICES={first}_but_{len(nodes)}_gpus(profile_of_gpu_0)"
    if not nodes:
        return dict(prof, gfx="", family="other")
    node, p = nodes[idx]
    gfx = _gfx(p.get("gfx_target_version", 0))
    simd_per_cu = max(1, p.get("simd_per_cu", 4))
    se = max(1, p.get("array_count", 1) // max(1, p.get("simd_arrays_per_engine", 1)))
    xcc = max(1, p.get("num_xcc", 1))
    family = "cdna" if re.match(r"gfx9", gfx) else "rdna" if re.match(r"gfx1[0-9]", gfx) else "other"
    mem, used, apu = _mem(p, family)
    pmc, err = _avail_run(["list", "--pmc"])
    counters = sorted(set(re.findall(r"(?<!\w)([A-Z][A-Za-z0-9_]{2,})(?!\w)", pmc)) - {"GPU", "Name"})
    err = "" if counters else (err or "rocprofv3-avail_listed_no_counters")
    busy = _procs_on_gpu(node)
    pcs = _avail_run(["info", "--pc-sampling"])[0]
    spm = _avail_run(["info", "--spm"])[0]
    prof.update(avail_ok=not err, avail_error=err)
    prof.update(
        gfx=gfx,
        family=family,
        wave_size=p.get("wave_front_size", 64),
        cu_count=p.get("simd_count", 0) // simd_per_cu,
        simd_per_cu=simd_per_cu,
        se_count=se,
        num_xcc=xcc,
        se_per_xcc=max(1, se // xcc),
        max_waves_per_simd=p.get("max_waves_per_simd", 0),
        apu=bool(apu),
        mem_gb=round(mem / 2**30, 1),
        mem_free_gb=round(max(0, mem - used) / 2**30, 1),
        counters=counters,
        pcs_methods=sorted(set(re.findall(r"Method\s*:\s*(\w+)", pcs))),
        pcs_busy=busy,
        spm=bool(re.search(r"Counter_Name", spm)),
        att=family in ("cdna", "rdna") and not re.match(r"gfx10", gfx),
        xnack=bool(re.match(r"gfx9(08|0a|4\d|5\d)", gfx)),
    )
    return prof


def cmd_hw_profile(_a: argparse.Namespace) -> int:
    emit(hw_profile())
    return 0


# ---------------------------------------------------------------- attach session


def cmd_attach_session(a: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import attach_session

    spec = json.loads(a.spec)
    env = dict(os.environ)
    for k in spec.get("env_unset", []):
        env.pop(k, None)
    env.update(spec.get("env_set", {}))
    r = attach_session.run_with_attach(
        spec["cmd"],
        env,
        spec["dir"],
        spec["rocprofv3"],
        spec.get("opts", ["--kernel-trace"]),
        timeout=spec.get("timeout", 900),
        preexec_fn=no_core if spec.get("no_core") else None,
        settle=spec.get("settle", 0.0),
        expect_records=spec.get("expect_records", False),
    )
    r["kernels"] = dict(r.get("kernels") or {})
    for k in ("txt", "attacher_txt"):
        if isinstance(r.get(k), str):
            r[k] = r[k][-200000:]
    emit(r)
    return 0


def klog_lines() -> tuple[list[str], bool]:
    """Kernel log lines through passwordless sudo, else directly (allowed when kernel.dmesg_restrict is 0)."""
    for cmd in (["sudo", "-n", "dmesg"], ["dmesg"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.splitlines(), True
    return [], False


KLOG_TS = re.compile(r"^\[ *(\d+\.\d+)\]")


def cmd_klog(a: argparse.Namespace) -> int:
    """mark: time stamp (seconds since boot) of the last kernel-log line; with --since, the lines logged after it (line
    counts do not work once the ring buffer is full)."""
    lines, ok = klog_lines()
    stamps = [m.group(1) for m in (KLOG_TS.match(x) for x in lines) if m]
    res: dict = {"readable": ok, "mark": float(stamps[-1]) if stamps else 0.0}
    if a.since is not None:
        res["lines"] = [x for x in lines if (m := KLOG_TS.match(x)) and float(m.group(1)) > a.since][-5000:]
    emit(res)
    return 0


def cmd_exec(a: argparse.Namespace) -> int:
    """Replace this process with the command (after --path-prepend took effect): for node-side driver scripts."""
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    sys.stdout.flush()
    os.execvp(cmd[0], cmd)  # nosec B606 - the driver argv built by the controller
    return 127


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="profiler_node.py")
    ap.add_argument("--path-prepend", action="append", default=[], help="directory put first on PATH")
    sub = ap.add_subparsers(dest="sub", required=True)
    r = sub.add_parser("run")
    r.add_argument("--timeout", type=float, required=True)
    r.add_argument("--no-core", action="store_true")
    r.add_argument("--stderr-after", action="store_true", help="print the command's stderr after its stdout")
    r.add_argument("--kfd-wait", type=float, default=30.0)
    r.add_argument("--keep-stragglers", action="store_true", help="leave processes the command left behind running")
    r.add_argument("--log")
    r.add_argument("--scan")
    r.add_argument("--scan-opts")
    r.add_argument("--rm", action="append")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("scan")
    s.add_argument("dir")
    s.add_argument("--scan-opts")
    s.set_defaults(fn=cmd_scan)
    g = sub.add_parser("gpu-procs")
    g.add_argument("--exclude", action="append", type=int)
    g.set_defaults(fn=cmd_gpu_procs)
    sub.add_parser("hw-profile").set_defaults(fn=cmd_hw_profile)
    sub.add_parser("facts").set_defaults(fn=cmd_facts)
    at = sub.add_parser("attach-session")
    at.add_argument("--spec", required=True)
    at.set_defaults(fn=cmd_attach_session)
    kl = sub.add_parser("klog")
    kl.add_argument("--since", type=float)
    kl.set_defaults(fn=cmd_klog)
    ex = sub.add_parser("exec")
    ex.add_argument("cmd", nargs=argparse.REMAINDER)
    ex.set_defaults(fn=cmd_exec)
    a = ap.parse_args(argv)
    if a.path_prepend:
        os.environ["PATH"] = os.pathsep.join([*a.path_prepend, os.environ.get("PATH", "")])
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
