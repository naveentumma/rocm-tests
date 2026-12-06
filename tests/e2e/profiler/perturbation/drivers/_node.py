# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared node-side pieces of the perturbation and stability drivers (standard library only, Python 3.8+).

A driver is started by the case through the area's run wrapper (own session, group kill on timeout, KFD wait) with one
JSON argument (the spec). It starts its own commands in their own sessions, writes their consoles into the work
directory, prints progress lines (so the case's no-output watcher sees it working) and ends with one line
``PERTURBATION_RESULT <json>`` holding the raw measurements; the case module applies the oracle.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import csv
import glob
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import time

csv.field_size_limit(1 << 30)
RESULT_MARK = "PERTURBATION_RESULT "
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
KEEP = os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1"
_started: list[subprocess.Popen] = []


# ---------------------------------------------------------------- spec, output


def spec() -> dict:
    return json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}


def log(msg: str) -> None:
    sys.stdout.write(f"[driver] {msg}\n")
    sys.stdout.flush()


def emit(result: dict) -> None:
    sys.stdout.write("\n" + RESULT_MARK + json.dumps(result, sort_keys=True, default=str) + "\n")
    sys.stdout.flush()


def median(values):
    v = [float(x) for x in values if x is not None]
    if not v:
        return None
    s = sorted(v)
    return s[(len(s) + 1) // 2 - 1]  # the lower middle, as `sort -n | awk a[int((NR+1)/2)]` takes it


def stat_median(values):
    v = [float(x) for x in values if x is not None]
    return statistics.median(v) if v else None


def drop(*paths) -> None:
    """Remove outputs a check has read (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1)."""
    if KEEP:
        return
    for p in paths:
        p = Path(p)
        if p.is_dir() and not p.is_symlink():
            for d in [p, *p.rglob("*")]:
                if d.is_dir():
                    with contextlib.suppress(OSError):
                        d.chmod(0o755)
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            with contextlib.suppress(OSError):
                p.unlink()


def read(path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def first_line(path, pattern: str) -> str:
    rx = re.compile(pattern)
    for line in read(path).splitlines():
        if rx.search(line):
            return line
    return ""


def field(line: str, key: str) -> str:
    m = re.search(rf"(?:^|\s){re.escape(key)}=(\S+)", line or "")
    return m.group(1) if m else ""


def hipfail(path) -> str:
    """The test program's first HIPFAIL line (a HIP call or launch failed: its kernels did not all run)."""
    return first_line(path, r"^HIPFAIL").strip()


def opt_app_check(log_path, label: str, program: str = "", args=()) -> dict:
    """{} when the opt_app console has no HIPFAIL line. Otherwise, for a profiled run (args given) the same opt_app run
    is repeated without a profiler (noprof_rc); for an unprofiled run (no args) only the line is returned."""
    h = hipfail(log_path)
    if not h:
        return {}
    if not args:
        return {"label": label, "hipfail": h, "unprofiled": True}
    rc = run([program, *args], f"{os.path.dirname(str(log_path))}/{label}_noprof.log", 600)
    return {"label": label, "hipfail": h, "noprof_rc": rc}


# ---------------------------------------------------------------- processes


def _kill_group(p: subprocess.Popen, sig=signal.SIGKILL) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, sig)
    if p.poll() is None and os.geteuid() != 0:  # a sudo child of another user
        subprocess.run(["sudo", "-n", "kill", f"-{int(sig)}", "--", f"-{p.pid}"], capture_output=True, timeout=30)


def kill_all() -> None:
    for p in _started:
        if p.poll() is None:
            _kill_group(p)
    for p in _started:
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            p.wait(timeout=30)


def _on_signal(signum, _frame) -> None:
    kill_all()
    os._exit(128 + signum)


atexit.register(kill_all)
for _s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(_s, _on_signal)


def env_with(extra=None, unset=()) -> dict:
    e = dict(os.environ)
    for k in unset:
        e.pop(k, None)
    e.update({k: str(v) for k, v in (extra or {}).items()})
    return e


def start(cmd, log_path, *, env=None, unset=(), cwd=None, append=False) -> subprocess.Popen:
    """cmd in its own session with stdout+stderr into log_path; killed with its group when the driver ends."""
    fh = open(log_path, "ab" if append else "wb")  # noqa: SIM115 - handed to the child
    try:
        p = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env_with(env, unset),
            cwd=cwd,
            start_new_session=True,
        )
    finally:
        fh.close()
    _started.append(p)
    return p


def wait(p: subprocess.Popen, timeout: float) -> int:
    """Exit code (shell style: 128+N for a signal); 124 after killing the group at the deadline."""
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=60)
        return 124
    _kill_group(p)  # what the command left behind in its group
    return 128 - rc if rc < 0 else rc


def run(cmd, log_path, timeout: float, **kw) -> int:
    return wait(start(cmd, log_path, **kw), timeout)


def run_tail(cmd, log_path, timeout: float, pattern: str, heartbeat: float = 600.0, **kw) -> int:
    """run() that echoes new log lines matching pattern while it waits (and a heartbeat line), so a long command does
    not look stalled to the case's no-output watcher."""
    p = start(cmd, log_path, **kw)
    rx, seen, t0, beat = re.compile(pattern), 0, time.monotonic(), time.monotonic()
    while p.poll() is None and time.monotonic() - t0 < timeout:
        time.sleep(10)
        lines = read(log_path).splitlines()
        for x in lines[seen:]:
            if rx.search(x):
                log(x[:300])
        seen = len(lines)
        if time.monotonic() - beat >= heartbeat:
            beat = time.monotonic()
            log(f"still running after {round(beat - t0)} s")
    return wait(p, max(1.0, timeout - (time.monotonic() - t0)))


def wait_for(path, pattern: str, limit: float, proc=None, count: int = 1) -> bool:
    """True once `pattern` occurs `count` times in the file (False at the limit or when proc ended first)."""
    rx = re.compile(pattern, re.M)
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if len(rx.findall(read(path))) >= count:
            return True
        if proc is not None and proc.poll() is not None:
            return len(rx.findall(read(path))) >= count
        time.sleep(0.1)
    return False


def children(pid: int):
    try:
        out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split()]


def descendants(pid: int):
    out, todo = [pid], [pid]
    while todo:
        for c in children(todo.pop()):
            out.append(c)
            todo.append(c)
    return out


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    st = read(f"/proc/{pid}/stat")
    return not (st and st.rsplit(")", 1)[-1].split()[:1] == ["Z"])


def signal_pid(pid: int, sig) -> None:
    try:
        os.kill(pid, sig)
    except PermissionError:
        subprocess.run(["sudo", "-n", "kill", f"-{int(sig)}", str(pid)], capture_output=True, timeout=30)
    except ProcessLookupError:
        pass


def gdb_stacks(pids, log_path) -> None:
    """Thread stacks of each pid into <log>.gdb_<pid>.txt (needs gdb and root or passwordless sudo)."""
    if not shutil.which("gdb") or not (os.geteuid() == 0 or sudo_ok()):
        return
    pre = [] if os.geteuid() == 0 else ["sudo", "-n"]
    for v in pids:
        with open(f"{log_path}.gdb_{v}.txt", "wb") as fh, contextlib.suppress(subprocess.SubprocessError, OSError):
            subprocess.run(
                [*pre, "timeout", "60", "gdb", "-p", str(v), "-batch", "-ex", "thread apply all bt"],
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=120,
            )


def run_watch(cmd, log_path, stall: float, limit: float, *, env=None, unset=(), stacks=False):
    """(rc, hung): cmd killed when its log stops growing for `stall` s (hung) or after `limit` s (rc 124); with
    `stacks`, a hung process tree's thread stacks are saved first (gdb_stacks)."""
    p = start(cmd, log_path, env=env, unset=unset)
    t0 = time.monotonic()
    last, still_since = -1, t0
    while p.poll() is None:
        time.sleep(1)
        now = time.monotonic()
        try:
            sz = os.path.getsize(log_path)
        except OSError:
            sz = 0
        if sz != last:
            last, still_since = sz, now
        if now - still_since >= stall or now - t0 >= limit:
            if p.poll() is not None:
                break
            hung = now - still_since >= stall
            if hung and stacks:
                gdb_stacks(descendants(p.pid), log_path)
            _kill_group(p)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=60)
            return 124, hung
    rc = p.wait()
    _kill_group(p)
    return (128 - rc if rc < 0 else rc), False


# ---------------------------------------------------------------- privilege


_SUDO = {}


def sudo_ok() -> bool:
    if os.geteuid() == 0:
        return True
    if "ok" not in _SUDO:
        try:
            _SUDO["ok"] = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _SUDO["ok"] = False
    return _SUDO["ok"]


def as_root(cmd, extra_env=None):
    """cmd as root: itself for root, else sudo -n env PATH=.. LD_LIBRARY_PATH=.. (sudo's secure_path drops the ROCm
    bin directory and sudoers may set another library path) plus the GPU selection and extra variables."""
    keep = {
        k: os.environ[k]
        for k in (
            "PATH",
            "LD_LIBRARY_PATH",
            "ROCM_PATH",
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
            "ROCR_VISIBLE_DEVICES",
            "DEBUG_CLR_AQL_DEV_QUEUE",
        )
        if k in os.environ
    }
    keep.update({k: str(v) for k, v in (extra_env or {}).items()})
    if os.geteuid() == 0:
        return [str(c) for c in cmd], keep
    return ["sudo", "-n", "env", *[f"{k}={v}" for k, v in keep.items()], *[str(c) for c in cmd]], None


def chown_back(*paths) -> None:
    if os.geteuid() != 0:
        for p in paths:
            subprocess.run(
                ["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(p)], capture_output=True, timeout=120
            )


# ---------------------------------------------------------------- GPUs, KFD, kernel log


def visible() -> list:
    return [x for x in os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",") if x.strip()]


def _props(node: Path) -> dict:
    out = {}
    for line in read(node / "properties").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def gpu_nodes():
    if not KFD_TOPOLOGY.exists():
        return []
    nodes = sorted((p for p in KFD_TOPOLOGY.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    return [(n, _props(n)) for n in nodes if _props(n).get("simd_count", 0) > 0]


def gpu_bdf(index) -> str:
    """PCI address dddd:bb:dd.f of the GPU with this ROCr index (KFD nodes with SIMDs, by node number)."""
    nodes = gpu_nodes()
    i = int(index)
    if i >= len(nodes):
        return ""
    p = nodes[i][1]
    loc, dom = p.get("location_id", 0), p.get("domain", 0)
    return f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7:x}"


def kfd_gpu_id(index) -> str:
    nodes = gpu_nodes()
    i = int(index)
    return read(nodes[i][0] / "gpu_id").strip() if i < len(nodes) else ""


def kfd_sysfs_pids():
    try:
        return sorted(int(p.name) for p in KFD_PROC.iterdir() if p.name.isdigit())
    except OSError:
        return []


def in_child_pidns() -> bool:
    """True in a container's own pid namespace (KFD sysfs and amd-smi name processes by host pid)."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino != 4026531836
    except OSError:
        return False


def kfd_fd_holders() -> set:
    """Pids of this pid namespace with /dev/kfd open (other users' processes through sudo -n when possible)."""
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
    if denied and os.geteuid() != 0 and sudo_ok():
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            r = subprocess.run(
                ["sudo", "-n", "find", *[f"/proc/{p}/fd" for p in denied], "-maxdepth", "1", "-lname", "/dev/kfd"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            pids |= {int(m.group(1)) for m in re.finditer(r"/(\d+)/fd/[^/\n]+$", r.stdout, re.M)}
    return pids


def gpu_procs_on(index, exclude=()) -> list:
    """KFD processes with device memory or a queue on this GPU (all KFD processes when its gpu_id is unknown)."""
    gid = kfd_gpu_id(index)
    skip = {int(x) for x in exclude} | {os.getpid()}
    out = []
    for pid in kfd_sysfs_pids():
        if pid in skip:
            continue
        d = KFD_PROC / str(pid)
        if not gid:
            out.append(pid)
            continue
        try:
            vram = int(read(d / f"vram_{gid}").strip() or 0)
        except ValueError:
            vram = 0
        queues = {read(q).strip() for q in d.glob("queues/*/gpuid")}
        if vram > 0 or gid in queues:
            out.append(pid)
    return out


def wait_idle_gpu(index, limit: float = 30.0, exclude=()) -> list:
    end = time.monotonic() + limit
    while True:
        left = gpu_procs_on(index, exclude)
        if not left or time.monotonic() >= end:
            return left
        time.sleep(1)


def _klog():
    for cmd in (["sudo", "-n", "dmesg"], ["dmesg"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.splitlines()
    return []


KLOG_TS = re.compile(r"^\[ *(\d+\.\d+)\]")
GPU_FAULT_WORDS = re.compile(r"\b(faults?|hang|hung|time ?out|timed out|reset(ting)?|hws|wedged)\b", re.I)
BDF_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def klog_readable() -> bool:
    return bool(_klog())


def kmark() -> float:
    for line in reversed(_klog()):
        m = KLOG_TS.match(line)
        if m:
            return float(m.group(1))
    return 0.0


def ksince(mark: float):
    return [x for x in _klog() if (m := KLOG_TS.match(x)) and float(m.group(1)) > mark]


def new_gpu_faults(mark: float, bdf: str) -> int:
    """Fault, hang, timeout and reset lines about amdgpu/KFD logged after mark, except lines naming another GPU."""
    n = 0
    for x in ksince(mark):
        if not re.search(r"amdgpu|kfd", x, re.I) or not GPU_FAULT_WORDS.search(x):
            continue
        if bdf and BDF_RE.search(x) and bdf not in x:
            continue
        n += 1
    return n


# ---------------------------------------------------------------- rocprofv3 output


def _csv_rows(path):
    with open(path, newline="", errors="replace") as f:
        return list(csv.DictReader(f))


CSV_KINDS = (
    ("kernel_trace.csv", "kernel"),
    ("memory_copy_trace.csv", "copy"),
    ("counter_collection.csv", "counter_rows"),
    ("marker_api_trace.csv", "marker"),
)
ROCPD_QUERIES = (
    ("kernel", ["select count(*) from kernels"]),
    ("copy", ["select count(*) from memory_copies"]),
    ("counter_rows", ["select count(*) from rocpd_pmc_event"]),
    ("pc_sample", ["select count(*) from pc_samples", "select count(*) from rocpd_sample"]),
    ("marker", ["select count(*) from regions where category like 'MARKER%'"]),
)


def _records_csv(files) -> dict:
    c = collections.Counter()
    for f in files:
        try:
            rows = _csv_rows(f)
        except (OSError, csv.Error):
            c["unreadable"] += 1
            continue
        kind = next((k for suffix, k in CSV_KINDS if f.name.endswith(suffix)), None)
        if kind is None and "pc_sampling" in f.name:
            kind = "pc_sample"
        if kind:
            c[kind] += len(rows)
        if kind == "counter_rows":
            c["counter_dispatches"] += len({r.get("Dispatch_Id") for r in rows})
    return dict(c)


def _rocpd_count(db, sqls):
    """(count, unreadable): the first query whose table exists; a missing table or view counts 0."""
    for sql in sqls:
        try:
            return db.execute(sql).fetchone()[0], 0
        except sqlite3.OperationalError as e:
            if "no such" not in str(e):
                return 0, 1
        except sqlite3.Error:
            return 0, 1
    return 0, 0


def _records_rocpd(files) -> dict:
    c = collections.Counter()
    for f in files:
        try:
            db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        except sqlite3.Error:
            c["unreadable"] += 1
            continue
        for key, sqls in ROCPD_QUERIES:
            v, bad = _rocpd_count(db, sqls)
            c[key] += v
            c["unreadable"] += bad
        db.close()
    return dict(c)


def records(d) -> dict:
    """Record counts per output format found under d (csv, rocpd): kernel, copy, counter_rows, counter_dispatches,
    pc_sample, marker; 'unreadable' counts files (or queries) that could not be read."""
    d = Path(d)
    out = {}
    if not d.exists():
        return out
    csvs, dbs = list(d.rglob("*.csv")), list(d.rglob("*.db"))
    if csvs:
        out["csv"] = _records_csv(csvs)
    if dbs:
        out["rocpd"] = _records_rocpd(dbs)
    return out


def counter(d, name: str, kernel: str) -> dict:
    """Summary of one counter's per-dispatch values in counter_collection.csv files under d."""
    vals, bad = [], 0
    for f in Path(d).rglob("*counter_collection.csv"):
        try:
            rows = _csv_rows(f)
        except (OSError, csv.Error):
            bad += 1
            continue
        for r in rows:
            if r.get("Counter_Name") == name and kernel in (r.get("Kernel_Name") or ""):
                try:
                    vals.append(float(r["Counter_Value"]))
                except (TypeError, ValueError, KeyError):
                    bad += 1
    if not vals:
        return {"n": 0, "unparsable": bad} if bad else {"n": 0}
    cnt = collections.Counter(vals)
    mode, mode_n = cnt.most_common(1)[0]
    res = {
        "n": len(vals),
        "distinct": len(cnt),
        "mode": mode,
        "mode_n": mode_n,
        "off_mode": len(vals) - mode_n,
        "min": min(vals),
        "max": max(vals),
    }
    if bad:
        res["unparsable"] = bad
    return res


def per_dispatch(d, names, kernel: str = "") -> dict:
    """{(file, dispatch id): {counter: value}} of the named counters in counter_collection.csv files under d."""
    by = collections.defaultdict(dict)
    for f in Path(d).rglob("*counter_collection.csv"):
        try:
            rows = _csv_rows(f)
        except (OSError, csv.Error):
            continue
        for r in rows:
            if kernel in (r.get("Kernel_Name") or "") and r.get("Counter_Name") in names:
                with contextlib.suppress(TypeError, ValueError, KeyError):
                    by[(str(f), r.get("Dispatch_Id"))][r["Counter_Name"]] = float(r["Counter_Value"])
    return dict(by)


def by_pid(d, kernels) -> dict:
    """{pid: {kernel substring: count}} from kernel_trace.csv files under d (one per process)."""
    res = {}
    for f in Path(d).rglob("*kernel_trace.csv"):
        try:
            rows = _csv_rows(f)
        except (OSError, csv.Error):
            continue
        if not rows:
            continue
        prefix = f.name.split("_")[0]
        num_dirs = [p.name for p in f.parents if p.name.isdigit()]
        pid = rows[0].get("Process_Id") or (prefix if prefix.isdigit() else num_dirs[0] if num_dirs else f.parent.name)
        cnt = res.setdefault(str(pid), {k: 0 for k in kernels})
        for r in rows:
            for k in kernels:
                if k in r.get("Kernel_Name", ""):
                    cnt[k] += 1
    return res


def ranks_with_kernels(d) -> int:
    return sum(1 for v in by_pid(d, [""]).values() if sum(v.values()) > 0)


# ---------------------------------------------------------------- hung-process stacks

LOCK_FRAME = re.compile(r"pthread_mutex_lock|__lll_lock_wait|lll_mutex_lock|Monitor::(lock|finishLock)")
HIP_FRAME = re.compile(r"libamdhip64|\b(amd|hip)::")
WAIT_FRAME = re.compile(r"syscall|futex|poll|ioctl|__GI_|lll_|pthread_|clock_nanosleep|hsaKmtWait|hsakmt_ioctl|Wait")


def _threads(text):
    out = []
    for line in text.splitlines():
        if line.startswith("Thread "):
            out.append((line, []))
        elif out and re.match(r"#\d+\s", line):
            out[-1][1].append(line)
    return out


def hang_stacks(log_path) -> dict:
    """Class of the gdb stacks saved for a hung run: 'async_callback_deadlock' (a ROCr AsyncEventsLoop thread blocked on
    a lock inside HIP while another thread waits in hipStreamCreate), 'other_stack', or 'no_stack'."""
    files = sorted(glob.glob(glob.escape(str(log_path)) + ".gdb_*.txt"))
    threads = []
    for f in files:
        threads += _threads(read(f))
    threads = [t for t in threads if t[1]]
    if not threads:
        return {"class": "no_stack", "threads": 0, "files": len(files), "detail": "no thread stacks (no gdb or sudo)"}
    callback_blocked = create_waiting = False
    for _, frames in threads:
        loop = next((i for i, f in enumerate(frames) if "AsyncEventsLoop" in f), None)
        if loop is not None:
            lock = next((i for i, f in enumerate(frames[:loop]) if LOCK_FRAME.search(f)), None)
            if lock is not None and any(HIP_FRAME.search(f) for f in frames[lock + 1 : loop]):
                callback_blocked = True
        if any("hipStreamCreate" in f for f in frames):
            create_waiting = True
    if callback_blocked and create_waiting:
        return {
            "class": "async_callback_deadlock",
            "threads": len(threads),
            "files": len(files),
            "detail": "AsyncEventsLoop_blocked_on_a_HIP_lock+hipStreamCreate_waiting",
        }
    top = "?"
    for f in threads[-1][1]:
        m = re.match(r"#\d+\s+(?:0x[0-9a-f]+ in )?(\S+)", f)
        if m and not WAIT_FRAME.search(m.group(1)):
            top = m.group(1)
            break
    return {
        "class": "other_stack",
        "threads": len(threads),
        "files": len(files),
        "detail": f"async_callback_blocked={int(callback_blocked)},hipStreamCreate={int(create_waiting)},"
        f"main_in={top[:60]}",
    }
