#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read rocprofv3 output on the node for the overhead cases (standard library only); every command prints one JSON line.

records.py counts <dir>
    record counts per output format under <dir>: csv / rocpd / json: kernel, copy, counter_rows, marker, and
    'unreadable' (files or queries that could not be read, so a cut-off file is not mistaken for 0 records)
records.py trace_kernels <dir>
    {"kernels": N}: rocpd kernels rows plus *kernel_trace.csv rows of every process under <dir>
records.py by_pid <dir> [kernel_substring...]
    {pid: {substring: count}} from *kernel_trace.csv under <dir> (one file per process); no substring counts all
records.py ranks_with_kernels <dir>
    {"ranks": N, "per_pid": {...}}: processes whose kernel_trace.csv has at least one row
records.py durations <dir> <kernel_substring>
    {"n": N, "median_ms": M}: kernels named like the substring in run_kernel_trace.csv (end - start)
records.py counter_rows <dir>
    {"rows": N}: rows of every counter_collection.csv / pmc_perf*.csv (gzip too) under <dir>
records.py torch_traces <dir>
    {"files", "files_with_kernels", "kernels", "bytes", "unreadable"} of torch.profiler JSON traces under <dir>
"""

from __future__ import annotations

import collections
import contextlib
import csv
import gzip
import json
from pathlib import Path
import sqlite3
import statistics
import sys

csv.field_size_limit(1 << 30)


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def counts(d: str) -> dict:  # noqa: C901 - one block per output format
    root = Path(d)
    out: dict = {}
    c: collections.Counter = collections.Counter()
    csvs = list(root.rglob("*.csv"))
    for f in csvs:
        try:
            rows = _rows(f)
        except (OSError, csv.Error):
            c["unreadable"] += 1
            continue
        n = f.name
        if n.endswith("kernel_trace.csv"):
            c["kernel"] += len(rows)
        elif n.endswith("memory_copy_trace.csv"):
            c["copy"] += len(rows)
        elif n.endswith("counter_collection.csv"):
            c["counter_rows"] += len(rows)
        elif n.endswith("marker_api_trace.csv"):
            c["marker"] += len(rows)
    if csvs:
        out["csv"] = dict(c)
    c = collections.Counter()
    dbs = list(root.rglob("*.db"))
    for f in dbs:
        try:
            db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        except sqlite3.Error:
            c["unreadable"] += 1
            continue
        queries = (
            ("kernel", "select count(*) from kernels", ()),
            ("copy", "select count(*) from memory_copies", ()),
            ("counter_rows", "select count(*) from rocpd_pmc_event", ()),
            ("marker", "select count(*) from regions where category like 'MARKER%'", ()),
        )
        for key, sql, params in queries:
            try:
                c[key] += db.execute(sql, params).fetchone()[0]
            except sqlite3.OperationalError as e:
                if "no such" not in str(e):
                    c["unreadable"] += 1
            except sqlite3.Error:
                c["unreadable"] += 1
        db.close()
    if dbs:
        out["rocpd"] = dict(c)
    c = collections.Counter()
    js = [f for f in root.rglob("*.json") if f.name.endswith("results.json")]
    for f in js:
        try:
            data = json.loads(f.read_text(errors="replace"))
        except (OSError, ValueError):
            c["unreadable"] += 1
            continue
        for tool in data.get("rocprofiler-sdk-tool", []):
            br = tool.get("buffer_records", {})
            c["kernel"] += len(br.get("kernel_dispatch", []))
            c["copy"] += len(br.get("memory_copy", []))
            c["marker"] += len(tool.get("callback_records", {}).get("marker_api", []))
    if js:
        out["json"] = dict(c)
    return out


def trace_kernels(d: str) -> dict:
    n = 0
    for db in Path(d).rglob("*.db"):
        with contextlib.suppress(sqlite3.Error):
            n += sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("SELECT COUNT(*) FROM kernels").fetchone()[0]
    for f in Path(d).rglob("*kernel_trace.csv"):
        with open(f, errors="replace") as fh:
            n += max(sum(1 for _ in fh) - 1, 0)
    return {"kernels": n}


def by_pid(d: str, kernels: list[str]) -> dict:
    kernels = kernels or [""]
    res: dict = {}
    for f in Path(d).rglob("*kernel_trace.csv"):
        rows = _rows(f)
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


def ranks_with_kernels(d: str) -> dict:
    per = {pid: sum(v.values()) for pid, v in by_pid(d, [""]).items()}
    return {"ranks": sum(1 for v in per.values() if v > 0), "per_pid": per}


def per_dir_kernels(d: str) -> dict:
    res = {}
    for sub in sorted(p for p in Path(d).glob("*") if p.is_dir()):
        f = sub / "run_kernel_trace.csv"
        n = 0
        if f.is_file():
            with open(f, errors="replace") as fh:
                n = max(sum(1 for _ in fh) - 1, 0)
        res[sub.name] = n
    return res


def durations(d: str, name: str) -> dict:
    files = sorted(Path(d).rglob("run_kernel_trace.csv"))
    ms = (
        [
            (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6
            for r in _rows(files[0])
            if name in r["Kernel_Name"]
        ]
        if files
        else []
    )
    return {"n": len(ms), "median_ms": statistics.median(ms) if ms else 0}


def counter_rows(d: str) -> dict:
    rows = 0
    for f in Path(d).rglob("*"):
        n = f.name
        if not f.is_file() or not ("counter_collection.csv" in n or ("pmc_perf" in n and ".csv" in n)):
            continue
        opener = gzip.open if n.endswith(".gz") else open
        try:
            with opener(f, "rt", errors="replace") as fh:
                rows += max(sum(1 for _ in fh) - 1, 0)
        except OSError:
            pass
    return {"rows": rows}


def torch_traces(d: str) -> dict:
    """torch.profiler (Kineto) trace files (*.json, *.json.gz): GPU kernel events per file; a file that is not valid
    JSON (truncated or still being written) counts as unreadable, not as an empty trace."""
    files = sorted(f for f in Path(d).rglob("*.json*") if f.is_file() and f.name.endswith((".json", ".json.gz")))
    ks, size = [], 0
    for f in files:
        size += f.stat().st_size
        try:
            with gzip.open(f, "rt") if f.name.endswith(".gz") else open(f) as fh:
                ev = json.load(fh).get("traceEvents", [])
            ks.append(sum(1 for e in ev if e.get("cat") == "kernel"))
        except Exception:  # any unreadable file counts as unreadable
            ks.append(-1)
    return {
        "files": len(files),
        "files_with_kernels": sum(1 for c in ks if c > 0),
        "kernels": sum(c for c in ks if c > 0),
        "bytes": size,
        "unreadable": ks.count(-1),
    }


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        sys.exit(__doc__)
    cmd, d, rest = argv[1], argv[2], argv[3:]
    if cmd == "counts":
        res = counts(d)
    elif cmd == "trace_kernels":
        res = trace_kernels(d)
    elif cmd == "by_pid":
        res = by_pid(d, rest)
    elif cmd == "ranks_with_kernels":
        res = ranks_with_kernels(d)
    elif cmd == "per_dir_kernels":
        res = per_dir_kernels(d)
    elif cmd == "durations":
        res = durations(d, rest[0])
    elif cmd == "counter_rows":
        res = counter_rows(d)
    elif cmd == "torch_traces":
        res = torch_traces(d)
    else:
        sys.exit(__doc__)
    print(json.dumps(res, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
