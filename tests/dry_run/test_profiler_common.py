# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests of tests/common/profiler: command builders, verdict mapping, gates, readers, the node-side helper.

No GPU required: the node-side helper runs local subprocesses (sleep, sh) and reads files written here.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pytest

from tests.common.profiler import hw_profile, priv, readers, risky
from tests.common.profiler.command import cd_prefix, env_prefix, join, rocprofv3_argv
from tests.common.profiler.node import parse_result
from tests.common.profiler.node_helper.attach_session import detach_console
from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INCONCLUSIVE,
    INFRA_ERROR,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
    conclude,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

HELPER = Path(__file__).resolve().parents[1] / "common" / "profiler" / "node_helper" / "profiler_node.py"
KNOWN = {"k1": "known defect one", "k2": "known defect two"}


# ------------------------------------------------------------------ command builders


def test_env_prefix_quotes_values_and_unsets():
    p = env_prefix({"A": "x y", "B": "$HOME"}, unset=["C"])
    assert p == "env -u C A='x y' B='$HOME' "
    assert env_prefix() == ""


def test_env_prefix_rejects_bad_names():
    with pytest.raises(ValueError, match="not an environment variable name"):
        env_prefix({"A;rm": "1"})


def test_cd_prefix_and_join_quote():
    assert cd_prefix("/w/a b") == "cd '/w/a b' && "
    assert join(["ls", "a b", "c"]) == "ls 'a b' c"


def test_rocprofv3_argv_order():
    argv = rocprofv3_argv("rv3", ["--kernel-trace"], ["app", "1"], output_dir="d", output_format="csv")
    assert argv == ["rv3", "--kernel-trace", "-d", "d", "-o", "run", "--output-format", "csv", "--", "app", "1"]
    assert rocprofv3_argv("rv3", [], ["app"], output_name=None) == ["rv3", "--", "app"]


def test_parse_result_splits_output():
    out, res = parse_result('hello\nworld\nPROFILER_NODE_RESULT {"rc": 3}')
    assert out == "hello\nworld"
    assert res == {"rc": 3}
    assert parse_result("no marker")[1] is None
    assert parse_result('PROFILER_NODE_RESULT {"a": 1}')[1] == {"a": 1}


# ------------------------------------------------------------------ verdict mapping


def test_pass_returns():
    conclude(Verdict(PASS, reported=["x"]), KNOWN)


@pytest.mark.parametrize(
    ("status", "prefix"),
    [(UNSUPPORTED, "TEST PLATFORM: "), (BLOCKED, "BLOCKED: "), (INCONCLUSIVE, "INCONCLUSIVE: ")],
)
def test_skip_statuses(status, prefix):
    with pytest.raises(pytest.skip.Exception, match=prefix):
        conclude(Verdict(status, reason="why"), KNOWN)


def test_infra_error_fails():
    with pytest.raises(pytest.fail.Exception, match="INFRA_ERROR"):
        conclude(Verdict(INFRA_ERROR, reason="workload broken"), KNOWN)


def test_known_only_is_xfail_with_description():
    v = Verdict.from_findings([Finding("cfg", "chk", "detail", "k1"), Finding("cfg2", "chk", "d2", "k1")])
    assert v.status == FAIL
    with pytest.raises(pytest.xfail.Exception, match="known defect one"):
        conclude(v, KNOWN)


def test_new_finding_fails_and_lists_known():
    v = Verdict.from_findings([Finding("cfg", "new_check", "boom"), Finding("cfg", "chk", "d", "k2")])
    with pytest.raises(pytest.fail.Exception, match=r"(?s)1 new finding.*cfg:new_check.*also known.*cfg:chk"):
        conclude(v, KNOWN)


def test_undefined_known_key_fails():
    with pytest.raises(pytest.fail.Exception, match="undefined known-defect keys"):
        conclude(Verdict.from_findings([Finding("", "c", "d", "nope")]), KNOWN)


def test_fail_without_findings_fails():
    with pytest.raises(pytest.fail.Exception, match="FAIL without findings"):
        conclude(Verdict(FAIL, reason="x"), KNOWN)


# ------------------------------------------------------------------ gates


@pytest.mark.parametrize(
    ("value", "case", "allowed"),
    [("", "c1", False), ("all", "c1", True), ("c0, c1", "c1", True), ("c0", "c1", False), ("c10", "c1", False)],
)
def test_risky_allowed(value, case, allowed):
    assert risky.risky_allowed(case, value) is allowed


def test_require_risky_skips_with_variable_name(monkeypatch):
    monkeypatch.delenv(risky.ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match=f"{risky.ENV}=c1"):
        risky.require_risky_allowed("c1", "suspends the host")


def test_privilege():
    assert priv.privilege({"euid": 0}) == priv.ROOT
    assert priv.privilege({"euid": 1000, "sudo_n": True}) == priv.SUDO
    assert priv.privilege({"euid": 1000, "sudo_n": False}) == priv.NONE
    assert priv.sudo_prefix({"euid": 0}) == []
    assert priv.sudo_prefix({"euid": 5, "sudo_n": True}) == ["sudo", "-n"]
    with pytest.raises(pytest.skip.Exception, match="BLOCKED: needs root or passwordless sudo"):
        priv.require_root_or_sudo({"euid": 5, "sudo_n": False}, "attach")


def test_hw_counter_and_supports():
    cdna = {"counters": ["SQ_WAVES", "TCC_HIT"], "avail_ok": True, "att": True, "pcs_methods": ["host_trap"]}
    rdna = {"counters": ["SQ_WAVES", "GL2C_HIT"], "avail_ok": True}
    assert hw_profile.counter("TCC_HIT", cdna) == "TCC_HIT"
    assert hw_profile.counter("TCC_HIT", rdna) == "GL2C_HIT"
    assert hw_profile.counter("GRBM_GUI_ACTIVE", rdna) == ""
    assert hw_profile.counter("X", {"counters": [], "avail_ok": False}) == "X"
    assert hw_profile.supports("att", cdna)
    assert not hw_profile.supports("att", rdna)
    assert hw_profile.supports("pcs_host_trap", cdna)
    assert not hw_profile.supports("pcs_stochastic", cdna)
    assert hw_profile.supports("spm", {"avail_ok": False})


def test_hw_profile_cache_builds_once(tmp_path):
    class FakeNode:
        calls = 0

        def facts(self):
            return {"hostname": "h", "rocr_visible_devices": "0", "rocprofv3_avail": "/x"}

        def call(self, sub, timeout):
            FakeNode.calls += 1
            return "", {"gfx": "gfx942", "pcs_busy": []}

    n = FakeNode()
    assert hw_profile.load(n, tmp_path, "s1")["gfx"] == "gfx942"
    assert hw_profile.load(n, tmp_path, "s1")["gfx"] == "gfx942"
    assert FakeNode.calls == 1
    hw_profile.load(n, tmp_path, "s2")
    assert FakeNode.calls == 2


# ------------------------------------------------------------------ readers


def test_norm_kernel_and_records():
    assert readers.norm_kernel("k_inc(int*) [clone .kd]") == "k_inc"
    assert readers.norm_kernel("k_count.kd") == "k_count"
    scan = {"kernel_names": {"k_count.kd": 3, "k_count": 2, "Cijk_x": 1}}
    assert readers.kernel_records(scan) == {"k_count": 5, "Cijk_x": 1}
    assert readers.rocpd_total({"rocpd": {"a.db": {"kernels": 4}, "b.db": {"kernels": "error: x"}}}, "kernels") == 4


def test_detach_console_rules():
    ok = "Attaching to PID 5 ... :: success\nDetaching. Please wait\nDetaching from PID 5 ... :: success\n"
    bad = ok.replace(
        "Detaching from", "rocprofiler_register_detach function returned non-zero status 1\nDetaching from"
    )
    assert detach_console(ok) == (True, "")
    assert detach_console(bad)[0] is False
    assert detach_console("Attaching to PID 5 ... :: success\n") == (False, "no_detach_line")


# ------------------------------------------------------------------ node-side helper (local subprocesses)


def _helper(*args, cwd=None, timeout=120):
    r = subprocess.run([sys.executable, str(HELPER), *args], capture_output=True, text=True, cwd=cwd, timeout=timeout)
    out, res = parse_result(r.stdout)
    assert res is not None, r.stdout + r.stderr
    return out, res


def test_run_reports_exit_status_and_output(tmp_path):
    out, res = _helper("run", "--timeout", "30", "--kfd-wait", "0", "--", "sh", "-c", "echo hi; exit 3", cwd=tmp_path)
    assert res["rc"] == 3
    assert not res["timed_out"]
    assert "hi" in out


def test_run_timeout_kills_the_whole_group(tmp_path):
    marker = tmp_path / "grandchild_pid"
    script = f"sh -c 'echo $$ > {marker}; sleep 60' & sleep 60"
    t0 = time.monotonic()
    _, res = _helper("run", "--timeout", "2", "--kfd-wait", "0", "--", "sh", "-c", script, cwd=tmp_path)
    assert res["rc"] == 124
    assert res["timed_out"]
    assert time.monotonic() - t0 < 30
    pid = int(marker.read_text())
    time.sleep(0.5)
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]


def test_run_stderr_after(tmp_path):
    out, res = _helper(
        "run",
        "--timeout",
        "30",
        "--kfd-wait",
        "0",
        "--stderr-after",
        "--",
        "sh",
        "-c",
        "echo E >&2; echo O",
        cwd=tmp_path,
    )
    assert res["rc"] == 0
    assert out.index("O") < out.index("E")


def test_run_scans_and_removes_outputs(tmp_path, monkeypatch):
    monkeypatch.delenv("ROCM_TEST_PROFILER_KEEP_OUTPUTS", raising=False)
    d = tmp_path / "rp" / "123"
    d.mkdir(parents=True)
    with open(d / "run_kernel_trace.csv", "w", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["Kernel_Name", "Start_Timestamp"])
        w.writerows([["k_count", "10"], ["k_count", "20"], ["Cijk_gemm", "30"]])
    (d / "run_hip_api_trace.csv").write_text("h\n1\n2\n")
    with sqlite3.connect(d / "run_results.db") as c:
        c.execute("create table kernels(x)")
        c.executemany("insert into kernels values (?)", [(1,), (2,)])
    opts = {
        "csv_lines": ["hip_api_trace.csv"],
        "rocpd_tables": ["kernels", "regions"],
        "timestamps": ["kernel_trace.csv"],
    }
    _, res = _helper(
        "run",
        "--timeout",
        "30",
        "--kfd-wait",
        "0",
        "--scan",
        str(tmp_path / "rp"),
        "--scan-opts",
        json.dumps(opts),
        "--rm",
        str(tmp_path / "rp"),
        "--",
        "true",
        cwd=tmp_path,
    )
    sc = res["scan"]
    assert sc["kernel_names"] == {"k_count": 2, "Cijk_gemm": 1}
    assert sc["csv_lines"] == {"123/run_hip_api_trace.csv": 2}
    assert sc["rocpd"]["123/run_results.db"]["kernels"] == 2
    assert str(sc["rocpd"]["123/run_results.db"]["regions"]).startswith("error")
    assert sc["timestamps"] == {"123/run_kernel_trace.csv": [10, 20, 30]}
    assert sc["subdirs"] == ["123"]
    assert not (tmp_path / "rp").exists()


def test_scan_att_waves(tmp_path):
    f = tmp_path / "x" / "stats_ui_output_agent_1_dispatch_1.csv"
    f.parent.mkdir()
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["Instruction", "Source", "Hitcount"])
        w.writeheader()
        w.writerows(
            [
                {"Instruction": "; k_long", "Source": "k_long(float*)", "Hitcount": ""},
                {"Instruction": "s_load", "Source": "", "Hitcount": "40"},
                {"Instruction": "s_endpgm", "Source": "", "Hitcount": "38"},
            ]
        )
    (tmp_path / "x" / "se0.att").write_bytes(b"\0" * 10)
    _, res = _helper("scan", str(tmp_path), "--scan-opts", json.dumps({"att_kernel": "k_long", "kernel_names": False}))
    assert res["att_waves"] == [40, 38]
    assert res["att_sizes"] == [10]


def test_facts_and_gpu_procs_run_without_gpu():
    _, f = _helper("facts")
    assert f["euid"] == os.geteuid()
    assert len(f["glibc"]) == 2
    _, g = _helper("gpu-procs")
    assert set(g) >= {"pids", "fd_only", "idle_check"}
