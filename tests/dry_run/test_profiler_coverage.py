# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler feature-coverage sub-area (tests/e2e/profiler/coverage): case table, public gate,
known-defect keys, oracles on driver lines, the lab judgement and the node-side helpers. No GPU needed."""

from __future__ import annotations

import pathlib
import re
import sqlite3
import sys

import pytest

from tests.common.profiler.verdict import BLOCKED, FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._subarea import SubArea, shared_programs
from tests.e2e.profiler.coverage import _oracles as o
from tests.e2e.profiler.coverage._all import CASES, KNOWN_DEFECTS
from tests.e2e.profiler.coverage._lab import gpu_records_lost, judge, to_verdict

SUB = pathlib.Path(__file__).resolve().parents[1] / "e2e" / "profiler" / "coverage"
DRIVERS = SUB / "drivers"
sys.path.insert(0, str(DRIVERS))

import combo_matrix  # noqa: E402
import labcommon  # noqa: E402

KNOWN = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS).known()
CASE = {c.sid: c for c in CASES}


def keys(ev: dict) -> list[str]:
    return [str(x).split(":", 1)[0] for x in ev.get("known", [])]


# ----------------------------------------------------------------------------------------------- table
def test_case_ids_unique_and_public():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert re.fullmatch(rf"rpo_\d{{3}}_{c.sid}", c.id), c.id
        assert re.fullmatch(r"[a-z0-9_]+", c.sid), c.sid


def test_drivers_and_programs_exist():
    progs = shared_programs()
    for c in CASES:
        for d, _ in ((c.driver, c.args), *c.then):
            assert (DRIVERS / d).is_file(), (c.id, d)
        assert set(c.binaries) <= progs, (c.id, set(c.binaries) - progs)
        assert set(c.optional) <= progs, (c.id, set(c.optional) - progs)


def test_every_known_key_is_defined():
    text = "".join(f.read_text() for f in SUB.glob("_oracles*.py"))
    used = set(re.findall(r'known\(\s*ev,\s*"([a-z_]+)"', text))
    used |= set(o.ATT_OPTION_KNOWN.values()) | {"spm_session_stuck", "kineto_clock_gap"}
    assert used, "no known() calls found"
    assert used <= set(KNOWN), sorted(used - set(KNOWN))


def test_public_gate():
    """No tracker ids or finding numbers in the sub-area (public repository)."""
    rx = re.compile(r"[A-Z]{2,}-[0-9]+|\bF[0-9]{2,3}\b")
    for f in SUB.rglob("*.py"):
        bad = rx.findall(f.read_text())
        assert not bad, (f.name, bad[:5])


# ----------------------------------------------------------------------------------------------- oracles
FC05 = (
    "feat stats rc=0 wall_s=0.5 files[summary.txt.txt:4KB results.db:x=1] kernels[k_compute=1100] errors=0 done=True "
    "summary_bytes=-\n"
    "feat summary_groups rc=0 wall_s=0.5 files[summary.txt.txt:4KB] kernels[] errors=0 done=True summary_bytes=-\n"
    "feat summary_doc_name rc=0 wall_s=0.6 files[123_filename.txt:34KB] kernels[] errors=0 done=True summary_bytes=-\n"
    "feat summary_stderr rc=0 wall_s=0.5 files[] kernels[] errors=0 done=True summary_bytes=- summary_rows_stdout=5 "
    "summary_rows_stderr=0\n"
    "feat summary_default rc=0 wall_s=0.5 files[] kernels[] errors=0 done=True summary_bytes=- summary_rows_stdout=5 "
    "summary_rows_stderr=0\n"
)


def test_feat_summary_defect_known_only():
    v, ev = o.feat_oracle("fc_05")(FC05)
    assert v == "FAIL"
    assert keys(ev) == ["summary_output_file"]
    assert "new" not in ev
    vd = to_verdict(CASE["fc_05"], v, ev)
    assert vd.status == FAIL
    assert all(f.known == "summary_output_file" for f in vd.findings)


def test_feat_unfiled_config_is_reported_not_judged():
    text = (
        "feat kfd rc=0 wall_s=1 files[results.db:regions=KFD_PAGE_MIGRATE:7] kernels[] errors=0 done=True "
        "summary_bytes=-\n"
        "feat kfd_pages_xnack rc=0 wall_s=1 files[results.db:regions=KFD_PAGE_FAULT:72] kernels[] errors=0 done=True "
        "summary_bytes=-\n"
        "feat kfd_queue rc=0 wall_s=0.4 files[] kernels[] errors=0 done=True summary_bytes=-\n"
    )
    v, ev = o.feat_oracle("fc_02")(text)
    assert v == "PASS"
    assert ev["reported"]
    assert "kfd_queue" in ev["reported"][0]


def test_feat_exact_count_does_not_match_larger():
    line = "feat event rc=0 wall_s=1 files[] kernels[k_compute=11000] errors=0 done=True summary_bytes=-\n"
    v, ev = o.feat_oracle("fc_01")(line)
    assert v == "FAIL"
    assert "event" in ev["new"]


def test_feat_refusal_and_unsupported():
    text = (
        "feat c_spm_kt rc=0 wall_s=1 files[] kernels[k_compute=1100] errors=0 done=True summary_bytes=-\n"
        "feat c_spm_pmc rc=1 wall_s=1 files[] kernels[] errors=1 first=E1 SPM and counters cannot be combined "
        "done=False summary_bytes=-\n"
        "feat c_spm_pcs rc=134 wall_s=1 files[] kernels[] errors=1 first=F1206 cannot done=False summary_bytes=-\n"
    )
    v, ev = o.feat_oracle("cb_06")(text)
    assert v == "FAIL"
    assert "c_spm_pcs" in ev["new"]
    assert "c_spm_pmc" not in ev["new"]
    v, ev = o.feat_oracle("cb_06")("".join(f"feat {c} skipped=unsupported(spm)\n" for c in o.FEAT["cb_06"]))
    assert v == "SKIP_UNSUPPORTED"
    v, ev = o.feat_oracle("cb_06")("".join(f"feat {c} skipped=unsupported(spm_budget)\n" for c in o.FEAT["cb_06"]))
    assert v == "SKIP_UNSUPPORTED"
    assert "budget" in ev["reason"]


def test_opt07_known_and_new_aborts():
    names = "att_base att_no_intercept att_res_hsa att_res_default att_buf_1mb att_consecutive att_serialize"
    lines = {n: f"opt {n} rc=0 wall_s=1 files=[] kernels=[] agents=[] note=[]" for n in names.split()}
    lines["att_no_intercept"] = "opt att_no_intercept skipped=risky(x)"
    lines["att_consecutive"] = "opt att_consecutive skipped=risky(x)"
    lines["att_buf_1mb"] = "opt att_buf_1mb rc=134 wall_s=1 files=[] kernels=[] agents=[] note=[]"
    v, ev = o.opt07(lines)
    assert v == "FAIL"
    assert keys(ev) == ["att_small_buffer_abort"]
    assert "new" not in ev
    lines["att_base"] = "opt att_base rc=139 wall_s=1 files=[] kernels=[] agents=[] note=[]"
    v, ev = o.opt07(lines)
    assert ev["new"] == "att_base"


def test_opt01_invalid_regex_outcomes():
    assert o.bad_regex_outcome("opt kt_bad_include rc=134 app_done=0 names_regex=0 regex_exception=1") == "abort"
    assert o.bad_regex_outcome("opt kt_bad_include rc=0 app_done=1 names_regex=0 regex_exception=0") == "ignored"
    assert o.bad_regex_outcome("opt kt_bad_include rc=1 app_done=0 names_regex=1 regex_exception=0") == "refused"
    assert o.bad_regex_outcome("opt kt_bad_include rc=1 app_done=0 names_regex=0 regex_exception=0") == "silent_failure"


def test_opt_shipped_samples_missing_is_unsupported():
    names = "rocdecode_csv rocdecode_rocpd rocjpeg_csv rocjpeg_rocpd rocjpeg_sys_rocpd"
    text = "".join(f"opt {n} missing_app=/x/share/rocjpeg/bin/jpegdecode\n" for n in names.split())
    v, _ev = o.opt_oracle(names, o.opt09, shipped_apps=True)(text)
    assert v == "SKIP_UNSUPPORTED"


def test_combo_spm_csv_loss_known():
    text = "FORMATS: {'OK': 22, 'LOST': 1}\n  LOST    spm@csv          rc=0 kernels 0<2160\n"
    v, ev = o.combo_oracle("formats")(text)
    assert v == "FAIL"
    assert keys(ev) == ["spm_output_rocpd_only"]
    assert "new" not in ev
    text = "FORMATS: {'OK': 22, 'LOST': 2}\n  LOST    spm@csv          rc=0 x\n  LOST    kt@csv           rc=0 y\n"
    v, ev = o.combo_oracle("formats")(text)
    assert ev["new"] == "LOST:kt@csv"


# ----------------------------------------------------------------------------------------------- lab judgement
def test_judge_infra_and_spm_and_idle():
    c = CASE["fc_01"]
    v, ev = judge(c, "LAB_INFRA_ERROR missing_binary=x\n", 1)
    assert v == "INFRA_ERROR"
    ok = "".join(
        f"feat {n} rc=0 wall_s=1 files[] kernels[] errors=0 done=True summary_bytes=-\n" for n in o.FEAT["fc_09"]
    )
    v, ev = judge(CASE["fc_09"], ok, 2)
    assert v == "INFRA_ERROR"
    assert "driver_exited_2" in ev["reason"]
    v, ev = judge(CASE["fc_09"], ok + "spm_leftover pids=[123:D]\n", 0)
    assert v == "FAIL"
    assert keys(ev)[-1] == "spm_session_stuck"


def test_to_verdict_mapping():
    c = CASE["opt_02"]
    vd = to_verdict(c, "PASS", {"agent_absolute": "Agent_4:10", "x": 3, "kind": "measurement"})
    assert vd.status == PASS
    assert vd.metrics == {"opt_02_x": 3.0}
    assert to_verdict(c, "SKIP_NO_TOOL", {"reason": "r"}).status == BLOCKED
    assert to_verdict(c, "SKIP_UNSUPPORTED", {"reason": "r"}).status == UNSUPPORTED
    assert to_verdict(c, "INCONCLUSIVE", {"reason": "r"}).status == INCONCLUSIVE
    assert to_verdict(c, "INFRA_ERROR", {"reason": "r"}).status == INFRA_ERROR
    vd = to_verdict(c, "FAIL", {"a": 1})
    assert vd.status == FAIL
    assert vd.findings[0].known is None


def test_gpu_records_lost():
    assert gpu_records_lost({"kernels_roctx_sel": 0})
    assert not gpu_records_lost({"kernels_roctx_sel": 80})


# ----------------------------------------------------------------------------------------------- node side
def test_spm_budget_counts_per_boot(tmp_path, monkeypatch):
    f = tmp_path / "count"
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_BUDGET_FILE", str(f))
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_MAX", "2")
    monkeypatch.setattr(labcommon, "_boot_id", lambda: "boot-a")
    assert labcommon.spm_take()
    assert labcommon.spm_take()
    assert not labcommon.spm_take()
    assert f.read_text().split()[:2] == ["2", "boot-a"]
    monkeypatch.setattr(labcommon, "_boot_id", lambda: "boot-b")
    assert labcommon.spm_take()
    f.write_text("8 boot-b (another layer)\n")
    assert not labcommon.spm_take()


def test_hw_gate(tmp_path):
    hwf = tmp_path / "hw.json"
    hwf.write_text('{"pcs_methods": ["host_trap"], "spm": false, "att": true, "xnack": false}')
    hw = labcommon.Hw(str(hwf))
    assert hw.unsupported("--pc-sampling-beta-enabled --pc-sampling-method stochastic") == "pc_sampling_stochastic"
    assert hw.unsupported("--pc-sampling-beta-enabled --pc-sampling-method host_trap") == ""
    assert hw.unsupported("--spm-beta-enabled --spm SQ_WAVES") == "spm"
    assert hw.unsupported("--kfd-trace HSA_XNACK=1") == "xnack"
    assert hw.modes("none", "pcs", "spm", "att") == ["none", "pcs", "att"]


def test_feat_summary(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "run_kernel_trace.csv").write_text("Kernel_Name,Agent_Id\nk_compute(float*),1\nvoid k_graph(int),1\n")
    db = sqlite3.connect(out / "run_results.db")
    db.execute("create table memory_copies(x)")
    db.execute("insert into memory_copies values (1)")
    db.commit()
    db.close()
    log = tmp_path / "app.log"
    log.write_text("EXPECT x\nDONE\nE1205 12:00:00.0 1 tool.cpp:1] rocprofiler error\n")
    s = labcommon.feat_summary(out, log)
    assert "kernel_trace.csv:2" in s
    assert "k_compute=1 k_graph=1" in s
    assert "results.db:memory_copies=1" in s
    assert "errors=1" in s
    assert s.endswith("done=True")


def test_combo_classifier(capsys):
    rec = "combo {n} fmt={f} rc={rc} wall_s=1.0 irq=0 dmesg_new=0 files[results.db:memory_copies={mc}] kernels[k_compute={k}] errors=0 done={d}"  # noqa: E501
    lines = [
        rec.format(n="kt@rocpd", f="rocpd", rc=0, mc=0, k=1100, d=True),
        rec.format(n="copy@rocpd", f="rocpd", rc=0, mc=400, k=0, d=True),
        rec.format(n="kt+copy", f="-", rc=0, mc=399, k=1100, d=True),
        rec.format(n="kt@csv", f="csv", rc=134, mc=0, k=0, d=True),
    ]
    combo_matrix.classify(lines)
    out = capsys.readouterr().out
    assert "PAIRS: {'LOST': 1}" in out
    assert "copy:memory_copies 399<400" in out
    assert "FORMATS: {'CRASH': 1}" in out


@pytest.mark.parametrize("name", sorted(p.name for p in DRIVERS.glob("*.py")))
def test_drivers_import_standard_library_only(name):
    src = (DRIVERS / name).read_text()
    mods = set(re.findall(r"^(?:import|from) (\w+)", src, re.M))
    allowed = {
        "__future__",
        "argparse",
        "ast",
        "collections",
        "contextlib",
        "csv",
        "ctypes",
        "fcntl",
        "glob",
        "json",
        "labcommon",
        "os",
        "pathlib",
        "random",
        "re",
        "shutil",
        "signal",
        "sqlite3",
        "statistics",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "time",
        "torch",
    }
    assert mods <= allowed, mods - allowed


def _driver_names(driver: str, rx: str) -> set[str]:
    return set(re.findall(rx, (DRIVERS / driver).read_text()))


def test_feature_configs_exist_in_the_driver():
    import feat_matrix

    names = {n for n, _o, _e in feat_matrix.configs(labcommon.Hw(None), "0")}
    for sid, cfgs in o.FEAT.items():
        assert set(cfgs) <= names, (sid, set(cfgs) - names)
        assert set(o.UNFILED.get(sid, {})) <= set(cfgs), sid


def test_tool_and_option_names_exist_in_the_drivers():
    tools = _driver_names("tools_matrix.py", r'm\.run\(\s*"(\w+)"')
    opts = _driver_names("opt_cov.py", r'c\.run\(\s*f?"(\w+)')
    opts |= {f"agent_{x}" for x in ("absolute", "relative", "type-relative")}
    for c in CASES:
        names = [a for a in c.args if not a.startswith(("-", "{"))]
        if c.driver == "tools_matrix.py":
            assert set(names) <= tools, (c.id, set(names) - tools)
        if c.driver == "opt_cov.py":
            assert set(names) <= opts, (c.id, set(names) - opts)


def test_combo_pc_samples_judged_by_plausibility(capsys):
    rec = (
        "combo {n} fmt={f} rc=0 wall_s=1.0 irq=0 dmesg_new=0 files[results.db:memory_copies={mc},pc_samples={ps}] "
        "kernels[k_compute=1100] errors=0 done=True"
    )

    def classify(ps):
        combo_matrix.classify(
            [
                rec.format(n="pcs@rocpd", f="rocpd", mc=0, ps=1864),
                rec.format(n="copy@rocpd", f="rocpd", mc=400, ps=0),
                rec.format(n="copy+pcs", f="-", mc=400, ps=ps),
            ]
        )
        return capsys.readouterr().out

    assert "PAIRS: {'OK': 1}" in classify(1688)
    assert "pcs:pc_samples 900<0.5x1864" in classify(900)
    assert "pc_samples missing" in classify(0)


def test_att_cost_reads_the_grid_columns(tmp_path):
    import att_spm_cost

    def rows(cols, grid):
        head = "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp," + cols + "\n"
        body = "".join(
            f'"k_compute(float*, int)",{i},{1000 + 100 * i},{1000 + 100 * i + (400 if i == 0 else 90)},{grid}\n'
            for i in range(10)
        )
        return head + body + f'"k_compute(float*, int)",99,1,2,{grid.replace("1048576", "64")}\n'

    for cols, grid in (("Grid_Size_X,Grid_Size_Y,Grid_Size_Z", "1048576,1,1"), ("Grid_Size", "1048576")):
        f = tmp_path / "k.csv"
        f.write_text(rows(cols, grid))
        assert "traced_dispatch_us=0.4 other_median_us=0.1 ratio=4.4" in att_spm_cost.att_line(f, "default", 1, 0)
