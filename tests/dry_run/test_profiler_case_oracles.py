# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler cases' oracles (tests/e2e/profiler/_case_*.py): which run results count as which
finding, and which findings are the known defects. No GPU required."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.common.profiler.node import RunResult
from tests.e2e.profiler import (
    _case_att_buffer_full as att,
    _case_attach_getenv_thread as getenv,
    _case_attach_new_queues as queues,
    _case_attach_sync_output_exit as sync_exit,
    _case_avail_sq_waves_description as sqw,
    _case_fork_child_buffer_file as fork,
    _case_kineto_suspend_clock_gap as gap,
    _case_proton_late_import_exit as pexit,
    _case_proton_late_import_trace as ptrace,
    _case_roc_global_cu_mask as cumask,
    _case_thread_launch_selected_regions as regions,
    _case_tmp_dir_unwritable as tmpdir,
)
from tests.e2e.profiler._constants import CASES, KNOWN_DEFECTS
from tests.e2e.profiler._torch_env import stack_mismatch

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def test_case_table_is_consistent():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    assert all(c.ci in ("nightly", "weekly") and c.runtime in ("fast", "medium", "soak") for c in CASES)
    assert all(not (c.ci == "nightly" and (c.root or c.risky)) for c in CASES)


def test_known_defect_texts_are_public():
    import re

    for text in KNOWN_DEFECTS.values():
        assert not re.search(r"[A-Z]{2,}-[0-9]+|\bF[0-9]{2,3}\b", text), text


# ------------------------------------------------------------------ 364


REF = dict(rc=0, app_ran=True, kernels=2403, txt="")


def _tmp_names(r, tmp="/x/.rocprofv3"):
    return [c for c, _ in tmpdir.judge(dict(dict(app_ran=True, kernels=None, txt="", msg=""), **r), REF, tmp)]


def test_364_judge():
    assert _tmp_names(dict(rc=0, kernels=2403)) == []
    assert _tmp_names(dict(rc=134, kernels=0, txt="F ring_buffer.cpp:106] mmap failed with errno 22", msg="mmap")) == [
        "app_aborted_at_exit",
        "records_lost",
        "message_misleading",
    ]
    assert _tmp_names(dict(rc=134, kernels=0, txt="Permission denied: '/x/.rocprofv3'"), "/x") == [
        "app_aborted_at_exit",
        "records_lost",
    ]
    assert _tmp_names(dict(rc=1, app_ran=False, kernels=0, txt="cannot write temporary files to /x/.rocprofv3")) == []
    assert _tmp_names(dict(rc=124, kernels=0)) == ["hang"]
    r = tmpdir.run_result(
        134, "[rocprofv3] '/b/interaction_probe event_chain' :: 1.0 sec\nmmap failed with errno 22", [], 0
    )
    assert r["app_ran"]
    assert r["msg"].startswith("mmap failed")


def test_364_known_mapping():
    assert tmpdir.known_key("tmp_unwritable", "records_lost") == "tmpdir_unwritable"
    assert tmpdir.known_key("doctor_tmp_unwritable", "doctor_misses_abort") == "doctor_tmpdir"
    assert tmpdir.known_key("tmpdir_env", "records_lost") is None  # the workaround must work
    assert tmpdir.known_key("cwd_unwritable", "hang") is None
    assert tmpdir.doctor_failures(0, "[ FAIL ] filesystem.tmp_writable\nfilesystem.x ok") == ["filesystem.tmp_writable"]
    assert tmpdir.doctor_failures(124, "filesystem.") is None


# ------------------------------------------------------------------ 365


def _reg_names(name, **r):
    base = dict(rc=0, launches=100, diff=0, kernels=0, api_errors=0, first_error="-", hang_at="")
    return [c for c, _ in regions.checks(name, dict(base, **r))]


def test_365_checks():
    assert _reg_names("kt_sel_toggle", kernels=50) == []
    assert _reg_names("kt_sel_toggle", diff=3, rc=1) == ["lost_launches"]
    assert _reg_names("kt_sel_notoggle", kernels=40) == ["records_without_region"]
    assert _reg_names("kt_toggle", kernels=90) == ["records_incomplete"]
    assert _reg_names("kt_sel_toggle", rc=124, diff=None) == ["hang"]
    assert _reg_names("none_toggle", rc=-11, diff=None, kernels=None) == ["crash"]
    assert _reg_names("kt_sel_toggle", diff=3, rc=2, api_errors=1) == ["api_error"]
    p = regions.parse(
        0, "CASE launches=100 counted=97 diff=3 launch_errors=0 sync_errors=0 roctx_errors=0 first_error=-", 5
    )
    assert p["diff"] == 3
    assert p["api_errors"] == 0


def test_365_known_only_for_the_toggling_configs():
    tally = {
        ("kt_sel_toggle", "lost_launches"): ["x"],
        ("kt_marker_toggle", "hang"): ["y"],
        ("sys_sel_toggle", "lost_launches"): ["z"],
        ("kt_sel_toggle", "api_error"): ["w"],
    }
    keys = {(f.where, f.check): f.known for f in regions.tally_findings(tally, 4)}
    assert keys[("kt_sel_toggle", "lost_launches")] == "selected_regions_other_thread"
    assert keys[("kt_marker_toggle", "hang")] == "selected_regions_other_thread"
    assert keys[("sys_sel_toggle", "lost_launches")] is None
    assert keys[("kt_sel_toggle", "api_error")] is None


# ------------------------------------------------------------------ 366


def _attach_r(**kw):
    r = dict(
        attach_status=0,
        attach_msg="",
        detach_ok=True,
        rc=0,
        txt="CASE stream_after ok=1 launched=50\n",
        kernels={"k_count": 50},
    )
    r.update(kw)
    return r


def test_366_checks_and_known():
    assert queues.checks(_attach_r()) == []
    ((c, d),) = queues.checks(_attach_r(kernels={}, no_output_folder=True))
    assert c == "records_missing"
    assert "no output folder" in d
    assert queues.known_key("stream_after", c) == "attach_new_queue"
    assert queues.known_key("stream_after_qi0", c) is None  # a control
    assert queues.known_key("stream_before", c) is None
    assert [c for c, _ in queues.checks(_attach_r(attach_status=-1))] == ["attach_failed"]


# ------------------------------------------------------------------ 370


def test_370_records_and_checks():
    scan = {
        "subdirs": ["100", "101"],
        "csv_lines": {"100/run_hip_api_trace.csv": 84096, "101/run_hip_api_trace.csv": 4096},
    }
    txt = "PARENT parent_pid=100 child=exit ok=1\n"
    r = fork.result("compiler_csv_exit", 0, txt, scan)
    assert (r["parent"], r["child"]) == (84096, 4096)
    assert [c for c, _ in fork.checks("compiler_csv_exit", r)] == ["child_repeats_parent_records"]
    r = fork.result(
        "compiler_csv_exit",
        134,
        txt + "E ring_buffer.cpp:106] mmap failed with errno 22\n",
        {"subdirs": ["100"], "csv_lines": {}},
    )
    assert [c for c, _ in fork.checks("compiler_csv_exit", r)] == ["parent_aborted", "parent_records_lost"]
    db = {"subdirs": ["7"], "rocpd": {"7/a.db": {"regions": 84100}}}
    assert fork.result("compiler_rocpd_exit", 0, "PARENT parent_pid=7 ok=1", db)["parent"] == 84100
    bad = {"subdirs": ["7"], "rocpd": {"7/a.db": {"regions": "error: locked"}}}
    assert fork.result("compiler_rocpd_exit", 0, "PARENT parent_pid=7 ok=1", bad)["parent"] == -1
    assert fork.checks("kernel_csv_exit", fork.result("kernel_csv_exit", 0, "PARENT ok=1", None)) == []


# ------------------------------------------------------------------ 371


def test_371_glibc_gating():
    crash = dict(rc=-11, attach_status=-1, attach_msg="", detach_ok=None, txt="GATE pid=5\n", kernels={})
    ((c, _),) = getenv.attach_checks(crash)
    assert c == "target_crashed_during_attach"
    assert getenv.known_key((2, 39), "getenv_attach", c) == "attach_getenv_crash"
    assert getenv.known_key((2, 43), "getenv_attach", c) is None  # a crash on newer glibc is new
    assert getenv.known_key((2, 39), "none_attach", c) is None
    ok = dict(
        rc=0, attach_status=0, attach_msg="", detach_ok=True, txt="RESULT ok=1 counted=10\n", kernels={"k_count": 10}
    )
    assert getenv.attach_checks(ok) == []


# ------------------------------------------------------------------ 372


def test_372_checks():
    full = att.result(0, "DONE ok=1", {"att_sizes": [16 << 20 // 32] * 32, "att_waves": [100, 60]}, 16 << 20)
    ((c, _),) = att.checks("all_se_16mb", full)
    assert c == "buffer_full_not_reported"
    reported = att.result(0, "DONE ok=1 buffer is full", {"att_sizes": [1], "att_waves": [100, 60]}, 16 << 20)
    assert att.checks("all_se_16mb", reported) == []
    assert [c for c, _ in att.checks("all_se_small", att.result(134, "", {}, 2 << 20))] == ["application_aborted"]
    assert att.checks("all_se_small", att.result(1, "invalid att buffer size", {}, 2 << 20)) == []
    ctrl = att.result(0, "DONE ok=1", {"att_sizes": [1000], "att_waves": [100, 100]}, 384 << 20)
    assert att.checks("one_se_default", ctrl) == []


# ------------------------------------------------------------------ 373 / 374


def test_373_counts_and_known():
    names = {"k_before": 20, "k_imported.kd": 20, "k_session": 20, "k_after": 20, "Cijk_Ailk": 21, "other": 3}
    assert ptrace.phase_counts(names) == {"k_before": 20, "k_imported": 20, "k_session": 20, "k_after": 20, "gemm": 21}
    line = (
        "PHASES import=late backend=default tprof=0 expected=20 pcs_env_before=unset pcs_env_after=ON proton: "
        "k_before=0 k_imported=0 k_session=0 k_after=0 gemm=0 kernel_nodes=5 | ok=1"
    )
    lost = {"k_before": 20, "k_imported": 0, "k_session": 0, "k_after": 0, "gemm": 1}
    r = ptrace.parse(134, line, lost)
    assert r["pcs_env"] == "unset->ON"
    checks = [c for c, _ in ptrace.checks("rv3_late", r)]
    assert checks == ["rocprofv3_records_lost", "proton_no_data"]
    assert ptrace.known_key("rv3_late", "rocprofv3_records_lost", r, 0.0) == "proton_late_rocprofv3"
    r_empty = ptrace.parse(0, line, dict(lost, k_before=0))
    assert ptrace.known_key("rv3_late", "rocprofv3_records_lost", r_empty, 0.0) is None  # an empty trace is other
    assert ptrace.known_key("late_tprof", "torch_profiler_no_kernels", r, 5.0) == "kineto_clock_gap"
    assert ptrace.known_key("rv3_late_pcs_off", "rocprofv3_records_lost", r, 0.0) is None  # a control


def test_374_checks():
    r = pexit.parse(
        "torch_after", 134, "DONE variant=torch_after kernels_ok=1\nwhat():  unordered_map::at\nstd::out_of_range"
    )
    assert [c for c, _ in pexit.checks("torch_after", r)] == ["abort_at_exit"]
    assert [c for c, _ in pexit.checks("triton_only", r)] == ["exit_failed"]  # a control that aborts is new
    r = pexit.parse("preload_torch_after", 0, "DONE variant=torch_after preload=0 kernels_ok=1")
    assert [c for c, _ in pexit.checks("preload_torch_after", r)] == ["workload_ignored_variant"]
    assert pexit.supported("preload_other_op", "OTHER_OP")
    assert not pexit.supported("preload_other_op", "")


# ------------------------------------------------------------------ 375


def test_375_judge():
    cfg = sync_exit.configs(3)
    aborted = dict(aborted=1, prof_rc=0, detach_success=1, hung=0, done="0/1", lost_output="5", signature="x")
    silent = dict(aborted, aborted=0)
    f = {
        x.where: x
        for x in sync_exit.judge(
            cfg, {"single_exit": [aborted], "tree_sync": [aborted, silent], "single_sync": [aborted]}
        )
    }
    assert f["single_exit"].known == "attach_exit_during_detach"
    assert f["tree_sync"].check == "failed_without_abort_message"
    assert f["tree_sync"].known is None
    assert f["single_sync"].check == "fails_without_the_trigger"
    assert f["single_sync"].known is None


# ------------------------------------------------------------------ 376 / 377 / 378


def test_376_parse_and_judge():
    ok = (
        "hipGetDeviceCount        -> hipSuccess, 1 device(s)\nhipGetDeviceProperties   -> hipSuccess: x, "
        "multiProcessorCount=8\nkernel: 4864 waves ran on 8 distinct CUs (per XCC: 1 1 1 1 1 1 1 1); results correct\n"
        "RESULT: HIP reports multiProcessorCount=8; the kernel ran on 8 CUs, the mask asks for 8\n"
    )
    wrong = ok.replace(
        "8 distinct CUs (per XCC: 1 1 1 1 1 1 1 1)", "304 distinct CUs (per XCC: 38 38 38 38 38 38 38 38)"
    )
    wrong = wrong.replace("ran on 8 CUs", "ran on 304 CUs")
    fail = (
        "hipGetDeviceCount        -> hipErrorUnknown (unknown error)\nRESULT: the application cannot use the GPU "
        "(first failing HIP call: hipGetDeviceCount)\n"
    )
    h = cumask.parse(ok)
    assert h["started"]
    assert h["correct"]
    assert h["cus"] == 8
    assert h["per_xcc"] == "1 1 1 1 1 1 1 1"
    assert cumask.judge_long({"bits_0_7": ("0xff", cumask.parse(ok), h)}) == []
    ((c, _),) = cumask.judge_long({"bits_32_39": ("0xff00000000", cumask.parse(wrong), h)})
    assert c == "wrong_cus_bits_32_39"
    assert cumask.known_key(c, 10) == "roc_global_cu_mask"
    assert cumask.known_key("wrong_cus_bits_0_7", 2) is None  # a short mask on the wrong CUs is new
    ((c, _),) = cumask.judge_small({"0x3": (cumask.parse(fail), h)})
    assert c == "startup_fails_0x3"
    assert cumask.known_key(c) == "roc_global_cu_mask"
    m = {n: (mm, hm) for n, mm, hm in cumask.long_cases(304)}
    assert list(m) == ["bits_0_7", "bits_32_39", "bits_64_71", "all_but_cu0"]
    assert len(m["bits_32_39"][0]) - 2 == 10
    assert len(m["bits_64_71"][0]) - 2 == 18
    assert m["all_but_cu0"][1] == "0:1-303"


def test_377_description():
    real = (
        "GPU:2\nName:gfx942\nCounter_Name        :\tSQ_WAVES\nDescription         :\tCount number of waves sent to "
        "distributed sequencers (SQs). This only counts new waves sent since the start of collection. A sum of all "
        "SQ_WAVES values will give the total number of waves started by the application.\n"
        "Block               :\tSQ\nSPM                 :\tSupported\n"
    )
    d = sqw.description(real)
    assert d.startswith("Count number")
    assert "Block" not in d
    bad, rep = sqw.judge(d)
    assert [n for n, _ in bad] == ["sum_is_waves_started", "restored_waves_not_mentioned"]
    assert [n for n, _ in rep] == ["new_waves_only"]
    fixed = (
        "Count number of waves sent to SQs. This only counts new waves sent since the start of collection. "
        "SQ_WAVES - SQ_WAVES_RESTORED gives the number of waves started; restored waves are counted again."
    )
    assert sqw.judge(fixed)[0] == []


def _tp(kernels=gap.N, copies=1, oor=None, rc=0):
    return dict(rc=rc, result=dict(trace_kernels=kernels, trace_gpu_memcpy=copies), window={"ok": 1}, out_of_range=oor)


def _rv(boot=gap.N, mono=0, copies=1):
    return dict(
        rc=0,
        rv3=dict(kernels_in_boottime=boot, kernels_in_monotonic=mono, copies_in_boottime=copies, copies_in_monotonic=0),
    )


def test_378_gap_decides_the_verdict():
    v, found, _ = gap.judge(104.6, _tp(0, 0, oor=11), _rv())
    assert v == "FAIL"
    assert [(c, k) for c, _, k in found] == [("tprof_gpu_events_lost", "kineto_clock_gap")]
    assert gap.judge(104.6, _tp(), _rv())[0] == "PASS"
    v, found, info = gap.judge(0.0, _tp(), _rv(boot=gap.N, mono=gap.N))
    assert v == "UNSUPPORTED"
    assert not found
    assert "rocprofv3_clock=both(no_gap)" in info[-1]
    v, found, _ = gap.judge(0.0, _tp(3, 1), _rv(boot=gap.N, mono=gap.N))
    assert v == "FAIL"
    assert [(c, k) for c, _, k in found] == [("tprof_gpu_events_lost_without_clock_gap", None)]
    v, found, _ = gap.judge(104.6, _tp(0, 0), _rv(boot=0, mono=0))
    assert {c for c, _, _ in found} == {"rocprofv3_kernels_missing", "tprof_gpu_events_lost"}
    assert gap.judge(104.6, _tp(), _rv(copies=0))[0] == "PASS"


def test_378_window_counts():
    ts = {"h/run_kernel_trace.csv": [150, 160, 1150], "h/run_memory_copy_trace.csv": [170]}
    w = dict(boottime_start=100, boottime_end=200, monotonic_start=1100, monotonic_end=1200)
    c = gap.window_counts(ts, w)
    assert c["kernels_in_boottime"] == 2
    assert c["kernels_in_monotonic"] == 1
    assert c["copies_in_boottime"] == 1
    assert c["kernels_total"] == 3
    assert gap.fields("x\nWINDOW boottime_start=1 boottime_end=2 ok=1\n", "WINDOW") == dict(
        boottime_start=1, boottime_end=2, ok=1
    )


# ------------------------------------------------------------------ PyTorch preconditions


class _FakeCtx:
    """Just enough of CaseContext for stack_mismatch: hipconfig --version prints *hipconfig*."""

    def __init__(self, hipconfig: str):
        self.node = SimpleNamespace(rock_dir="/r")
        self.work = "/w"
        self._out = hipconfig

    def run(self, argv, **_kw):
        return RunResult(rc=0, output=self._out, timed_out=False, duration=0.0)


def test_torch_stack_mismatch():
    out = "TORCH_HIP 7.16.1 TORCH 2.15.0+rocm10.2.0\n"
    why = stack_mismatch(_FakeCtx("7.18.1-0000000\n"), out)
    assert "HIP 7.16" in why
    assert "HIP 7.18" in why
    assert "2.15.0+rocm10.2.0" in why
    assert stack_mismatch(_FakeCtx("7.16.1-0\n"), out) == ""
    assert stack_mismatch(_FakeCtx(""), out) == ""  # unknown is not a mismatch
    assert stack_mismatch(_FakeCtx("7.18.1\n"), "no version line") == ""


_SIG = "generateRocpd.cpp:315] [read_schema_file] rocpd_sql_load_schema(ROCPD_SQL_ENGINE_SQLITE3, schema_kin"


def _r375(**kw):
    r = dict(aborted=3, prof_rc=0, detach_success=1, hung=0, done="2/2", lost_output="-", signature=_SIG)
    r.update(kw)
    return r


def test_375_tree_nosync_known_on_gfx1151_only_with_the_signature():
    cfg = sync_exit.configs(3)
    (f,) = sync_exit.judge(cfg, {"tree_nosync": [_r375(), _r375(aborted=6)]}, "gfx1151")
    assert f.known == "attach_exit_during_detach"
    assert f.check.endswith("in_control_on_gfx1151")
    assert sync_exit.judge(cfg, {"tree_nosync": [_r375()]}, "gfx942")[0].known is None
    for bad in (
        dict(aborted=0, signature="no_abort_message"),
        dict(hung=1),
        dict(done="1/2"),
        dict(prof_rc=137),
        dict(signature="F1205 tool.cpp:12] other check"),
    ):
        (f,) = sync_exit.judge(cfg, {"tree_nosync": [_r375(), _r375(**bad)]}, "gfx1151")
        assert f.check == "fails_without_the_trigger"
        assert f.known is None
    (f,) = sync_exit.judge(cfg, {"single_sync": [_r375(done="1/1")]}, "gfx1151")
    assert f.check == "fails_without_the_trigger"
    assert f.known is None
