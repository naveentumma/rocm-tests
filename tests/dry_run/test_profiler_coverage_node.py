# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the feature-coverage cases that need root, several GPUs or the whole node
(tests/e2e/profiler/coverage/_cases_node.py and _oracles_node.py). No GPU needed."""

from __future__ import annotations

from tests.e2e.profiler.coverage import _oracles_node as o
from tests.e2e.profiler.coverage._all import CASES
from tests.e2e.profiler.coverage._lab import judge

CASE = {c.sid: c for c in CASES}


def keys(ev: dict) -> list[str]:
    return [str(x).split(":", 1)[0] for x in ev.get("known", [])]


def test_all_cases():
    assert len(CASES) == 77


def test_markers_from_table():
    gated = [c.id for c in CASES if c.risky]
    assert gated == ["rpo_177_cb_10"]
    assert all(c.gpus == 1 and not c.root for c in CASES if c.ci == "nightly")
    assert {c.sid for c in CASES if c.gpus == "all"} == {
        "s_06",
        "com_01",
        "at_05",
        "pg_01",
        "pg_02",
        "pg_04",
        "pg_05",
        "pg_06",
    }


def test_com01_sys_loss_is_known_other_loss_new():
    base = "com01 mode=none run1 rc=0 33554432:100.0 134217728:200.0\n"
    sys_ = "com01 mode=sys run1 rc=0 33554432:91.4 134217728:198.0\n"
    kt = "com01 mode=kernel run1 rc=0 33554432:99.5 134217728:199.0\n"
    v, ev = o.com01_oracle(base + sys_ + kt)
    assert v == "FAIL"
    assert keys(ev) == ["sys_trace_rccl_bandwidth"]
    assert "new" not in ev
    v, ev = o.com01_oracle(base + sys_ + kt.replace("99.5", "90.0"))
    assert "kernel" in ev["new"]


def test_churn_cross_gpu_stall_known():
    rows = []
    for nb, over in (("none", 4), ("plain", 90), ("sys", 60), ("other", 38)):
        for v in ("pmc", "kt", "self"):
            rows.append(
                f"churn neighbour={nb} victim={v} run1 rc=0 neighbour_processes=5 n=8000 wrong=0 over_2x={over} "
                "victim_gpu_id=1 nb_pids_on_victim_gpu=0 nb_pids_on_other_gpus=3 attribution=ok"
            )
    v, ev = o.e_churn("\n".join(rows))
    assert v == "FAIL"
    assert keys(ev) == ["cross_gpu_process_exit_stall"]
    assert ev["without_profiler"] == "reproduced"


def test_dyndbg_control_and_known():
    ctl = "dyndbg mode=none rc=0 new_kernel_lines=66 limit_reached=0 kinds=[]\n"
    kt = "dyndbg mode=kt rc=0 new_kernel_lines=1000 limit_reached=1 kinds=[]\n"
    v, ev = o.g_dyndbg(ctl + kt)
    assert v == "FAIL"
    assert keys(ev) == ["kfd_event_limit"]
    v, ev = o.g_dyndbg(ctl.replace("limit_reached=0", "limit_reached=2") + kt)
    assert v == "INFRA_ERROR"


def test_at02_root_attach_known():
    text = (
        "at02 kerneltrace attacher=root target_owner=root target_found=1 rocprofv3_rc=0 target_rc=0 kernels_traced=10\n"
        "at02 systrace attacher=root target_owner=root target_found=1 rocprofv3_rc=0 target_rc=0 kernels_traced=10\n"
        "at02 cross_user attacher=root target_owner=user target_found=1 rocprofv3_rc=0 target_rc=134 "
        "kernels_traced=10 mmap_errors=0\n"
    )
    v, ev = o.at_oracle("at02", o.at02)(text)
    assert v == "FAIL"
    assert keys(ev) == ["root_attach_user_target"]


def test_rdna_precondition():
    base = (
        "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=1 monotonic=1 total=0] expected_user_waves=100\n"
    )
    pl = "perf_level gpu=0 level=auto kfd_profiler=0 perf_level_needed=1\n"
    warn = "perf_level_warning src=daemon text=[Agent 1 has power_dpm_force_performance_level=auto]\n"
    v, ev = o.dc_plain("lab_gfx=gfx1151\n" + pl + base + warn)
    assert v == "SKIP_UNSUPPORTED"
    v, ev = o.dc_plain("lab_gfx=gfx1151\n" + pl + base + "perf_level_warning src=none text=[]\n")
    assert v == "FAIL"
    assert ev["new"] == "documented_perf_level_warning_missing"
    v, ev = o.dc_plain("lab_gfx=gfx942\n" + base.replace("total=0", "total=100"))
    assert v == "PASS"


def test_judge_idle_inconclusive():

    dc = CASE["dc_01"]
    text = (
        "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=1 monotonic=1 total=100] "
        "expected_user_waves=100\nidle_check dc_plain_r1_before scope=gpu1 foreign=[555:python3] fd_scan=sudo "
        "verified=yes\n"
    )
    v, ev = judge(dc, text, 0)
    assert v == "INCONCLUSIVE"
    assert "555:python3" in ev["other_gpu_processes"]


def test_cache_key_separates_cases_with_later_steps():
    from tests.e2e.profiler.coverage._lab import cache_key

    subst = {"R": "/r"}
    assert cache_key(CASE["dc_01"], subst, ["1"]) == cache_key(CASE["dc_02"], subst, ["1"])
    assert cache_key(CASE["dc_01"], subst, ["1"]) != cache_key(CASE["dc_03"], subst, ["1"])
    assert cache_key(CASE["dc_01"], subst, ["1"]) != cache_key(CASE["dc_01"], subst, ["2"])


STRIX_CHURN = (
    "c12 neighbour=churn rc=0 neighbour_processes=229 waves=2432 dispatches=8000 doubled=41 with_restored=0 "
    "doubled_and_restored=0 partial=465 net_waves_wrong=506 net_wrong_whole=41 net_wrong_partial=465 "
    "net_wrong_values=[(2560.0, 168), (2816.0, 1), (2944.0, 1), (3072.0, 5), (3200.0, 1)] restored_on_normal=0 | x\n"
)
STRIX_NONE = (
    "c12 neighbour=none rc=0 neighbour_processes=0 waves=2432 dispatches=8000 doubled=0 with_restored=0 "
    "doubled_and_restored=0 partial=0 net_waves_wrong=0 net_wrong_whole=0 net_wrong_partial=0 net_wrong_values=[] | x\n"
)


def test_c12_rdna_restored_waves_known_only_with_the_signature():
    v, ev = o.g_c12("lab_gfx=gfx1151\n" + STRIX_NONE + STRIX_CHURN)
    assert v == "FAIL"
    assert keys(ev) == ["rdna_restored_waves_zero"]
    assert "new" not in ev
    assert "new" in o.g_c12("lab_gfx=gfx942\n" + STRIX_NONE + STRIX_CHURN)[1]
    for bad in (
        STRIX_CHURN.replace("(2560.0, 168)", "(2000.0, 168)"),
        STRIX_CHURN.replace("with_restored=0", "with_restored=3"),
        STRIX_CHURN.replace(" waves=2432", ""),
    ):
        v, ev = o.g_c12("lab_gfx=gfx1151\n" + STRIX_NONE + bad)
        assert v == "FAIL"
        assert "new" in ev
        assert "known" not in ev


def test_i04_unsupported_modes_reported():
    text = (
        "== bare rc=0 wall_ms=1001 launch_sync_ns=7344.1\n== kernel rc=0 wall_ms=3455 launch_sync_ns=10950.1\n"
        "== pcs skipped=unsupported(pcs_not_on_this_gpu)\n"
    )
    v, ev = o.interfaces_oracle(text)
    assert v == "PASS"
    assert ev["unsupported_modes"] == "pcs"
    assert o.interfaces_oracle(text + "== pmc rc=1 wall_ms=1 launch_sync_ns=NA\n")[0] == "FAIL"
