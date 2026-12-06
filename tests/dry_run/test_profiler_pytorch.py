# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the PyTorch profiler sub-area: case table, known-defect keys, lab oracles and verdict mapping.

No GPU, no node: the oracles are pure functions of a driver's output, fed with output in the drivers' formats.
"""

from __future__ import annotations

import json
import os
import pathlib
import re

import pytest

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA_KNOWN
from tests.e2e.profiler._subarea import shared_programs
from tests.e2e.profiler.pytorch import _driver, _lab, _lab_oracles as o
from tests.e2e.profiler.pytorch._cases import CASES, KNOWN_DEFECTS, LAB

ALL_KNOWN = {**AREA_KNOWN, **KNOWN_DEFECTS}


def _summary(rows: dict, failed: str = "") -> str:
    """A tprof summary in the driver's format; rows: {(config, workload): (median_ms, pct, events)}."""
    out = []
    for wl in ("train", "tiny"):
        out.append(f"== workload {wl}: baseline (plain PyTorch) median 1.650 ms; no-SDK baseline 1.64")
        for (cfg, w), (ms, pct, ev) in rows.items():
            if w == wl:
                out.append(f"{cfg:12s} runs=3 median_ms={ms:.3f} vs_plain={pct:+.2f}% gpu_events={ev}")
    return "\n".join(out) + ("\n" + failed if failed else "") + "\n"


BASE = {("none", "train"): (1.65, 0.0, []), ("none", "tiny"): (1.9, 0.0, [])}


def test_case_ids_unique_public_and_programs_exist() -> None:
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert re.fullmatch(r"rpo_\d{3}_[a-z0-9_]+", c.id), c.id
        assert not re.search(r"[A-Z]{2,}-[0-9]+", c.id + c.description), c.id
        assert set(c.binaries) | set(c.optional) <= shared_programs(), c.id
        if c.module == LAB:
            assert c.oracle in o.ORACLES, c.id
            assert c.lab, c.id
            assert c.lab[0] in ("tprof", "pt", "batch", "c1b", "vllm", "vllm_compiler_trace", "feat"), c.id


def test_known_keys_do_not_clash_with_the_area() -> None:
    for k, v in KNOWN_DEFECTS.items():
        assert k not in AREA_KNOWN or AREA_KNOWN[k] == v, k
        assert not re.search(r"[A-Z]{2,}-[0-9]+|\bF\d{1,3}\b", v), k


def test_oracle_tags_are_defined() -> None:
    tags = {"tprof_graph_last_replay_lost", "pytorch_no_attach_thread", "fork_child_buffer", "kineto_clock_gap"}
    for rule in _lab.UNTAGGED.values():
        for ev in (
            {"limit_pct": 5.0},
            {"active_step_worst_pct": 20.0},
            {"lost_in": "sys-trace"},
            {"over_5pct": "sys"},
            {"hung_or_failed": "kt_cp"},
        ):
            k = rule(ev)
            if k:
                tags.add(k)
    assert tags <= set(ALL_KNOWN)


def test_tprof_gate_and_mapping() -> None:
    rows = {**BASE, ("cuda", "train"): (1.86, 12.55, [2840])}
    v, ev = o.ORACLES["t02"](_summary(rows))
    assert v == "FAIL"
    assert ev["limit_pct"] == 5.0
    verdict = _lab.to_verdict(next(c for c in CASES if c.scenario == "t02"), v, ev)
    assert verdict.status == FAIL
    assert verdict.findings[0].known == "tprof_gpu_activity_cost"
    rows[("cuda", "train")] = (1.70, 3.0, [2840])
    assert o.ORACLES["t02"](_summary(rows))[0] == "PASS"
    # failed torch.profiler rounds are a FAIL that is not the known cost
    failed = "tprof_failed name=cuda workload=train failed=1 of=3"
    v, ev = o.ORACLES["t02"](_summary(rows, failed))
    verdict = _lab.to_verdict(next(c for c in CASES if c.scenario == "t02"), v, ev)
    assert verdict.status == FAIL
    assert verdict.findings[0].known is None
    # the baseline's failure is the test's own problem
    assert o.ORACLES["t02"](_summary(rows, "tprof_failed name=none workload=train failed=1 of=3"))[0] == INFRA_ERROR


def test_t17_control() -> None:
    rows = {**BASE, ("cuda_noreg", "train"): (1.66, 0.5, [0])}
    assert o.ORACLES["t17"](_summary(rows))[0] == "PASS"
    rows[("cuda_noreg", "train")] = (1.66, 0.5, [2840])
    v, ev = o.ORACLES["t17"](_summary(rows))
    assert v == "FAIL"
    assert "did_not_disable" in ev["reason"]


def test_t04_active_steps() -> None:
    steps = " ".join(["1.65"] * 7 + ["2.01"] * 5) * 1
    text = _summary(dict(BASE)) + f"schedule per-step median ms (wait=5 warmup=2 active=5 repeat=3): {steps}\n"
    v, ev = o.ORACLES["t04"](text)
    assert v == "FAIL"
    assert ev["active_step_worst_pct"] == pytest.approx(21.8, abs=0.1)
    case = next(c for c in CASES if c.scenario == "t04")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "tprof_schedule_window_cost"


def test_single_configs() -> None:
    text = (
        'single TPROF {"config": "attrib", "kernels": 680, "kernels_linked_to_op": 680, "annotation_ranges": 20}\n'
        'single TPROF {"config": "memcpy", "copies_expected": 400, "copies_recorded": 400, "bytes": [4194304]}\n'
        'single TPROF {"config": "toggle", "gpu_events": 1420, "note": "off for 10"}\n'
    )
    for name in ("t08", "t09", "t19"):
        assert o.ORACLES[name](text)[0] == "PASS", name
    assert o.ORACLES["t09"](text.replace('"copies_recorded": 400', '"copies_recorded": 399'))[0] == "FAIL"
    assert o.ORACLES["t08"]("")[0] == INFRA_ERROR


def test_t10_kineto_under_rocprofv3() -> None:
    text = (
        'kineto alone: "kineto_gpu_events": 10000 | client\n'
        'kineto under rocprofv3 --kernel-trace: "kineto_gpu_events": 0 rocprofv3_kernel_rows=10502 | \n'
        'kineto under rocprofv3 --sys-trace: "kineto_gpu_events": 0 rocprofv3_kernel_rows=10502 | \n'
    )
    v, ev = o.ORACLES["t10"](text)
    assert v == "FAIL"
    case = next(c for c in CASES if c.scenario == "t10")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_under_rocprofv3"
    assert o.ORACLES["t10"](text.replace("10000", "0"))[0] == INFRA_ERROR


def test_children_oracles() -> None:
    text = (
        "child-tprof method=spawn parent_init=0: TORCH_CHILD pid=1 method=spawn ok=True kineto_gpu_events=100 "
        "TORCH_CHILD pid=2 method=spawn ok=True kineto_gpu_events=100\n"
        "child-tprof method=spawn parent_init=1: TORCH_CHILD pid=3 method=spawn ok=True kineto_gpu_events=0 "
        "TORCH_CHILD pid=4 method=spawn ok=True kineto_gpu_events=0\n"
        "child-rocprofv3 method=forkserver rc=0 exitcode=1 exitcode=1  errors=2\n"
    )
    assert o.ORACLES["mp07"](text)[0] == "FAIL"
    v, ev = o.ORACLES["mp05"](text)
    assert v == "FAIL"
    assert ev["child_exitcodes"] == "1,1"
    ok = text.replace("exitcode=1 exitcode=1  errors=2", "exitcode=0 exitcode=0  errors=0")
    assert o.ORACLES["mp05"](ok)[0] == "PASS"


def test_g02_race_known_other_loss_new() -> None:
    race = "TORCH_GRAPH mode=graph nodes=256 replays=8 expected=2048 got=1792 delay_ms=0\n"
    v, ev = o.g02(race)
    assert v == "FAIL"
    assert ev["known"] == "tprof_graph_last_replay_lost"
    assert "new" not in ev
    delayed = "TORCH_GRAPH mode=graph nodes=256 replays=8 expected=2048 got=1792 delay_ms=20\n"
    v, ev = o.g02(delayed)
    assert v == "FAIL"
    assert "new" in ev
    assert "known" not in ev
    assert o.g02("TORCH_GRAPH mode=eager nodes=4 replays=8 expected=32 got=32 delay_ms=0\n")[0] == "PASS"


def test_s04_and_mp09() -> None:
    s = "\n".join(f"faults {t} SUMMARY: faults=0 runs={n}" for t, n in (("sys", 8), ("kernel", 3), ("none", 2)))
    assert o.s04(s)[0] == "PASS"
    assert o.s04(s.replace("faults sys SUMMARY: faults=0", "faults sys SUMMARY: faults=1"))[0] == "FAIL"
    assert o.s04(s.replace("faults none SUMMARY: faults=0", "faults none SUMMARY: faults=1"))[0] == INFRA_ERROR
    ddp = (
        "ddp baseline rc=0 elapsed=20s rank0 step 0 loss 1.2345;rank1 step 0 loss 1.2345;\n"
        "ddp rank0_3groups rc=137 elapsed=200s \n"
        "ddp all_1group rc=0 elapsed=30s rank0 step 0 loss 1.2345;rank1 step 0 loss 1.2345;\n"
    )
    v, ev = o.mp09(ddp)
    assert v == "PASS"
    assert ev["documented_limitation"] == "rank0_3groups=killed_at_time_limit"
    v, ev = o.mp09(
        ddp.replace(
            "all_1group rc=0 elapsed=30s rank0 step 0 loss 1.2345", "all_1group rc=0 elapsed=30s rank0 step 0 loss 1.3"
        )
    )
    assert v == "FAIL"
    assert ev["all_1group"] == "wrong_loss"


def test_p12_and_at06() -> None:
    lines = "".join(
        f"carveout mode={m} | CARVE ratio matmul={r} linear=1.10 (1.00 = carve-out had no effect)\n"
        for m, r in (
            ("none", "1.13"),
            ("--kernel-trace", "1.13"),
            ("--sys-trace", "1.01"),
            ("--hip-runtime-trace", "1.14"),
        )
    )
    v, ev = o.p12(lines)
    assert v == "FAIL"
    assert ev["lost_in"] == "sys-trace"
    case = next(c for c in CASES if c.scenario == "p12")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "carveout_lost_queue_replacement"
    v, ev = o.p12(
        lines.replace("mode=--kernel-trace | CARVE ratio matmul=1.13", "mode=--kernel-trace | CARVE ratio matmul=1.00")
    )
    assert _lab.to_verdict(case, v, ev).findings[0].known is None
    both = lines.replace(
        "mode=--hip-runtime-trace | CARVE ratio matmul=1.14", "mode=--hip-runtime-trace | CARVE ratio matmul=1.02"
    )
    v, ev = o.p12(both)
    assert ev["lost_in"] == "sys-trace,hip-runtime-trace"
    assert _lab.to_verdict(case, v, ev).findings[0].known == "carveout_lost_queue_replacement"
    assert o.p12(lines.replace("mode=none | CARVE ratio matmul=1.13", "mode=none | CARVE ratio matmul=1.01"))[0] == (
        "SKIP_UNSUPPORTED"
    )
    at = "at06 attach_thread=0\nat06 attach rc=1 kernels=0 marker_records=0\nat06 noattach target_rc=0 steps=40\n"
    assert o.at06(at)[1]["known"] == "pytorch_no_attach_thread"
    assert "new" in o.at06(at.replace("attach_thread=0", "attach_thread=1"))[1]


def test_c1b_and_s06b() -> None:
    lines = "".join(
        f"c1b mode={m} run{r} rc=0 elapsed=30s sizes=4 kernel_trace_files=0 "
        f"131072:{b} 524288:{b} 2097152:{b} 8388608:{b}\n"
        for m, b in (("none", 100.0), ("kernel", 99.0), ("sys", 45.0))
        for r in (1, 2)
    )
    v, ev = o.ORACLES["com01b"](lines)
    assert v == "FAIL"
    assert ev["over_5pct"] == "sys"
    case = next(c for c in CASES if c.scenario == "com01b")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "collective_sys_trace_cost"
    hung = "c1b mode=kt_cp run1 rc=137 elapsed=300s sizes=2\nc1b mode=none run1 rc=0 elapsed=30s sizes=4\n"
    v, ev = o.ORACLES["s06b"](hung)
    s06b = next(c for c in CASES if c.scenario == "s06b")
    assert v == "FAIL"
    assert _lab.to_verdict(s06b, v, ev).findings[0].known == "collection_period_hang"
    v, ev = o.ORACLES["s06b"](hung.replace("mode=none run1 rc=0", "mode=none run1 rc=137"))
    assert _lab.to_verdict(s06b, v, ev).findings[0].known is None


def test_vllm_oracles() -> None:
    base = "vllm plain rc=0 elapsed=60s VLLM_READY VLLM_GEN n=4\n"
    s09 = base + "vllm cycles20 rc=0 elapsed=94s VLLM_DONE mode=cycles\n"
    assert o.ORACLES["s09"](s09)[0] == "PASS"
    mp11 = (
        base + "vllm tprof rc=0 elapsed=70s VLLM_GEN\nVLLM_TRACE file=a.json gpu_kernels=20296\n"
        "vllm rpv3_kernel_tprof rc=0 elapsed=80s VLLM_GEN\nVLLM_TRACE file=b.json gpu_kernels=0\n"
    )
    v, ev = o.ORACLES["mp11"](mp11)
    case = next(c for c in CASES if c.scenario == "mp11")
    assert v == "FAIL"
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_under_rocprofv3"
    s10 = (
        "S10 run=csv rc=134 generated=4 mmap_error=1\nS10 run=rocpd rc=134 generated=4 mmap_error=1\n"
        "S10 run=spawn rc=0 generated=4 mmap_error=0\n"
    )
    assert o.s10(s10)[1]["known"] == "fork_child_buffer"
    assert "new" in o.s10(s10.replace("run=spawn rc=0", "run=spawn rc=1"))[1]


def test_judge_rules_and_clock_gap() -> None:
    case = next(c for c in CASES if c.scenario == "t09")
    assert _lab.judge(case, "LAB_INFRA_ERROR x", 0)[0] == INFRA_ERROR
    text = 'single TPROF {"config": "memcpy", "copies_expected": 400, "copies_recorded": 0, "bytes": []}\n'
    assert _lab.judge(case, text, 1)[0] == INFRA_ERROR
    v, ev = _lab.judge(case, text, 0)
    ev = _lab.apply_clock_gap(case, v, ev, 30.0)
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_clock_gap"
    t17 = next(c for c in CASES if c.scenario == "t17")
    assert "known" not in _lab.apply_clock_gap(t17, "FAIL", {"gpu_events": 0}, 30.0)
    assert _lab.to_verdict(case, "SKIP_UNSUPPORTED", {"reason": "x"}).status == UNSUPPORTED
    assert _lab.to_verdict(case, "PASS", {"copies_recorded": 400}).status == PASS


# ----------------------------------------------------------------------------- driver cases
DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "e2e" / "profiler" / "pytorch" / "drivers"
DRIVER_TAGS = {
    "interaction_driver.py": {
        "cu_mask_dropped_queue_replacement",
        "blocking_sync_waits_spin",
        "stream_create_pending_callback_hang",
        "signal_pool_crash_pmc",
        "fork_handler_deadlock",
        "module_unload_waits",
        "signal_handlers_replaced",
        "attach_signal_handlers",
        "attach_new_queue",
    },
    "torch_features_driver.py": {
        "kineto_under_rocprofv3",
        "tprof_kernel_name_kd_suffix",
        "tprof_device_index",
        "proton_late_no_data",
        "proton_late_rocprofv3",
        "kineto_buffer_full_silent",
        "proton_late_exit_abort",
        "inductor_kernel_file_missing",
    },
    "torch_interaction_driver.py": {
        "code_object_load_waits",
        "signal_handlers_replaced",
        "tprof_fault_stop_raises",
        "fault_exit_hang",
        "pytorch_no_attach_thread",
        "shared_output_database",
    },
    "torch_moments_driver.py": {"pytorch_no_attach_thread", "profiler_start_stop_other_thread"},
    "attach_interaction_driver.py": {
        "attach_rss_growth",
        "attach_signal_handlers",
        "reattach_missing_state_abort",
        "attacher_killed_kills_target",
        "attach_children_profiled",
        "attach_stopped_or_traced_target",
        "attach_pmc_long_kernel_abort",
        "attach_getenv_crash",
    },
    "_driver_common.py": {"kineto_clock_gap"},
}


@pytest.mark.parametrize("name", sorted(DRIVER_TAGS))
def test_driver_tags_are_known_and_public(name: str) -> None:
    src = (DRIVERS / name).read_text()
    for tag in DRIVER_TAGS[name]:
        assert f'"{tag}"' in src, (name, tag)
        assert tag in ALL_KNOWN, (name, tag)
    assert not re.search(r"\bF\d{1,3}\b(?!\d)|[A-Z]{2,}-\d+", src.replace("# noqa: F401", "")), name


def test_every_driver_case_has_its_driver() -> None:
    for c in CASES:
        if c.module != LAB:
            assert (DRIVERS / c.driver).is_file(), c.id
            assert not c.gpu2 or c.gpus == 2, c.id


def test_driver_verdict_parse() -> None:
    known = set(ALL_KNOWN)
    line = {
        "status": "FAIL",
        "evidence": {"modes": 9},
        "new": ["kernel:threads:crash"],
        "known": ["sys:cumask:cu_mask_dropped(cu_mask_dropped_queue_replacement)", "x/tprof:hang(not_a_key)"],
        "reported": ["pmc:xstream_spin:serialized(counter collection serializes dispatches)"],
    }
    v = _driver.parse("noise\nPROFILER_CASE_VERDICT " + json.dumps(line) + "\n", known)
    assert v.status == FAIL
    by_label = {f.detail: f for f in v.findings}
    assert by_label["kernel:threads:crash"].known is None
    assert by_label["kernel:threads:crash"].check == "crash"
    assert by_label["sys:cumask:cu_mask_dropped(cu_mask_dropped_queue_replacement)"].known == (
        "cu_mask_dropped_queue_replacement"
    )
    assert by_label["x/tprof:hang(not_a_key)"].known is None  # an unknown tag fails the test as new
    ok = dict(line, status="PASS", new=[], known=[])
    assert _driver.parse("PROFILER_CASE_VERDICT " + json.dumps(ok), known).status == PASS
    skip = {"status": "SKIP_UNSUPPORTED", "evidence": {"reason": "x"}}
    assert _driver.parse("PROFILER_CASE_VERDICT " + json.dumps(skip), known).status == UNSUPPORTED
    assert _driver.parse("Traceback ...\n", known).status == INFRA_ERROR


def test_cb09_and_spm_leftover() -> None:
    kt = "feat kt rc=0 wall_s=3.1 files[kernel_trace.csv:2160] kernels[k_compute=1100 k_graph=800] errors=0 done=True"
    text = kt + "\nfeat spm_ok rc=0 wall_s=9 files[] kernels[] errors=0 done=True summary_bytes=-\n"
    v, ev = o.ORACLES["cb09"](text)
    assert v == "PASS"
    assert ev["exit_0_and_done"] == 2
    assert o.ORACLES["cb09"](text.replace("k_compute=1100", "k_compute=11000"))[0] == "FAIL"
    case = next(c for c in CASES if c.scenario == "cb09")
    v, ev = _lab.judge(case, text + "spm_leftover pids=[123:D] (stuck)\n", 0)
    verdict = _lab.to_verdict(case, v, ev)
    assert verdict.status == FAIL
    assert [f.known for f in verdict.findings] == ["spm_stuck_session"]


def test_sub_area_files_are_public() -> None:
    """No tracker keys, finding numbers, home paths, image names of internal repositories or the old env prefix, nor
    any site-specific term listed (comma-separated) in ROCM_TEST_PROFILER_BLOCKED_TERMS (set where the tests run, never
    committed)."""
    terms = [t.strip() for t in os.environ.get("ROCM_TEST_PROFILER_BLOCKED_TERMS", "").split(",") if t.strip()]
    root = DRIVERS.parent
    for f in sorted(root.rglob("*.py")):
        src = f.read_text().replace("# noqa: F401", "")
        assert not re.search(r"[A-Z]{2,}-\d+|\bF\d{1,3}(?:_|\b)", src), f.name
        assert not re.search(r"-internal\b|/home/|\bRPO_", src), f.name
        assert not [t for t in terms if t in src], f.name


def test_lab_driver_reports_shell_exit_status() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("lab_torch", DRIVERS / "lab_torch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.shell_rc(-6) == 134
    assert mod.shell_rc(0) == 0
    rc, _ = mod.run(["sh", "-c", "kill -ABRT $$"], timeout=30)
    assert rc == 134  # the oracles parse rc=<digits>, as the shell scripts printed
    rc, _ = mod.run(["sleep", "30"], timeout=0.5, kill_at_once=True)
    assert rc == 137


def test_gpu_fault_case_runs_weekly_only() -> None:
    """rpo_361 makes a real GPU memory fault (and a GPU trap) in its own process; a fault can disturb another
    process's job on the same GPU, so the case stays out of the nightly set (not marked state-mutating: it changes no
    persistent GPU or host state)."""
    case = next(c for c in CASES if c.id == "rpo_361_pytorch_interaction")
    assert case.ci == "weekly"
    assert not case.risky
