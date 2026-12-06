# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the overhead sub-area (tests/e2e/profiler/overhead): case table, statistics, oracles of the case
modules and the node-side drivers (run on synthetic data as local subprocesses). No GPU required."""

from __future__ import annotations

import importlib
import json
import pathlib
import sqlite3
import subprocess
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS
from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA_KNOWN
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.overhead import _case_overhead as ovh, _util as u
from tests.e2e.profiler.overhead._cases import CASES, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1] / "e2e" / "profiler" / "overhead"
DRIVERS = SUB / "drivers"


# ---------------------------------------------------------------- case table


def test_case_ids_unique_and_named():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert c.id.startswith("rpo_"), c.id
        assert c.id.split("_")[1].isdigit(), c.id
        assert c.description
        assert c.stall > 0


def test_case_modules_exist():
    sub = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers",))
    for c in CASES:
        mod = case_module(c, sub)
        assert callable(getattr(mod, "run", None)), c.module


def test_programs_exist_in_shared_build():
    have = shared_programs()
    for c in CASES:
        for p in (*c.binaries, *c.optional):
            assert p in have, f"{c.id}: {p} not in src/CMakeLists.txt"


def test_known_keys_do_not_clash():
    for k, v in KNOWN_DEFECTS.items():
        assert k not in AREA_KNOWN or AREA_KNOWN[k] == v


def test_known_keys_used_by_modules_are_defined():
    known = {**AREA_KNOWN, **KNOWN_DEFECTS}
    for c in CASES:
        for key in getattr(importlib.import_module(f"tests.e2e.profiler.overhead.{c.module}"), "KNOWN_KEYS", ()):
            assert key in known, f"{c.module}: {key}"


# ---------------------------------------------------------------- statistics


def test_med_takes_lower_middle_of_even_counts():
    assert u.med([3, 1, 2]) == 2
    assert u.med([4, 1, 3, 2]) == 2
    assert u.med([5.0, 7.0]) == 5.0
    assert u.med([]) is None
    assert u.med(["", "x", "2.5"]) == 2.5


def test_spread_and_percentages():
    assert u.spread_pct([100, 110, 105]) == 10.0
    assert u.spread_pct([]) == 0.0
    assert u.pct_slower(10.0, 10.5) == 5.0
    assert u.pct_fewer(100.0, 95.0) == 5.26
    assert u.pct_slower(None, 1.0) is None
    assert u.pct_fewer(1.0, 0) is None
    assert u.round2(5.004, 1) == 5.0


def test_win_eval_states():
    assert u.win_eval(5, 100, 100, 104)["state"] == "ok"
    r = u.win_eval(5, 100, 110, 112)  # mean 105, pct 6.67, spread 9.52
    assert r["state"] == "band"
    assert r["pct"] == 6.67
    assert r["spread"] == 9.52
    assert u.win_eval(1, 100, 100, 103)["state"] == "over"
    bad = u.win_eval(1, 100, "", 103)
    assert bad["state"] == "band"
    assert bad["invalid"]
    assert u.win_eval(1, 100, 100, "nan")["state"] == "band"


def test_judge_limit():
    assert u.judge_limit(2.0, 2, 0) == "ok"
    assert u.judge_limit(3.0, 2, 1.5) == "band"
    assert u.judge_limit(4.0, 2, 1.5) == "over"
    assert u.judge_limit(None, 2, 10) == "over"


def test_field_parsing():
    line = "HPC app=stencil step_ms=0.71 check=abc step_ms=0.72"
    assert u.field(line, "step_ms") == "0.72"
    assert u.field(line, "app") == "stencil"
    assert u.field("xstep_ms=1", "step_ms") == ""
    assert u.field(None, "k") == ""
    assert u.first_line("a\nHPC x=1\nHPC x=2", "HPC") == "HPC x=1"


# ---------------------------------------------------------------- 01-09, 30: run_overhead.py summary


def test_split_args():
    wl, modes, extra = ovh.split_args(("launch_bound", "--modes", "baseline", "kernel", "--env", "A=1"))
    assert (wl, modes, extra) == ("launch_bound", ["baseline", "kernel"], ["--env", "A=1"])
    wl, modes, extra = ovh.split_args(("gemm",))
    assert modes == list(ovh.DEFAULT_MODES)
    assert extra == []


def test_unsupported_modes():
    prof = {"counters": ["SQ_WAVES"], "pcs_methods": []}
    assert ovh.unsupported_modes(["baseline", "pmc", "pc_sampling"], prof) == ["pmc", "pc_sampling"]
    assert ovh.unsupported_modes(["baseline", "pmc"], {"counters": []}) == []  # unknown list: run all
    prof = {"counters": ["SQ_WAVES", "GRBM_COUNT"], "pcs_methods": ["host_trap"]}
    assert ovh.unsupported_modes(["pmc", "pc_sampling"], prof) == []


def _summary(**modes):
    return {
        "meta": {"rocprofv3_version": "rocprofv3 version: 1.4.2 | x"},
        "workloads": [
            {
                "workload": "w",
                "baseline": {"host_median_s": 0.01},
                "modes": {
                    m: {"verdict": v, "iteration_time": {"overhead_pct": p, "ci_pct": [p - 1, p + 1]}, "problems": pr}
                    for m, (v, p, pr) in modes.items()
                },
            }
        ],
    }


def test_judge_summary_outcomes():
    v = ovh.judge(_summary(sdk_idle=("PASS", 0.1, []), kernel=("REPORT_ONLY", 60.0, [])), ["baseline"], [])
    assert v.status == PASS
    assert any("kernel" in r for r in v.reported)
    assert v.metrics["kernel_overhead_pct"] == 60.0
    assert v.metrics["kernel_ci_high_pct"] == 61.0
    v = ovh.judge(_summary(sdk_idle=("INCONCLUSIVE", 1.9, [])), ["baseline", "sdk_idle"], [])
    assert v.status == INCONCLUSIVE
    v = ovh.judge(
        _summary(
            sdk_idle=("INCONCLUSIVE", 1.9, []), kernel=("FAIL", 2.0, ["kernel tracing enabled but no kernel records"])
        ),
        ["baseline"],
        [],
    )
    assert v.status == FAIL
    assert v.findings[0].where == "kernel"
    assert not v.findings[0].known
    assert "no_kernel" in v.findings[0].detail.replace("kernel_tracing_enabled_but_no_kernel", "no_kernel")
    v = ovh.judge({"workloads": [{"error": "only 1 usable baseline runs"}]}, ["baseline"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge({"workloads": [{"modes": {}}]}, ["baseline", "kernel"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge(_summary(kernel=("WEIRD", 1.0, [])), ["baseline", "kernel"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge(_summary(), ["baseline"], ["pmc"])
    assert v.status == PASS
    assert "pmc" in v.reported[-1]


def _run_record(mode, rnd, host, problems=()):
    return {
        "workload": "gemm",
        "mode": mode,
        "round": rnd,
        "exit_code": 0,
        "timed_out": False,
        "wall_s": 10.0,
        "peak_rss_kb": 1000,
        "user_s": 1.0,
        "sys_s": 0.1,
        "cmd": [],
        "problems": list(problems),
        "result": {
            "host_median_s": host,
            "gpu_median_s": host,
            "units_per_iter": 1,
            "unit": "gemm",
            "setup_s": 1.0,
            "warmup_s": 0.1,
            "measure_s": 0.5,
            "correct": True,
            "correctness_error": None,
            "extra": {},
            "env": {},
        },
    }


def test_run_overhead_from_runs(tmp_path):
    """The measurement driver's statistics on synthetic runs: kernel +0.2% PASS at 5%, sys +30% FAIL at 15%, a mode
    with a problem in every run FAIL, sdk_idle 1% gate."""
    runs = []
    for r in range(5):
        runs.append(_run_record("baseline", r, 0.0100 + r * 1e-6))
        runs.append(_run_record("kernel", r, 0.01002 + r * 1e-6))
        runs.append(_run_record("sys", r, 0.0130 + r * 1e-6))
        runs.append(_run_record("sdk_idle", r, 0.0100 + r * 1e-6, ["kernel tracing enabled but no kernel records"]))
    f = tmp_path / "runs.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in runs))
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "run_overhead.py"), "--from-runs", str(f)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1, r.stderr
    data = json.loads((tmp_path / "summary.json").read_text())
    modes = data["workloads"][0]["modes"]
    assert modes["kernel"]["verdict"] == "PASS"
    assert modes["sys"]["verdict"] == "FAIL"
    assert round(modes["sys"]["iteration_time"]["overhead_pct"]) == 30
    assert modes["sdk_idle"]["verdict"] == "FAIL"
    v = ovh.judge(data, ["baseline", "kernel", "sys", "sdk_idle"], [])
    assert v.status == FAIL
    assert {x.where for x in v.findings} == {"sys", "sdk_idle"}


def test_run_overhead_lists_modes():
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "run_overhead.py"), "--list"], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0
    assert "sdk_idle" in r.stdout
    assert "launch_bound" in r.stdout


# ---------------------------------------------------------------- records.py


def _records(*args) -> dict:
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "records.py"), *args], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_records_csv_rocpd_and_ranks(tmp_path):
    for pid, n in (("101", 3), ("102", 0)):
        d = tmp_path / "t" / pid
        d.mkdir(parents=True)
        rows = "".join(f"{pid},k_{i},{100 + i},{200 + 2 * i}\n" for i in range(n))
        (d / "run_kernel_trace.csv").write_text("Process_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n" + rows)
    db = sqlite3.connect(tmp_path / "t" / "x_results.db")
    db.execute("create table kernels (name text)")
    db.executemany("insert into kernels values (?)", [("a",), ("b",)])
    db.commit()
    db.close()
    c = _records("counts", str(tmp_path / "t"))
    assert c["csv"]["kernel"] == 3
    assert c["rocpd"]["kernel"] == 2
    assert _records("trace_kernels", str(tmp_path / "t"))["kernels"] == 5
    rk = _records("ranks_with_kernels", str(tmp_path / "t"))
    assert rk["ranks"] == 1
    assert rk["per_pid"] == {"101": 3}
    dur = _records("durations", str(tmp_path / "t" / "101"), "k_")
    assert dur["n"] == 3
    assert dur["median_ms"] == pytest.approx(101e-6)


def test_records_torch_traces_and_counters(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"traceEvents": [{"cat": "kernel"}, {"cat": "cpu_op"}]}))
    (tmp_path / "b.json").write_text(json.dumps({"traceEvents": []}))
    (tmp_path / "c.json").write_text("{trunc")
    t = _records("torch_traces", str(tmp_path))
    assert t == {"files": 3, "files_with_kernels": 1, "kernels": 1, "bytes": t["bytes"], "unreadable": 1}
    (tmp_path / "run_counter_collection.csv").write_text("h\n1\n2\n")
    assert _records("counter_rows", str(tmp_path))["rows"] == 2


# ---------------------------------------------------------------- 31, 32, 66, 67, 68 oracles


def test_31_tprof_vs_rocprofv3():
    from tests.e2e.profiler.overhead import _case_tprof_vs_rocprofv3 as m

    assert m.tprof('x\nTPROF {"median_ms": 5.0, "gpu_events": 0}') == (5.0, 0)
    assert m.tprof('TPROF {"median_ms": 5.0}') == (5.0, "-")
    assert m.tprof("nothing") == (None, None)
    assert m.judge(None, 1, 1, 1, 1, 0.0).status == INFRA_ERROR
    assert m.judge(5.0, 5.5, 0, 5.2, 100, 0.0).status == PASS  # no clock gap: measurement only
    v = m.judge(5.0, 5.5, 0, 5.2, 100, 30.0)
    assert v.status == FAIL
    assert v.findings[0].known == "kineto_clock_gap"
    assert m.judge(5.0, 5.5, "-", 5.2, 100, 30.0).status == PASS
    assert m.judge(5.0, None, None, 5.2, 100, 30.0).status == FAIL


def test_32_torch_compile_training():
    from tests.e2e.profiler.overhead import _case_torch_compile_training as m

    t = {"none": ["10", "10.1", "9.9"], "kernel": ["10.4", "10.5", "10.3"], "sys": ["11", "11.2", "11.1"]}
    k = {"kernel": [5, 5, 5], "sys": [5, 5, 5]}
    assert m.judge(t, k).status == PASS
    assert m.judge({**t, "kernel": ["10.6", "10.6", "10.6"]}, k).status == FAIL  # +6.0%
    assert m.judge({**t, "none": ["", ""]}, k).status == INFRA_ERROR
    assert m.judge({**t, "sys": [""]}, k).status == FAIL
    assert m.judge(t, {**k, "sys": [5, 0, 5]}).findings[0].check == "profiled_run_without_kernel_records"


def test_66_hpc_miniapps():
    from tests.e2e.profiler.overhead import _case_hpc_miniapps as m

    assert m.duration_ok(0.70, 0.71)
    assert not m.duration_ok(0.70, 0.75)
    assert m.duration_ok(20.3, 20.0)  # within 2%
    r = m.judge_app("stencil", 3, ["1.0", "1.0", "1.0"], ["1.01", "1.01", "1.01"], ["c"] * 6, 0, ["ok"] * 3)
    assert r["bad"] == []
    assert not r["noisy"]
    r = m.judge_app("stencil", 3, ["1.0", "1.05", "1.0"], ["1.03", "1.03", "1.03"], ["c"] * 6, 0, ["ok"] * 3)
    assert r["noisy"]  # +3% within 2% + 5% spread
    r = m.judge_app("stencil", 3, ["1.0", "1.0", "1.0"], ["1.03", "1.03", "1.03"], ["c", "d"] * 3, 1, ["ok"] * 3)
    assert len(r["bad"]) == 3
    assert "infra" in m.judge_app("stencil", 3, ["1.0", ""], [], [], 0, [])
    assert m.judge([("stencil", r)]).status == FAIL


def test_67_hpc_solvers():
    from tests.e2e.profiler.overhead import _case_hpc_solvers as m

    v = {
        "cg.none": ["100", "100"],
        "cg.kernel": ["99", "99"],
        "cg.sys": ["80", "80"],
        "streams.none": ["3.0", "3.0"],
        "streams.kernel": ["2.9", "2.9"],
        "streams.sys": ["2.0", "2.0"],
    }
    res = {"cg": ["1e-6"] * 6, "streams": ["5"] * 6}
    assert m.judge(v, res, 2).status == PASS
    assert m.judge({**v, "streams.kernel": ["2.5", "2.5"]}, res, 2).status == FAIL  # 0.83 kept
    assert m.judge({**v, "cg.kernel": ["90", "90"]}, res, 2).status == FAIL
    assert m.judge({**v, "cg.none": ["100", "110"], "cg.kernel": ["97", "97"]}, res, 2).status == INCONCLUSIVE
    assert m.judge({**v, "cg.none": ["100"]}, res, 2).status == INFRA_ERROR
    assert m.judge(v, {**res, "cg": ["1e-6", "2e-6"]}, 2).status == FAIL


def test_68_hf_models():
    from tests.e2e.profiler.overhead import _case_hf_models as m

    ev, bad = m.judge_model("bert", {"none": ["100", "100"], "kernel": ["96", "96"], "sys": ["88", "88"]})
    assert bad == []
    assert ev["bert_kernel_overhead_pct"] == 4.17
    ev, bad = m.judge_model("llama", {"none": ["10"], "kernel": ["8"], "sys": [""]})
    assert bad == ["llama_kernel_overhead_25.0pct"]
    assert ev["llama_sys_overhead_pct"] == -1.0


# ---------------------------------------------------------------- 47, 48, 53, 54, 76, 77, 83 oracles


def test_47_ddp_overhead():
    from tests.e2e.profiler.overhead import _case_ddp_overhead as m

    ok = {"rc": 0, "step": "10.0", "loss": "1.5"}
    res = {"none": ok, "kernel": {**ok, "step": "10.4"}, "sys": {**ok, "step": "11.4"}}
    assert m.judge(8, res).status == PASS
    assert m.judge(8, {**res, "sys": {**ok, "step": "11.6"}}).status == FAIL
    assert m.judge(8, {**res, "kernel": {**ok, "loss": "1.6"}}).findings[0].check == "loss_changed"
    assert m.judge(8, {**res, "none": {"rc": 1, "step": "", "loss": ""}}).status == INFRA_ERROR


def test_48_tprof_every_rank():
    from tests.e2e.profiler.overhead import _case_tprof_every_rank as m

    a = {"rc": 0, "step": "10", "events": ""}
    assert m.judge(8, a, {"rc": 0, "step": "11", "events": "500"}, 0.0).status == PASS
    assert m.judge(8, a, {"rc": 0, "step": "12", "events": "500"}, 0.0).status == FAIL
    v = m.judge(8, a, {"rc": 0, "step": "11", "events": "0"}, 50.0)
    assert v.findings[0].known == "kineto_clock_gap"
    assert m.judge(8, a, {"rc": 0, "step": "11", "events": "0"}, 0.0).findings[0].known is None
    assert m.judge(8, a, {"rc": 1, "step": "", "events": ""}, 0.0).status == FAIL


def test_53_vllm_prefill():
    from tests.e2e.profiler.overhead import _case_vllm_prefill as m

    t = {"none": ["0.55", "0.56"], "kernel": ["0.56", "0.57"], "kernel_inline": ["0.55", "0.55"]}
    assert m.judge(t, {"kernel": [10, 10], "kernel_inline": [10, 10]}, {}).status == PASS
    v = m.judge(t, {"kernel": [10, 10], "kernel_inline": [0, 0]}, {})
    assert v.status == FAIL
    assert v.findings[0].check == "no_kernel_records_under_kernel_trace"
    assert m.judge({**t, "kernel": ["0.6", "0.6"]}, {"kernel": [1, 1]}, {}).status == FAIL  # +9.1%
    assert m.judge({"none": [""]}, {}, {}).status == INFRA_ERROR


def test_54_vllm_serving():
    from tests.e2e.profiler.overhead import _case_vllm_serving as m

    def g(none, prof, nk=(5, 5, 5)):
        return {"none": none, "prof": {"kernel": prof}, "nk": {"kernel": list(nk)}}

    steady = ["100", "101", "100"]
    assert m.judge({"graphs": g(steady, ["97"] * 3), "eager": g(steady, ["99"] * 3)}, {}).status == PASS
    v = m.judge({"graphs": g(steady, ["85"] * 3), "eager": g(["100", "110", "100"], ["90"] * 3)}, {})
    assert v.status == FAIL  # graphs steady and below the limit: a result even though eager is noisy
    v = m.judge({"graphs": g(steady, ["99"] * 3), "eager": g(["100", "110", "100"], ["90"] * 3)}, {})
    assert v.status == INCONCLUSIVE
    v = m.judge({"graphs": g(steady, ["99"] * 3, (5, 0, 5)), "eager": g(steady, ["99"] * 3)}, {})
    assert v.status == FAIL
    assert m.spread_int(["100", "106"]) == 6


def test_76_resnet_ddp_loaders():
    from tests.e2e.profiler.overhead import _case_resnet_ddp_loaders as m

    ips = {"none_fork": ["1000", "1000"], "kernel_fork": ["960", "960"], "tprof_fork": ["995", "995"]}
    assert m.judge(8, ips, [], {}).status == PASS
    v = m.judge(8, ips, ["kernel_forkserver_run1:rc=1", "kernel_forkserver_run2:rc=1"], {})
    assert v.status == FAIL
    assert {f.known for f in v.findings} == {"forkserver_workers_abort"}
    v = m.judge(8, {**ips, "tprof_fork": ["980", "980"]}, [], {})
    assert v.findings[0].detail.startswith("tprof_window_")
    v = m.judge(8, {**ips, "none_fork": ["1000", "1030"], "tprof_fork": ["985", "985"]}, [], {})
    assert v.status == INCONCLUSIVE


def test_77_llm_fsdp_windows():
    from tests.e2e.profiler.overhead import _case_llm_fsdp as m

    assert m.check_mode("tprof_before") == "tprof"
    assert m.check_mode("kernel") == "kernel"
    base = "LLM step_ms_median=100 win_ms=100 pre_ms=100 post_ms=100 finite=True"
    lines = {
        "none": base,
        "none2": base,
        "kernel": "LLM step_ms_median=104 win_ms=1 pre_ms=1 post_ms=1",
        "tprof": "LLM step_ms_median=150 win_ms=114 pre_ms=100.5 post_ms=102",
        "roctx": "LLM step_ms_median=150 win_ms=104 pre_ms=100 post_ms=100",
    }
    out = {"over": [], "band": [], "invalid": []}
    ev: dict = {}
    m.window_checks("c0", lines, ev, out)
    assert out["over"] == ["c0_tprof_after_2.0pct"]
    assert ev["c0_kernel_pct"] == 4.0
    assert m.conclude([], out, ev).status == FAIL
    assert m.conclude([], {"over": [], "band": ["x"], "invalid": []}, ev).status == INCONCLUSIVE
    assert m.conclude(["c0_none:rc=1"], out, ev).findings[0].detail == "c0_none:rc=1"


def test_83_windows_and_gap_tags():
    from tests.e2e.profiler.overhead import _case_moe_expert_parallel as m

    vals = {
        "none": {
            "step_ms_median": ["100", "100"],
            "win_ms": ["100", "102"],
            "pre_ms": ["100", "100"],
            "post_ms": ["100", "100"],
        },
        "kernel": {"step_ms_median": ["104", "104"]},
        "roctx": {"win_ms": ["105", "105"], "pre_ms": ["100", "100"], "post_ms": ["100", "100"]},
    }
    ev: dict = {}
    w = m.windows(vals, ev)
    assert w == {"over": [], "band": [], "invalid": []}
    assert ev["roctx_pct"] == 3.96
    v = m.conclude(["tprof_run1_traces=0"], [], w, ev, 30.0)
    assert v.findings[0].known == "kineto_clock_gap"
    v = m.conclude(["kernel_run1:rc=1"], [], w, ev, 30.0)
    assert v.findings[0].known is None
    assert m.conclude([], ["x"], w, ev, 0.0).status == INCONCLUSIVE


# ---------------------------------------------------------------- 69, 74, 87, 88, 90, 91, 92: MPI helpers and oracles


def test_mpi_helpers():
    from tests.e2e.profiler.overhead import _mpi as m

    assert m.bind_blocks([0, 0, 0, 0, 1, 1, 1, 1]) == ["--map-by", "ppr:4:numa", "--bind-to", "numa"]
    assert m.bind_blocks([0, 1, 0, 1]) == ["--bind-to", "none"]
    assert m.bind_blocks([-1, -1]) == ["--bind-to", "none"]
    assert m.bind_ppr(8, 2) == ["--map-by", "ppr:4:numa", "--bind-to", "numa"]
    assert m.bind_ppr(8, 3) == ["--bind-to", "none"]
    assert m.two_base(100.0, 102.0) == (101.0, 1.98)
    assert m.ov_time(10.0, 10.5) == 5.0
    assert m.ov_rate(100.0, 95.0) == 5.26
    assert m.ov_rate(100.0, None) == -1.0
    over, band = m.limits([("kernel", 6.0, 5.0), ("sys", 18.0, 15.0)], 2.0)
    assert over == ["sys_18.0pct"]
    assert band == ["kernel"]
    cmd = m.mpirun_cmd("mpirun", 4, ["--bind-to", "none"], ("ROCM_PATH",))
    assert cmd[:5] == ["mpirun", "-np", "4", "--bind-to", "none"]
    assert cmd[-2:] == ["-x", "ROCM_PATH"]


def test_69_hpc_fft_mpi():
    from tests.e2e.profiler.overhead import _case_hpc_fft_mpi as m

    assert m.trace_ok({"0": 10, "1": 10}, 2)
    assert not m.trace_ok({"0": 10, "1": 9}, 2)
    assert not m.trace_ok({"0": 10}, 2)
    assert m.judge(2, ["10", "10"], ["10.1", "10.1"], [], {}).status == PASS
    assert m.judge(2, ["10", "11"], ["10.5", "10.5"], [], {}).status == INCONCLUSIVE
    assert m.judge(2, ["10", "10"], ["10.5", "10.5"], [], {}).status == FAIL
    assert m.judge(2, ["10", "10"], ["10", "10"], ["run1:trace_dirs=1,counts=5"], {}).status == FAIL


def test_74_ensemble_parsers():
    from tests.e2e.profiler.overhead import _case_ensemble_output_locations as m

    logs = [
        "W simple_timer.hpp:1] [rocprofv3] tool initialization ::     0.25 sec\n"
        "W simple_timer.hpp:1] [rocprofv3] output generation ::     1.5 sec",
        "W simple_timer.hpp:1] [rocprofv3] tool initialization ::     0.75 sec",
    ]
    t = m.max_timers(logs)
    assert t["tool initialization"] == 0.75
    assert t["output generation"] == 1.5
    assert t["tool finalization"] is None
    table = (
        "% time     seconds  usecs/call     calls    errors syscall\n"
        " 90.0  0.1  10  292  0 fsync\n100.0 0.2 1 37000 50 total"
    )
    assert m.strace_counts(table) == ("37000", "292")
    assert m.hipfail("x\nHIPFAIL step=launch error=hipErrorX\n") == "HIPFAIL_step=launch_error=hipErrorX"


def test_87_88_90_91_92_judges():
    from tests.e2e.profiler.overhead import (
        _case_hpcg_ranks as hpcg,
        _case_hpl_node as hpl,
        _case_lammps_kokkos as lmp,
        _case_openmp_offload_tools as omp,
        _case_warpx_ranks as wx,
    )

    ok = {"rc": 0, "invalid": 0, "total_gflops": "1000"}
    res = {
        "none": ok,
        "kernel": {**ok, "total_gflops": "960", "ranks_with_kernels": 8},
        "counters": {**ok, "total_gflops": "500", "counter_rows": 10},
        "none2": ok,
    }
    assert hpcg.judge(8, res, {}).status == PASS
    assert hpcg.judge(8, {**res, "counters": {**ok, "counter_rows": 0}}, {}).status == FAIL
    assert hpcg.figures("Total = 123.4 GFlop/s\nINVALID RUN")["invalid"] == 1
    assert hpl.n_for(0.65, 8, 256 << 30) % hpl.NB == 0
    r = hpl.result("Residual Check: PASSED\nFinal Score:    1.2e+05 GFLOPS", 0)
    assert r["gflops"] == "1.2e+05"
    assert r["passed"] == 1
    log = (
        "Created 2048000 atoms\nLoop time of 600.5 on 8 procs\n"
        "Performance: 10.0 tau/day, 9.5 timesteps/s\nComm    | 1 | 2 | 3"
    )
    p = lmp.parse_log(log)
    assert p["timesteps_per_s"] == "9.5"
    assert p["atoms"] == "2048000"
    assert p["loop_s"] == "600.5"
    assert wx.step_s("\n".join(f"STEP {i} ends. This step = {0.1 + i / 1000} s" for i in range(25))) == "0.122"
    assert wx.step_s("nothing") == ""
    lines = {
        m: {"rc": 0, "line": "OMPW offloaded=1 step_ms_median=0.4 energy=1.5", "ranks_with_kernels": 8}
        for m in ("none", "kernel", "none2")
    }
    assert omp.judge(8, lines, []).status == PASS
    lines["kernel"] = {"rc": 0, "line": "OMPW offloaded=0", "ranks_with_kernels": 8}
    assert omp.judge(8, lines, []).findings[0].check == "openmp_host_fallback_only_under_tool"
    lines["none"] = {"rc": 0, "line": "OMPW offloaded=0"}
    assert omp.judge(8, lines, []).status == INFRA_ERROR


def test_inputs_are_generated():
    from tests.e2e.profiler.overhead import _inputs

    deck = _inputs.lammps_lj()
    assert "pair_style   lj/cut 2.5" in deck
    assert "run          ${steps}" in deck
    assert "amr.n_cell = 256 256 512" in _inputs.warpx_plasma()


def test_rank_exec_and_ensemble(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "OMPI_COMM_WORLD_LOCAL_RANK": "1", "OMPI_COMM_WORLD_RANK": "0"}
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "rank_exec.py"), "--gpus", "4,5", "--rank0", '["env", "RANK0=1"]', "--", "env"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert "ROCR_VISIBLE_DEVICES=5" in r.stdout
    assert "RANK0=1" in r.stdout
    r = subprocess.run(
        [
            sys.executable,
            str(DRIVERS / "ensemble.py"),
            str(tmp_path / "e"),
            "0,1",
            "60",
            "--",
            "sh",
            "-c",
            "echo {job} $ROCR_VISIBLE_DEVICES",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert set(res["rc"].values()) == {0}
    assert (tmp_path / "e_1.log").read_text().strip() == "job1 1"


def test_hpl_patch(tmp_path):
    src = tmp_path / "run_rochpl"
    src.write_text("rochpl_bin=/x\n${rochpl_bin} --version\n${numa_bind} ${rochpl_bin} ${rochpl_args}\n")
    dst = tmp_path / "copy"
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "hpl_tools.py"), "patch", str(src), str(dst)], capture_output=True, text=True
    )
    assert json.loads(r.stdout)["patched"]
    assert "${numa_bind} ${PROFILER_TEST_PROF_PREFIX:-} ${rochpl_bin} ${rochpl_args}" in dst.read_text()
    assert "${rochpl_bin} --version" in dst.read_text()


# ---------------------------------------------------------------- 75, 79: serving session driver and oracles


def test_vllm_session_driver(tmp_path):
    """Servers start in their own sessions, steps run after /health answers, SIGINT then SIGKILL stops them."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "health").write_text("ok")
    spec = {
        "servers": [
            {
                "argv": [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(tmp_path)],
                "env": {},
                "unset": [],
                "log": str(tmp_path / "srv.log"),
                "port": port,
            }
        ],
        "start_timeout": 60,
        "steps": [
            {"tag": "load", "run": ["sh", "-c", "echo x; echo LOAD requests=3 errors=0"], "timeout": 30},
            {"tag": "post", "post": f"http://127.0.0.1:{port}/start_profile"},
        ],
        "stop_timeout": 5,
    }
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "vllm_session.py"), "--spec", json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["started"]
    assert res["steps"]["load"]["load"] == "LOAD requests=3 errors=0"
    assert res["steps"]["post"]["http"] == 501
    assert res["left"] == []


def test_79_itl_checks():
    from tests.e2e.profiler.overhead import _case_vllm_tp8_serving as m

    rounds = {
        "none1": "LOAD itl_p50_ms=20.0",
        "none2": "LOAD itl_p50_ms=20.0",
        "kernel": "LOAD itl_p50_ms=21.6",
        "before": "LOAD itl_p50_ms=20.1",
        "inside": "LOAD itl_p50_ms=40",
        "after": "LOAD itl_p50_ms=21",
    }
    ev: dict = {}
    over, band, invalid = m.judge_itl(rounds, ev)
    assert over == ["kernel_itl_8.0pct"]
    assert band == []
    assert invalid == []
    assert "documented" in ev  # after-window round reported, not judged
    over, band, invalid = m.judge_itl({**rounds, "kernel": "LOAD itl_p50_ms=20.5", "before": "LOAD"}, {})
    assert over == []
    assert invalid == ["before"]


def test_75_overhead():
    from tests.e2e.profiler.overhead import _case_vllm_replicas as m

    assert m.overhead("10.0", "9.8") == 2.04
    assert m.overhead("10.0", "") == -1.0


# ---------------------------------------------------------------- 96: Caliper report reader and oracle


def test_96_caliper_check_and_judge(tmp_path):
    from tests.e2e.profiler.overhead import _case_laghos_caliper_apu as m

    hdr = "Path            Min time/rank Max time/rank Calls/rank (min) Calls/rank (max) Total GPU time (E)"
    rows = [
        "timestep loop        1.0           1.1                1                1             0.5",
        "  ForceMult          0.5           0.6               20               20             0.25",
    ]
    log = tmp_path / "job.log"
    log.write_text("\n".join(["x", hdr, *rows, "", "rocprofiler: wrote 42 activity records"]) + "\n")
    tdir = tmp_path / "t" / "0"
    tdir.mkdir(parents=True)
    db = sqlite3.connect(tdir / "run_results.db")
    db.execute("create table kernels (n)")
    db.execute("create table memory_copies (n)")
    db.execute("create table regions (name, category)")
    db.executemany("insert into kernels values (?)", [(1,)] * 40)
    db.executemany("insert into memory_copies values (?)", [(1,)] * 2)
    db.executemany("insert into regions values (?, ?)", [("ForceMult", "MARKER_CORE_API")] * 20)
    db.commit()
    db.close()
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "caliper_check.py"), str(log), str(tmp_path / "t"), "1"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    c = json.loads(r.stdout)
    assert c["report"] == 1
    assert c["cali_records_r0"] == "42"
    assert c["rocprofv3_records_r0"] == 42
    assert c["marker_mismatch"] == "none"
    assert c["regions"] == 1
    assert c["cali_gpu_s"] == "0.750"
    state: dict = {}
    assert m.judge_run("none", "none_1", {"rc": 0, "tt": "10.0", "energy": "1.5"}, 1, state) == []
    assert m.judge_run("two_sdk", "two_sdk_1", {"rc": 0, "tt": "10.2", "energy": "1.5", "check": c}, 1, state) == []
    assert m.judge_run("cali", "cali_1", {"rc": 0, "tt": "10.1", "energy": "1.6", "check": c}, 1, state) == [
        "cali_1_energy_1.6_vs_1.5"
    ]
    assert m.median(["1", "2", "3", "4"]) == 2.5
    assert m.solver("Major kernels total time (seconds): 12.5\nstep 10 |e| = 1.25e+00\n") == ("12.5", "1.25e+00")


def test_app_library_path_keeps_the_node_path_behind_rock_lib():
    from types import SimpleNamespace

    from framework.common.helpers import ExecutionResult

    class Exec:
        def run(self, cmd, timeout=60):
            return ExecutionResult(exit_code=0, stdout="/img/lib:/r/lib:/img/sysdeps\n", stderr="")

    node = SimpleNamespace(
        executor=Exec(), rock_dir="/r", base_env={"LD_LIBRARY_PATH": "/r/lib:/r/lib/llvm/lib:/img/lib"}
    )
    assert u.app_library_path(SimpleNamespace(node=node)) == "/r/lib:/img/lib:/img/sysdeps"
    assert node.base_env["LD_LIBRARY_PATH"] == "/r/lib:/img/lib:/img/sysdeps"
