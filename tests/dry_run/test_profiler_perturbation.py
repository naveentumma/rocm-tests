# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the perturbation and stability sub-area (tests/e2e/profiler/perturbation): case table, known
defects, the oracles applied to recorded driver results, and the node-side driver helpers. No GPU required."""

from __future__ import annotations

import importlib
import json
import pathlib
import re
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.perturbation import _util
from tests.e2e.profiler.perturbation._cases import CASES, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1] / "e2e" / "profiler" / "perturbation"
DRIVERS = SUB / "drivers"


def _sub() -> SubArea:
    return SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers", "workloads"))


def _mod(name: str):
    return importlib.import_module(f"tests.e2e.profiler.perturbation.{name}")


def _keys(v) -> set:
    return {f.known for f in v.findings}


def _node():
    sys.path.insert(0, str(DRIVERS))
    try:
        return importlib.import_module("_node")
    finally:
        sys.path.remove(str(DRIVERS))


# ---------------------------------------------------------------- table


def test_case_table_is_consistent() -> None:
    sub = _sub()
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    progs = shared_programs()
    for c in CASES:
        assert c.id.startswith("rpo_")
        assert c.id.split("_")[1].isdigit()
        mod = case_module(c, sub)
        assert callable(mod.run), c.id
        assert set(c.binaries) <= progs, (c.id, set(c.binaries) - progs)
        assert set(c.optional) <= progs, (c.id, set(c.optional) - progs)
        if c.ci == "nightly":
            assert (c.root, c.gpus, c.risky, c.runtime == "soak") == (False, 1, False, False), c.id


def test_every_known_key_of_the_subarea_is_used() -> None:
    src = "\n".join(p.read_text() for p in SUB.glob("_case_*.py"))
    for key in KNOWN_DEFECTS:
        assert f'"{key}"' in src, key


def test_every_driver_named_by_a_case_exists() -> None:
    for p in SUB.glob("_case_*.py"):
        for script in re.findall(r'"([a-z0-9_]+\.py)"', p.read_text()):
            assert (DRIVERS / script).is_file() or (SUB.parent / "src" / script).is_file(), (p.name, script)


def test_parse_result_takes_the_last_line() -> None:
    out = 'x\nPERTURBATION_RESULT {"a": 1}\nmore\nPERTURBATION_RESULT {"a": 2}\nPROFILER_NODE_RESULT {}\n'
    assert _util.parse_result(out) == {"a": 2}
    assert _util.parse_result("nothing") is None
    assert _util.median([3, 1, 2]) == 2
    assert _util.median([4, 1]) == 1
    assert _util.median([]) is None


def test_opt_app_verdict() -> None:
    assert _util.opt_app_verdict([{}, {}]) is None
    assert _util.opt_app_verdict([{"label": "none", "hipfail": "HIPFAIL x", "unprofiled": True}]).status == INFRA_ERROR
    v = _util.opt_app_verdict([{}, {"label": "pmc", "hipfail": "HIPFAIL x", "noprof_rc": 0}])
    assert v.status == FAIL
    assert not _keys(v) - {None}
    assert _util.opt_app_verdict([{"label": "pmc", "hipfail": "h", "noprof_rc": 3}]).status == INFRA_ERROR


# ---------------------------------------------------------------- oracles


def test_pmc_two_process() -> None:
    m = _mod("_case_pmc_two_process")
    solo = {"a": {"mode": 1216.0}}
    good = {"solo": solo, "pair": {"rc": {"a": 0, "b": 0}}, "pair_a": {"n": 2000}, "pair_b": {"n": 2000}}
    assert m.judge(good).status == PASS
    pre = dict(good, pair_a={"n": 2000, "wrong": 3, "explained": 3})
    v = m.judge(pre)
    assert v.status == PASS
    assert v.reported
    bad = dict(good, pair_a={"n": 2000, "wrong": 887, "unexplained": 887, "xcc_share": 862})
    v = m.judge(bad)
    assert v.status == FAIL
    assert _keys(v) == {"concurrent_counter_sessions"}
    short = dict(good, pair_a={"n": 1500}, pair_b={})
    assert m.judge(short).status == FAIL
    assert _keys(m.judge(short)) == {None}
    assert m.judge({"solo": {"a": {"n": 0}}}).status == INFRA_ERROR


def test_cu_mask_queue_path() -> None:
    m = _mod("_case_cu_mask_queue_path")
    assert m.mask_cus(304, 8) == 16
    assert m.mask_cus(32, 1) == 4
    assert m.mask_cus(12, 1) == 2
    assert m.mask_cus(80, 6) == 18
    modes = ["none", "kernel", "sys", "hip_runtime", "pmc"]
    env_ok = {f"{mm}.{v}": [10.0, 10.0] if v == "plain" else [40.0, 40.0] for mm in modes for v in ("plain", "hsa")}
    env_ok.update({f"{mm}.roc_global": [40.0, 40.0] for mm in modes})
    res = {"stream": {mm: [4.0, 4.0, 4.0] for mm in modes}, "env": env_ok}
    assert m.judge(res, modes, 16, 304, 8).status == PASS
    lost = json.loads(json.dumps(res))
    for mm in ("sys", "hip_runtime", "pmc"):
        lost["stream"][mm] = [1.0, 1.0, 1.0]
        lost["env"][f"{mm}.roc_global"] = [10.0, 10.0]
    v = m.judge(lost, modes, 16, 304, 8)
    assert v.status == FAIL
    assert _keys(v) == {"queue_replacement_queue_properties"}
    lost["env"]["sys.hsa"] = [10.0, 10.0]
    v = m.judge(lost, modes, 16, 304, 8)
    assert v.status == FAIL
    assert None in _keys(v)
    assert m.judge({"stream": {"none": [None]}}, modes, 16, 304, 8).status == INFRA_ERROR
    assert m.judge({"stream": {"none": [2.0]}}, modes, 16, 304, 8).status == UNSUPPORTED
    small = json.loads(json.dumps(res))
    small["env"]["none.roc_global"] = [None, None]
    v = m.judge(small, modes, 2, 12, 1)
    assert v.status == PASS
    assert "below 32 CUs" in v.evidence["roc_global_not_judged"]


def test_blocking_wait_spin() -> None:
    m = _mod("_case_blocking_wait_spin")
    ok = {
        "none": {"cpu": "5", "thread": "5"},
        "kernel": {"cpu": "105", "thread": "5"},
        "sys": {"cpu": "6", "thread": "6"},
    }
    v = m.judge(ok)
    assert v.status == PASS
    assert v.reported
    spin = dict(ok, sys={"cpu": "101", "thread": "100"})
    v = m.judge(spin)
    assert v.status == FAIL
    assert _keys(v) == {"blocking_wait_spin"}
    old = {"none": {"cpu": "5"}, "kernel": {"cpu": "201"}, "sys": {"cpu": "102"}}
    assert _keys(m.judge(old)) == {"blocking_wait_spin"}
    v = m.judge(dict(ok, sys={}))
    assert v.status == FAIL
    assert _keys(v) == {None}
    assert m.judge({"none": {}}).status == INFRA_ERROR


def test_pmc_idle_clock() -> None:
    m = _mod("_case_pmc_idle_clock")
    modes = ["none", "kernel", "pmc", "pcs"]
    res = {"modes": {"none": {"clk": 2101}, "kernel": {"clk": 2100}, "pmc": {"clk": 131}, "pcs": {"clk": 2101}}}
    v = m.judge(res, modes)
    assert v.status == PASS
    assert v.reported
    assert "pmc" in v.reported[0]
    assert v.metrics["idle_gfx_mhz_pmc"] == 131.0
    assert m.judge({"idle_wait_left": [123]}, modes).status == INFRA_ERROR
    assert m.judge({"modes": {"none": {"clk": None}}}, modes).status == "BLOCKED"


def test_signal_stop() -> None:
    m = _mod("_case_signal_stop")
    ok = {"signals": {"TERM": {"kernels": 9}, "INT": {"kernels": 9}, "KILL": {"kernels": 0}}}
    assert m.judge(ok).status == PASS
    bad = {"signals": {"TERM": {"kernels": 0}, "INT": {"kernels": 9, "hung": True}, "KILL": {"kernels": 0}}}
    v = m.judge(bad)
    assert v.status == FAIL
    assert {f.check for f in v.findings} == {"no_trace", "no_exit"}


def test_pmc_oversubscription() -> None:
    m = _mod("_case_pmc_oversubscription")
    ok = {"rc": 0, "done": True, "dispatches": 3000, "solo_value": 1216, "off_value": 4, "unexplained": 0}
    assert m.judge(ok, "gfx942", 64).status == PASS
    assert m.judge(dict(ok, rc=1)).status == FAIL
    assert m.judge({"dispatches": 0}).status == INFRA_ERROR


def test_pmc_oversubscription_undercount_reported() -> None:
    """Measured on an MI300-class GPU: one unpreempted dispatch of 3,000 read 1,212 of 1,216 waves."""
    m = _mod("_case_pmc_oversubscription")
    un = [{"SQ_WAVES": 1212.0, "SQ_WAVES_SAVED": 0.0, "SQ_WAVES_RESTORED": 0.0}]
    res = {
        "rc": 0,
        "done": True,
        "dispatches": 3000,
        "solo_value": 1216.0,
        "off_value": 39,
        "unexplained": 1,
        "unexplained_values": un,
    }
    v = m.judge(res, "gfx942", 64)
    assert v.status == PASS
    assert v.reported[0].startswith("counter_undercount_unpreempted:")
    assert m.judge(dict(res, unexplained_values=un * 4), "gfx942", 64).status == FAIL  # more than 1 per 1,000
    short8 = [{"SQ_WAVES": 1208.0, "SQ_WAVES_RESTORED": 0.0}]  # two workgroups short
    assert m.judge(dict(res, unexplained_values=short8), "gfx942", 64).status == FAIL
    assert m.judge(res, "gfx1151", 32).status == FAIL  # the gfx9 signature does not apply on RDNA


def test_pmc_oversubscription_neighbour_waves_reported() -> None:
    """Measured on an RDNA APU: 383 unexplained dispatches, all above 2,432 by multiples of 8 waves."""
    m = _mod("_case_pmc_oversubscription")
    un = [{"SQ_WAVES": 2432.0 + e, "SQ_WAVES_RESTORED": 0.0} for e in (8, 128, 296, 512, 1024, 8456)]
    res = {
        "rc": 0,
        "done": True,
        "dispatches": 3000,
        "solo_value": 2432.0,
        "off_value": 941,
        "unexplained": 6,
        "unexplained_values": un,
    }
    v = m.judge(res, "gfx1151", 32)
    assert v.status == PASS
    assert v.reported[0].startswith("counter_neighbour_waves_counted:")
    odd = dict(res, unexplained_values=[*un, {"SQ_WAVES": 2444.0, "SQ_WAVES_RESTORED": 0.0}])
    v = m.judge(odd, "gfx1151", 32)
    assert v.status == FAIL
    assert _keys(v) == {None}
    assert m.judge(dict(res, unexplained_values=[{"SQ_WAVES_RESTORED": 0.0}]), "gfx1151", 32).status == FAIL
    assert m.judge(res, "gfx942", 64).status == FAIL  # the RDNA signature does not apply on gfx9


def test_pending_commands() -> None:
    m = _mod("_case_pending_commands")
    ok = {k: {"rc": 0, "kernels": 20000} for k in ("sys", "hip_runtime", "legacy")}
    assert m.judge(ok).status == PASS
    assert m.judge(dict(ok, legacy={"rc": 0, "kernels": 19999})).status == FAIL


def test_fork_child_exit() -> None:
    m = _mod("_case_fork_child_exit")
    steps = {
        f"{a}_{mm}": {"rc": 0, "wall": 3, "output": 1, "dup": 0}
        for a in ("shell", "python")
        for mm in ("kernel", "sys", "pmc")
    }
    assert m.judge({"klog": True, "steps": steps}).status == PASS
    dup = json.loads(json.dumps(steps))
    dup["shell_sys"]["dup"] = 1
    v = m.judge({"klog": True, "steps": dup})
    assert v.status == FAIL
    assert _keys(v) == {"kfd_duplicate_process_registration"}
    hung = json.loads(json.dumps(steps))
    hung["python_pmc"] = {"rc": 124, "wall": 60, "output": 0, "dup": 0}
    v = m.judge({"klog": True, "steps": hung})
    assert v.status == FAIL
    assert v.findings[0].check == "hung"
    assert _keys(v) == {None}
    skip = json.loads(json.dumps(steps))
    skip["shell_sys"] = {"skipped": "risky"}
    v = m.judge({"klog": False, "steps": skip}, "rpo_94_fork_child_exit")
    assert v.status == PASS
    assert "ROCM_TEST_PROFILER_ALLOW_RISKY=rpo_94_fork_child_exit" in v.reported[0]


# ---------------------------------------------------------------- node-side helpers


def test_node_records_and_counter(tmp_path) -> None:
    n = _node()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x_kernel_trace.csv").write_text("Kernel_Name,Dispatch_Id\nk,1\nk,2\n")
    (tmp_path / "a" / "x_counter_collection.csv").write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,fixed_waves<0>,SQ_WAVES,1216\n2,fixed_waves<0>,SQ_WAVES,1216\n3,fixed_waves<0>,SQ_WAVES,1300\n"
        "3,fixed_waves<0>,SQ_WAVES_RESTORED,84\n"
    )
    r = n.records(tmp_path / "a")
    assert r["csv"]["kernel"] == 2
    assert r["csv"]["counter_rows"] == 4
    assert r["csv"]["counter_dispatches"] == 3
    c = n.counter(tmp_path / "a", "SQ_WAVES", "fixed_waves<0>")
    assert c["n"] == 3
    assert c["mode"] == 1216.0
    assert c["off_mode"] == 1
    pd = n.per_dispatch(tmp_path / "a", ("SQ_WAVES", "SQ_WAVES_RESTORED"))
    assert any(v.get("SQ_WAVES_RESTORED") == 84.0 for v in pd.values())
    assert n.field("EVWAIT cpu_pct=5.0 wait_thread_cpu_pct=4.0", "cpu_pct") == "5.0"
    assert n.median([5, 1, 3, 2]) == 2


def test_node_hang_stacks(tmp_path) -> None:
    n = _node()
    log = tmp_path / "sys.1.log"
    log.write_text("")
    assert n.hang_stacks(log)["class"] == "no_stack"
    (tmp_path / "sys.1.log.gdb_10.txt").write_text(
        "Thread 2 (LWP 11):\n#0 __lll_lock_wait ()\n#1 pthread_mutex_lock ()\n#2 amd::Monitor::lock ()\n"
        "#3 rocr::core::Runtime::AsyncEventsLoop ()\n"
        "Thread 1 (LWP 10):\n#0 ioctl ()\n#1 hipStreamCreate ()\n"
    )
    assert n.hang_stacks(log)["class"] == "async_callback_deadlock"


def test_pcs_two_settings() -> None:
    m = _mod("_case_pcs_two_settings")
    same_ok = {"ra": 0, "sa": 50, "rb": 1, "sb": 0, "overlapped": True, "msg": "already_active_session", "opt_app": []}
    assert m.judge({"same": same_ok}).status == PASS
    generic = dict(same_ok, msg="Given_PC_sampling_configuration_is_not_supported_on_any_of_the_agents")
    other_bad = {"ra": 0, "sa": 50, "rb": 1, "sb": 0, "overlapped": True, "msg": "x", "opt_app": []}
    v = m.judge({"same": generic, "other": other_bad})
    assert v.status == FAIL
    assert _keys(v) == {"pcs_second_session_message", "pcs_session_on_hidden_gpu"}
    silent = dict(same_ok, msg="")
    assert None in _keys(m.judge({"same": silent}))
    assert m.judge({"same": dict(same_ok, overlapped=False)}).status == INFRA_ERROR
    assert m.judge({"same": {"first_ended_early": True}}).status == INFRA_ERROR
    v = m.judge({"same": dict(same_ok, ra=134)})
    assert v.findings[0].check == "first_process_disturbed"


def test_basic_gpu_probe_and_ptl() -> None:
    g = _mod("_case_basic_gpu_probe")
    assert g.judge({"default": {"rc": 0, "errors": 0}, "devq0": {"rc": 0, "errors": 0}}).status == PASS
    assert g.judge({"default": {"rc": 0, "errors": 1}, "devq0": {"rc": 0, "errors": 0}}).status == FAIL
    p = _mod("_case_ptl_state_pmc")
    assert p.judge({"no_ptl": True, "path": "/x"}).status == UNSUPPORTED
    assert p.judge({"idle_wait_left": [5]}).status == INFRA_ERROR
    ok = {"before": "enable=1/format=a", "pmc_after": "enable=1/format=a"}
    assert p.judge(ok).status == PASS
    assert p.judge(dict(ok, devcnt_before="enable=1/format=a", devcnt_after="enable=0/format=a")).status == FAIL
    assert p.judge(dict(ok, pmc_after="enable=0/format=a")).status == FAIL


def test_kfd_process_visibility() -> None:
    m = _mod("_case_kfd_process_visibility")
    assert m.judge({"skip": "needs Linux 6.17"}).status == UNSUPPORTED
    v = m.judge({"skip_risky": "kernel x"}, "rpo_97_kfd_process_visibility")
    assert v.status == UNSUPPORTED
    assert "ROCM_TEST_PROFILER_ALLOW_RISKY=rpo_97_kfd_process_visibility" in v.reason
    ok = {"ready": True, "rc": 0, "wrong": "0", "sysfs": True, "smi": True}
    runs = [dict(ok, case=c) for _ in range(3) for c in ("race", "control")]
    assert m.judge({"amd_smi": True, "klog": True, "runs": runs}).status == PASS
    miss = [dict(r, sysfs=False, smi=False) if r["case"] == "race" else r for r in runs]
    v = m.judge({"amd_smi": True, "klog": True, "runs": miss})
    assert v.status == FAIL
    assert _keys(v) == {"kfd_duplicate_process_registration"}
    ctl = [dict(r, sysfs=False) if r["case"] == "control" else r for r in runs]
    assert m.judge({"amd_smi": True, "runs": ctl}).status == INFRA_ERROR
    smi_ctl = [dict(r, smi=False) for r in runs]
    v = m.judge({"amd_smi": True, "runs": smi_ctl})
    assert v.status == PASS
    assert v.evidence["race_missing_from_amd_smi"].startswith("not_judged")
    bad = [dict(r, wrong="5") if r["case"] == "race" else r for r in runs]
    assert _keys(m.judge({"amd_smi": True, "runs": bad})) == {None}


def test_pcs_attach_recovery() -> None:
    m = _mod("_case_pcs_attach_recovery")
    cyc = [{"samples": 100, "after": 10.5, "alive": True}] * 10
    assert m.judge({"base": 10.0, "cycles": cyc}).status == PASS
    v = m.judge({"base": 10.0, "cycles": [{"samples": 0, "after": 12.0, "alive": False}]})
    assert {f.check for f in v.findings} == {"no_samples", "slow", "target_died"}
    assert m.judge({"base": None}).status == INFRA_ERROR


def test_mqd_restored() -> None:
    m = _mod("_case_mqd_restored")
    ok = {
        "n0": 4,
        "n1": 4,
        "n0p": 4,
        "n2": 4,
        "d1": "none",
        "d2": "none",
        "ob_w": 0,
        "ob_n": 300,
        "oa_w": 0,
        "oa_n": 300,
        "pmc_rows": 10,
        "pcs_samples": 10,
    }
    assert m.judge(ok).status == PASS
    perfcount_left_set = dict(ok, d1="q0.compute_perfcount_enable:00000000->00000001", oa_w=300)
    v = m.judge(perfcount_left_set)
    assert v.status == FAIL
    assert _keys(v) == {"pmc_detach_leaves_perfcount"}
    mixed = dict(perfcount_left_set, d2="q1.se1:ffffffff->0000ffff")
    assert _keys(m.judge(mixed)) == {"pmc_detach_leaves_perfcount", None}
    assert m.judge(dict(ok, n0=0)).status == "BLOCKED"
    assert m.judge(dict(ok, ob_w=3)).status == INFRA_ERROR
    assert m.judge(dict(ok, pcs_samples=0)).findings[0].check == "attach_session_collected_nothing"
    assert _keys(m.judge(dict(ok, oa_w=5))) == {None}


def test_att_with_debugger() -> None:
    m = _mod("_case_att_with_debugger")
    assert m.judge({"gdb_rc": 0, "att_files": 8, "gdb": "  1 AMDGPU Agent (GPUID 1)\n"}).status == PASS
    v = m.judge({"gdb_rc": 1, "att_files": 8, "gdb": "Attaching to process 5\namd-dbgapi: thread trace is active\n"})
    assert v.status == PASS
    assert "refusal" in v.evidence
    v = m.judge({"gdb_rc": 1, "att_files": 8, "gdb": "Attaching to process 5\nNo agents are currently active.\n"})
    assert v.findings[0].check == "debugger_silently_sees_nothing"
    assert m.judge({"gdb_rc": 127, "att_files": 8, "gdb": ""}).status == INFRA_ERROR
    assert m.judge({"gdb_rc": 0, "att_files": 0, "gdb": "AMDGPU Agent"}).findings[0].check == "no_thread_trace"


def test_pmc_pcs_one_process() -> None:
    m = _mod("_case_pmc_pcs_one_process")
    v = m.judge({"rc": 0, "hung": False, "faults": 0, "counter": {"n": 2000, "off_mode": 0}, "msg": ""})
    assert v.status == PASS
    assert v.reported  # accepted although documented unsupported: reported, not judged
    assert m.judge({"rc": 1, "hung": False, "faults": 0, "counter": {"n": 0}, "msg": "cannot combine"}).status == PASS
    assert m.judge({"rc": 124, "hung": True, "faults": None, "counter": {}, "msg": ""}).status == FAIL
    assert m.judge({"rc": 0, "hung": False, "faults": 2, "counter": {"off_mode": 0}, "msg": ""}).status == FAIL
    assert m.judge({"rc": 0, "hung": False, "faults": 0, "counter": {"n": 0}, "msg": ""}).status == FAIL


def test_tprof_start_stop() -> None:
    m = _mod("_case_tprof_start_stop")

    def line(kind, end, rec="1.0", empty=0, stop="25.0"):
        return (
            f"SS mode={kind} base_ms=2.0 end_ms={end} median_after_stop_pct={rec} worst_after_stop_pct=3.0 "
            f"empty_windows={empty} stop_ms={stop} burst_ms=0.0"
        )

    runs = []
    for r in (1, 2):
        for k, e in (("prof", "2.05"), ("ctrl", "2.0"), ("prof_read", "3.2"), ("ctrl_burst", "3.2")):
            runs.append({"run": r, "kind": k, "rc": 0, "hung": False, "line": line(k, e)})
    v = m.judge({"runs": runs})
    assert v.status == PASS
    assert v.evidence["read_after_stop_pct"] == 60.0
    slow = [dict(x, line=line("prof", "2.5")) if x["kind"] == "prof" else x for x in runs]
    assert m.judge({"runs": slow}).findings[0].check.startswith("profiled_process_stays_slower")
    empty = [dict(x, line=line("prof", "2.05", empty=20)) if x["kind"] == "prof" else x for x in runs]
    assert _keys(m.judge({"runs": empty})) == {None}
    assert _keys(m.judge({"runs": empty}, clock_gap_s=30.0)) == {"kineto_clock_gap"}
    assert m.judge({"runs": [{"run": 1, "kind": "prof", "hung": True}]}).findings[0].check == "hang"
    assert m.judge({"runs": [{"run": 1, "kind": "ctrl", "rc": 1, "line": ""}]}).status == INFRA_ERROR


def test_tprof_queue_priority() -> None:
    m = _mod("_case_tprof_queue_priority")
    a = "queues=3 priorities=1:0/1:0/2:15 raised=1"
    assert m.judge({"off": a, "on": a}).status == PASS
    assert m.judge({"off": a, "on": "queues=4 priorities=1:0/1:0/1:0/2:15 raised=1"}).status == FAIL
    assert m.judge({"off": "queues=0 priorities= raised=0", "on": ""}).status == UNSUPPORTED
    assert m.judge({"off": "queues=2 priorities=1:0/1:0 raised=0", "on": ""}).status == INFRA_ERROR


def test_device_counter_lock_victim() -> None:
    m = _mod("_case_device_counter_lock_victim")

    def cyc(a, b):
        return {"session_started": True, "alone": [a] * 5, "with": [b] * 5, "hipfail": ""}

    ok = {"cycles": [cyc(10, 9.5), cyc(10, 10.5), cyc(10, 9.75)], "opt_app": [{}, {}, {}]}
    v = m.judge(ok)
    assert v.status == PASS
    assert v.evidence["slowdown_pct_per_cycle"] == [-5.0, 5.0, -2.5]
    slow = {"cycles": [cyc(10, 11), cyc(10, 11), cyc(10, 10.5)], "opt_app": [{}, {}, {}]}
    assert m.judge(slow).status == FAIL
    mixed = {"cycles": [cyc(10, 11), cyc(10, 9), cyc(10, 11)], "opt_app": [{}, {}, {}]}
    assert m.judge(mixed).status == "INCONCLUSIVE"
    assert m.judge({"idle_wait_left": [3]}).status == INFRA_ERROR
    assert m.judge({"cycles": [{"session_started": False}], "opt_app": [{}]}).status == INFRA_ERROR


def test_priority_under_sys_trace() -> None:
    m = _mod("_case_priority_under_sys_trace")
    base = {"build_rc": 0, "bare": {"verdict": "PASS", "ratio": "3.1"}, "warnings": 0}
    assert m.judge(dict(base, sys={"verdict": "PASS"})).status == PASS
    v = m.judge(dict(base, sys={"verdict": "FAIL", "ratio": "1.0"}, warnings=2))
    assert _keys(v) == {"queue_replacement_queue_properties"}
    assert _keys(m.judge(dict(base, sys={"verdict": "FAIL"}))) == {None}
    assert m.judge(dict(base, bare={"verdict": "SKIP_UNSUPPORTED", "reason": "x"})).status == UNSUPPORTED
    assert m.judge(dict(base, bare={"verdict": "FAIL"})).status == INFRA_ERROR
    assert m.judge({"build_rc": 1, "build_tail": "error"}).status == INFRA_ERROR


def test_pcs_neighbour_buslocks() -> None:
    m = _mod("_case_pcs_neighbour_buslocks")
    meth = {"victim": [1.02, 2.0], "buslocks": 10, "other_gpu_processes": 0, "hipfail": "", "agg_check": {}}
    res = {
        "alone": [1.0, 2.0],
        "opt_app": [{}],
        "buslocks_idle": 0,
        "stochastic_interval": "1048576",
        "methods": {"host_trap": meth, "stochastic": meth},
    }
    assert m.judge(res).status == PASS
    res["methods"]["host_trap"] = dict(meth, victim=[4.0, 6.0])
    v = m.judge(res)
    assert v.status == FAIL
    assert _keys(v) == {"pcs_neighbour_bus_locks"}
    res["methods"]["host_trap"] = dict(meth, hipfail="HIPFAIL step=x")
    assert _keys(m.judge(res)) == {None}


def test_stream_deadlock() -> None:
    m = _mod("_case_stream_deadlock")

    def runs(**hang):
        out = []
        for mode, count in (("none", 2), ("kernel", 2), ("sys", 3), ("hip_runtime", 3), ("sys_keep", 2)):
            for r in range(1, count + 1):
                st = hang.get(f"{mode}{r}")
                out.append(
                    {
                        "mode": mode,
                        "run": r,
                        "rc": 124 if st else 0,
                        "hung": bool(st),
                        "done": not st,
                        "stacks": st,
                        "detail": "d",
                    }
                )
        return {"runs": out}

    assert m.judge(runs()).status == PASS
    v = m.judge(runs(sys1="async_callback_deadlock", sys2="no_stack"))
    assert v.status == FAIL
    assert _keys(v) == {"stream_cycle_deadlock"}
    assert None in _keys(m.judge(runs(sys1="other_stack")))
    assert _keys(m.judge(runs(hip_runtime1="no_stack"))) == {None}
    assert m.judge(runs(none1="no_stack")).status == INFRA_ERROR
    exits = runs()
    exits["runs"][4]["done"] = False
    assert m.judge(exits).findings[0].check == "runs_exit_without_DONE_under_profiler"


def test_pcs_stop_under_preemption() -> None:
    m = _mod("_case_pcs_stop_under_preemption")
    assert m.judge({"runs": 20, "hangs": 0, "faults": 0, "opt_app": []}).status == PASS
    assert m.judge({"runs": 20, "hangs": 0, "faults": None, "opt_app": []}).status == PASS
    assert m.judge({"runs": 20, "hangs": 1, "faults": 0, "opt_app": []}).status == FAIL
    assert m.judge({"runs": 20, "hangs": 0, "faults": 3, "opt_app": []}).status == FAIL


def test_concurrent_collectives() -> None:
    m = _mod("_case_concurrent_collectives")

    def r(ms, rc=0):
        return {"rc": rc, "line": f"DDP world=8 step_median_ms_max_rank={ms} step_median_ms_min_rank=1.0"}

    assert m.judge({"none": r(100), "kernel_rccl": r(110), "sys": r(114)}, 8).status == PASS
    assert m.judge({"none": r(100), "kernel_rccl": r(120), "sys": r(110)}, 8).findings[0].check == "slow"
    assert m.judge({"none": {"rc": 1, "line": ""}, "kernel_rccl": r(1), "sys": r(1)}, 8).status == INFRA_ERROR
    assert m.judge({"none": r(100), "kernel_rccl": {"rc": 1, "line": ""}, "sys": r(100)}, 8).status == FAIL


def test_attach_ready_collectives() -> None:
    m = _mod("_case_attach_ready_collectives")
    assert m.judge({"ready": 0, "plain": 0}, 8).status == PASS
    assert m.judge({"ready": 3, "plain": 0}, 8).status == FAIL
    assert m.judge({"ready": 3, "plain": 1}, 8).status == INFRA_ERROR


def test_site_counter_daemon() -> None:
    m = _mod("_case_site_counter_daemon")
    e = 8 * 4000 * 1216

    def row(mode, total, wrong=0, r=1, **kw):
        return {
            "mode": mode,
            "run": r,
            "total": total,
            "expected_waves": e,
            "daemon_rc": 0,
            "users_failed": 0,
            "user_dispatches": 0 if mode == "plain" else 32000,
            "user_wrong_dispatches": wrong,
            **kw,
        }

    ok = {"rows": [row("plain", e), row("pmc", e), row("pmc_alone", None)]}
    assert m.judge(ok).status == PASS
    blind = {"rows": [row("plain", e), row("pmc", 2432), row("pmc_alone", None)]}
    v = m.judge(blind)
    assert v.status == FAIL
    assert _keys(v) == {"concurrent_counter_sessions"}
    loud = {"rows": [row("plain", e), row("pmc", 2432, conflict_lines=1), row("pmc_alone", None)]}
    assert m.judge(loud).status == PASS
    high = {"rows": [row("plain", e), row("pmc", 2 * e), row("pmc_alone", None)]}
    assert _keys(m.judge(high)) == {None}
    zero = {
        "rows": [
            row("plain", 0, pl_warning=["dcn_plain_r1/daemon.log", 23, "auto", "W ... 'auto' ..."]),
            row("pmc", 0),
            row("pmc_alone", None),
        ]
    }
    pl = {"level": "auto", "perf_level_needed": "1", "kfd_profiler": "none"}
    assert m.judge(zero, rdna=True, pl=pl).status == UNSUPPORTED
    nowarn = {"rows": [row("plain", 0), row("pmc", 0), row("pmc_alone", None)]}
    assert m.judge(nowarn, rdna=True, pl=pl).findings[0].check == "documented_perf_level_warning_missing"
    assert m.judge(nowarn).status == INFRA_ERROR
    assert m.judge({"idle_wait_left": [1]}).status == INFRA_ERROR


def test_ckpt_flight_recorder() -> None:
    m = _mod("_case_ckpt_flight_recorder")
    ck = {
        "rc": 0,
        "line": "CKPT world=8 steps=60 step_ms_median=100.0 ckpt_step_ms_median=150.0 saves=2 finite=True",
        "saves_on_disk": 2,
        "ranks_with_kernels": 8,
    }
    res = {
        "ck_none": ck,
        "ck_kernel": ck,
        "ck_tprof": ck,
        "traces": "TRACES files=8 files_with_kernels=8 kernels=900 bytes=1 unreadable=0 per_file=1",
        "hang_none": {"wall_s": 120, "fr_dumps": 7},
        "hang_kernel": {"wall_s": 130, "fr_dumps": 7, "ranks_with_kernels": 8},
    }
    assert m.judge(res, 8).status == PASS
    no_tp = dict(res, traces="TRACES files=8 files_with_kernels=0 kernels=0 bytes=1 unreadable=0 per_file=0")
    assert _keys(m.judge(no_tp, 8)) == {None}
    assert _keys(m.judge(no_tp, 8, clock_gap_s=40.0)) == {"kineto_clock_gap"}
    unread = dict(res, traces="TRACES files=8 files_with_kernels=6 kernels=1 bytes=1 unreadable=2 per_file=1")
    assert m.judge(unread, 8).status == "INCONCLUSIVE"
    assert m.judge(dict(res, hang_none={"wall_s": 100, "fr_dumps": 0}), 8).status == INFRA_ERROR
    stuck = dict(res, hang_kernel={"wall_s": 900, "fr_dumps": 0, "ranks_with_kernels": 8})
    assert {f.check for f in m.judge(stuck, 8).findings} == {"job_did_not_end_in_600s", "flight_recorder_dumps"}


def test_large_solver_counters() -> None:
    m = _mod("_case_large_solver_counters")
    assert m.lu_order(256 << 30, 304) == 100000
    assert m.lu_order(16 << 30, 304) == 25000
    assert m.scaled(20000, 2000, 0.3333, 32) < 20000
    good = {"pmc": "SOLVER getrf_s=10 syevd_s=5 resid=1e-14 info=0,0", "dispatches": 1000, "covered": 1000}
    res = {
        "none": {"rcs": {"0": 0, "1": 0}, "wall_s": 34},
        "pmc": {"rcs": {"0": 0, "1": 0}, "wall_s": 70},
        "gpus": {"0": good, "1": dict(good, covered=872)},
    }
    v = m.judge(res, {"ranks": 2})
    assert v.status == PASS
    assert v.reported  # missing counter rows reported, not judged
    bad = json.loads(json.dumps(res))
    bad["gpus"]["1"]["pmc"] = "SOLVER resid=1e-3 info=0,1"
    assert {f.check for f in m.judge(bad, {}).findings} == {"info", "resid"}
    assert m.judge({"none": {"rcs": {"0": 1}, "wall_s": 3}}, {}).status == INFRA_ERROR


def test_vllm_helpers() -> None:
    c = _mod("_vllm_ctl")
    assert c.parse_tp("noise\n2 model_gb=14.2\n") == (2, "model_gb=14.2")
    assert c.parse_tp("none model_140GB_does_not_fit_tp1") == (None, "model_140GB_does_not_fit_tp1")
    assert c.parse_tp("") == (None, "")
    m = _mod("_case_vllm_attach_cycles")
    assert m.win_eval(1, 10.0, 10.2, 10.05)["state"] == "ok"
    assert m.win_eval(1, 10.0, 10.4, 10.4)["state"] == "band"
    assert m.win_eval(1, 10.0, 10.0, 11.0)["state"] == "over"
    assert m.win_eval(1, 10.0, None, 10.0)["invalid"]


def _load(itl="10.0", errors=0):
    return f"LOAD requests=10 errors={errors} out_tok_per_s=500.0 itl_p50_ms={itl} e2e_p99_ms=900"


def test_vllm_attach_cycles() -> None:
    m = _mod("_case_vllm_attach_cycles")
    caps = [{"rc": 0, "workers_with_kernels": 2, "load": _load(), "wall_s": 40} for _ in range(3)]
    res = {
        "rounds": {k: _load("10.0") for k in ("base1", "base2", "idle", "after")},
        "caps": caps,
        "sys": [{"pid": 1, "rc": 0, "kernels": 5}],
        "mem0": 1000,
        "mem1": 1030,
    }
    assert m.judge(res, 2).status == PASS
    attach_no_kernels = dict(
        res, caps=[dict(c, workers_with_kernels=0) for c in caps], sys=[{"pid": 1, "rc": 1, "kernels": 0}]
    )
    v = m.judge(attach_no_kernels, 2)
    assert v.status == FAIL
    assert _keys(v) == {"attach_skipped_in_pytorch_processes", "rocprof_sys_attach_vllm_workers"}
    errs = dict(res, rounds=dict(res["rounds"], idle=_load(errors=3)))
    assert None in _keys(m.judge(errs, 2))
    slow = dict(res, rounds=dict(res["rounds"], after=_load("11.0")))
    assert m.judge(slow, 2).findings[0].check == "decode_latency_over_limit"
    assert m.judge(dict(res, rounds=dict(res["rounds"], idle=_load("nan"))), 2).status == "INCONCLUSIVE"
    assert m.judge(dict(res, rounds=dict(res["rounds"], idle="")), 2).status == FAIL
    assert m.judge({"server_failed": "none"}, 2).status == INFRA_ERROR


def test_training_soak() -> None:
    m = _mod("_case_training_soak")
    win = [
        f"WIN k={k} kind={'tprof' if k % 2 == 0 else 'roctx'} step={50 + 500 * k} pre_ms=1000.0 in_ms=1100.0 "
        f"post_ms=1005.0 rss_mb={5000 + k} gpu_reserved_mb=100 trace_bytes={3600000 if k % 2 == 0 else -1}"
        for k in range(4)
    ]
    soak = ["SOAK steps=28000 seconds=28800 windows=4 first_hour_ms=1000.0 last_hour_ms=1005.0 loss=7.1 finite=True"]
    res = {
        "rc": 0,
        "ranks_with_kernels": 8,
        "traces": "TRACES files=1 kernels=0 unreadable=0",
        "win": win,
        "soak": soak,
    }
    v = m.judge(res, 8)
    assert v.status == PASS
    assert v.evidence["slow_recoveries"] == 0
    slow = dict(res, win=[x.replace("post_ms=1005.0", "post_ms=1020.0") for x in win])
    assert m.judge(slow, 8).findings[0].check == "slow_recoveries"
    assert m.judge(dict(res, soak=[]), 8).findings[0].check == "no_soak_summary"
    drift = dict(res, soak=[soak[0].replace("last_hour_ms=1005.0", "last_hour_ms=1020.0")])
    assert m.judge(drift, 8).findings[0].check == "residual_slowdown"
    assert m.judge(dict(res, ranks_with_kernels=4), 8).findings[0].check == "records_from_too_few_ranks"


def test_serving_soak() -> None:
    m = _mod("_case_serving_soak")
    minutes = [
        f"MINUTE i={i} at_s={60 * i} conc=8 window={int(i % 15 == 0)} LOAD requests=20 errors=0 out_tok_per_s=900 "
        f"ttft_p50_ms=100 ttft_p99_ms=200 itl_p50_ms={'20.0' if i < 400 else '20.1'} itl_p99_ms=30 e2e_p99_ms=6000"
        for i in range(480)
    ]
    windows = [
        f"WINDOW k={k} at_s={900 * k} stop_http=200 stop_s=40.0 rss_mb={50000 + 10 * k} TRACES files=8 "
        f"files_with_kernels=8 kernels=900 bytes=1 unreadable=0 per_file=1"
        for k in range(1, 30)
    ]
    res = {"minutes": minutes, "windows": windows, "alive": True, "rss_before": 49000}
    v = m.judge(res, 8)
    assert v.status == PASS
    nok = dict(res, windows=[x.replace("files_with_kernels=8", "files_with_kernels=0") for x in windows])
    assert _keys(m.judge(nok, 8)) == {None}
    assert _keys(m.judge(nok, 8, clock_gap_s=10.0)) == {"kineto_clock_gap"}
    grow = [x.replace(f"rss_mb={50000 + 10 * k}", f"rss_mb={50000 + 200 * k}") for k, x in enumerate(windows, 1)]
    doc = dict(res, windows=grow, early="server_rss_x")
    v = m.judge(doc, 8)
    assert v.status == PASS
    assert len(v.reported) == 2
    died = dict(res, alive=False)
    assert m.judge(died, 8).findings[0].check == "server_died"
    drift = dict(res, minutes=[x.replace("itl_p50_ms=20.1", "itl_p50_ms=22.0") for x in minutes])
    assert m.judge(drift, 8).findings[0].check == "residual_slowdown"
