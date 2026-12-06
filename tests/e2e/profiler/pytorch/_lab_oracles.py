# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Oracles of the PyTorch and vLLM lab cases: (verdict, evidence) from the output of ``drivers/lab_torch.py``.

Verdicts: PASS, FAIL, INCONCLUSIVE, SKIP_UNSUPPORTED, INFRA_ERROR. A FAIL may carry ``known`` (a key of the sub-area's
known-defect table) or ``new`` (what failed that is not a known defect); ``_lab.to_verdict`` turns the result into the
test's verdict. Each function is a pure function of the driver's output.
"""

from __future__ import annotations

import collections
import json
import re
import statistics

KV = re.compile(r"([A-Za-z_][\w.\-]*)=(\[[^\]]*\]|'[^']*'|\S+)")


def kv(line: str) -> dict:
    d: dict = {}
    for k, v in KV.findall(line):
        v = v.strip("'")
        try:
            d[k] = int(v)
        except ValueError:
            try:
                d[k] = float(v.rstrip("%s"))
            except ValueError:
                d[k] = v
    return d


def rows(text: str, prefix: str) -> list[tuple[str, dict]]:
    return [(ln, kv(ln)) for ln in text.splitlines() if ln.startswith(prefix)]


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def none_found(what):
    return "INFRA_ERROR", {"reason": f"no_{what}_lines_in_output"}


# ----------------------------------------------------------------------------- torch.profiler configs
def tprof_table(text):
    """{(config, workload): (median_ms, vs_plain_pct, gpu_events)} from the tprof summary."""
    res, wl = {}, None
    for ln in text.splitlines():
        m = re.match(r"== workload (\w+)", ln)
        if m:
            wl = m.group(1)
            continue
        m = re.match(r"(\w+)\s+runs=\d+ median_ms=([\d.]+) vs_plain=([+\-][\d.]+)% gpu_events=\[([^\]]*)\]", ln)
        if m and wl:
            ev = [int(x) for x in re.findall(r"\d+", m.group(4))]
            res[(m.group(1), wl)] = (float(m.group(2)), float(m.group(3)), ev)
    return res


def tprof_failed(text, cfg, wl):
    """Rounds of (config, workload) whose process failed or printed no result ('tprof_failed' lines)."""
    m = re.search(rf"^tprof_failed name={cfg} workload={wl} failed=(\d+)", text, re.M)
    return int(m.group(1)) if m else 0


def single(text, cfg):
    m = re.search(rf"^single TPROF (\{{.*\"config\": \"{cfg}\".*\}})$", text, re.M)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except ValueError:
        return {}


def tp(cfg, wl="train", gate=None, need_events=False):
    def f(text):
        t = tprof_table(text)
        if not t:
            return none_found("tprof_summary")
        if tprof_failed(text, "none", wl):
            return "INFRA_ERROR", {"reason": f"runs_without_the_profiler_failed:{tprof_failed(text, 'none', wl)}"}
        x, nf = t.get((cfg, wl)), tprof_failed(text, cfg, wl)
        if nf:
            return "FAIL", {"reason": f"torch.profiler_runs_failed:{nf}", "median_ms": x[0] if x else None}
        if not x:
            return "INFRA_ERROR", {"reason": f"no_row_{cfg}_{wl}"}
        ms, pct, evs = x
        ev = {"median_ms": ms, "vs_plain_pct": pct, "gpu_events": max(evs) if evs else 0}
        if need_events and not (evs and max(evs) > 0):
            return "FAIL", dict(ev, reason="torch.profiler_recorded_no_gpu_events")
        if gate is not None:
            return ("PASS" if pct <= gate else "FAIL"), dict(ev, limit_pct=gate)
        return "PASS", dict(ev, kind="measurement")

    return f


def failed_rounds(text, cfg):
    """(verdict, evidence) when the baseline or the config's rounds failed, else None."""
    if tprof_failed(text, "none", "train"):
        return "INFRA_ERROR", {"reason": "runs_without_the_profiler_failed"}
    if tprof_failed(text, cfg, "train"):
        return "FAIL", {"reason": f"torch.profiler_runs_failed:{tprof_failed(text, cfg, 'train')}"}
    return None


def t05(text):
    if failed_rounds(text, "export"):
        return failed_rounds(text, "export")
    vals = {}
    for x in ("export_s", "trace_mb"):
        m = re.search(rf"^export {x} \[([^\]]*)\]", text, re.M)
        nums = sorted(float(v) for v in re.findall(r"[\d.]+", m.group(1))) if m else []
        if not nums:
            return "INFRA_ERROR", {"reason": f"no_{x}_values"}
        vals[f"{x}_median"] = nums[len(nums) // 2]
    x = tprof_table(text).get(("export", "train"))
    return "PASS", dict(vals, step_ms=x[0] if x else "NA", kind="measurement")


def t17(text):
    """ROCPROFILER_REGISTER_ENABLED=0 is the documented switch that disables rocprofiler-register, so no SDK tool,
    Kineto included, gets the runtime tables: torch.profiler records no GPU activity. A control: GPU events under the
    switch mean it did not work."""
    v, ev = tp("cuda_noreg")(text)
    if v != "PASS":
        return v, ev
    if ev.get("gpu_events"):
        return "FAIL", dict(ev, reason="ROCPROFILER_REGISTER_ENABLED=0_did_not_disable_the_SDK", kind="control")
    return "PASS", dict(ev, kind="control(0_GPU_events_expected:documented_switch)")


def t04(text):
    if failed_rounds(text, "schedule"):
        return failed_rounds(text, "schedule")
    m = re.search(r"schedule per-step median ms[^:]*:\s*([\d. ]+)", text)
    t = tprof_table(text)
    base = t.get(("none", "train"), (None,))[0]
    if not m or not base:
        return none_found("schedule")
    steps = [float(x) for x in m.group(1).split()]
    # wait=5 warmup=2 active=5 per repeat
    active = [s for i, s in enumerate(steps) if i % 12 >= 7]
    worst = max(100 * (s / base - 1) for s in active) if active else None
    ok = worst is not None and worst <= 5
    return ("PASS" if ok else "FAIL"), {
        "active_step_worst_pct": round(worst, 1) if worst is not None else None,
        "baseline_ms": base,
    }


def t_single(cfg, check):
    def f(text):
        j = single(text, cfg)
        if not j:
            return none_found(f"single_{cfg}")
        return check(j)

    return f


def t08_check(j):
    ok = j.get("kernels_linked_to_op") == j.get("kernels") and j.get("kernels")
    return ("PASS" if ok else "FAIL"), {k: j.get(k) for k in ("kernels", "kernels_linked_to_op", "annotation_ranges")}


def t09_check(j):
    ok = (
        j.get("copies_recorded") == j.get("copies_expected")
        and j.get("copies_expected")
        and j.get("bytes") == [4194304]
    )
    return ("PASS" if ok else "FAIL"), {k: j.get(k) for k in ("copies_expected", "copies_recorded", "bytes")}


def t19_check(j):
    return ("PASS" if (j.get("gpu_events") or 0) > 0 else "FAIL"), {
        "gpu_events": j.get("gpu_events"),
        "note": (j.get("note") or "").replace(" ", "_"),
    }


# ----------------------------------------------------------------------------- pt phases
def t06(text):
    r = rows(text, "firstops ")
    if not r:
        return none_found("firstops")

    def ms(reg, op):
        vals = []
        for ln, _ in r:
            if f"register={reg}" in ln:
                m = re.search(rf"op={op}=ms=([\d.]+)", ln)
                if m:
                    vals.append(float(m.group(1)))
        return med(vals)

    ev = {f"{op}_ms_default": ms("default", op) for op in ("matmul_fp16", "softmax_layernorm")}
    ev |= {f"{op}_ms_sdk_off": ms("off", op) for op in ("matmul_fp16", "softmax_layernorm")}
    return "PASS", dict(ev, kind="measurement")


def t10(text):
    """torch.profiler alone (the control) must record GPU events; then it must also record them under rocprofv3."""
    m = re.findall(r"kineto under rocprofv3 (\S+): \"kineto_gpu_events\": (\d+) rocprofv3_kernel_rows=(\d+)", text)
    alone = re.search(r"kineto alone: \"kineto_gpu_events\": (\d+)", text)
    if not m:
        return none_found("kineto")
    ev = {f"kineto_events_under_{o}": int(e) for o, e, n in m} | {
        "rocprofv3_rows": m[0][2],
        "kineto_events_alone": int(alone.group(1)) if alone else None,
    }
    if not alone or int(alone.group(1)) == 0:
        return "INFRA_ERROR", dict(ev, reason="torch.profiler_alone_recorded_no_GPU_events")
    missing = {"--kernel-trace", "--sys-trace"} - {o for o, e, n in m}
    if missing:
        return "INFRA_ERROR", dict(ev, reason="no_result_under:" + ",".join(sorted(missing)))
    return ("PASS" if all(int(e) > 0 for o, e, n in m) else "FAIL"), ev


def mp05(text):
    m = re.search(r"child-rocprofv3 method=forkserver rc=(\d+) (.*?) errors=(\d+)", text)
    if not m:
        return none_found("child-rocprofv3_forkserver")
    codes = re.findall(r"exitcode=(-?\d+)", m.group(2))
    ok = m.group(1) == "0" and m.group(3) == "0" and codes and all(c == "0" for c in codes)
    return ("PASS" if ok else "FAIL"), {"child_exitcodes": ",".join(codes) or "none", "errors": m.group(3)}


def mp07(text):
    """Children spawned after the parent used the GPU; control: the same children when the parent did not."""
    m = re.search(r"child-tprof method=spawn parent_init=1: (.*)", text)
    c = re.search(r"child-tprof method=spawn parent_init=0: (.*)", text)
    if not m:
        return none_found("child-tprof_spawn")
    evs = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", m.group(1))]
    ctl = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", c.group(1))] if c else []
    ev = {
        "child_gpu_events": ",".join(map(str, evs)) or "none",
        "control_child_gpu_events": ",".join(map(str, ctl)) or "none",
    }
    if not ctl or min(ctl) == 0:
        return "INFRA_ERROR", dict(ev, reason="control_children_record_no_GPU_events")
    if not evs:
        return "INFRA_ERROR", dict(ev, reason="spawned_children_printed_no_result")
    return ("PASS" if min(evs) > 0 else "FAIL"), ev


def g02(text):
    """Graph sessions without a stop delay (several processes) and with a 20 ms delay before the stop. A short no-delay
    session that lost at most one replay's kernels is the known stop/flush race (Kineto in torch 2.15 flushes once);
    loss with the delay, a larger loss, or a short eager session beyond that race is new."""
    m = re.findall(
        r"TORCH_GRAPH mode=(graph|eager) nodes=(\d+) replays=\d+ expected=(\d+) got=(\d+)(?: delay_ms=(\d+))?", text
    )
    if not m:
        return none_found("TORCH_GRAPH")
    sess = collections.defaultdict(lambda: [0, 0])
    race, new = [], []
    for mode, n, e, g, d in m:
        n, e, g, d = int(n), int(e), int(g), int(d or 0)
        key = f"{mode}_{n}" + ("_delay" if d else "")
        sess[key][1] += 1
        if g == e:
            continue
        sess[key][0] += 1
        item = f"{key}:{g}/{e}"
        (race if mode == "graph" and not d and 0 <= e - g <= n else new).append(item)
    ev = {f"short_{k}": f"{s}/{t}" for k, (s, t) in sorted(sess.items()) if s or k.startswith("graph_")}
    ev["sessions"] = len(m)
    if new:
        ev["new"] = ",".join(new[:6])
    if race:
        ev["known"] = "tprof_graph_last_replay_lost"
        ev["lost_last_replay"] = ",".join(race[:6])
    return ("PASS" if not race and not new else "FAIL"), ev


def s04(text):
    r = re.findall(r"faults (\S+) SUMMARY: faults=(\d+) runs=(\d+)", text)
    if not r:
        return none_found("faults_SUMMARY")
    ev = {f"faults_{t}": f"{f}/{n}" for t, f, n in r}
    if any(t == "none" and int(f) > 0 for t, f, n in r):
        return "INFRA_ERROR", dict(ev, reason="unprofiled_control_runs_fail(see_fault_none_run*.log)")
    return ("FAIL" if any(int(f) for t, f, n in r) else "PASS"), ev


def mp09(text):
    """Judged: one counter group on every rank exits 0 and every rank's step-0 loss equals the unprofiled baseline's
    (same seed and input). Several groups in a distributed job are a documented limitation, so those cases are only
    recorded: application replay re-runs each rank's process once per group, so a re-run rank cannot rejoin the job,
    and kernel replay is single-process, unsafe for collectives."""
    r = rows(text, "ddp ")
    if not r:
        return none_found("ddp")
    loss = {ln.split()[1]: dict(re.findall(r"(rank\d+) step 0 loss ([\d.]+)", ln)) for ln, d in r}
    rc = {ln.split()[1]: d.get("rc") for ln, d in r}
    ref = set(loss.get("baseline", {}).values())
    if rc.get("baseline") != 0 or len(ref) != 1:
        return "INFRA_ERROR", {"reason": "unprofiled_baseline_failed_or_ranks_disagree", "cases": len(r)}
    if "all_1group" not in rc:
        return "INFRA_ERROR", {"reason": "one_group_case_missing", "cases": len(r)}

    def outcome(name):
        if rc[name] in (124, 137):
            return "killed_at_time_limit"
        if rc[name] != 0:
            return f"rc={rc[name]}"
        if len(loss[name]) < len(loss["baseline"]):
            return "loss_missing"
        return "wrong_loss" if set(loss[name].values()) - ref else "ok"

    ev = {
        "cases": len(r),
        "all_1group": outcome("all_1group"),
        "documented_limitation": ",".join(f"{n}={outcome(n)}" for n in rc if n not in ("baseline", "all_1group"))
        or "-",
    }
    return ("PASS" if ev["all_1group"] == "ok" else "FAIL"), ev


# ----------------------------------------------------------------------------- batch phases
def i11(text):
    libs = re.findall(r"(lib(?:amdhip64|hsa-runtime64|rocprofiler[\w-]*|roctx64|roctracer64)\S*)", text)
    return ("PASS" if libs else "INFRA_ERROR"), {"libraries": len(set(libs)), "kind": "measurement"}


def p12(text):
    r = re.findall(r"carveout mode=(\S+) \| (.*)", text)
    if not r:
        return none_found("carveout")
    ratio = {m: float(x.group(1)) for m, ln in r for x in [re.search(r"CARVE ratio matmul=([\d.]+)", ln)] if x}
    base = ratio.get("none")
    if base is None:
        return "INFRA_ERROR", {"reason": "carve-out_probe_gave_no_ratio_without_a_profiler"}
    if base < 1.05:
        return "SKIP_UNSUPPORTED", {"reason": "carve-out_has_no_effect_without_a_profiler", "ratio_none": base}
    effect = {m: v - 1 for m, v in ratio.items()}
    bad = [m for m, e in effect.items() if m != "none" and e < (base - 1) / 2]
    bad += [m for m, ln in r if m not in ratio]  # the profiled run printed no ratio (failed)
    return ("PASS" if not bad else "FAIL"), {f"slowdown_{m.strip('-')}": round(v, 2) for m, v in ratio.items()} | {
        "lost_in": ",".join(b.strip("-") for b in bad) or "-"
    }


# rocprofv3's refusal when the target has no attach thread, or the thread count the driver printed
NO_ATTACH_THREAD = re.compile(
    r"'rocp-bg-attach' thread not found|Could not find 'rocp-bg-attach' thread|attach_thread=0\b"
)


def at06(text):
    """Attach to a PyTorch process started with ROCP_TOOL_ATTACH=1. A refusal is the known defect only when the
    process has no rocp-bg-attach thread (Kineto exports rocprofiler_configure, which rocprofiler-register takes as an
    active tool, so the attach listener never starts)."""
    m = re.search(r"at06 attach rc=(\d+) kernels=(\d+)", text) or re.search(
        r"pytorch_attach.*?rc=(\d+).*?kernels=(\d+)", text
    )
    if not m:
        return none_found("at06")
    ctl = re.search(r"^at06 noattach target_rc=(-?\d+) .*?steps=(\d+)", text, re.M)
    ev = {"attach_rc": m.group(1), "kernels": m.group(2)}
    if ctl and (ctl.group(1) != "0" or ctl.group(2) == "0"):
        return "INFRA_ERROR", dict(ev, reason="target_fails_without_attach", control_rc=ctl.group(1))
    if m.group(1) == "0" and int(m.group(2)) > 0:
        return "PASS", ev
    if NO_ATTACH_THREAD.search(text):
        return "FAIL", dict(
            ev, known="pytorch_no_attach_thread", reason="no_rocp-bg-attach_thread_in_the_PyTorch_process"
        )
    return "FAIL", dict(ev, new="attach_failed_with_an_attach_thread_or_unknown")


# ----------------------------------------------------------------------------- collectives, one process per GPU
def c1b(hang_check=False):
    def f(text):
        r = rows(text, "c1b mode=")
        if not r:
            return none_found("c1b")
        if hang_check:
            hung = [f"{d['mode']}" for ln, d in r if d.get("rc") not in (0, None)]
            return ("PASS" if not hung else "FAIL"), {"runs": len(r), "hung_or_failed": ",".join(hung) or "-"}
        bw: dict = {}
        for ln, d in r:
            v = [float(x) for x in re.findall(r"\b\d+:([\d.]+)", ln)]
            if v:
                bw.setdefault(d["mode"], []).append(v)
        base = bw.get("none")
        if not base:
            return "INFRA_ERROR", {"reason": "no_baseline"}
        ev, bad = {}, []
        for m, runs in bw.items():
            if m == "none":
                continue
            n = min(len(base[0]), len(runs[0]))
            loss = [100 * (1 - med([x[i] for x in runs]) / med([b[i] for b in base])) for i in range(n)]
            big = loss[n // 2 :]
            ev[f"{m}_worst_loss_large_pct"] = round(max(big), 1) if big else None
            if big and max(big) > 5:
                bad.append(m)
        return ("PASS" if not bad else "FAIL"), dict(ev, over_5pct=",".join(bad) or "-")

    return f


# ----------------------------------------------------------------------------- vLLM
def vllm(part):
    def f(text):
        r = rows(text, "vllm ")
        if not r:
            return none_found("vllm")
        plain = next((d for ln, d in r if ln.startswith("vllm plain ")), {})
        if plain.get("rc") != 0 or "VLLM_GEN" not in next((ln for ln, d in r if ln.startswith("vllm plain ")), ""):
            return "INFRA_ERROR", {"reason": "vLLM_does_not_generate_without_a_profiler", "plain_rc": plain.get("rc")}
        if part == "s09":
            ln = next((ln for ln, d in r if ln.startswith("vllm cycles20")), "")
            d = kv(ln)
            ok = d.get("rc") == 0 and "VLLM_DONE mode=cycles" in ln  # printed after the last of the 20 windows
            return ("PASS" if ok else "FAIL"), {
                "cycles20_rc": d.get("rc"),
                "elapsed": d.get("elapsed"),
                "all_windows_done": "VLLM_DONE mode=cycles" in ln,
            }
        if part == "mp11":
            return mp11(text)
        return "INFRA_ERROR", {}

    return f


def mp11(text):
    def section(tag):  # the lines printed after the run's 'vllm <tag> rc=' line
        sec = re.search(rf"^vllm {tag} rc=.*?$(.*?)(?=^vllm |\Z)", text, re.M | re.S)
        return sec.group(1) if sec else ""

    def trace_kernels(tag):
        return [int(x) for x in re.findall(r"VLLM_TRACE .*?gpu_kernels=(\d+)", section(tag))]

    alone, under = trace_kernels("tprof"), trace_kernels("rpv3_kernel_tprof")
    ev = {
        "engine_trace_gpu_kernels_alone": ",".join(map(str, alone)) or "none",
        "engine_trace_gpu_kernels_under_rocprofv3": ",".join(map(str, under)) or "none",
    }
    bad = [t for t in ("tprof", "rpv3_kernel_tprof") if re.search(r"^VLLM_TRACE .*\bunreadable=", section(t), re.M)]
    if bad and not (under and max(under) > 0 and alone and max(alone) > 0):
        return "INCONCLUSIVE", dict(ev, reason="trace_file_not_valid_JSON_in:" + ",".join(bad))
    if not alone or max(alone) == 0:
        return "INFRA_ERROR", dict(ev, reason="engine_trace_without_rocprofv3_has_no_kernels")
    return ("PASS" if under and max(under) > 0 else "FAIL"), ev


def s10(text):
    """vLLM under --hip-compiler-trace in CSV and rocpd, and with spawned engine workers (control). Each run must exit 0
    after generating. Known: the engine-core process vLLM forks inherits rocprofv3's HIP buffer file and deletes it when
    it ends, so the parent aborts at exit ('mmap failed with errno 22') in CSV and rocpd; spawn avoids it."""
    runs = {
        m.group(1): (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        for m in re.finditer(r"^S10 run=(\w+) rc=(\d+) generated=(\d+) mmap_error=(\d+)", text, re.M)
    }
    if not runs:
        return none_found("S10")
    ev = {f"{k}_rc": rc for k, (rc, g, e) in runs.items()} | {f"{k}_mmap_error": e for k, (rc, g, e) in runs.items()}
    if not runs.get("spawn", (0, 0, 0))[1]:
        return "INFRA_ERROR", dict(ev, reason="vllm_did_not_generate_in_the_spawn_control")
    bad = [k for k, (rc, g, e) in runs.items() if rc != 0 or not g]
    if not bad:
        return "PASS", ev
    if all(runs[k][2] for k in bad) and "spawn" not in bad:
        ev["known"] = "fork_child_buffer"
    else:
        ev["new"] = ",".join(bad)
    return "FAIL", ev


ORACLES = {
    "t01": tp("cpu"),
    "t02": tp("cuda", gate=5.0),
    "t03": tp("shapes"),
    "t05": t05,
    "t16": tp("cuda", wl="tiny"),
    "t17": t17,
    "t04": t04,
    "t08": t_single("attrib", t08_check),
    "t09": t_single("memcpy", t09_check),
    "t19": t_single("toggle", t19_check),
    "t06": t06,
    "t10": t10,
    "mp05": mp05,
    "mp07": mp07,
    "g02": g02,
    "s04": s04,
    "mp09": mp09,
    "i11": i11,
    "p12": p12,
    "at06": at06,
    "com01b": c1b(),
    "s06b": c1b(hang_check=True),
    "s09": vllm("s09"),
    "mp11": vllm("mp11"),
    "s10": s10,
}


def cb09(text):
    """Feature matrix inside the framework environment (compared with the bare-metal feature cases by hand); kernel
    trace must work."""
    r = [ln for ln in text.splitlines() if ln.startswith("feat ")]
    if not r:
        return none_found("feat")
    ok = [ln.split()[1] for ln in r if kv(ln).get("rc") == 0 and "done=True" in ln]
    ev = {
        "configurations": len(r),
        "exit_0_and_done": len(ok),
        "kind": "measurement (compare with bare-metal FC tests)",
    }
    kt = next((ln for ln in r if ln.split()[1] == "kt"), "")
    if not re.search(r"k_compute=1100(?!\d)", kt) or "kt" not in ok:
        return "FAIL", dict(ev, reason="kernel_trace_in_the_container_incomplete", kind="-")
    return "PASS", ev


ORACLES["cb09"] = cb09
