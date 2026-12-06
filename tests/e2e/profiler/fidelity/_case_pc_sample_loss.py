# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC-sample delivery against the sampling interval, exit latency and process start-up around long intervals.

Host-trap PC sampling (CSV) on opt_app long (8 long kernels that keep every CU busy) at the shortest supported interval
(at least 100 us) and at 10 times that, both from rocprofv3-avail for the GPU under test. Oracle: both supported
intervals are accepted; the short interval delivers at least half the expected ratio (10x ideal) of samples per second
of the long one, or a loss is reported (a line with drop, lost or overflow); with a single supported interval, samples
arrive at it or a loss is reported. Also, when the platform's maximum allows it:
- with a 5 s interval the process exits at most 2 s later than with the short one (stopping must not wait for the
  sampling thread's sleep);
- after SIGKILL of a process sampling at a 10 s interval while its kernels run, a new GPU process starts at most 2 s
  slower than before (run only when no other process uses a GPU on the node: the stall would hit it);
- 2^32 + 1,000 us must be refused or sample at that interval (no more than 10 samples in the run), not like a short
  interval, and 2^32 us must be accepted or refused naming the interval limit, not with a generic message (run last,
  only on a node without other GPU processes; ROCM_TEST_PROFILER_PCS_HUGE_INTERVALS=0 skips them).
Those four are one known defect (the driver truncates the interval to 32 bits and waits a whole interval at teardown).
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, opt_app_ok, records, wait_idle

PCS = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]
KNOWN = "pcs_long_interval"
HUGE = (("2pow32_plus_1000", 4294968296), ("2pow32", 4294967296))
HUGE_ENV = "ROCM_TEST_PROFILER_PCS_HUGE_INTERVALS"
LOSS = re.compile(r"drop|lost|overflow", re.I)
NAMED = re.compile(
    r"interval.*(range|maximum|exceed|too (large|long)|32)|(range|maximum|exceed|too (large|long)).*interval", re.I
)


def host_trap_range(avail: str, gpu: str) -> tuple[float, float] | None:
    """(min, max) host-trap time interval in us from `rocprofv3-avail info --pc-sampling` for GPU `gpu` (else any)."""
    mn: dict[str, float] = {}
    mx: dict[str, float] = {}
    g = m = u = ""
    for line in (avail or "").splitlines():
        f = line.split()
        if not f:
            continue
        if line.startswith("GPU"):
            g = f[-1]
        if "Method" in line:
            m = f[-1]
        if "Unit" in line:
            u = f[-1]
        if m == "host_trap" and u == "time":
            try:
                if "Min_Interval" in line:
                    mn[g] = float(f[-1])
                elif "Max_Interval" in line:
                    mx[g] = float(f[-1])
            except ValueError:
                continue
    k = gpu if gpu in mn else next(iter(mn), None)
    return (mn[k], mx.get(k, mn[k])) if k is not None else None


def intervals(lo: float, hi: float) -> tuple[int, int]:
    s = lo if lo > 100 else 100
    if s > hi:
        s = lo
    long_ = s * 10
    if long_ > hi:
        long_ = hi
    return int(s), int(long_)


def judge_rates(ivs: list[int], samples: dict, rate: dict, lost: int) -> tuple[str, str]:
    """(PASS or FAIL, note) of the delivery check."""
    short = ivs[0]
    if len(ivs) == 1:
        if samples.get(short, 0) > 0:
            return PASS, "single_supported_interval"
        if lost > 0:
            return PASS, "loss_reported"
        return FAIL, "no_samples_at_the_only_supported_interval_without_a_report"
    long_ = ivs[1]
    a, b, r = rate.get(short, 0), rate.get(long_, 0), long_ // short
    if b > 0 and a >= r / 2 * b:
        return PASS, ""
    if lost > 0:
        return PASS, "loss_reported"
    return FAIL, "fewer_samples_than_the_interval_implies_without_a_report"


def judge_huge(name: str, iv: int, started: bool, samples: int, named: int) -> str:
    """'' or the truncation item of one huge-interval run."""
    if started and samples > 10:
        return f"interval_{name}us_sampled_like_a_short_interval"
    if not started and named == 0 and iv == 4294967296:
        return f"interval_{name}us_offered_by_rocprofv3-avail_refused_with_a_generic_message"
    return ""


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's steps in order
    hw = ctx.hw()
    if hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports("pcs_host_trap", hw):
        return Verdict(UNSUPPORTED, reason=f"host-trap PC sampling not supported on {hw.get('gfx')}")
    avail = ctx.facts().get("rocprofv3_avail") or ""
    if not avail:
        return Verdict(INFRA_ERROR, reason="rocprofv3-avail not found")
    exe = ctx.binaries["opt_app"]
    info = ctx.run([avail, "info", "--pc-sampling"], cwd=ctx.work, timeout=120, no_core=False, label="avail")
    gpu = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    rng = host_trap_range(info.output, gpu)
    if not rng:
        return Verdict(UNSUPPORTED, reason="no host_trap time configuration in rocprofv3-avail")
    lo, hi = rng
    short, long_ = intervals(lo, hi)
    ivs = [short] if long_ == short else [short, long_]

    def pcs_run(name: str, iv: int, timeout: float):
        d = ctx.path(name)
        rr = ctx.run(
            [
                ctx.rocprofv3,
                *PCS,
                "--pc-sampling-interval",
                str(iv),
                "-f",
                "csv",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "long",
            ],
            cwd=ctx.work,
            timeout=timeout,
            label=name,
        )
        return d, rr

    samples, wall, rate, rcs, outs = {}, {}, {}, {}, []
    for iv in ivs:
        d, rr = pcs_run(f"i{iv}", iv, 600)
        rcs[iv] = rr.rc
        v = opt_app_ok(ctx, rr.output, f"i{iv}", ["long"])
        if v:
            return v
        wall[iv], samples[iv] = rr.duration, int(records(ctx, d).get("csv", {}).get("pc_sample", 0))
        rate[iv] = round(samples[iv] / wall[iv]) if wall[iv] else 0
        outs.append(rr.output)
        ctx.log(f"interval_us={iv} rc={rr.rc} samples={samples[iv]} wall_s={wall[iv]} samples_per_s={rate[iv]}")
        ctx.rm(d)
    lost = sum(1 for o in outs for line in (o or "").splitlines() if LOSS.search(line))
    ev = {"supported_us": f"{lo:g}..{hi:g}", "loss_messages": lost}
    for iv in ivs:
        ev[f"samples_per_s_{iv}us"], ev[f"rc_{iv}us"] = rate[iv], rcs[iv]
    for iv in ivs:
        if rcs[iv] != 0:
            return Verdict.from_findings(
                [Finding(f"i{iv}", "supported_interval_refused", f"rc {rcs[iv]}")], evidence=ev
            )
    findings = []
    if hi >= 5000000:
        d, rr = pcs_run("stop5s", 5000000, 120)
        v = opt_app_ok(ctx, rr.output, "stop5s", ["long"])
        if v:
            return v
        late = round(rr.duration - wall[short], 1)
        ctx.log(f"stop latency: wall_s={rr.duration} at 5 s interval, {wall[short]} at {short} us, late_s={late}")
        ev["exit_late_s_at_5s_interval"] = late
        if late > 2:
            findings.append(Finding("stop5s", "process_exit_waits_for_the_sampling_interval", f"{late} s late", KNOWN))
        ctx.rm(d)
    driver = ctx.staged_path(DRIVERS, "pcs_kill_driver.py")
    if hi >= 10000000:
        others, state = wait_idle(ctx, 15)
        ev["idle_check_kill"] = state
        if not others:
            d = ctx.path("kill10s")
            _, r = ctx.node.python_script(
                driver,
                ["kill", "--rocprofv3", ctx.rocprofv3, "--app", exe, "--dir", d],
                timeout=1500,
                label="kill10s",
                cwd=ctx.work,
            )
            for k in ("start_before", "start_after"):
                v = opt_app_ok(ctx, r.get(f"{k}_out", ""), k)
                if v:
                    return v
            wait_idle(ctx, 30)
            stall = round(float(r["start_after_s"]) - float(r["start_before_s"]), 1)
            ctx.log(
                f"new GPU process after SIGKILL of a 10 s-interval session: start_s={r['start_after_s']} "
                f"(before: {r['start_before_s']}), stall_s={stall}"
            )
            ev["new_process_stall_s_after_kill"] = stall
            if stall > 2:
                findings.append(
                    Finding("kill10s", "new_gpu_processes_stall_after_kill_during_a_long_interval", f"{stall} s", KNOWN)
                )
            ctx.rm(d)
        else:
            ev["kill_check"] = f"skipped(other_gpu_processes={others})"
    if os.environ.get(HUGE_ENV, "1") == "1" and hi >= 4294968296:
        others, state = wait_idle(ctx, 30)
        if others:
            ev["huge_interval_check"] = f"skipped(other_gpu_processes={others})"
        else:
            for name, iv in HUGE:
                d = ctx.path(f"iv_{name}")
                _, r = ctx.node.python_script(
                    driver,
                    ["huge", "--rocprofv3", ctx.rocprofv3, "--app", exe, "--dir", d, "--interval", str(iv)],
                    timeout=600,
                    label=f"iv_{name}",
                    cwd=ctx.work,
                )
                if r.get("stuck"):
                    findings.append(
                        Finding(
                            f"iv_{name}",
                            "process_unkillable_at_a_huge_interval",
                            f"pid {r.get('pid')} state {r.get('state')} {r.get('stack', '')}",
                            KNOWN,
                        )
                    )
                    break
                s = int(records(ctx, d).get("csv", {}).get("pc_sample", 0))
                log = r.get("log", "")
                started = bool(re.search(r"^EXPECT", log, re.M))
                named = sum(1 for line in log.splitlines() if NAMED.search(line))
                ctx.log(
                    f"interval_us={iv} rc={r.get('rc')} workload_started={int(started)} samples={s} "
                    f"wall_s={r.get('wall_s')} refusal_names_the_interval={named}"
                )
                ev[f"samples_{name}us"], ev[f"rc_{name}us"] = s, r.get("rc")
                t = judge_huge(name, iv, started, s, named)
                if t:
                    findings.append(Finding(f"iv_{name}", "interval_truncated_to_32_bits", t, KNOWN))
                ctx.rm(d)
            left, _ = wait_idle(ctx, 15)
            if left:
                ev["gpu_processes_after_huge_intervals"] = left
    if findings:
        return Verdict.from_findings(findings, evidence=ev)
    status, note = judge_rates(ivs, samples, rate, lost)
    if note:
        ev["note"] = note
    if status == PASS:
        return Verdict.from_findings([], evidence=ev)
    return Verdict.from_findings([Finding("", "delivery", note)], evidence=ev)
