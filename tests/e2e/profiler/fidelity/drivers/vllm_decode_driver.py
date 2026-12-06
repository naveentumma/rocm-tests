# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM server steps of the graph-decode case. Run with the interpreter that has vLLM; each subcommand prints one
PROFILER_NODE_RESULT JSON line.

  vllm_decode_driver.py cached --model M [--hub DIR]
      Whether the model resolves offline (in DIR, then used as HF_HUB_CACHE, else the default cache).
  vllm_decode_driver.py pick-tp --model M --max N --ngpu G --mem-gb X [--util U] [--forced TP] [--hub DIR]
      Tensor-parallel size: TP if forced, else the largest power of two up to N and G that divides the attention heads
      (and the KV heads, or is a multiple of them); the weights * 1.3 must fit TP * X * U.
  vllm_decode_driver.py serve --tag T --port P --out D --model M --rounds R1[,R2] [--prefix JSON] [--hub DIR]
                              [--wait-s S] -- <vllm serve args>
      Starts `[prefix] vllm serve <args> --port P` in its own session with every GPU visible (TMPDIR through a short
      link into D/tmp: vLLM's IPC socket paths are limited), waits for /health, runs each round (a warm-up, then batch
      sizes 64 and 256 x output lengths 64 and 192 with 128 input tokens, requests starting together), and stops the
      server (SIGINT to its group, SIGKILL of its session after 300 s). Result: up, rounds {R: [[B, N, LOAD line]]},
      graph_capture_logs, server log tail.
  vllm_decode_driver.py analyze --out D --tp TP --mode K --prefix PX --rounds-file F
      Workers with kernels in the profiled rounds, kernels per decode step per worker and batch size (the kernels of the
      192-token round minus the 64-token round over the 128 extra steps, counted in each round's CLOCK_BOOTTIME window),
      the largest deviation from the median worker, and inter-token latency against the two unprofiled rounds.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import csv
import glob
import json
import os
from pathlib import Path
import re
import signal
import statistics as st
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
MARKER = "PROFILER_NODE_RESULT "
SHAPES = [(64, 64), (64, 192), (256, 64), (256, 192)]


def emit(res: dict) -> None:
    print(MARKER + json.dumps(res), flush=True)


def _snapshot(model: str, hub: str | None) -> str:
    from huggingface_hub import snapshot_download

    if hub:
        os.environ["HF_HUB_CACHE"] = hub
    os.environ["HF_HUB_OFFLINE"] = "1"
    return snapshot_download(model, local_files_only=True)  # nosec B615 - offline lookup of a cached model


def cmd_cached(a) -> dict:
    for hub in ([a.hub] if a.hub else []) + [None]:
        try:
            _snapshot(a.model, hub)
            return {"cached": True, "hub": hub or ""}
        except Exception as e:
            err = str(e)[-200:]
            os.environ.pop("HF_HUB_CACHE", None)
    return {"cached": False, "error": err}


def cmd_pick_tp(a) -> dict:
    d = _snapshot(a.model, a.hub)
    cfg = json.loads(Path(d, "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    heads = cfg.get("num_attention_heads", 1)
    kv = cfg.get("num_key_value_heads", heads)
    gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) / 2**30

    def ok(tp: int) -> bool:
        return heads % tp == 0 and (kv % tp == 0 or tp % kv == 0)

    if a.forced:
        tp = int(a.forced)
        if tp > a.ngpu:
            return {"tp": None, "why": f"needs_{tp}_gpus"}
    else:
        tp = 1
        while tp * 2 <= min(a.max, a.ngpu) and ok(tp * 2):
            tp *= 2
    if gb * 1.3 > tp * a.mem_gb * a.util:
        return {"tp": None, "why": f"model_{gb:.0f}GB_does_not_fit_tp{tp}"}
    return {"tp": tp, "info": f"model_gb={gb:.1f}"}


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:  # nosec B310 - local server
            return r.status == 200
    except OSError:
        return False


def load(a, b: int, n: int) -> str:
    cmd = [sys.executable, str(HERE / "vllm_stream_load.py"), a.model, str(a.port), str(b), str(b), "128", str(n)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return next((x for x in (r.stdout + r.stderr).splitlines() if x.startswith("LOAD")), "")


def session_alive(sid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                f = (d / "stat").read_text().rsplit(")", 1)[1].split()
                if int(f[3]) == sid and f[0] != "Z":
                    out.append(int(d.name))
            except (OSError, IndexError, ValueError):
                continue
    return out


def stop(p: subprocess.Popen, log) -> float:
    t0 = time.monotonic()
    with contextlib.suppress(OSError):
        os.killpg(p.pid, signal.SIGINT)
    for _ in range(300):
        if not session_alive(p.pid):
            break
        time.sleep(1)
    for pid in session_alive(p.pid):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=60)
    for _ in range(30):
        if not session_alive(p.pid):
            break
        time.sleep(1)
    log.close()
    return round(time.monotonic() - t0, 1)


def cmd_serve(a) -> dict:
    out = Path(a.out)
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    link = Path(f"/tmp/rtp_vllm_{os.getpid()}")  # nosec B108 - short socket directory link, removed below
    link.unlink(missing_ok=True)
    link.symlink_to(out / "tmp")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    }
    env.update(HF_HUB_OFFLINE="1", TMPDIR=str(link))
    if a.hub:
        env["HF_HUB_CACHE"] = a.hub
    vllm = str(Path(sys.executable).with_name("vllm"))
    vllm = vllm if os.access(vllm, os.X_OK) else "vllm"
    serve = a.serve[1:] if a.serve and a.serve[0] == "--" else a.serve
    cmd = [*json.loads(a.prefix or "[]"), vllm, "serve", *serve, "--port", str(a.port)]
    slog = out / f"{a.tag}_server.log"
    fh = open(slog, "w")  # noqa: SIM115 - closed in stop()
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0, up = time.monotonic(), False
    while time.monotonic() - t0 < a.wait_s:
        if healthy(a.port):
            up = True
            break
        if p.poll() is not None:
            break
        time.sleep(10)
    rounds: dict = {}
    if up:
        for r in a.rounds.split(","):
            load(a, 32, 32)
            rounds[r] = [[b, n, load(a, b, n)] for b, n in SHAPES]
    stop_s = stop(p, fh)
    link.unlink(missing_ok=True)
    text = slog.read_text(errors="replace")
    return {
        "up": up,
        "up_s": round(time.monotonic() - t0, 1),
        "stop_s": stop_s,
        "rounds": rounds,
        "graph_capture_logs": len(re.findall(r"graph capturing finished", text, re.I)),
        "server_log_tail": text[-3000:],
    }


def _kv(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([-\d.na]+)", line or ""))


def cmd_analyze(a) -> dict:
    rounds = json.loads(Path(a.rounds_file).read_text())

    def rmap(name: str) -> dict:
        return {(int(b), int(n)): _kv(line) for b, n, line in rounds[name]}

    none, none2, kern = rmap("none"), rmap("none2"), rmap(a.mode)
    starts: dict[str, list[int]] = {}
    for f in glob.glob(f"{a.out}/kt_{a.mode}/**/*kernel_trace.csv", recursive=True):
        with open(f, newline="", errors="replace") as fh:
            s = sorted(int(r["Start_Timestamp"]) for r in csv.DictReader(fh) if r.get("Start_Timestamp", "").isdigit())
        if s:
            starts[f.split(f"/kt_{a.mode}/")[1].split("/")[0]] = s

    def count(s: list[int], lo: int, hi: int) -> int:
        return bisect.bisect_right(s, hi) - bisect.bisect_left(s, lo)

    px = a.prefix
    lo, hi = int(kern[(64, 64)]["boot_start_ns"]), int(kern[(256, 192)]["boot_end_ns"])
    workers = [pid for pid, s in starts.items() if count(s, lo, hi) > 0]
    res: dict = {f"{px}workers_with_kernels": len(workers)}
    worst = 0.0
    for b in (64, 256):
        per = []
        for pid in workers:
            k = [
                count(starts[pid], int(kern[(b, n)]["boot_start_ns"]), int(kern[(b, n)]["boot_end_ns"]))
                for n in (64, 192)
            ]
            per.append((k[1] - k[0]) / 128)
        med = st.median(per) if per else 0
        dev = max((abs(p - med) / med for p in per), default=1.0) if med else 1.0
        worst = max(worst, dev)
        itl_n = st.median([float(none[(b, 192)]["itl_p50_ms"]), float(none2[(b, 192)]["itl_p50_ms"])])
        itl_k = float(kern[(b, 192)]["itl_p50_ms"])
        sp = 100 * abs(float(none[(b, 192)]["itl_p50_ms"]) - float(none2[(b, 192)]["itl_p50_ms"])) / itl_n
        res.update(
            {
                f"{px}B{b}_kernels_per_step": round(med, 1),
                f"{px}B{b}_worker_dev_pct": round(100 * dev, 2),
                f"B{b}_itl_none_ms": round(itl_n, 2),
                f"{px}B{b}_itl_kernel_ms": round(itl_k, 2),
                f"{px}B{b}_itl_overhead_pct": round(100 * (itl_k / itl_n - 1), 2),
                f"B{b}_spread_pct": round(sp, 2),
                f"{px}B{b}_cost_us_per_kernel": round(1e3 * (itl_k - itl_n) / med, 2) if med else -1,
            }
        )
    res[f"{px}worst_worker_dev_pct"] = round(100 * worst, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("cached")
    s.add_argument("--model", required=True)
    s.add_argument("--hub")
    s = sub.add_parser("pick-tp")
    s.add_argument("--model", required=True)
    s.add_argument("--max", type=int, required=True)
    s.add_argument("--ngpu", type=int, required=True)
    s.add_argument("--mem-gb", type=float, required=True)
    s.add_argument("--util", type=float, default=0.85)
    s.add_argument("--forced", default="")
    s.add_argument("--hub")
    s = sub.add_parser("serve")
    s.add_argument("--tag", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--rounds", required=True)
    s.add_argument("--prefix", default="[]")
    s.add_argument("--hub")
    s.add_argument("--wait-s", type=float, default=1800)
    s.add_argument("serve", nargs=argparse.REMAINDER)
    s = sub.add_parser("analyze")
    s.add_argument("--out", required=True)
    s.add_argument("--tp", type=int, required=True)
    s.add_argument("--mode", required=True)
    s.add_argument("--prefix", default="")
    s.add_argument("--rounds-file", required=True)
    a = ap.parse_args()
    steps = {"cached": cmd_cached, "pick-tp": cmd_pick_tp, "serve": cmd_serve, "analyze": cmd_analyze}
    emit(steps[a.step](a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
