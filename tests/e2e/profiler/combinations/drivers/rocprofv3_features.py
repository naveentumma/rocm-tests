# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 options and features, their constraints, and the combinations that cover them.

Source of truth for the feature-combination cases (the rocprofv3 options of the ROCm release under test); node-side
and controller-side code both import it, so it uses the standard library only.
``tests/e2e/profiler/combinations/_plan.py`` checks the combinations against the constraints.

F: one entry per command-line option (every entry of ``rocprofv3 --help``, plus the hidden --benchmark-mode).
  group     what the option belongs to (GROUPS)
  needs     workload properties the option needs to produce checkable data (WORKLOADS)
  requires  options that must be in the same run (any one of a tuple)
  values    value variants worth covering (one per run)
CONSTRAINTS: pairs or sets that must not share a run, with the kind:
  refused   rocprofv3 refuses with a message (source line in rocprofv3 or the tool library)
  broken    accepted but failed in the past: kept out of the maximal combinations, tested on its own
  risky     can hang or reset the GPU: own combination, on a node with nothing else on it
INTERACTIONS: compatible options that change each other's results; a combination with both checks the effect.
COMBOS: the planned runs. Each combo names a workload and its options (with values); ``standalone`` combos test a
refusal, a known break or a risky feature on its own.
"""

from __future__ import annotations

GROUPS = {
    "info": "Information commands (exit without profiling)",
    "io": "Input and output",
    "trace": "Tracing domains",
    "trace_lib": "Tracing of optional libraries (need a workload that uses them)",
    "counters": "Per-dispatch counters",
    "replay": "Kernel replay",
    "spm": "Streaming performance monitor (SPM)",
    "pcs": "PC sampling",
    "att": "Thread trace (ATT)",
    "summary": "Statistics and summaries",
    "naming": "Kernel naming",
    "filter": "Kernel filters",
    "window": "Collection windows",
    "mpi": "MPI ranks",
    "perfetto": "Perfetto output",
    "attach": "Attach to a running process",
    "advanced": "Process and tool behaviour",
}

# workloads: what each provides (the program that runs it)
WORKLOADS = {
    "feat_app": {
        "desc": "feat_app: kernels, copies, allocations, scratch, HIP graph, events, managed memory, 7 ROCTx ranges "
        "(one GPU)",
        "has": {
            "kernels",
            "copies",
            "allocs",
            "scratch",
            "graph",
            "events",
            "markers",
            "managed",
            "hip",
            "hsa",
            "one_gpu",
        },
    },
    "combo_mgpu": {
        "desc": "combo_mgpu: same 18 dispatches on every visible GPU, copies, ROCTx ranges, roctxProfilerResume/Pause",
        "has": {"kernels", "copies", "markers", "regions", "hip", "hsa", "multi_gpu", "one_gpu"},
    },
    "feat_app_xnack": {
        "desc": "feat_app with HSA_XNACK=1 (page migration and faults on managed memory)",
        "has": {"kernels", "copies", "managed", "page_faults", "hip", "hsa", "markers", "one_gpu"},
    },
    "attach_target": {
        "desc": "attach_target started with ROCP_TOOL_ATTACH=1, profiled with --pid",
        "has": {"kernels", "hip", "hsa", "attach", "one_gpu"},
    },
    "mpi_app": {
        "desc": "feat_app on 2 OpenMPI ranks; custom rank variables set in reverse rank order",
        "has": {"kernels", "hip", "hsa", "mpi", "one_gpu"},
    },
    "omp_app": {"desc": "omp_app, OpenMP offload (amdclang), 10 target regions", "has": {"kernels", "ompt", "one_gpu"}},
    "rccl_app": {
        "desc": "rccl_allreduce: one process, 2 GPUs, 20 grouped all-reduce rounds, self-checking",
        "has": {"kernels", "rccl", "hip", "hsa", "multi_gpu"},
    },
    "kokkos_app": {
        "desc": "LAMMPS Kokkos HIP build (ROCM_TEST_PROFILER_LAMMPS), Lennard-Jones melt, 200 steps",
        "has": {"kernels", "kokkos", "markers", "one_gpu"},
    },
    "rocshmem_app": {
        "desc": "rocSHMEM host-stream demo from the SDK tests, 2 MPI ranks",
        "has": {"kernels", "rocshmem", "mpi"},
    },
    "torch_app": {
        "desc": "torch_steps.py: 10 training-like steps in NVTX ranges step_<i> (needs PyTorch)",
        "has": {"kernels", "markers", "hip", "one_gpu"},
    },
    "rocdecode_app": {
        "desc": "ROCm samples videodecoderaw (H.264 sample video) and jpegdecode (sample images), one run each",
        "has": {"rocdecode", "rocjpeg", "kernels"},
    },
    "hipfile_app": {
        "desc": "hipfile_roundtrip: GPU buffer to file and back, 8 rounds, verified on the GPU",
        "has": {"hipfile", "kernels"},
    },
    "none": {"desc": "no application", "has": set()},
}

F: dict[str, dict] = {}


def feat(fid, opt, group, needs=(), requires=(), values=(), note="", helper=False):
    F[fid] = {
        "opt": opt,
        "group": group,
        "needs": set(needs),
        "requires": list(requires),
        "values": list(values),
        "note": note,
        "helper": helper,
    }


# info commands
feat("help", "-h/--help", "info")
feat("version", "-v/--version", "info")
feat("list_avail", "-L/--list-avail", "info", note="counters, PC sampling and SPM configurations per GPU")
feat("doctor", "--doctor", "info")
# input and output
feat(
    "input",
    "-i/--input",
    "io",
    values=["json", "yaml", "txt counters"],
    note="run configuration file; pmc_groups only from here",
)
feat("output_file", "-o/--output-file", "io", values=["name", "%pid%/%rank% keys"])
feat("output_dir", "-d/--output-directory", "io", values=["path", "%hostname%/%pid% keys"])
feat(
    "format",
    "-f/--output-format",
    "io",
    values=["csv", "json", "pftrace", "otf2", "rocpd", "all five", "csv rocpd", "pftrace otf2"],
    note="domains per format differ: no KFD records in CSV, no SPM data in CSV; OMPT only in rocpd (documented)",
)
feat("output_config", "--output-config", "io")
feat("log_level", "--log-level", "io", values=["fatal", "error", "warning", "info", "trace", "env", "config"])
feat("extra_counters", "-E/--extra-counters", "io", requires=[("pmc",)], note="YAML with derived counter definitions")
# tracing
for _fid, _opt, _needs in [
    ("runtime_trace", "-r/--runtime-trace", ["kernels"]),
    ("sys_trace", "-s/--sys-trace", ["kernels"]),
    ("hip_trace", "--hip-trace", ["hip"]),
    ("marker_trace", "--marker-trace", ["markers"]),
    ("kernel_trace", "--kernel-trace", ["kernels"]),
    ("hip_graph_trace", "--hip-graph-trace", ["graph"]),
    ("hip_event_trace", "--hip-event-trace", ["events"]),
    ("memory_copy_trace", "--memory-copy-trace", ["copies"]),
    ("memory_allocation_trace", "--memory-allocation-trace", ["allocs"]),
    ("kfd_trace", "--kfd-trace", ["managed"]),
    ("scratch_memory_trace", "--scratch-memory-trace", ["scratch"]),
    ("hsa_trace", "--hsa-trace", ["hsa"]),
    ("hip_runtime_trace", "--hip-runtime-trace", ["hip"]),
    ("hip_compiler_trace", "--hip-compiler-trace", ["hip"]),
    ("hsa_core_trace", "--hsa-core-trace", ["hsa"]),
    ("hsa_amd_trace", "--hsa-amd-trace", ["hsa"]),
    ("hsa_image_trace", "--hsa-image-trace", ["hsa"]),
    ("hsa_finalizer_trace", "--hsa-finalizer-trace", ["hsa"]),
    ("kfd_page_migration_trace", "--kfd-page-migration-trace", ["page_faults"]),
    ("kfd_page_mapping_trace", "--kfd-page-mapping-trace", ["page_faults"]),
    ("kfd_queue_trace", "--kfd-queue-trace", ["kernels"]),
    ("kfd_dropped_events_trace", "--kfd-dropped-events-trace", ["kernels"]),
]:
    feat(_fid, _opt, "trace", _needs)
feat("rccl_trace", "--rccl-trace", "trace_lib", ["rccl"])
feat(
    "ompt_trace",
    "--ompt-trace",
    "trace_lib",
    ["ompt"],
    values=["all", "parallel task target"],
    note="records only in rocpd, as documented; no run-time warning for the other formats",
)
feat("kokkos_trace", "--kokkos-trace", "trace_lib", ["kokkos"], note="implies --marker-trace and --kernel-rename")
feat("rocdecode_trace", "--rocdecode-trace", "trace_lib", ["rocdecode"])
feat("rocjpeg_trace", "--rocjpeg-trace", "trace_lib", ["rocjpeg"], note="no rocJPEG records in rocpd")
feat("rocshmem_trace", "--rocshmem-trace", "trace_lib", ["rocshmem"])
feat("hipfile_trace", "--hipfile-trace", "trace_lib", ["hipfile"])
# counters, replay, SPM, PC sampling
feat(
    "pmc",
    "--pmc",
    "counters",
    ["kernels"],
    values=["single pass", "multi-pass", "memory", "too large"],
    note="single pass: SQ_WAVES GRBM_GUI_ACTIVE; multi-pass: two --pmc groups; memory: SQ_WAVES FETCH_SIZE and "
    "WRITE_SIZE (FETCH_SIZE and WRITE_SIZE do not fit one pass on gfx942); too large: FETCH_SIZE WRITE_SIZE in one "
    "group fails the job (documented one-pass limit)",
)
feat(
    "replay_mode",
    "--replay-mode",
    "replay",
    requires=[("pmc",), ("kernel_replay_beta",)],
    values=["kernel", "application"],
)
feat("kernel_replay_beta", "--kernel-replay-beta-enabled", "replay", requires=[("replay_mode",)])
feat("spm_beta", "--spm-beta-enabled", "spm", requires=[("spm",)])
feat(
    "spm",
    "--spm",
    "spm",
    ["kernels"],
    requires=[("spm_beta",), ("spm_interval",), ("spm_interval_unit",)],
    values=["one counter", "two counters"],
    note="without an interval or a unit the application aborts",
)
feat("spm_interval", "--spm-sample-interval", "spm", requires=[("spm",)])
feat(
    "spm_interval_unit",
    "--spm-sample-interval-unit",
    "spm",
    requires=[("spm_interval",)],
    values=["sclk_cycles", "refclk_cycles"],
    note="refclk_cycles works only on gfx1200, gfx1201 and gfx1250; elsewhere, like an interval outside the advertised "
    "32-65,504 sclk cycles on gfx942 and gfx950, the application aborts with 'Invalid input parameter'",
)
feat("pcs_beta", "--pc-sampling-beta-enabled", "pcs", requires=[("pcs_unit",), ("pcs_method",), ("pcs_interval",)])
feat(
    "pcs_unit",
    "--pc-sampling-unit",
    "pcs",
    ["kernels"],
    requires=[("pcs_beta",)],
    values=["time", "cycles", "instructions"],
)
feat(
    "pcs_method",
    "--pc-sampling-method",
    "pcs",
    ["kernels"],
    requires=[("pcs_beta",)],
    values=["host_trap", "stochastic"],
)
feat("pcs_interval", "--pc-sampling-interval", "pcs", requires=[("pcs_beta",)], values=["100 us", "1 ms", "10 ms"])
# thread trace
feat("att", "--att/--advanced-thread-trace", "att", ["kernels"])
for _fid, _opt, _vals in [
    ("att_no_intercept", "--att-no-intercept", []),
    ("att_library_path", "--att-library-path", []),
    ("att_target_cu", "--att-target-cu", ["0", "1"]),
    ("att_simd_select", "--att-simd-select", ["0x1", "0xF"]),
    ("att_buffer_size", "--att-buffer-size", ["16 MB", "default 384 MB"]),
    ("att_resource_mode", "--att-resource-mode", ["default", "hsa", "code-object"]),
    ("att_se_mask", "--att-shader-engine-mask", ["0x1", "0x11111111", "0xFFFFFFFF"]),
    ("att_gpu_index", "--att-gpu-index", ["one GPU", "three GPUs"]),
    ("att_perfcounters", "--att-perfcounters", ["SQ_WAVES"]),
    ("att_perfcounter_ctrl", "--att-perfcounter-ctrl", ["4"]),
    ("att_perfcounter_target_only", "--att-perfcounter-target-only", []),
    ("att_activity", "--att-activity", ["8"]),
    ("att_serialize_all", "--att-serialize-all", []),
    ("att_no_detail", "--att-no-detail", []),
]:
    feat(_fid, _opt, "att", requires=[("att",)], values=_vals)
F["att_perfcounters"]["requires"].append(("att_perfcounter_ctrl",))
F["att_perfcounter_ctrl"]["requires"].append(("att_perfcounters",))
F["att_perfcounter_target_only"]["requires"].append(("att_perfcounters", "att_activity"))
feat(
    "att_consecutive",
    "--att-consecutive-kernels",
    "att",
    ["kernels"],
    requires=[("att",)],
    values=["1", "3"],
    note="can reset every GPU of the node; batches can overfill",
)
# options that only configure another option: not counted separately in pair coverage
for _h in (
    "kernel_replay_beta",
    "spm_beta",
    "spm_interval",
    "spm_interval_unit",
    "pcs_unit",
    "pcs_method",
    "pcs_interval",
    "att_perfcounter_ctrl",
    "att_library_path",
):
    F[_h]["helper"] = True
# summaries
TRACING = (
    "runtime_trace",
    "sys_trace",
    "hip_trace",
    "marker_trace",
    "kernel_trace",
    "memory_copy_trace",
    "hsa_trace",
    "hip_runtime_trace",
    "kfd_trace",
    "memory_allocation_trace",
    "scratch_memory_trace",
)
feat("stats", "--stats", "summary", requires=[TRACING])
feat("summary", "-S/--summary", "summary", requires=[TRACING])
feat("summary_per_domain", "-D/--summary-per-domain", "summary", requires=[TRACING])
feat("summary_groups", "--summary-groups", "summary", requires=[TRACING], values=["KERNEL_DISPATCH|MEMORY_COPY"])
feat(
    "summary_output_file",
    "--summary-output-file",
    "summary",
    requires=[("summary", "summary_per_domain", "summary_groups")],
    values=["file", "stdout", "stderr"],
    note="X.txt is written as X.txt.txt",
    helper=True,
)
feat(
    "summary_units",
    "-u/--summary-units",
    "summary",
    requires=[("summary", "summary_per_domain", "summary_groups")],
    values=["sec", "msec", "usec", "nsec"],
    helper=True,
)
# naming and filters
feat("mangled", "-M/--mangled-kernels", "naming")
feat("truncate", "-T/--truncate-kernels", "naming")
feat("kernel_rename", "--kernel-rename", "naming", ["markers"])
feat(
    "include_regex",
    "--kernel-include-regex",
    "filter",
    requires=[("pmc", "att")],
    note="filters counters and thread trace only",
)
feat("exclude_regex", "--kernel-exclude-regex", "filter", requires=[("pmc", "att")])
feat(
    "iteration_range", "--kernel-iteration-range", "filter", requires=[("pmc", "att")], values=["[2-4]", "[1-2],[4-5]"]
)
# windows
feat("collection_period", "-P/--collection-period", "window", values=["0:500:0 msec", "repeat 3"])
feat("collection_period_unit", "--collection-period-unit", "window", requires=[("collection_period",)], helper=True)
feat("selected_regions", "--selected-regions", "window", ["regions"])
feat(
    "selected_regions_ref_count",
    "--selected-regions-ref-count",
    "window",
    ["regions"],
    requires=[("selected_regions",)],
)
# MPI
feat("profile_mpi_ranks", "--profile-mpi-ranks", "mpi", ["mpi"], values=["0", "0-1"])
feat("mpi_rank_var", "--mpi-world-rank-variable", "mpi", ["mpi"], requires=[("mpi_size_var",)])
feat("mpi_size_var", "--mpi-world-size-variable", "mpi", ["mpi"], requires=[("mpi_rank_var",)])
# perfetto
feat(
    "perfetto_backend",
    "--perfetto-backend",
    "perfetto",
    requires=[("format",)],
    values=["inprocess", "system"],
    note="system without the Perfetto daemons writes an empty trace",
)
feat(
    "perfetto_buffer_size",
    "--perfetto-buffer-size",
    "perfetto",
    requires=[("format",)],
    values=["2 MB", "default 1 GB"],
)
feat(
    "perfetto_fill_policy",
    "--perfetto-buffer-fill-policy",
    "perfetto",
    requires=[("format",)],
    values=["discard", "ring_buffer"],
    note="not forwarded to the tool",
)
feat("perfetto_shmem_hint", "--perfetto-shmem-size-hint", "perfetto", requires=[("format",)], values=["4 KB", "64 KB"])
# display and advanced
feat("group_by_queue", "--group-by-queue", "advanced")
feat("preload", "--preload", "advanced")
feat("rocm_root", "--rocm-root", "advanced")
feat("sdk_soversion", "--sdk-soversion", "advanced", note="bogus values are ignored without a message")
feat("sdk_version", "--sdk-version", "advanced", note="bogus values are ignored without a message")
feat("agent_index", "-A/--agent-index", "advanced", values=["absolute", "relative", "type-relative"])
feat("disable_signal_handlers", "--disable-signal-handlers", "advanced")
feat("process_sync", "--process-sync", "advanced")
feat("minimum_output_data", "--minimum-output-data", "advanced")
feat("benchmark_mode", "--benchmark-mode (hidden)", "advanced", values=["execution-profile", "disabled-sdk-contexts"])
# attach
feat("attach", "-p/--pid/--attach", "attach", ["attach"])
feat("attach_duration", "--attach-duration-msec", "attach", ["attach"], requires=[("attach",)])
feat("attach_children", "--attach-children", "attach", ["attach"], requires=[("attach",)])
feat("attach_sync_output", "--attach-sync-output", "attach", ["attach"], requires=[("attach",)])

# (kind, set of features, source). A set of two or more features must not all share a run. The source of a risky
# constraint starts with its short name (up to the first ':'), which the runner reports.
CONSTRAINTS = [
    ("refused", {"spm", "pmc"}, "rocprofv3:2380 SPM cannot be enabled along with pc sampling or pmc"),
    ("refused", {"spm", "pcs_beta"}, "rocprofv3:2380"),
    ("refused", {"att_perfcounters", "pmc"}, "rocprofv3:2493 ATT perfcounters cannot be enabled with PMC"),
    ("refused", {"att_perfcounter_ctrl", "pmc"}, "rocprofv3:2502"),
    ("refused", {"att_activity", "pmc"}, "rocprofv3:2517"),
    ("refused", {"att_activity", "att_perfcounters"}, "rocprofv3:2519"),
    ("refused", {"att_activity", "att_perfcounter_ctrl"}, "rocprofv3:2519"),
    ("refused", {"selected_regions", "att_consecutive"}, "rocprofv3:2673, tool.cpp:3609"),
    ("refused", {"selected_regions", "collection_period"}, "rocprofv3:2679, tool.cpp:3935"),
    ("refused", {"replay_mode", "att"}, "rocprofv3:1466 kernel replay cannot be combined with --att"),
    ("refused", {"replay_mode", "pcs_beta"}, "rocprofv3:1469"),
    ("refused", {"replay_mode", "spm"}, "rocprofv3:1475"),
    ("refused", {"attach", "collection_period"}, "rocprofv3:2778"),
    (
        "refused",
        {"pmc", "input"},
        "rocprofv3:2251 --pmc with input-file pmc_groups (only when the file has pmc_groups)",
    ),
    ("refused", {"mangled", "truncate"}, "semantic: truncation works on demangled names"),
    (
        "broken",
        {"pmc", "kernel_trace", "collection_period"},
        "pmc_kernel_trace_period: the application aborted (stable_vector::at) on earlier builds",
    ),
    (
        "risky",
        {"att_no_intercept", "att_se_mask"},
        "att_no_intercept_all_se: --att-no-intercept with a multi-SE mask aborted (error 19) on earlier builds; later "
        "every SE buffer overflowed, the application hung at exit and the driver reset every GPU of the node",
    ),
    ("risky", {"att_consecutive"}, "att_consecutive: can reset every GPU of the node"),
    (
        "risky",
        {"pcs_beta", "pmc"},
        "pcs_with_pmc: documented unsupported (pc_sampling.h:95-96); counter collection re-enables clock gating under "
        "PC sampling, which can hang the GPU (pc_sampling/service.cpp:155-166)",
    ),
]
# combinations that are risky as a whole although they contain no risky set (short name up to the first ':'); they run
# only when the risky gate is open, like the risky stand-alone checks
RISKY_COMBOS = {
    "MX6": "att_per_dispatch_multi_gpu: per-dispatch thread trace on three GPUs with --pmc and selected regions; on "
    "MI350X a run hung after a queue-preemption timeout and the driver reset every GPU of the node",
}
INTERACTIONS = [
    (
        {"att", "pmc"},
        "with --att, --pmc collects only the first launch of each kernel unless --kernel-iteration-range is given "
        "(one first-launch filter shared with SPM)",
    ),
    (
        {"att", "spm"},
        "with --att (also armed for another GPU), SPM samples only the first launch of each kernel unless "
        "--kernel-iteration-range is given",
    ),
    ({"include_regex", "kernel_trace"}, "filters apply to counters and thread trace only; kernel trace stays complete"),
    ({"collection_period", "marker_trace"}, "roctxProfilerPause/Resume are ignored while collection periods are set"),
    ({"selected_regions", "att"}, "marker-controlled thread trace uses the device-wide trace of consecutive mode"),
    (
        {"kernel_rename", "marker_trace"},
        "kernel names become ROCTx range names in every format; rocpd convert keeps them only with --kernel-rename",
    ),
    ({"att_gpu_index", "att"}, "node-order GPU index, the same numbering as ROCR_VISIBLE_DEVICES"),
    ({"group_by_queue", "kernel_trace"}, "records show HIP streams instead of HSA queues"),
    ({"agent_index", "kernel_trace"}, "agent ids in every record follow the chosen numbering"),
    ({"minimum_output_data", "kernel_trace"}, "files below the size are not written"),
]

T_ALL = [
    "kernel_trace",
    "memory_copy_trace",
    "marker_trace",
    "hip_runtime_trace",
    "hip_compiler_trace",
    "hsa_core_trace",
    "hsa_amd_trace",
    "hsa_image_trace",
    "hsa_finalizer_trace",
    "memory_allocation_trace",
    "scratch_memory_trace",
    "hip_graph_trace",
    "hip_event_trace",
    "kfd_queue_trace",
    "kfd_dropped_events_trace",
]
SUMMARY = ["stats", "summary", "summary_per_domain", "summary_groups", "summary_output_file", "summary_units"]
COMMON = ["output_file", "output_dir", "output_config", "log_level", "process_sync", "disable_signal_handlers"]


def _none(*groups):
    return {f: None for g in groups for f in g}


# (id, workload, features {fid: value or None}, purpose, standalone)
COMBOS = [
    (
        "MX1",
        "feat_app",
        {
            **_none(T_ALL, SUMMARY, COMMON),
            "pmc": "single pass",
            "extra_counters": None,
            "att": None,
            "att_target_cu": "0",
            "att_simd_select": "0xF",
            "att_se_mask": "0xFFFFFFFF",
            "att_buffer_size": "default 384 MB",
            "att_resource_mode": "code-object",
            "att_serialize_all": None,
            "att_library_path": None,
            "include_regex": None,
            "exclude_regex": None,
            "iteration_range": "[2-4]",
            "kernel_rename": None,
            "format": "all five",
            "perfetto_backend": "inprocess",
            "perfetto_buffer_size": "default 1 GB",
            "perfetto_shmem_hint": "64 KB",
            "group_by_queue": None,
            "agent_index": "type-relative",
            "preload": None,
            "rocm_root": None,
        },
        "every tracing domain of feat_app + counters + thread trace with its selection options + filters + summaries + "
        "all formats",
        False,
    ),
    (
        "MX2",
        "feat_app",
        {
            **_none(T_ALL, COMMON),
            "sys_trace": None,
            "pcs_beta": None,
            "pcs_unit": "time",
            "pcs_method": "host_trap",
            "pcs_interval": "1 ms",
            "att": None,
            "att_perfcounters": "SQ_WAVES",
            "att_perfcounter_ctrl": "4",
            "att_perfcounter_target_only": None,
            "att_no_detail": None,
            "att_se_mask": "0x11111111",
            "truncate": None,
            "format": "csv",
            "minimum_output_data": None,
            "agent_index": "absolute",
        },
        "PC sampling + thread trace with perfcounters + system trace",
        False,
    ),
    (
        "MX3",
        "feat_app",
        {
            **_none(T_ALL, COMMON),
            "runtime_trace": None,
            "spm_beta": None,
            "spm": "two counters",
            "spm_interval": None,
            "spm_interval_unit": "sclk_cycles",
            "att": None,
            "att_activity": "8",
            "att_gpu_index": "one GPU",
            "mangled": None,
            "format": "rocpd",
            "agent_index": "relative",
        },
        "SPM + thread trace activity counters + runtime trace",
        False,
    ),
    (
        "MX4",
        "feat_app",
        {
            **_none(T_ALL, SUMMARY),
            "hip_trace": None,
            "hsa_trace": None,
            "pmc": "multi-pass",
            "replay_mode": "kernel",
            "kernel_replay_beta": None,
            "format": "csv",
        },
        "kernel replay with multi-pass counters + tracing",
        False,
    ),
    (
        "MX5",
        "feat_app_xnack",
        {
            "kfd_trace": None,
            "kfd_page_migration_trace": None,
            "kfd_page_mapping_trace": None,
            "memory_copy_trace": None,
            "pmc": "single pass",
            "format": "rocpd",
            "collection_period": "repeat 3",
            "collection_period_unit": None,
        },
        "KFD page faults and migration (XNACK) + counters + collection periods without kernel trace",
        False,
    ),
    (
        "MX6",
        "combo_mgpu",
        {
            "kernel_trace": None,
            "memory_copy_trace": None,
            "marker_trace": None,
            "pmc": "single pass",
            "att": None,
            "att_gpu_index": "three GPUs",
            "att_se_mask": "0x11111111",
            "selected_regions": None,
            "selected_regions_ref_count": None,
            "format": "csv",
        },
        "every GPU, shuffled ROCR_VISIBLE_DEVICES: selected regions + counters + marker-controlled thread trace",
        False,
    ),
    (
        "MX7",
        "attach_target",
        {
            "attach": None,
            "attach_duration": None,
            "attach_children": None,
            "attach_sync_output": None,
            "kernel_trace": None,
            "hip_runtime_trace": None,
            "pmc": "single pass",
            "format": "rocpd",
        },
        "attach and detach with tracing and counters",
        False,
    ),
    (
        "MX8",
        "mpi_app",
        {
            "profile_mpi_ranks": "0",
            "mpi_rank_var": None,
            "mpi_size_var": None,
            "kernel_trace": None,
            "pmc": "single pass",
            "output_file": "%pid%/%rank% keys",
            "format": "csv",
        },
        "MPI ranks: selected-rank output with custom rank variables",
        False,
    ),
    (
        "MX9",
        "omp_app",
        {"ompt_trace": "all", "kernel_trace": None, "format": "all five"},
        "OpenMP offload tracing (OMPT is documented rocpd-only: the other formats need a run-time warning)",
        False,
    ),
    (
        "MX10",
        "rccl_app",
        {"rccl_trace": None, "kernel_trace": None, "hip_runtime_trace": None, "format": "all five"},
        "RCCL tracing",
        False,
    ),
    ("MX11", "kokkos_app", {"kokkos_trace": None, "kernel_trace": None, "format": "csv"}, "Kokkos tracing", False),
    (
        "MX12",
        "rocshmem_app",
        {"rocshmem_trace": None, "kernel_trace": None, "format": "rocpd"},
        "rocSHMEM tracing",
        False,
    ),
    (
        "MX13",
        "rocdecode_app",
        {"rocdecode_trace": None, "rocjpeg_trace": None, "kernel_trace": None, "format": "all five"},
        "rocDecode (videodecoderaw, H.264 sample video) and rocJPEG (jpegdecode, sample images) tracing",
        False,
    ),
    (
        "MX14",
        "hipfile_app",
        {"hipfile_trace": None, "kernel_trace": None, "format": "all five"},
        "hipFILE round trip (GPU buffer to file and back, verified): exact API counts",
        False,
    ),
    (
        "MX15",
        "feat_app",
        {
            "kernel_trace": None,
            "memory_copy_trace": None,
            "format": "pftrace",
            "perfetto_backend": "system",
            "perfetto_buffer_size": "2 MB",
            "perfetto_fill_policy": "ring_buffer",
            "perfetto_shmem_hint": "4 KB",
            "input": "yaml",
            "sdk_version": None,
            "sdk_soversion": None,
        },
        "Perfetto options, input file, SDK version options (system backend judged only with traced running)",
        False,
    ),
    (
        "MX16",
        "feat_app_xnack",
        {
            "sys_trace": None,
            "hip_trace": None,
            "hsa_trace": None,
            "kfd_trace": None,
            "runtime_trace": None,
            "att": None,
            "att_se_mask": "0x11111111",
            "att_no_detail": None,
            "att_serialize_all": None,
            "att_buffer_size": "16 MB",
            "att_resource_mode": "hsa",
            "collection_period": "0:500:0 msec",
            "collection_period_unit": None,
            "include_regex": None,
            "exclude_regex": None,
            "truncate": None,
            "kernel_rename": None,
            **_none(SUMMARY),
            "format": "json",
        },
        "aggregate tracing + KFD + thread trace + collection periods + filters + summaries (no --pmc)",
        False,
    ),
    (
        "MX17",
        "feat_app",
        {
            "hip_trace": None,
            "hsa_trace": None,
            "kernel_trace": None,
            "memory_copy_trace": None,
            "pcs_beta": None,
            "pcs_unit": "cycles",
            "pcs_method": "stochastic",
            "pcs_interval": "10 ms",
            "att": None,
            "att_activity": "8",
            "att_perfcounter_target_only": None,
            "att_se_mask": "0x1",
            "att_target_cu": "1",
            "att_simd_select": "0x1",
            "iteration_range": "[1-2],[4-5]",
            "collection_period": "0:500:0 msec",
            "mangled": None,
            **_none(SUMMARY),
            "format": "csv",
        },
        "stochastic PC sampling + thread trace activity + collection period + summaries",
        False,
    ),
    (
        "MX18",
        "feat_app",
        {
            "sys_trace": None,
            "kfd_trace": None,
            "spm_beta": None,
            "spm": "one counter",
            "spm_interval": None,
            "spm_interval_unit": "sclk_cycles",
            "att": None,
            "att_perfcounters": "SQ_WAVES",
            "att_perfcounter_ctrl": "4",
            "att_no_detail": None,
            "include_regex": None,
            "kernel_rename": None,
            "collection_period": "repeat 3",
            **_none(SUMMARY),
            "format": "rocpd",
        },
        "SPM + thread trace perfcounters + system and KFD trace + collection periods + summaries",
        False,
    ),
    # stand-alone checks
    (
        "S1",
        "none",
        {"help": None, "version": None, "list_avail": None, "doctor": None},
        "information commands, one run each",
        True,
    ),
    (
        "S2",
        "feat_app",
        {"pmc": "single pass", "kernel_trace": None, "collection_period": "0:500:0 msec"},
        "counters + kernel trace + collection period (aborted the application on earlier builds)",
        True,
    ),
    (
        "S3",
        "combo_mgpu",
        {"att": None, "att_consecutive": "3", "att_gpu_index": "one GPU", "kernel_trace": None, "format": "csv"},
        "risky: consecutive-kernel thread trace (can reset every GPU of the node)",
        True,
    ),
    (
        "S4",
        "feat_app",
        {
            "pcs_beta": None,
            "pcs_unit": "cycles",
            "pcs_method": "stochastic",
            "pcs_interval": None,
            "pmc": "single pass",
        },
        "risky: PC sampling with counters in one process, documented unsupported: a refusal with a message passes; an "
        "accepted run is judged on its data and reported",
        True,
    ),
    (
        "S5",
        "feat_app",
        {"att": None, "att_no_intercept": None, "att_se_mask": "0xFFFFFFFF"},
        "risky: --att-no-intercept with every SE (aborts, or overflows every SE buffer, hangs at exit and resets every "
        "GPU of the node)",
        True,
    ),
    (
        "S6",
        "feat_app",
        {"benchmark_mode": ["execution-profile", "disabled-sdk-contexts"], "kernel_trace": None, "format": "csv"},
        "benchmark modes (hidden option), one run per mode: the run completes",
        True,
    ),
    (
        "S7",
        "feat_app",
        {
            "spm_beta": None,
            "spm": "one counter",
            "spm_interval": None,
            "spm_interval_unit": "refclk_cycles",
            "kernel_trace": None,
        },
        "SPM with refclk_cycles, documented for gfx1200 and later only: a refusal before the application starts is "
        "expected; it aborts the running application on gfx94x",
        True,
    ),
    (
        "S8",
        "feat_app",
        {"pmc": "too large", "kernel_trace": None, "format": "csv"},
        "documented one-pass limit: a group that does not fit one pass fails the job with error 38; an application "
        "abort instead of a usage error is reported as an enhancement",
        True,
    ),
]
REFUSAL_RUNS = [c for c in CONSTRAINTS if c[0] == "refused"]

# Profiling recipes: the small option subsets users run to answer one question, each with the checks that question
# depends on (in addition to the per-option checks). (id, workload, features, question, recipe checks)
RECIPES = [
    (
        "UC1",
        "feat_app",
        {"runtime_trace": None, "stats": None, "summary": None, "format": "csv rocpd"},
        "first look: where does the time go (runtime trace, statistics, summary on the console)",
        ["summary_matches_trace"],
    ),
    (
        "UC2",
        "feat_app",
        {"kernel_trace": None, "stats": None, "truncate": None, "format": "csv"},
        "kernel hot spots: calls and time per kernel",
        ["kernel_stats_match_trace"],
    ),
    (
        "UC3",
        "feat_app",
        {
            "memory_copy_trace": None,
            "memory_allocation_trace": None,
            "hip_runtime_trace": None,
            "stats": None,
            "format": "csv rocpd",
        },
        "host-device transfers: copies per direction and size, allocations, copy statistics",
        ["copy_directions_and_bytes"],
    ),
    (
        "UC4",
        "feat_app",
        {"hip_runtime_trace": None, "kernel_trace": None, "format": "csv"},
        "launch latency: every kernel tied to the HIP call that launched it",
        ["kernel_api_correlation"],
    ),
    (
        "UC5",
        "combo_mgpu",
        {
            "selected_regions": None,
            "kernel_trace": None,
            "memory_copy_trace": None,
            "marker_trace": None,
            "format": "csv",
        },
        "region of interest on every GPU: only the dispatches and copies between roctxProfilerResume and Pause",
        [],
    ),
    (
        "UC6",
        "feat_app",
        {
            "pmc": "memory",
            "replay_mode": "kernel",
            "kernel_replay_beta": None,
            "include_regex": "k_compute",
            "iteration_range": "[2-4]",
            "kernel_trace": None,
            "format": "csv",
        },
        "counter deep dive on one kernel: memory traffic of selected launches, groups checked with rocprofv3-avail "
        "pmc-check",
        ["pmc_check_agrees", "memory_counters_plausible"],
    ),
    (
        "UC7",
        "feat_app",
        {
            "pcs_beta": None,
            "pcs_unit": "time",
            "pcs_method": "host_trap",
            "pcs_interval": "1 ms",
            "kernel_trace": None,
            "truncate": None,
            "format": "csv",
        },
        "PC-sampling hot spots: the most sampled kernel is the one with the most GPU time",
        ["pcs_hotspot_matches_time"],
    ),
    (
        "UC8",
        "feat_app",
        {"sys_trace": None, "format": "pftrace otf2"},
        "timeline export for viewers: kernels and ROCTx ranges complete in Perfetto, OTF2 written",
        ["pftrace_markers"],
    ),
    (
        "UC9",
        "torch_app",
        {"kernel_trace": None, "marker_trace": None, "kernel_rename": None, "format": "csv"},
        "PyTorch step attribution: NVTX step ranges, kernels renamed after their step, the same kernels in every "
        "steady step",
        ["torch_step_attribution"],
    ),
]
