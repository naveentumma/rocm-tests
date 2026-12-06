# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared helpers for profiler tests (rocprofv3, rocprofiler-sdk, torch.profiler, Triton Proton).

Controller side: command builders (``command``), node access and staging (``node``), the no-output stall watcher
(``run``), verdict mapping to pytest outcomes (``verdict``), privilege and risky-test gates (``priv``, ``risky``),
GPU-idle checks (``gpu_idle``) and the per-session hardware profile cache (``hw_profile``).
Node side (standard library only, staged to the GPU node): ``node_helper/profiler_node.py`` and
``node_helper/attach_session.py``.
"""
