# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- PyTorch sub-area of tests/e2e/profiler: case modules, known defects and node-side drivers."""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.pytorch._cases import KNOWN_DEFECTS

# per-run repeat count and the case and mode selections of the drivers (comma lists), from the controller to the node
FORWARD_ENV = (
    "ROCM_TEST_PROFILER_REPEATS",
    "ROCM_TEST_PROFILER_FEATURES_CASES",
    "ROCM_TEST_PROFILER_FEATURES_MODES",
    "ROCM_TEST_PROFILER_MOMENTS_CASES",
    "ROCM_TEST_PROFILER_MOMENTS_MODES",
    "ROCM_TEST_PROFILER_INTERACTION_CASES",
    "ROCM_TEST_PROFILER_INTERACTION_MODES",
    "ROCM_TEST_PROFILER_PROBE_CASES",
    "ROCM_TEST_PROFILER_PROBE_MODES",
    "ROCM_TEST_PROFILER_ATTACH_CASES",
    "ROCM_TEST_PROFILER_SPM_MAX",
)


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    """Cases from this package, judged against the area's and this sub-area's known defects; drivers staged."""
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",), forward_env=FORWARD_ENV)
