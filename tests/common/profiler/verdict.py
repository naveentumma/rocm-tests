# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Map a profiler test's verdict to a pytest outcome.

A case collects findings (check failures) and tags each one that is a known product defect with a key of the area's
defect table (plain-English descriptions). Mapping:

  PASS                                  pass (reported items are logged and attached)
  FAIL, every finding known             pytest.xfail naming the defects (shown as KNOWN_ISSUE)
  FAIL with a finding not known         pytest.fail listing the new findings and the known ones
  UNSUPPORTED                           pytest.skip("TEST PLATFORM: ...")
  BLOCKED (missing privilege)           pytest.skip("BLOCKED: ...")
  INFRA_ERROR (workload fails without   pytest.fail: the test could not judge the profiler (missing tool, failed
  any profiler, missing tool)           build, workload broken)
  INCONCLUSIVE                          pytest.skip("INCONCLUSIVE: ...") with the numbers as report metrics
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import logging

import pytest

from framework.reporting.allure_reporter import attach_json, report_metric

logger = logging.getLogger("rocm.test")

PASS = "PASS"
FAIL = "FAIL"
UNSUPPORTED = "UNSUPPORTED"
BLOCKED = "BLOCKED"
INFRA_ERROR = "INFRA_ERROR"
INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class Finding:
    """One failed check: where (config / run), which check, the evidence, and the known-defect key if any."""

    where: str
    check: str
    detail: str
    known: str | None = None

    def label(self) -> str:
        return f"{self.where}:{self.check}" if self.where else self.check


@dataclass
class Verdict:
    """A case's result before it is turned into a pytest outcome."""

    status: str
    reason: str = ""
    findings: list[Finding] = field(default_factory=list)
    reported: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_findings(cls, findings: list[Finding], **kw) -> Verdict:
        return cls(FAIL if findings else PASS, findings=list(findings), **kw)


def summarize(findings: list[Finding], limit: int = 40) -> str:
    """Findings grouped by label with counts, one per line."""
    counts: dict[str, list[Finding]] = {}
    for f in findings:
        counts.setdefault(f.label(), []).append(f)
    lines = [f"  {lbl} ({len(fs)}x): {fs[0].detail}" for lbl, fs in list(counts.items())[:limit]]
    if len(counts) > limit:
        lines.append(f"  ... {len(counts) - limit} more")
    return "\n".join(lines)


def conclude(v: Verdict, known_defects: Mapping[str, str]) -> None:
    """Turn the verdict into the test's outcome (returns only on PASS)."""
    for k, val in v.metrics.items():
        report_metric(k, val)
    doc = json.dumps(
        {
            "status": v.status,
            "reason": v.reason,
            "findings": [f.__dict__ for f in v.findings],
            "reported": v.reported,
            "evidence": v.evidence,
        },
        indent=1,
        default=str,
    )
    logger.info("PROFILER_VERDICT %s", doc)
    attach_json(doc, name="profiler_verdict")
    for r in v.reported:
        logger.info("REPORTED (not judged): %s", r)
    if v.status == PASS:
        return
    if v.status == UNSUPPORTED:
        pytest.skip(f"TEST PLATFORM: {v.reason}")
    if v.status == BLOCKED:
        pytest.skip(f"BLOCKED: {v.reason}")
    if v.status == INCONCLUSIVE:
        pytest.skip(f"INCONCLUSIVE: {v.reason}")
    if v.status == INFRA_ERROR:
        pytest.fail(f"INFRA_ERROR (the profiler could not be judged): {v.reason}")
    if v.status != FAIL:
        pytest.fail(f"unknown verdict {v.status!r}: {v.reason}")
    if not v.findings:
        pytest.fail(f"FAIL without findings: {v.reason}")
    unknown_keys = sorted({f.known for f in v.findings if f.known and f.known not in known_defects})
    if unknown_keys:
        pytest.fail(f"findings tagged with undefined known-defect keys {unknown_keys}:\n{summarize(v.findings)}")
    new = [f for f in v.findings if not f.known]
    known = [f for f in v.findings if f.known]
    if new:
        pytest.fail(
            f"{len(new)} new finding(s) (not a known defect):\n{summarize(new)}"
            + (f"\nalso known:\n{summarize(known)}" if known else "")
        )
    keys = sorted({f.known for f in known if f.known})
    pytest.xfail("Known defect(s): " + " | ".join(known_defects[k] for k in keys) + f"\nobserved:\n{summarize(known)}")
