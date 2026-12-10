# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run real pytest and independently audit primary cases and subtest reports."""

import json
import sys
from pathlib import Path


def main():
    cwd, audit_path, *args = sys.argv[1:]
    sys.path.insert(0, cwd)
    import pytest

    # Pytest 9 emits separate SubtestReport objects for unittest subtests.
    # Older supported pytest versions aggregate those into the primary case.
    try:
        from _pytest.subtests import SubtestReport
    except ImportError:
        SubtestReport = ()

    class ReportAudit:
        def __init__(self):
            self.primary = set()
            self.collected = None
            self.passed_subtests = 0
            self.nonpassing_subtests = 0

        def pytest_collection_finish(self, session):
            self.collected = [item.nodeid for item in session.items]

        def pytest_runtest_logreport(self, report):
            if isinstance(report, SubtestReport):
                if report.passed and not hasattr(report, "wasxfail"):
                    self.passed_subtests += 1
                else:
                    self.nonpassing_subtests += 1
            elif report.when == "call" or (report.when == "setup" and report.skipped):
                self.primary.add(report.nodeid)

    audit = ReportAudit()
    rc = pytest.main(args, plugins=[audit])
    # pytest.exit(0) or an early stop must not turn partial execution
    # into successful qualification. Compare actual collected node IDs.
    if int(rc) == 0 and (
        not audit.collected
        or len(audit.collected) != len(set(audit.collected))
        or set(audit.collected) != audit.primary
    ):
        return 1
    with Path(audit_path).open("x", encoding="utf-8") as stream:
        json.dump({"primary_cases": len(audit.primary),
                   "collected_cases": len(audit.collected or []),
                   "passed_subtests": audit.passed_subtests,
                   "nonpassing_subtests": audit.nonpassing_subtests}, stream)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
