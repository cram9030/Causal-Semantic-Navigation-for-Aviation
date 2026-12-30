"""Suite-wide settings."""

from __future__ import annotations

import os

import pytest


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    """With ``CSNAV_NO_SKIPS=1`` (set in CI) a skipped test fails the run.

    Tests skip when the GEOID18 grid, node or Playwright is missing. That is right on a
    laptop, but in CI it would hide a broken setup behind a green check.
    """
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter else []
    if os.environ.get("CSNAV_NO_SKIPS") == "1" and skipped and session.exitstatus == 0:
        reporter.write_line(f"\nCSNAV_NO_SKIPS: {len(skipped)} test(s) skipped, failing the run", red=True)
        session.exitstatus = 1
