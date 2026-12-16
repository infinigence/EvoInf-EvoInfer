"""Tests for the 2026-11-17 resume-ergonomics engine helpers (CPU only)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.engine import rearmable_blocked  # noqa: E402


class RearmableBlocked(unittest.TestCase):
    def job(self, hard):
        return {"id": "b", "hard": list(hard)}

    def test_rearms_when_all_hard_deps_passed(self):
        rows = {"d1": {"state": "passed"}, "d2": {"state": "passed"}, "b": {"state": "blocked"}}
        self.assertTrue(rearmable_blocked(self.job(["d1", "d2"]), rows))

    def test_stays_blocked_when_any_hard_dep_failed(self):
        rows = {"d1": {"state": "passed"}, "d2": {"state": "failed"}, "b": {"state": "blocked"}}
        self.assertFalse(rearmable_blocked(self.job(["d1", "d2"]), rows))

    def test_stays_blocked_without_hard_deps(self):
        self.assertFalse(rearmable_blocked(self.job([]), {"b": {"state": "blocked"}}))

    def test_missing_dependency_state_is_not_passed(self):
        rows = {"d1": {"state": "pending"}, "b": {"state": "blocked"}}
        self.assertFalse(rearmable_blocked(self.job(["d1", "d2"]), rows))


if __name__ == "__main__":
    unittest.main()
