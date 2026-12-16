"""Minimal Hiker-style optimizer adapter plugin for the zero-GPU open-source quickstart.

Loaded by EvoInf-EvoInfer via:
  "optimizer": {
    "repo": "/path/to/mock_hiker",
    "kind": "plugin:/path/to/mock_hiker/plugin.py:MockHikerOptimizer",
    "platforms": ["mock-gpu", "nvidia"],
    "managed_devices": true,
    "registration_paths": ["ops/"]
  }
"""
from __future__ import annotations

from e2e_harness.extensions import GenericOptimizer


class MockHikerOptimizer(GenericOptimizer):
    """Demonstrates the exact plugin contract expected by `e2e_harness.extensions.get_optimizer`."""

    name = "mock-hiker"

    def __init__(self, config):
        cfg = dict(config)
        cfg.setdefault("registration_paths", ["ops/"])
        cfg.setdefault("managed_devices", True)
        super().__init__(cfg)

    def instructions(self):
        return (
            "Mock Hiker optimizer: register frozen custom-op tasks strictly under ops/E2E/<name>/ "
            "(definition.json, reference.py, workload.jsonl, eval.py). In tuning stages, invoke "
            "run_cell.py to run the frozen evaluator and emit authoritative ledger + receipt files."
        )
