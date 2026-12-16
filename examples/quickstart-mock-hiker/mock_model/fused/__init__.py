"""Per-operator switchable registry (default OFF for newly integrated roles)."""
from __future__ import annotations

import os

ROLES = ("layer", "attn", "moe")
REGISTRY = {}


def register(role: str, fn):
    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    REGISTRY[role] = fn


def is_enabled(role: str) -> bool:
    if os.environ.get("MOCK_FUSED", "0") != "1":
        return False
    return os.environ.get(f"MOCK_FUSED_{role.upper()}", "0") == "1"


def resolve_operator(role: str):
    if not is_enabled(role):
        return None
    return REGISTRY.get(role)
