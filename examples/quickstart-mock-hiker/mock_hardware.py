#!/usr/bin/env python3
"""Mock hardware inventory script for CommandHardware (zero-GPU laptop & CI quickstart)."""
from __future__ import annotations

import json

print(
    json.dumps(
        {
            "devices": [
                {"id": i, "available": True, "busy_pids": []}
                for i in range(4)
            ]
        }
    )
)
