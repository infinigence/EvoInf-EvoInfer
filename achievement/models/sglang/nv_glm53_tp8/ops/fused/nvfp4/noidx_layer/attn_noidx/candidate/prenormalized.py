"""Experimental boundary: inputs = {pre, positions, selection}, with pre already RMS-normalized."""
from __future__ import annotations

import torch

from . import _Plan, _plan_key, _run_attention, _run_attention_m1

_PLANS = {}


@torch.inference_mode()
def run_attention(inputs, weights, caches, metadata):
    internal = {'hidden': inputs['pre'], 'positions': inputs['positions'], 'selection': inputs['selection']}
    if metadata['M'] == 1:
        return _run_attention_m1(internal, weights, caches, metadata, prenormalized=True)
    key = _plan_key(weights, metadata)
    plan = _PLANS.get(key)
    if plan is None or plan.owner is not weights:
        plan = _PLANS[key] = _Plan(weights, metadata, prenormalized=True)
    return _run_attention(internal, caches, metadata, plan)
