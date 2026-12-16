"""The operators a route may bind, and the switches that bind them.

Roles -- where an operator stands in, the SGLang module it replaces (sglang/srt/models/deepseek_v2.py), and the rows
it sees at DP4 TP4 (config.py):

  attn_idx    self_attn of the 21 full-indexer layers   DeepseekV2AttentionMLA.forward: q/kv projections and norms,
                                                        the DSA indexer (top-2048), both cache writes, sparse MLA,
                                                        W_vc, o_proj. The DP rank's own rows (attn_tp 1: all 64 heads),
                                                        the whole o_proj output (no reduce). Returns (out, topk).
  attn_noidx  self_attn of the 57 shared layers         the same over the selection handed down (prev_topk_indices)
  moe         mlp of layers 3..77                       DeepseekV2MoE.forward: router, top-8, the 256 NVFP4 experts'
                                                        TP4 slice, the shared expert's slice. Every DP rank's rows
                                                        (the gathered buffer), this rank's partial; SGLang's
                                                        postprocess_layer reduce-scatters it (or all-reduces inside the
                                                        MoE when the decoder did not ask for the reduce-scatter)
  ffn         mlp of layers 0..2                        DeepseekV2MLP.forward (FP8, the whole intermediate): the DP
                                                        rank's own rows, the whole output (no collective)
  layer       a whole target decoder layer              DeepseekV2DecoderLayer.forward, called by the route's loop in
                                                        its place (both seams, the DP gather / scatter included)
  layer_idx   a whole full-indexer MoE layer (18)       the route's loop runs it from the layer's input seam's output
  layer_noidx a whole shared MoE layer (57)             to the next layer's (input_layernorm of layer L + 1, the final
                                                        norm after layer 77): attention, the post-attention seam, the DP
                                                        all-gather, the MoE's TP4 slice, the reduce-scatter
                                                        (ops/adapters.py Layer, route.py)
  mtp_attn    self_attn of the NextN layer              as attn_idx (the MTP layer owns an indexer)
  mtp_moe     mlp of the NextN layer                    as moe
  mtp_extend  the whole NextN forward, draft extend      DeepseekModelNextN.forward in the CUDA-graph DRAFT_EXTEND_V2
                                                        of 1 .. config.MTP_MAX_BS requests per DP rank (6 rows each):
                                                        eh glue, attention with its DSA indexer, the DP all-gather,
                                                        the MoE's TP4 slice, the reduce-scatter, shared_head.norm;
                                                        returns the hidden and hands the selection on as SGLang's seed
  mtp_chain   the whole NextN forward, draft decode      the same in each CUDA-graph draft decode step (1 row per
                                                        request) over the handed seed (route.py DraftRoute)

Switches, read once at start-up ("on unless ``0``"):

  GLM53_FUSED          master switch; 0 is SGLang's forward everywhere (the route itself stays out)
  GLM53_FUSED_<ROLE>   the role's operator (ATTN_IDX, ATTN_NOIDX, MOE, FFN, LAYER, LAYER_IDX, LAYER_NOIDX,
                       MTP_ATTN, MTP_MOE, MTP_EXTEND, MTP_CHAIN)
  GLM53_OP_<ROLE>      which REGISTRY entry the role binds, in place of OPERATORS[role]
"""
from __future__ import annotations

import importlib
import os

from .. import config

# the layer operators bind first: the rank-local roles then bind only the layers no layer operator holds
TARGET_ROLES = ('layer_idx', 'layer_noidx', 'attn_idx', 'attn_noidx', 'moe', 'ffn', 'layer')
LAYER_ROLES = ('layer_idx', 'layer_noidx')
DRAFT_ROLES = ('mtp_attn', 'mtp_moe', 'mtp_extend', 'mtp_chain')
ROLES = TARGET_ROLES + DRAFT_ROLES

# name -> (module, how its row counts are read: an attribute holding a tuple, or a tuple)
REGISTRY: dict[str, tuple[str, object]] = {
    'nvfp4/dp4_attn_idx': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_attn_idx.kernel', config.VERIFY_ROWS),
    'nvfp4/dp4_attn_noidx': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_attn_noidx.kernel', config.VERIFY_ROWS),
    'nvfp4/dp4_moe': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_moe.kernel', config.MOE_ROWS),
    'nvfp4/dp4_ffn': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_ffn.kernel', config.VERIFY_ROWS),
    # the whole-layer operators, verify batches of 1 .. config.LAYER_MAX_BS requests per DP rank
    'nvfp4/dp4_layer_idx': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_idx.kernel', config.LAYER_ROWS),
    'nvfp4/dp4_layer_noidx': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_noidx.kernel', config.LAYER_ROWS),
    # fixmem (ops/fixmem.py): the three above re-versioned so SGLang's attention weights can be
    # released -- copies made one layer at a time at load (weights_for / adopt / restore), the o_proj K splits read in
    # place, the per-layer output and plan buffers shared by the layers. Same kernels, same numerics
    'nvfp4/dp4_attn_idx_fm': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_attn_idx_fm.kernel', config.VERIFY_ROWS),
    'nvfp4/dp4_layer_idx_fm': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_idx_fm.kernel', config.LAYER_ROWS),
    'nvfp4/dp4_layer_noidx_fm': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_noidx_fm.kernel', config.LAYER_ROWS),
    'nvfp4/dp4_layer_idx_v2': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_idx_v2.kernel', config.LAYER_ROWS),
    'nvfp4/dp4_layer_noidx_v2': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_layer_noidx_v2.kernel', config.LAYER_ROWS),
    'nvfp4/dp4_mtp_extend': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_mtp_extend.kernel', config.MTP_EXTEND_ROWS),
    'nvfp4/dp4_mtp_chain': ('nv_glm53_dp4tp4.ops.fused.nvfp4.dp4_mtp_chain.kernel', config.MTP_CHAIN_ROWS),
}

# role -> the REGISTRY entry it binds by default; None: SGLang's module
OPERATORS: dict[str, str | None] = {role: None for role in ROLES}
OPERATORS.update(attn_idx='nvfp4/dp4_attn_idx_fm', attn_noidx='nvfp4/dp4_attn_noidx', moe='nvfp4/dp4_moe',
                 ffn='nvfp4/dp4_ffn', layer_idx='nvfp4/dp4_layer_idx_v2', layer_noidx='nvfp4/dp4_layer_noidx_v2',
                 mtp_extend='nvfp4/dp4_mtp_extend', mtp_chain='nvfp4/dp4_mtp_chain')


def load(name):
    """The operator module of a registry entry and the row counts it serves, as a tuple."""
    path, rows = REGISTRY[name]
    module = importlib.import_module(path)
    if isinstance(rows, str):
        rows = getattr(module, rows)
    rows = (rows,) if isinstance(rows, int) else tuple(rows)
    return module, rows


class FusedPolicy:
    """The switches above, parsed once. ``enabled`` is the master (the route runs); each role flag is already AND-ed
    with it; ``operators`` is role -> the REGISTRY name it binds (None: SGLang's module)."""

    def __init__(self, env=None):
        env = os.environ if env is None else env
        on = lambda name: env.get(name, '1') != '0'
        self.enabled = on('GLM53_FUSED')
        self.operators = {}
        for role in ROLES:
            setattr(self, role, self.enabled and on(f'GLM53_FUSED_{role.upper()}'))
            name = env.get(f'GLM53_OP_{role.upper()}', OPERATORS[role]) or None
            if name is not None and name not in REGISTRY:
                raise ValueError(f'GLM53_OP_{role.upper()}={name}: not in the registry {sorted(REGISTRY)}')
            self.operators[role] = name

    @classmethod
    def off(cls):
        return cls({'GLM53_FUSED': '0'})

    def as_dict(self):
        return {'enabled': self.enabled, **{r: getattr(self, r) for r in ROLES}, 'operators': self.operators}

    def __repr__(self):
        return f'FusedPolicy({self.as_dict()})'


def plan(role, policy):
    """The operator names the role binds under ``policy``: [] (SGLang's module) or [name]."""
    assert role in ROLES, role
    name = policy.operators[role]
    return [name] if name is not None and getattr(policy, role) else []
