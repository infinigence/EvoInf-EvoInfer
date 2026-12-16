"""  nvfp4/bs_attn_idx    a full-indexer layer's attention block (indexer over each request's page table, top-2048)
  nvfp4/bs_attn_noidx  a shared layer's attention block over the handed selection
  nvfp4/bs_moe         the MoE block (moe_nvfp4's interface)
  nvfp4/bs_ffn         the dense FP8 MLP of layers 0..2 (ffn_fp8's interface)

  nvfp4/paged_idx_layer    a full-indexer MoE layer: indexer attention, both seams, the NVFP4 MoE, ending with the
                           NEXT layer's input seam; returns the top-2048 (physical slots)
  nvfp4/paged_noidx_layer  a shared layer the same way, over the handed selection
  nvfp4/paged_mtp_draft    the NextN refresh (SGLang's draft extend): eh, indexer attention, BF16 MoE, shared_head.norm
  nvfp4/paged_mtp_chain    a NextN chain step (SGLang's draft decode) over the refresh row's selection, one row per request

Each tree is vendored verbatim: do not edit them, replace them. The three
with their own communication (noidx_layer, mtp_draft, mtp_chain) rendezvous torch symmetric memory with NVLS
multicast and have a collective ``prepare``; the other four return this rank's partial sum and leave the
allreduce + residual + RMSNorm seam to the layer loop.

Switches, read once at start-up ("on unless ``0``"):
"""
from __future__ import annotations

import importlib
import os

from ..config import CHAIN_ROWS, DRAFT_ROWS, NVFP4_ROWS, PAGED_ROWS

# name -> (module, how its row counts are read: an attribute holding a tuple, or a tuple)
REGISTRY = {
    'nvfp4/attn_full': ('nv_glm53_tp8.ops.fused.nvfp4.attn_full.candidate', NVFP4_ROWS),
    'nvfp4/attn_full_1m': ('nv_glm53_tp8.ops.fused.nvfp4.attn_full_1m.attn_build', NVFP4_ROWS),
    'nvfp4/attn_noidx': ('nv_glm53_tp8.ops.fused.nvfp4.attn_noidx.candidate.prenormalized', NVFP4_ROWS),
    'nvfp4/moe_nvfp4': ('nv_glm53_tp8.ops.fused.nvfp4.moe_nvfp4', NVFP4_ROWS),
    'nvfp4/ffn_fp8': ('nv_glm53_tp8.ops.fused.nvfp4.ffn_fp8', NVFP4_ROWS),
    'nvfp4/noidx_layer': ('nv_glm53_tp8.ops.fused.nvfp4.noidx_layer.kernel', (1, 4, 5, 9)),   # the widths its v2 judge scored
    'nvfp4/mtp_draft': ('nv_glm53_tp8.ops.fused.nvfp4.mtp_draft', 'ROWS_M'),
    'nvfp4/mtp_chain': ('nv_glm53_tp8.ops.fused.nvfp4.mtp_chain', 'ROWS_M'),
    'nvfp4/idx_layer': ('nv_glm53_tp8.ops.fused.nvfp4.idx_layer.kernel', (1, 4, 5, 9)),   # the widths its judge scored
    'nvfp4/bs_attn_idx': ('nv_glm53_tp8.ops.fused.nvfp4.bs_attn_idx.kernel', PAGED_ROWS),
    'nvfp4/bs_attn_noidx': ('nv_glm53_tp8.ops.fused.nvfp4.bs_attn_noidx.kernel', PAGED_ROWS),
    'nvfp4/bs_moe': ('nv_glm53_tp8.ops.fused.nvfp4.bs_moe.kernel', PAGED_ROWS),
    'nvfp4/bs_ffn': ('nv_glm53_tp8.ops.fused.nvfp4.bs_ffn.kernel', PAGED_ROWS),
    # the whole-iteration paged operators serve (B, n) shapes, not a row list: model/forward/paged/layers.py, model/forward/paged/draft.py
    'nvfp4/paged_idx_layer': ('nv_glm53_tp8.ops.fused.nvfp4.paged_idx_layer.kernel', ()),
    'nvfp4/paged_noidx_layer': ('nv_glm53_tp8.ops.fused.nvfp4.paged_noidx_layer.kernel', ()),
    'nvfp4/paged_mtp_draft': ('nv_glm53_tp8.ops.fused.nvfp4.paged_mtp_draft.kernel', ()),
    'nvfp4/paged_mtp_chain': ('nv_glm53_tp8.ops.fused.nvfp4.paged_mtp_chain.kernel', ()),
}
EXPECTED_ROWS = {'nvfp4/mtp_draft': DRAFT_ROWS, 'nvfp4/mtp_chain': CHAIN_ROWS}


def load(name):
    """The operator module of a registry entry and the row counts it serves, as a tuple."""
    path, rows = REGISTRY[name]
    module = importlib.import_module(path)
    if isinstance(rows, str):
        rows = getattr(module, rows)
    rows = (rows,) if isinstance(rows, int) else tuple(rows)
    if name in EXPECTED_ROWS and set(rows) != set(EXPECTED_ROWS[name]):
        raise RuntimeError(f'{name} serves M={rows}, config expects {EXPECTED_ROWS[name]}: update config and the callers')
    return module, rows


class FusedPolicy:
    """The switches above, parsed once. ``enabled`` is the master; every other flag is already AND-ed with it
    except ``draft_attn``, which only says whether the draft layer may bind attn_full."""

    FLAGS = ('attn_full', 'attn_full_1m', 'draft_sliced', 'attn_noidx', 'moe', 'ffn', 'noidx_layer', 'idx_layer', 'draft_step',
             'draft_chain', 'paged_whole')

    def __init__(self, env=None):
        env = os.environ if env is None else env
        on = lambda name: env.get(name, '1') != '0'
        self.enabled = on('GLM53_FUSED')
        self.attn_full = self.enabled and on('GLM53_FUSED_ATTN_FULL')
        self.attn_full_1m = self.attn_full and on('GLM53_FUSED_ATTN_FULL_1M')
        self.attn_noidx = self.enabled and on('GLM53_FUSED_ATTN_NOIDX')
        self.moe = self.enabled and on('GLM53_FUSED_MOE')
        self.ffn = self.enabled and on('GLM53_FUSED_FFN')
        self.noidx_layer = self.enabled and on('GLM53_FUSED_NOIDX_LAYER')
        self.idx_layer = self.enabled and on('GLM53_FUSED_IDX_LAYER')
        self.draft_step = self.enabled and on('GLM53_FUSED_DRAFT')
        self.draft_sliced = self.attn_full_1m and self.draft_step and on('GLM53_FUSED_DRAFT_SLICED')
        self.draft_chain = self.enabled and on('GLM53_FUSED_DRAFT_CHAIN')
        self.draft_attn = on('GLM53_DRAFT_ATTN_FULL')
        self.paged_whole = self.enabled and env.get('GLM53_PAGED_WHOLE', '0') == '1'     # off by default

    @classmethod
    def off(cls):
        return cls({'GLM53_FUSED': '0'})

    def as_dict(self):
        return {'enabled': self.enabled, **{f: getattr(self, f) for f in self.FLAGS}, 'draft_attn': self.draft_attn}

    def __repr__(self):
        return f'FusedPolicy({self.as_dict()})'


# ----------------------------------------------------------------------------- the plans: layer role x policy -> names
def attention_plan(indexed, policy, draft=False):
    """The attention operator of a target layer (``indexed``: owns a DSA indexer) or of the MTP layer (``draft``)."""
    if draft and not policy.draft_attn:
        return []
    block = policy.attn_full if indexed else policy.attn_noidx
    return ['nvfp4/attn_full' if indexed else 'nvfp4/attn_noidx'] if block else []


def moe_plan(policy):
    """The MoE operator of layers 3..77 (the MTP layer's BF16 experts have none; mtp_draft covers them)."""
    return ['nvfp4/moe_nvfp4'] if policy.moe else []


def ffn_plan(policy):
    """The dense-FFN operator of layers 0..2."""
    return ['nvfp4/ffn_fp8'] if policy.ffn else []


def layer_plan(indexed, last, policy):
    """The whole-iteration operator of a shared target layer: never an indexed layer, never the last layer (the
    operator ends with the NEXT layer's input seam)."""
    return ['nvfp4/noidx_layer'] if policy.noidx_layer and not indexed and not last else []


def idx_layer_plan(indexed, dense, policy):
    """The whole-iteration operator of a full-indexer MoE target layer (never a dense layer: its arm is the FFN)."""
    return ['nvfp4/idx_layer'] if policy.idx_layer and indexed and not dense else []


def draft_plan(policy):
    """The operator replacing the whole MTP draft step (SGLang's draft extend, M = k + 1 <= 6)."""
    return ['nvfp4/mtp_draft'] if policy.draft_step else []


def chain_plan(policy, share):
    """The operator replacing an MTP chain step under the index share (SGLang's draft decode, M = 1)."""
    return ['nvfp4/mtp_chain'] if policy.draft_chain and share else []


# ----------------------------------------------------------------------------- the paged route's whole iterations
def paged_layer_plan(indexed, dense, policy):
    """The whole-iteration operator of target layer i on the paged route: every MoE layer (3..77, the last one too --
    its "next input seam" is the final norm), never a dense layer (0..2: bs_attn_idx + bs_ffn in SGLang's layer); none
    without GLM53_PAGED_WHOLE=1 (the bs_* blocks serve every layer)."""
    if dense or not policy.paged_whole:
        return []
    if indexed:
        return ['nvfp4/paged_idx_layer'] if policy.idx_layer else []
    return ['nvfp4/paged_noidx_layer'] if policy.noidx_layer else []


def paged_draft_plan(policy, share):
    """The paged route's draft operators: (refresh, chain) names, None where off (both without GLM53_PAGED_WHOLE=1:
    SGLang's draft forward); the chain needs the index share."""
    if not policy.paged_whole:
        return None, None
    return ('nvfp4/paged_mtp_draft' if policy.draft_step else None,
            'nvfp4/paged_mtp_chain' if policy.draft_chain and share else None)
