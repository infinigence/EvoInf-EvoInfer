"""nvfp4/attn_full_1m on the full-indexer layers: attn_full's attention block up to a 1M cache.

  short  every position < route.SHORT (128k): attn_full's contiguous plan over the first 128k rows, no exchange
  long   the rank-sliced plan over the whole capacity (layout.op_capacity: eight slices of capacity / 8 rows)

The mode is a plan choice made on the host (route.long_prefix), so a CUDA graph holds one of them: every graph with
this operator inside is captured once per mode (hooks.py, spec_round.py). The replicated q_a | kv_a GEMM is split
over the ranks by column tiles and the latent all-gathered over NVLS (allreduce_norm.GatherOp), as in the solution.
The gather and the candidate buffers are Lamport (the data is its own flag) and reused call after call; reuse is safe
because between two calls of this operator every rank passes the all-reduce after its attention (SGLang's seam), which
needs every rank's partial of the earlier call, which each rank issues after that call's gather and merge.

``SlicedAttention(...)`` is collective (symmetric memory on WORLD, the TP group here): every rank, same order, before
graph capture. The selection it returns is the operators' format (positions, -1 padded), what attn_noidx /
noidx_layer take. Weights are SGLang's parameters; the operator keeps its own lane-packed copies (LayerPack, one per
layer for every M and both modes).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import get_tp_group

from .. import config
from ..mem import layout

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn


def _layer(attn, w, caches, md):
    """The solution's layer namespace (attn_build.LayerPack / metadata, kernel._attention) from ops/attn.py's dicts."""
    ix = w['indexer']
    return SimpleNamespace(
        qkv=SimpleNamespace(weight=w['qkv']['weight']), q_b=SimpleNamespace(weight=w['q_b']['weight']),
        o_proj=SimpleNamespace(weight=w['o_proj']['weight']), q_norm=w['q_norm'], k_norm=w['k_norm'],
        w_kc=w['w_kc'], w_vc=w['w_vc'], kv=caches['kv'],
        indexer=SimpleNamespace(wq_b=SimpleNamespace(weight=ix['wq_b']['weight']), wk_weights=ix['wk_weights'],
                                k_norm_w=ix['k_norm_w'], k_norm_b=ix['k_norm_b'], ln_eps=md['ln_eps'],
                                gate_scale=md['gate_scale'], cache=caches['indexer']))


class SlicedAttention:
    """attn_full_1m over the indexed layers. ``layers``: {layer id: (attn, weights dict, caches dict, metadata dict)}."""

    def __init__(self, layers, capacity, short, cos_sin):
        from .fused.nvfp4.attn_full_1m import attn_build
        from .fused.nvfp4.attn_full_1m.allreduce_norm import GatherOp
        from .fused.nvfp4.attn_full_1m.indexer_split import CandBuffers
        tp = get_tp_group()
        assert tp.world_size == config.TP and dist.get_world_size() == config.TP, \
            'attn_full_1m rendezvous on WORLD: TP8 with no DP / PP is required'
        world, rank = dist.get_world_size(), dist.get_rank()
        assert capacity % layout.LONG_GRAIN == 0 and short < capacity <= layout.LONG_CAPACITY, (capacity, short)
        assert short == layout.SHORT_CAPACITY, short          # the solution's contiguous plan is the 128k one
        self.B = attn_build
        attn0 = next(iter(layers.values()))[0]
        dev = attn0.o_proj.weight.device
        cfg = SimpleNamespace(hidden=config.HIDDEN, q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE,
                              nope=config.NOPE, v_dim=config.V_DIM, index_heads=config.INDEX_HEADS,
                              index_dim=config.INDEX_DIM, index_topk=config.INDEX_TOPK)
        self.target = SimpleNamespace(cfg=cfg, local_heads=config.LOCAL_HEADS, softmax_scale=float(attn0.scaling),
                                      eps=config.EPS, capacity=capacity, page_size=config.PAGE_SIZE, cos_sin=cos_sin,
                                      device=dev)
        self.layers = {i: _layer(*v) for i, v in layers.items()}
        self.capacity, self.short, self.world, self.rank = capacity, short, world, rank
        self.cap_slice = capacity // world
        group = dist.group.WORLD
        # the solution's prepare, less what belongs to its seams / MoE: no push of the output partial (SGLang's seam
        # reduces `attended`), the q_a | kv_a GEMM split + NVLS gather of the latent, the 1024-per-rank candidates
        attn_build.PUSH_HID = 0
        attn_build.QKV_SPLIT = (world, rank)
        u_width = cfg.q_lora + cfg.kv_lora + cfg.rope
        t0, t1 = attn_build.qkv_split_tiles(u_width // 16, world, rank)
        self.gather = GatherOp(group, dev, u_width, t0 * 16, (t1 - t0) * 16)
        self.cands = CandBuffers(group, dev, world, candk=1024)
        self.packs = {i: attn_build.LayerPack(self.target, ns) for i, ns in self.layers.items()}
        self.plans = {}
        logger.info('nv_glm53_tp8 attn_full_1m prepared for %d layers: capacity %d, contiguous plan to %d, then %d-row '
                    'slices', len(layers), capacity, short, self.cap_slice)

    def _plan(self, i, M, long):
        key = (i, M, long)
        plan = self.plans.get(key)
        if plan is None:
            B = self.B
            md = B.metadata(self.target, self.layers[i], M)
            # short: rank = -1 / world = 1 is attn_full's own contiguous page view, its selection real positions
            cap, rank, world = (self.cap_slice, self.rank, self.world) if long else (self.short, -1, 1)
            # attn_build's switches are module globals (the solution's kernel.prepare sets them too): ours, here
            B.PUSH_HID, B.QKV_SPLIT = 0, (self.world, self.rank)
            k = B.kernels_for(md, cap, rank, world)
            plan = (md, k, B.PlanScratch(md, k, self.target.device), cap)
            self.plans[key] = plan
        return plan

    def run(self, i, pre, positions, long):
        """kernel._attention of the solution: this rank's partial ``attended`` [M, 6144] and the selection [M, 2048];
        writes this step's rows into layer i's two caches."""
        P, layer, M = self.packs[i], self.layers[i], pre.shape[0]
        md, k, S, cap_slice = self._plan(i, M, long)
        dev = pre.device
        hidden, q_lora, kv_lora, rope = md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
        H, nope, v_dim, ih, idim, topk = (md['local_heads'], md['nope'], md['v_dim'], md['index_heads'],
                                          md['index_dim'], md['index_topk'])
        u_width, v_width = q_lora + kv_lora + rope, H * (nope + rope) + ih * idim
        f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
        kv, ixc = layer.kv, layer.indexer.cache
        x = pre.view(-1)
        kv8 = kv.view(-1).view(FP8)
        kv_words = kv.view(-1).view(i32)
        # 1. q_a | kv_a linear (this rank's column tiles, the rest gathered), latent norms + KV row write, wk | gates
        u = torch.empty(M * u_width, dtype=bf16, device=dev)
        k['pack_qkv'](x, S.qkv_packed)
        k['gemm_qkv_packed'](P.bf['qkv'], S.qkv_packed, u)
        if k['qkv_cols'] is not None:
            self.gather(u, M)
        kg = torch.empty(M * (idim + ih), dtype=bf16, device=dev)
        k['norms_wk'](u, P.nw, P.cos_sin, positions, S.ql_packed, kv8, P.bf['wk'], S.qkv_packed, kg)
        # 2. q_b | wq_b; index query / key (+ index cache write), absorbed query, query rope
        v = torch.empty(M * v_width, dtype=bf16, device=dev)
        k['gemm_q2_packed'](P.bf['q2'], S.ql_packed, v)
        iq8 = torch.empty(k['iq8_len'], dtype=FP8, device=dev)
        gates = torch.empty(M * ih, dtype=f32, device=dev)
        mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
        local_topk = k.get('local_topk', topk)
        sel_storage = torch.empty(M * topk, dtype=i32, device=dev)
        sel_local = sel_storage[:M * local_topk]
        score = torch.empty(M * cap_slice, dtype=i32, device=dev)
        HHF = torch.empty(k['fused_total'], dtype=i32, device=dev)
        k['index_kc_mla'](v, kg, P.ln_w, P.ln_b, P.cos_sin, positions, P.fp8_max, iq8, gates, ixc.view(-1).view(FP8),
                          ixc.view(-1).view(f32), P.bf['kc'], mq8, sel_storage, HHF)
        # 3. the index scores and the top-k: the first 128k rows (short) or this rank's slice (long, virtual indices)
        k['index_scores'](iq8, gates, ixc.view(-1).view(i32), ixc.view(-1).view(f32), positions, score, HHF)
        k['topk_fused'](score, positions, sel_local, HHF, kv_words)
        # 4. long: the eight slices' candidates exchanged and merged into the exact top-2048 (real positions)
        if long:
            selection = torch.empty(M, topk, dtype=i32, device=dev)
            self.cands.merge(M, sel_local, score, positions, cap_slice, selection.view(-1))
        else:
            selection = sel_local.view(M, topk)
        # 5. sparse MLA over the selection, value projection, output projection
        compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
        k['attn_mla'](mq8, kv_words, selection.view(-1), positions, compp, S.mla_part, S.mla_stat, S.mla_ctr, P.wvc,
                      compp)
        k['gemm_vc_packed_out'](P.bf['vc'], compp, S.o_in_packed)
        attended = torch.empty(M, hidden, dtype=bf16, device=dev)
        k['gemm_o_packed'](P.bf['o'], S.o_in_packed, attended.view(-1))
        return attended, selection
