"""mtp_draft's indexer past 128k: the score pass and the top-2048 rank-sliced, as attn_full_1m does it on the target.

  q        mtp_draft's QPrep output: the exact f16 of the FP8 index query in IndexScore's fragment order, and the gates
           g * gate_scale * s_q -- re-laid to the dense row-major FP8 query IndexScoresT5Q takes (a permute and an exact
           f16 -> e4m3 cast, ~24k elements); the gates are already its [m * 32 + h] layout
  score    IndexScoresT5Q(vrank): this rank's index-cache pages g % 8 == rank (a 128k virtual slice), keys for every row
           and the level-0 histograms; HHF zeroed first (attn_full's FusedIndexKcMla does that on the target)
  select   TopKRSFused(vrank): the slice's top-1024 (virtual indices)
  merge    indexer_split.CandMerge: the eight lists exchanged over NVLS, the exact top-2048 as positions, -1 padded,
           into mtp_draft's own selection buffer, where its Mla (and SGLang's index share, ops/draft.py) read it

Same arithmetic as mtp_draft's pass (score = sum_h gate * relu(<q8, k8>) * s_k over the same FP8 values; accumulation order
differs), an exact top-k of it (ties at the cut may differ). The short mode keeps mtp_draft's own launches. The mode is
the host's, so a graph holds one form: the round graphs exist per mode (spec_round.py); SGLang's draft-extend runner graph
is captured once, in the short mode -- a fallback round past 128k runs mtp_draft's own (slow, exact) select.

``GLM53_CHECK_DRAFT=<file.jsonl>`` (debug, eager only): every long-mode call also runs mtp_draft's own score pass and
TopK into a scratch selection, and rank 0 appends the per-row share of that top-2048 the sliced select also chose
(scripts/check_report.py reads it with the attention checks).

``SlicedSelect(...)`` is collective (its candidate buffer is symmetric memory on WORLD): every rank, same order, after
mtp_draft.prepare. Buffer reuse across calls is safe for indexer_split's reason: between two draft steps every rank passes
mtp_draft's seam 1, which needs every rank's output-projection partial, issued after that rank's merge.
"""
from __future__ import annotations

import importlib
import json
import logging
import os

import torch
import torch.distributed as dist

from .. import config
from ..mem import layout
from ..model.forward import route

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn
LOCAL_TOPK = 1024                    # attn_build.kernels_for: the rank-sliced plans' local candidate list
CHECK = os.environ.get('GLM53_CHECK_DRAFT', '')


class SlicedSelect:

    def __init__(self, step_module, draft, rows):
        from cutlass import Float8E4M3FN, Float32, Int32, Int64
        from .fused.nvfp4.attn_full_1m import attn_build as AB
        from .fused.nvfp4.attn_full_1m.indexer_split import CandBuffers
        self.AB, self.K, self.B = AB, AB.K, AB.B
        self.types = (Float8E4M3FN, Float32, Int32, Int64)
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.cap = cap = draft.capacity
        assert cap % layout.LONG_GRAIN == 0 and cap <= layout.LONG_CAPACITY, cap
        self.cap_slice = cap // self.world
        self.draft, self.dev = draft, draft.device
        # attn_build.metadata's keys, from the draft (the MTP layer's attention has the target's shapes)
        self.md = dict(hidden=config.HIDDEN, q_lora=config.Q_LORA, kv_lora=config.KV_LORA, rope=config.ROPE,
                       nope=config.NOPE, v_dim=config.V_DIM, local_heads=config.LOCAL_HEADS,
                       softmax_scale=float(draft.softmax_scale), eps=float(draft.eps), page_size=config.PAGE_SIZE,
                       index_heads=config.INDEX_HEADS, index_dim=config.INDEX_DIM, index_topk=config.INDEX_TOPK,
                       ln_eps=float(draft.layer.indexer.ln_eps), gate_scale=float(draft.layer.indexer.gate_scale))
        self.st = importlib.import_module(step_module.__name__ + '.kernel')._get(draft)
        layer = draft.layer
        self.ixc_i32 = layer.indexer.cache.view(-1).view(torch.int32)
        self.ixc_f32 = layer.indexer.cache.view(-1).view(torch.float32)
        self.kv_words = layer.kv.view(-1).view(torch.int32)
        self.cands = CandBuffers(dist.group.WORLD, self.dev, self.world, candk=LOCAL_TOPK)
        self.plans = {}
        self.pos = None                  # this call's positions (int64 [M]): DraftStep.run sets it before the step
        self.calls = 0
        f = self.st.f
        self.orig_score, self.orig_topk = f['score'], f['topk']
        f['score'], f['topk'] = self._score, self._topk
        logger.info('nv_glm53_tp8 mtp_draft: rank-sliced score + select past %d (capacity %d, %d-row slices), M in %s',
                    route.SHORT, cap, self.cap_slice, sorted(rows))

    def _plan(self, M):
        """attn_build.kernels_for's score pass and select for M rows over this rank's slice (compiled once per M)."""
        p = self.plans.get(M)
        if p is not None:
            return p
        AB, K, B = self.AB, self.K, self.B
        Float8E4M3FN, Float32, Int32, Int64 = self.types
        TUNE, spec, flat = AB.TUNE, AB.spec, AB._flat
        ih, idim, topk, cap, cs = config.INDEX_HEADS, config.INDEX_DIM, config.INDEX_TOPK, self.cap, self.cap_slice
        B.configure(dict(self.md, capacity=cs, context=cs, M=M))   # the kernels' trace-time switches, the slice's regime
        rank, world = self.rank, self.world
        page_bytes = spec.PAGE * spec.INDEX_ROW_BYTES
        row = spec.KV_ROW_BYTES
        fused = K.TopKRSFused(M, cs, LOCAL_TOPK, short_radix=0, contig=bool(TUNE['frs_contig']), keys_fmt=True, topk_w=0,
                              forced_elsewhere=False, long_min=16384, short_look=False, cluster=0, pass_hist=True,
                              ph_form=int(TUNE['pass_hist']), short_keys=True, hist0=False, vrank=rank, vworld=world)
        NCH = K.IndexScoresT5.NCH
        t5_fit = (M * ih) % NCH == 0 and (M * ih) // NCH >= 2
        iq_rows = max(2, -(-(M * ih) // NCH)) * NCH if not t5_fit else M * ih
        scores = K.IndexScoresT5Q(M, ih, idim, cs, spec.PAGE, page_bytes, forced_exit=0, zero_hh=fused.TOTAL - fused.SYNC_OFF,
                                  G=TUNE['scores_pers2'], keys_fmt=True, keys_min=LOCAL_TOPK, pass_hist=True,
                                  zero_off=fused.SYNC_OFF, hist_min=LOCAL_TOPK, hist_alias=False, vrank=rank, vworld=world,
                                  keys_all=True)
        f_scores = AB._compile(scores, flat(Float8E4M3FN, iq_rows * idim), flat(Float32, M * ih),
                               flat(Int32, cap // spec.PAGE * page_bytes // 4), flat(Float32, cap // spec.PAGE * page_bytes // 4),
                               flat(Int64, M, align=8), flat(Int32, M * cs), flat(Int32, fused.TOTAL))
        f_select = AB._compile(fused, flat(Int32, M * cs), flat(Int64, M, align=8), flat(Int32, M * LOCAL_TOPK),
                               flat(Int32, fused.TOTAL), flat(Int32, cap * row // 4))
        dev = self.dev
        p = dict(scores=f_scores, select=f_select,
                 iq8=torch.zeros(iq_rows * idim, dtype=FP8, device=dev),           # padding rows: skipped by the pass
                 score=torch.empty(M * cs, dtype=torch.int32, device=dev),
                 hhf=torch.zeros(fused.TOTAL, dtype=torch.int32, device=dev),
                 sel_local=torch.empty(M * LOCAL_TOPK, dtype=torch.int32, device=dev))
        self.plans[M] = p
        return p

    # ----------------------------------------------------------------------------- the two wrapped launches
    def _score(self, d, iq16, gates, ixc, pos, score, ldscore, M):
        if not route.long_prefix():
            return self.orig_score(d, iq16, gates, ixc, pos, score, ldscore, M)
        # long: scoring and selection both run in _topk (one sliced chain); the check also runs mtp_draft's own pass
        if CHECK and not torch.cuda.is_current_stream_capturing():
            self.orig_score(d, iq16, gates, ixc, pos, score, ldscore, M)

    def _topk(self, d, score, ldscore, pos, sel, M):
        if not route.long_prefix():
            return self.orig_topk(d, score, ldscore, pos, sel, M)
        self.calls += 1
        p, st, positions = self._plan(M), self.st, self.pos
        assert positions is not None and positions.numel() == M and positions.dtype == torch.int64
        ih, idim = config.INDEX_HEADS, config.INDEX_DIM
        # QPrep's fragment order [m, head group, k-step s, head g, chunk c, 4 dims] -> [m, 8 * hg + g, 32 * c + 4 * s + j]
        q16 = st.iq16.view(torch.float16)[:M * ih * idim].view(M, 4, 8, 8, 4, 4).permute(0, 1, 3, 4, 2, 5)
        p['iq8'][:M * ih * idim].view(M, 4, 8, 4, 8, 4).copy_(q16)     # exact: the f16 values are FP8 values
        p['hhf'].zero_()
        p['scores'](p['iq8'], st.gates.view(-1)[:M * ih], self.ixc_i32, self.ixc_f32, positions, p['score'], p['hhf'])
        p['select'](p['score'], positions, p['sel_local'], p['hhf'], self.kv_words)
        out = st.sel.view(-1)[:M * config.INDEX_TOPK]
        self.cands.merge(M, p['sel_local'], p['score'], positions, self.cap_slice, out)
        if CHECK and not torch.cuda.is_current_stream_capturing():
            ref = torch.full((M, config.INDEX_TOPK), -1, dtype=torch.int32, device=self.dev)
            self.orig_topk(d, score, ldscore, pos, ref.data_ptr(), M)
            mine, share = out.view(M, -1), []
            for m in range(M):
                t = ref[m][ref[m] >= 0]
                share.append(float(torch.isin(t, mine[m][mine[m] >= 0]).float().mean()) if t.numel() else 1.0)
            if dist.get_rank() == 0:
                with open(CHECK, 'a') as f:
                    f.write(json.dumps({'layer': config.MTP_LAYER, 'op': 'mtp_draft:sliced_select', 'mode': 'long', 'M': M,
                                        'pos': [int(positions[0]), int(positions[-1])], 'rel': [], 'sel': share,
                                        'sel_n': [int((mine[m] >= 0).sum()) for m in range(M)]}) + '\n')
