"""One GLM-5.3 full-indexer MoE layer's decode iteration on eight sm103 GPUs (TP8), CuTe-DSL throughout.

    run(target, i, pre, residual, positions) -> (pre_next, residual_next, selection)

        attended, selection = attention(pre, positions)                 the DSA indexer's top-2048 + sparse MLA,
                                                                        this rank's 8 heads: a partial [M, 6144]
        normed, residual_out = seam(attended, residual, norm_post)      all-reduce + residual add + RMSNorm
        hidden = moe(normed)                                            routed NVFP4 experts + shared expert, partial
        pre_next, residual_next = seam(hidden, residual_out, next_norm_in)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.distributed as dist

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from .allreduce_norm import HID, SeamBuffers, SeamOp, GatherOp  # noqa: E402
from . import moe_nvfp4 as moe_op  # noqa: E402
from . import attn_build  # noqa: E402
from .indexer_split import CandBuffers  # noqa: E402
from .root_ar import RootAR  # noqa: E402

FP8 = torch.float8_e4m3fn
_STATE: dict = {}

# the MoE kernel's CTA setup runs before its PDL wait and its shared gate_up CTAs issue their first weight tiles there too
# (moe_nvfp4.GU_PRE): the 6 MB shared gate_up stream moves under the post-attention seam, off the routed experts' HBM window
MOE_GU_PRE = 1
SEAM_THREADS = 768
SEAM_SLEEP = 32
SEAM_OWN_BUF = 1
# L2 prefetch of the chain's later weights while the HBM is idle (attn_build.L2_PF): bit 0 = q2 | kc from the packer launch,
# bit 1 = o_proj | vc from the index score pass
L2_PF = 0
# the sliced long rows' lean local select (attn_build.LEAN_SELECT) and the candidate merge's CTA size (1024 threads: 8 entries
# per thread over the 8 x 1024 candidates; the ledger's 512-thread form holds 16)
LEAN_SELECT = 1
MERGE_THREADS = 1024
# the head of the chain (attn_build.NOPACK / GATHER_FUSED): the GEMMs read `pre` directly (no packer launch), and the split root
# GEMM pushes the latent into every rank's gather buffer which the norms poll (no gather launch)
NOPACK = 1
GATHER_FUSED = 1
# the candidate merge inside the sliced select launch (attn_build.FUSE_MERGE: the row's last select block merges the row)
FUSE_MERGE = 0
# parity-tagged candidate words (indexer_split.CandMerge tagged): no sentinel refill of the exchanged slots
MERGE_TAGGED = 0
# the merge skips its candidate-count phase when every rank's list is provably full (indexer_split.CandMerge skip_count)
MERGE_SKIP_COUNT = 0
# the merge prefetches its candidates' KV rows into L2 right after its poll (indexer_split.CandMerge kv_pf = lines per row; 0 = off)
MERGE_KV_PF = 0
# the sliced select pushes its emitted candidate ranges into the merge slots; the merge has no push phase (attn_build.SEL_PUSH, v2)
SEL_PUSH = 1
SEL_PUSH_MINM = 4
# the q2 / o GEMMs' schedule at M <= 8 (attn_build.SFOLD_RG1): 0 = body_pf, 1 = sfold (registers), 2 = sfold (shared-memory stage)
SFOLD_RG1 = 0
# the forced-regime plan (attn_build.FORCED_PLAN): calls whose every row is forced (target.length + M <= 2048) skip the index
# score pass and the select launches (the identity selection is written by the fused index / kc / mla launch)
FORCED_PLAN = 0
# the contiguous plan's score pass exits at once when every row of the call is forced (attn_build.FORCED_EXIT: the operator's fx) and,
# in the forced regime (length + M <= topk), the fused index launch triggers that pass at its first instruction (attn_build.FORCED_TF)
FORCED_EXIT = 1
FORCED_TF = 1
# the index score pass prefetches its later spans' pages into L2 at its head (attn_build.SCORES_PF_NEXT)
SCORES_PF_NEXT = 0
# the score pass at M <= 3 runs its single real query chunk only (attn_build.ONE_CHUNK: no all-padding second chunk)
ONE_CHUNK = 1
# the contiguous plan's long rows: the lean select made exact (attn_build.LEAN_EXACT)
LEAN_EXACT = 1
SHORT_LEAN = 1
SHORT_LEAN_MINM = 2
# ... and its second span's index-cache tile has its own buffer, issued before the PDL wait as well (attn_build.SCORES_PRE_A2)
SCORES_PRE_A2 = 1
# the score pass issues its first span's index-cache tile before its PDL wait (attn_build.SCORES_PRE_A); the fused index / kc / mla
# launch triggers the score pass at its first instruction (attn_build.IKM_TF)
SCORES_PRE_A = 1
IKM_TF = 0
MLA_PF = 0
MLA_PF_LONG = 1
# the value projection folded into the MLA's tail (attn_build.MLA_VC): no gemm_vc launch
MLA_VC = 0
# the q_b | wq_b GEMM split over the ranks with the fused-head recipe (attn_build.Q2_SPLIT): the replicated index-query columns are
# computed 1/8 per rank, multicast from the GEMM's epilogue into an index-query gather buffer and polled by the consumer
Q2_SPLIT = 1
# the value projection's K segments at M = 9 (attn_build.VC_SEGS_RG2; 0 = the operator's 32)
VC_SEGS_RG2 = 8
ROOT_AR = 1
# the root CTA width: n8 tiles per CTA at M = 9 (ROOT_NT: 2 = 164 CTAs x 256 threads) and at M <= 8 (ROOT_NT_SMALL: 4 = 82 x 512,
# leaves SMs free for the next kernels' CTAs); the weights are laid out for every width in ROOT_NTS at prepare
ROOT_NT = 2
ROOT_NT_SMALL = 4
ROOT_NTS = (2, 4)
# ROOT_PF (B2): the root kernel also bulk-prefetches this call's later attention weights into L2 right after its own weight loads,
# while the DRAM idles through the root projection, its all-reduce and the latent norms: ROOT_PF_MASK bit 0 = this rank's q_b | wq_b
# tiles (its own q_b columns + its index-query share: ~7 MB), bit 3 = o_proj (25 MB)
ROOT_PF = 0
ROOT_PF_MASK = 9
ROOT_PF_CHUNK = 32768
# NORMS_DIRECT (B4): the latent norm blocks poll their own 8-byte latent pieces straight into registers, with the norm weights /
# position / rope cos-sin loaded BEFORE the poll (attn_build.NORMS_DIRECT) -- no copy into `u`, no barrier, no re-read of `u`
NORMS_DIRECT = 0
# IQ_DIRECT (B4): the index-query blocks poll their word of the index-query gather buffer straight into registers (constants loaded
# before the poll), the index-key blocks load their constants before their PDL wait (attn_build.IQ_DIRECT)
IQ_DIRECT = 0


def prepare(target) -> None:
    """Once per rank, all ranks together: the symmetric seam / candidate buffers, the MoE's push address, the layers' packed
    weights."""
    group = dist.group.WORLD
    dev = target.device
    bufs = SeamBuffers(group, dev)
    cands = CandBuffers(group, dev, bufs.world, candk=1024, threads=MERGE_THREADS, tagged=bool(MERGE_TAGGED),
                        skip_count=bool(MERGE_SKIP_COUNT), kv_pf=int(MERGE_KV_PF), pushed=bool(SEL_PUSH))
    # the attention's output GEMM pushes this rank's partial straight into every rank's seam slot (multicast) and into the
    # local own-copy buffer (attn_build.PUSH_HID, kernels.Bf16Gemm push); the post-attention seam then polls the slots
    attn_build.PUSH_HID = HID
    attn_build.PUSH_LOCAL = int(SEAM_OWN_BUF)
    attn_build.L2_PF = L2_PF
    attn_build.LEAN_SELECT = LEAN_SELECT
    attn_build.NOPACK = NOPACK
    attn_build.GATHER_FUSED = GATHER_FUSED
    attn_build.FUSE_MERGE = FUSE_MERGE
    attn_build.SEL_PUSH = SEL_PUSH
    attn_build.SEL_PUSH_MINM = SEL_PUSH_MINM
    attn_build.SFOLD_RG1 = SFOLD_RG1
    attn_build.FORCED_PLAN = FORCED_PLAN
    attn_build.FORCED_EXIT = FORCED_EXIT
    attn_build.FORCED_TF = FORCED_TF
    attn_build.SCORES_PF_NEXT = SCORES_PF_NEXT
    attn_build.ONE_CHUNK = ONE_CHUNK
    attn_build.LEAN_EXACT = LEAN_EXACT
    attn_build.SHORT_LEAN = SHORT_LEAN
    attn_build.SHORT_LEAN_MINM = SHORT_LEAN_MINM
    attn_build.SCORES_PRE_A2 = SCORES_PRE_A2
    attn_build.SCORES_PRE_A = SCORES_PRE_A
    attn_build.IKM_TF = IKM_TF
    attn_build.MLA_PF = MLA_PF
    _STATE['mla_pf'] = (MLA_PF, MLA_PF_LONG)
    attn_build.MLA_VC = MLA_VC
    attn_build.VC_SEGS_RG2 = VC_SEGS_RG2
    attn_build.Q2_SPLIT = (bufs.world, bufs.rank) if Q2_SPLIT else None
    iq_w = target.cfg.index_heads * target.cfg.index_dim
    gather_v = GatherOp(group, dev, iq_w, 0, 0)                 # the index-query gather buffer (sentinel-filled, multicast-mapped)
    assert gather_v.buf.numel() == attn_build.IQ_GATHER_ROWS * iq_w
    attn_build.MERGE_CANDS = cands
    cands.mc_tensor = torch.tensor([cands.h.multicast_ptr], dtype=torch.int64, device=dev)   # the fused merge's multicast address
    push_attn = torch.tensor([bufs.push_base('attn'), bufs.push_local_base('attn')], dtype=torch.int64, device=dev)
    # the replicated q_a | kv_a GEMM split over the ranks by column tiles; the latent `u` [M, 2624] all-gathered over NVLS
    cfg = target.cfg
    u_width = cfg.q_lora + cfg.kv_lora + cfg.rope
    attn_build.QKV_SPLIT = (bufs.world, bufs.rank)
    t0, t1 = attn_build.qkv_split_tiles(u_width // 16, bufs.world, bufs.rank)
    gather = GatherOp(group, dev, u_width, t0 * 16, (t1 - t0) * 16)
    assert gather.buf.numel() == attn_build.GATHER_ROWS * u_width
    attn_build.ROOT_AR = ROOT_AR
    attn_build.NORMS_DIRECT = NORMS_DIRECT
    attn_build.IQ_DIRECT = IQ_DIRECT
    if ROOT_AR:
        root = RootAR(group, dev, cfg.hidden, u_width, nts=ROOT_NTS)
        for li, lay in enumerate(target.layers):
            root.add_layer(li, lay.qkv.weight)
        _STATE['root'] = root
    moe_op.set_push(dev, bufs.push_base('moe'), bufs.push_local_base('moe') if SEAM_OWN_BUF else 0)
    moe_op.TMA_POLICY = "evict_first"
    moe_op.TMA_POLICY_SHARED = "evict_last"
    moe_op.PUSH16 = False
    moe_op.ROUTE_ASSIGN = 2
    moe_op.G1_SPLIT_OVER = 2
    moe_op.GU_PRE = bool(MOE_GU_PRE)
    _STATE.update(bufs=bufs, cands=cands, seam=SeamOp(bufs), rank=bufs.rank, world=bufs.world, push_attn=push_attn, gather=gather,
                  gather_v=gather_v,
                  packs=[attn_build.LayerPack(target, layer) for layer in target.layers], plans={},
                  cap_slice=target.capacity // bufs.world)
    assert target.capacity % (bufs.world * 64) == 0
    if ROOT_AR and ROOT_PF:
        # the root kernel's L2 prefetch regions per layer (byte address, bytes; whole ROOT_PF_CHUNKs): the packed q_b | wq_b blob is
        # tile-major (16 columns x q_lora per tile), so this rank's tiles are two contiguous runs -- its own q_b columns [0, own) and its
        # index-query share (attn_build Q2_SPLIT) -- and the packed o_proj blob is read whole
        tile_b = 16 * cfg.q_lora * 2
        own_t = target.local_heads * (cfg.nope + cfg.rope) // 16
        i0, i1 = attn_build.qkv_split_tiles(iq_w // 16, bufs.world, bufs.rank)
        tabs = []
        for P in _STATE['packs']:
            q2, o = P.bf['q2'], P.bf['o']
            words = []
            if ROOT_PF_MASK & 1:
                words += [q2.data_ptr(), own_t * tile_b, q2.data_ptr() + (own_t + i0) * tile_b, (i1 - i0) * tile_b]
            if ROOT_PF_MASK & 8:
                words += [o.data_ptr(), (o.numel() * 2) // ROOT_PF_CHUNK * ROOT_PF_CHUNK]
            assert all(w % ROOT_PF_CHUNK == 0 for w in words[1::2])
            tabs.append(torch.tensor(words, dtype=torch.int64, device=dev))
        _STATE['root_pf'] = tabs


def _plan(target, i, M):
    short = target.length + M <= 128 * 1024
    # the forced regime: every row's prefix fits the selection (positions[m] + 1 <= topk for all m: the positions are
    # target.length .. target.length + M - 1), so the selection is the identity -- no score pass, no select
    forced = bool(FORCED_PLAN) and target.length + M <= target.cfg.index_topk
    forced_regime = bool(short) and target.length + M <= target.cfg.index_topk     # every row forced: a host-side regime, as the engines route
    key = (i, M, bool(short), forced, forced_regime)
    plan = _STATE['plans'].get(key)
    if plan is None:
        layer = target.layers[i]
        md = attn_build.metadata(target, layer, M)
        if short:
            # rank=-1/world=1 selects the original contiguous cache-page view;
            # the resulting selection entries are real positions, so no
            # candidate exchange or position de-interleave is needed below.
            cap, rank, world = 128 * 1024, -1, 1
        else:
            cap, rank, world = _STATE['cap_slice'], _STATE['rank'], _STATE['world']
        attn_build.MLA_PF = _STATE['mla_pf'][0] if short else _STATE['mla_pf'][1]
        k = attn_build.kernels_for(md, cap, rank, world, forced=forced, forced_regime=forced_regime)
        S = attn_build.PlanScratch(md, k, target.device)
        # the latent `u` is plan scratch (its address is baked into the push address pair of the gather-fused root GEMM)
        u_width = md['q_lora'] + md['kv_lora'] + md['rope']
        S.u = torch.empty(M * u_width, dtype=torch.bfloat16, device=target.device)
        S.u.view(torch.int32).fill_(0x80008000 - (1 << 32))      # gather form 2 polls the own chunks of `u` (sentinel-filled; refilled per call)
        S.push_u = torch.tensor([_STATE['gather'].mc_base, S.u.data_ptr()], dtype=torch.int64, device=target.device)
        S.dummy = torch.zeros(2, dtype=torch.int64, device=target.device)        # stands in for an unused push address pair
        S.dummy1 = torch.zeros(1, dtype=torch.int64, device=target.device)       # stands in for an unused prefetch table
        S.push_v = torch.tensor([_STATE['gather_v'].mc_base, 0], dtype=torch.int64, device=target.device)   # q2 split: multicast only
        plan = (md, k, S, bool(short), cap)
        _STATE['plans'][key] = plan
    return plan


def _attention(target, i, pre, positions, M):
    """The attention block: this rank's partial `attended` [M, 6144] and the merged selection [M, 2048]; writes this step's
    rows into layer i's two caches."""
    st = _STATE
    P = st['packs'][i]
    layer = target.layers[i]
    md, k, S, short, cap_slice = _plan(target, i, M)
    dev = pre.device
    hidden, q_lora, kv_lora, rope = md['hidden'], md['q_lora'], md['kv_lora'], md['rope']
    H, nope, v_dim, ih, idim, topk = md['local_heads'], md['nope'], md['v_dim'], md['index_heads'], md['index_dim'], md['index_topk']
    u_width, v_width, o_in = q_lora + kv_lora + rope, H * (nope + rope) + ih * idim, H * v_dim
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    kv, ixc = layer.kv, layer.indexer.cache
    x = pre.view(-1)
    kv8 = kv.view(-1).view(FP8)
    kv_words = kv.view(-1).view(i32)
    # 1. q_a | kv_a linear (packed activation), the latent norms + KV row write + index key | gate GEMM
    u = S.u
    if k['nopack']:
        xin = x                                                 # the GEMMs read `pre` row-major (clamp-direct operands)
    else:
        if k['pf_q2']:
            k['pack_qkv'](x, S.qkv_packed, P.pf_q2)             # + the q2 | kc weights' L2 prefetch (L2_PF bit 0)
        else:
            k['pack_qkv'](x, S.qkv_packed)
        xin = S.qkv_packed
    if k.get('root_ar'):
        # the root projection's K slice of every output column, all-reduced in the same kernel; the BF16 latent lands in the local
        # gather buffer the norm blocks poll (+ the B2 L2 prefetch of this call's q2 tiles / o_proj)
        nt = int(ROOT_NT_SMALL) if (ROOT_NT_SMALL and M <= 8) else int(ROOT_NT)
        st['root'](i, x, st['gather'].buf, nt=nt, pf=st['root_pf'][i] if ROOT_PF else None, pf_chunk=ROOT_PF_CHUNK)
    elif k['qkv_ws']:
        # this rank's column tiles of the latent; gather-fused: pushed into every rank's gather buffer (and the local `u`);
        # nopack: the root GEMM's blocks issue the q2 | kc L2 prefetch
        k['gemm_qkv_packed'](P.bf['qkv'], xin, u, S.push_u if k['gather_fused'] else S.dummy,
                             P.pf_q2 if (k['pf_q2'] and k['nopack']) else S.dummy1)
    else:
        k['gemm_qkv_packed'](P.bf['qkv'], xin, u)               # this rank's column tiles of the latent
    if k['qkv_cols'] is not None and not k['gather_fused']:
        st['gather'](u, M)                                      # the other ranks' columns (multicast push + Lamport poll)
    kg = torch.empty(M * (idim + ih), dtype=bf16, device=dev)
    # gather-fused: the norm blocks poll the gather buffer for the whole latent row (every rank's pushes) instead of waiting on `u`
    k['norms_wk'](u, P.nw, P.cos_sin, positions, S.ql_packed, kv8, P.bf['wk'], xin, kg,
                  st['gather'].buf if k['gather_fused'] else u)
    # 2. q_b | wq_b over the producer-packed q latent; index query / key (+ index cache write), absorbed query, query rope
    v = torch.empty(M * v_width, dtype=bf16, device=dev)
    if k['q2_split']:
        k['gemm_q2_packed'](P.bf['q2'], S.ql_packed, v, S.push_v)   # own q_b columns into v; this rank's index-query share multicast
    else:
        k['gemm_q2_packed'](P.bf['q2'], S.ql_packed, v)
    iq8 = torch.empty(k['iq8_len'], dtype=FP8, device=dev)
    gates = torch.empty(M * ih, dtype=f32, device=dev)
    mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
    local_topk = k.get('local_topk', topk)
    sel_storage = torch.empty(M * topk, dtype=i32, device=dev)
    sel_local = sel_storage[:M * local_topk]
    score = torch.empty(M * cap_slice, dtype=i32, device=dev)
    HHF = torch.empty(k['fused_total'], dtype=i32, device=dev)
    if k['q2_split']:
        k['index_kc_mla'](v, kg, P.ln_w, P.ln_b, P.cos_sin, positions, P.fp8_max, iq8, gates, ixc.view(-1).view(FP8),
                          ixc.view(-1).view(f32), P.bf['kc'], mq8, sel_storage, HHF, st['gather_v'].buf)   # + the index-query poll
    else:
        k['index_kc_mla'](v, kg, P.ln_w, P.ln_b, P.cos_sin, positions, P.fp8_max, iq8, gates, ixc.view(-1).view(FP8),
                          ixc.view(-1).view(f32), P.bf['kc'], mq8, sel_storage, HHF)
    # 3. this rank's slice of the prefix: index scores (keys), the slice's top-2048 (virtual indices); nothing in the forced plan
    if k['forced_plan']:
        pass
    elif k['pf_o']:
        k['index_scores'](iq8, gates, ixc.view(-1).view(i32), ixc.view(-1).view(f32), positions, score, HHF, P.pf_o)   # + o | vc L2 prefetch
    else:
        k['index_scores'](iq8, gates, ixc.view(-1).view(i32), ixc.view(-1).view(f32), positions, score, HHF)
    # 4. Long prefixes exchange the eight virtual slices (the merge inside the select launch, or its own launch).  The
    # contiguous short-prefix plan already emitted real positions and can feed MLA directly, avoiding the multicast
    # candidate round trip.
    if k['forced_plan']:
        selection = sel_local.view(M, topk)                   # the identity selection, written by index_kc_mla's forced blocks
    elif short:
        k['topk_fused'](score, positions, sel_local, HHF, kv_words)
        selection = sel_local.view(M, topk)
    else:
        selection = torch.empty(M, topk, dtype=i32, device=dev)
        if k['merge_fused']:
            cb = st['cands']
            k['topk_fused'](score, positions, sel_local, HHF, kv_words, cb.buf, selection.view(-1), cb.mc_tensor, cb.stamps, cb.epoch)
        elif k['sel_push']:
            k['topk_fused'](score, positions, sel_local, HHF, kv_words, st['cands'].mc_tensor)   # + the candidate range push
            st['cands'].merge(M, sel_local, score, positions, cap_slice, selection.view(-1), kv_words, pushed=True)
        else:
            k['topk_fused'](score, positions, sel_local, HHF, kv_words)
            st['cands'].merge(M, sel_local, score, positions, cap_slice, selection.view(-1), kv_words, pushed=False)
    # 5. sparse MLA over the selected rows, value projection, output projection
    compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
    oinp = S.o_in_packed if k['mla_vc'] else compp              # mla_vc: the MLA writes gemm_o's lane-packed operand itself
    if k['mla_pf']:
        k['attn_mla'](mq8, kv_words, selection.view(-1), positions, compp, S.mla_part, S.mla_stat, S.mla_ctr, P.wvc, oinp, P.pf_o)
    else:
        k['attn_mla'](mq8, kv_words, selection.view(-1), positions, compp, S.mla_part, S.mla_stat, S.mla_ctr, P.wvc, oinp)
    if not k['mla_vc']:
        k['gemm_vc_packed_out'](P.bf['vc'], compp, S.o_in_packed)
    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
    if k['o_push']:
        k['gemm_o_packed'](P.bf['o'], S.o_in_packed, attended.view(-1), st['push_attn'])
    else:
        k['gemm_o_packed'](P.bf['o'], S.o_in_packed, attended.view(-1))
    return attended, selection


@torch.inference_mode()
def run(target, i, pre, residual, positions):
    st = _STATE
    layer, mlp, M = target.layers[i], target.layers[i].mlp, pre.shape[0]
    eps = float(target.eps)
    attended, selection = _attention(target, i, pre, positions, M)
    # post-attention seam: all-reduce + residual add + RMSNorm(norm_post) -> the MoE input and residual_out. gemm_o pushed
    # the partial into the slots and the own-copy buffer: no wait on the producer grid, no push phase (pushed / nowait / own_buf)
    normed, residual_out = st['seam']('attn', M, attended, residual, layer.norm_post, eps, pushed=True, trig_late=False,
                                      nowait=True, threads=SEAM_THREADS, sleep_ns=SEAM_SLEEP, own_local=True, own_buf=bool(SEAM_OWN_BUF))
    # MoE: its finalize pushes this rank's partial into the next seam's slots (and the local own-copy buffer)
    hidden = moe_op.run(normed, mlp.router_w, mlp.router_bias, mlp.act_scale_inv,
                        mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
                        mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas,
                        mlp.shared_gate_up.weight, mlp.shared_down.weight)
    # the next layer's input seam: all-reduce + residual add + RMSNorm(next_norm_in) -> pre_next, residual_next
    pre_next, residual_next = st['seam']('moe', M, hidden, residual_out, layer.next_norm_in, eps, pushed=True, trig_late=False,
                                         nowait=True, threads=SEAM_THREADS, sleep_ns=SEAM_SLEEP, own_local=True, own_buf=bool(SEAM_OWN_BUF),
                                         resid_late=True)
    return pre_next, residual_next, selection
