"""One GLM-5.3 shared-indexer MoE layer's decode iteration on eight sm103 GPUs (TP8), CuTe-DSL throughout.

    run(target, i, pre, residual, positions, selection) -> (pre_next, residual_next)     on target.layers[i]

        attended     = attention(pre, positions, selection)            this rank's 8 heads, a partial [M, 6144]
        normed, residual_out = seam(attended, residual, norm_post)      all-reduce + residual add + RMSNorm
        hidden       = moe(normed)                                      routed NVFP4 experts + shared expert, partial
        pre_next, residual_next = seam(hidden, residual_out, layer.next_norm_in)

Several layers (the benchmark's three, called in turn): ``prepare`` builds the symmetric seam / gather buffers once and
the attention operator's weight / metadata dicts per layer and cache plan -- the engine's 128k cache while the context
fits there (ENGINE_CAPACITY, as the reference binds it), the whole cache beyond. The seam and gather buffers and the
MoE's device-side call counter are shared by every layer: a seam's buffer is reused only by the same seam of the next
call, which no rank reaches before every rank has read it (the protocol is the same whether the next call is the same
layer or the next one). PIN_QKV re-prefetches the CURRENT layer's packed qkv blob, i.e. for that layer's next call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.distributed as dist

from .allreduce_norm import HID, SeamBuffers, SeamOp, SpecCfg, GatherOp  # noqa: E402
from .spec_prefetch import SpecPrefetch  # noqa: E402
from .root_ar import RootAR  # noqa: E402
from .attn_noidx.candidate import prenormalized as attn_op  # noqa: E402
from .attn_noidx.candidate import build as attn_build  # noqa: E402
from .attn_noidx import candidate as attn_pkg  # noqa: E402
from . import moe_nvfp4 as moe_op  # noqa: E402

ROWS = tuple(range(1, 10))
# The engine's static cache (glm52.config.SEQUENCE_ROWS): the attention operator runs on a plan for it while the
# context fits there, on the whole target.capacity-row cache beyond.
ENGINE_CAPACITY = 128 * 1024
_STATE: dict = {}
FUSE_ATTN_SEAM = False
FUSE_MOE_SEAM = False
SEAM_NOWAIT = True
SEAM_TRIG_LATE = False
PREFETCH_SEAM = False
PUSH_IN_GEMMO = True
MOE_PUSH = True
# SEAM_OWN_LOCAL: the seam reads this rank's own partial from the producer's output (after a griddepcontrol.wait placed
# behind the remote polls) instead of its own multicast slot, skipping the local visibility of the own push
SEAM_OWN_LOCAL = True
# SEAM_OWN_BUF: the producers also plain-store their sanitized partial into a LOCAL own-copy buffer and the seam polls
# that row like a slot -- no griddepcontrol.wait on the producer grid, no multicast round trip for the own copy. Must be
# set before prepare() (the push GEMM is compiled with the local store). Implies SEAM_OWN_LOCAL.
SEAM_OWN_BUF = False
PREFETCH_MOE = False
NPF = 16
# SEAM_MINB: launch bound of the seam kernels (min CTAs per SM -> register cap) so a seam CTA can co-reside with a
# MoE CTA and start polling before the MoE's CTAs exit (0 = none, 2 = <= 85 registers at 384 threads)
SEAM_MINB = 0
# MOE_EVICT_FIRST: the MoE's weight TMA streams carry an L2 evict_first hint (the operator's default, tuned for a
# harness that flushed L2 between calls); False = no hint (this harness does not flush: lines can survive to the
# next replay, 100 MB working set at M = 1 against a 126 MB L2)
MOE_EVICT_FIRST = True
MOE_EXPERT_EVICT_LAST_MAXM = 0
# MOE_LARGE_POLICY: the routed experts' L2 policy for M >= MOE_LARGE_MINM: 0 = the operator's evict_first, 1 = evict_last
# (the same experts are read again by the next back-to-back candidate replay: half of the harness's samples), 2 = none
MOE_LARGE_POLICY = 0
MOE_LARGE_MINM = 6
# MOE_G1_SPLIT_OVER: the G1 split-K factor when 4 * nu unique-expert tiles exceed the operator's one-wave budget (M = 9:
# 160 items on 148 CTAs = two ~8 us waves); 0 = the operator's S = 1, 2 / 3 = split anyway (moe_nvfp4.G1_SPLIT_OVER)
MOE_G1_SPLIT_OVER = 2
# MOE_G1_SPLIT_MAX_M1: the cap on the G1 split-K factor at M = 1 (the operator's 6 -> S = 3: 96 G1 items + 32 GU + 24 SD
# exceed the 148 CTAs, so the 96 tickets' W2 streams start only when G1 items finish; 2 -> S = 2: 64 items, 28 tickets
# resident from the start, same bytes over the same HBM-bound window)
MOE_G1_SPLIT_MAX_M1 = 6
# MOE_G1_BUDGET: the operator's one-wave item budget for the G1 split-K choice (124 = 148 SMs - 24 GU items; a larger
# budget keeps S = 2 up to more unique experts, e.g. 172 -> S = 2 until nu = 21 instead of 15)
MOE_G1_BUDGET = 124
MOE_SHARED_EVICT_LAST = True
SEAM_T256 = False
SEAM_SEQ = False
# SEAM_T768: 768-thread row CTAs (one 16-byte chunk per thread: half the per-thread chain of the 384-thread CTA)
SEAM_T768 = True
# SEAM_LIGHT / SEAM_SLEEP: light polling (SEAM_LIGHT threads per slot spin on one chunk each while the data is in
# flight, then one full pass) and the backoff of the leftover re-poll in ns
SEAM_LIGHT = 0
SEAM_SLEEP = 32
# MOE_READY_WAIT: the MoE kernel starts on the post-attention seam's rows when the seam's row CTAs have published
# them (a release counter), instead of griddepcontrol.wait on the seam grid's completion
MOE_READY_WAIT = False
# ATTN_UKS_DSMEM: the root GEMM's split-K combine over DSMEM in a cluster of 3 (the operator's round-26 variant; its
# chained-graph hang needs the standalone entry's appended norm CTAs, which the pre-normalized entry has not)
ATTN_UKS_DSMEM = False
# ATTN_UKS_PAR: the split-K combine loads its partial planes in parallel (operator knob uks_par)
ATTN_UKS_PAR = False
# SPEC_PREFETCH: a side-stream kernel at the top of the iteration predicts the MoE's experts from the residual
# stream (router on RMSNorm(residual) * norm_post) and prefetches their NVFP4 weights into L2 during the attention
# (rows M <= SPEC_MAX_M; SPEC_NEXP experts per row)
SPEC_PREFETCH = False
SPEC_MAX_M = 2
SPEC_NEXP = 8
# MOE_PUSH16: the MoE finalize pushes 16-byte multicast chunks (lane pairs) instead of 8-byte ones
MOE_PUSH16 = False
MOE_ROUTE_ASSIGN = 2
MOE_ROUTE_ASSIGN_SMALL_VALUE = 1
MOE_ROUTE_ASSIGN_SMALL = False
# SEAM_SPLIT_A / SEAM_SPLIT_B: the seam rows split over this many CTAs (a cluster; allreduce_norm.SeamSplitKernel) --
# one 16-byte slot chunk per thread, so a poll pass is 12 KB instead of 96 KB per CTA. 0 = the one-CTA-per-row kernel.
# SEAM_RESID_LATE: seam B loads residual_out behind the griddepcontrol.wait that precedes its own-partial read
SEAM_SPLIT_A = 0
SEAM_SPLIT_B = 0
SEAM_RESID_LATE = True
# SEAM_XGLOBAL: the split kernel's cross-CTA sum-of-squares exchange through global memory (no cluster launch) instead
# of DSMEM inside a cluster
SEAM_XGLOBAL = 0
# SPEC2: speculative expert prefetch v2 -- SPEC2_CTAS extra CTAs of the post-attention seam kernel that, AFTER this
# rank's gemm_o has completed (griddepcontrol.wait), predict the MoE's experts from RMSNorm(residual) * norm_post and
# bulk-prefetch the MoE's static weights (router_w, shared gate_up) and then the predicted experts' NVFP4 weights into
# L2, up to SPEC2_BUDGET_MB per call -- in the HBM-idle window of the seam's poll and the MoE's routing phase
SPEC2 = False
SPEC2_CTAS = 32
SPEC2_BUDGET_MB = 40
SPEC2_NEXP = 8
SPEC2_STATIC = True
SPEC2_EVICT_FIRST = True
# PIN_*: the attention operator's packed weight blobs re-promoted to L2 evict_last every call by the seam-B kernel's
# row threads (cp.async.bulk.prefetch.L2 with the evict_last policy; L2 hits in steady state), so the next call's
# attention streams them from L2 instead of HBM: qkv 32 MB (replicated on every rank), q_b 8.4 MB, o 25 MB
PIN_QKV = True
PIN_QB = False
PIN_O = False
PIN_CTAS = 64                 # prefetch CTAs appended to the seam-B kernel (one CTA pinning 32 MB alone took ~120 us)
# PIN_MODE: 1 = cp.async.bulk.prefetch.L2 with the evict_last hint (droppable: NCU still saw 18% of the blob come from
# DRAM, and a probe recovered only half of a demand read's gain), 2 = ld.global.L2::cache_hint demand loads
PIN_MODE = 1
# PIN_WAIT: the pin CTAs wait for the MoE grid before re-reading (their grid launches at the MoE's top via PDL)
PIN_WAIT = False
# QKV_SPLIT: the replicated q_a | kv_a root GEMM (32 MB of weight, the same on every rank) is split over the 8 ranks by
# column tiles (6 or 5 of 41 per rank) and the latent `u` all-gathered with an NVLS multicast push + Lamport poll
# (allreduce_norm.GatherKernel) between the root GEMM and gemm_q2. Must be set before prepare().
QKV_SPLIT = True
# QKV_KSPLIT: the root GEMM's split-K factor (the operator's 3 = 123 CTAs at the full width; with the N-split each rank
# has only 5-6 column tiles, so more K splits put more CTAs on the 4.7 MB stream: 6 -> 30-36 CTAs, 8 -> 40-48)
QKV_KSPLIT = 6
# QKV_SPLIT_PUSH: v2 -- the push from the root GEMM's epilogue (per finished tile) instead of from the gather kernel
QKV_SPLIT_PUSH = False
QKV_SPLIT_FUSE = False
# ROOT_AR: the q_a | kv_a root projection split over the ranks by K (each rank multiplies its 768-wide slice of the
# hidden columns for all 2624 outputs) and all-reduced inside the same kernel (solution/root_ar.py: mma.sync with the
# weights loaded before the PDL wait, FP32 partials multicast from the epilogue, the eight summed in rank order) --
# in place of QKV_SPLIT's UMMA split-K GEMM + gather kernel. The qkv blob pins (PIN_QKV) are off with it.
ROOT_AR = True
# ROOT_NT: n8 tiles per root CTA (2: 164 CTAs x 256 threads, 4: 82 x 512 -- leaves SMs free for the next kernels' CTAs
# that need a whole SM's shared memory; the weights are laid out for every width in ROOT_NTS at prepare);
# ROOT_EVL: the root weights' loads carry an L2 evict_last hint
ROOT_NT = 2
ROOT_NTS = (2, 4)
ROOT_EVL = False
# ROOT_NT_SMALL: the root CTA width for M <= 8 (the fused kcq attention chain), ROOT_NT for M = 9 (0 = ROOT_NT always)
ROOT_NT_SMALL = 4
# ROOT_PF: the root kernel also bulk-prefetches this call's later attention weights into L2 right after its own weight
# loads (the plan's packed blobs selected by ROOT_PF_MASK: 1 q2 = q_b 8.4 MB, 2 kc / 4 vc = w_kc / w_vc 1.5 MB each,
# 8 o = o_proj 25 MB), while the DRAM idles through the root projection, the all-reduce and the latent norms
ROOT_PF = True
ROOT_PF_MASK = 9
ROOT_PF_CHUNK = 32768
MOE_SETUP_EARLY = True
ATTN_IKET = False
# SEAM_TIMING: diagnostic -- the seam kernels store %globaltimer stamps (start, push issued, slots complete, end) per
# row CTA; seam_stats() returns them. Must be set before prepare().
SEAM_TIMING = False


def prepare(target) -> None:
    """Once per rank, all ranks together: the symmetric seam buffers and every layer's attention argument dicts."""
    # `layer`: the first layer, whose tensors only the off-by-default PREFETCH_MOE / SPEC_PREFETCH / SPEC2 paths read
    layer, cfg, m = target.layers[0], target.cfg, target
    group = dist.group.WORLD
    bufs = SeamBuffers(group, target.device)
    # the producers push their partials straight into the seam buffers: gemm_o's epilogue (attention) and the MoE
    # kernel's finalize, each at the multicast address of this rank's slot
    attn_build.PUSH_HID = HID
    # gemm_o's CTAs also L2-prefetch the MoE's input-independent BF16 weights after their push (PREFETCH_MOE)
    mlp = layer.mlp
    regions = [mlp.router_w, mlp.shared_gate_up.weight, mlp.shared_down.weight] if PREFETCH_MOE else []
    attn_build.PUSH_NPF = len(regions)
    attn_build.PUSH_LOCAL = int(SEAM_OWN_BUF)
    words = [bufs.push_base('attn')] + ([bufs.push_local_base('attn')] if SEAM_OWN_BUF else [])
    for t in regions:
        words += [t.data_ptr(), t.numel() * t.element_size()]
    attn_pkg.PUSH_ADDR = torch.tensor(words, dtype=torch.int64, device=target.device)
    moe_op.set_push(target.device, bufs.push_base('moe'), bufs.push_local_base('moe') if SEAM_OWN_BUF else 0)
    # the attention operator's weights dict (views of the layer's tensors) and one metadata dict per row count,
    # exactly as glm52/blocks/attention.py::AttnShared._bind_nvfp4 builds them; the operator keys its plan cache on
    # the weights dict's identity, so one dict per M, kept alive here
    # (per layer and cache plan: `attn[i, capacity]` = (weights dicts by M, metadata dicts by M, caches))
    attn = {}
    for i, lay in enumerate(target.layers):
        for cap in sorted({min(ENGINE_CAPACITY, m.capacity), m.capacity}):
            w = {'qkv': {'weight': lay.qkv.weight}, 'q_b': {'weight': lay.q_b.weight},
                 'o_proj': {'weight': lay.o_proj.weight}, 'q_norm': lay.q_norm, 'k_norm': lay.k_norm,
                 'w_kc': lay.w_kc, 'w_vc': lay.w_vc, 'cos_sin': m.cos_sin[:cap], 'norm_in': lay.norm_in}
            common = dict(hidden=cfg.hidden, q_lora=cfg.q_lora, kv_lora=cfg.kv_lora, rope=cfg.rope, nope=cfg.nope,
                          v_dim=cfg.v_dim, local_heads=m.local_heads, softmax_scale=float(m.softmax_scale),
                          eps=float(m.eps), capacity=cap, page_size=m.page_size, context=cap)
            attn[i, cap] = ({M: dict(w) for M in ROWS}, {M: dict(common, M=M, topk=cfg.index_topk) for M in ROWS},
                            {'kv': lay.kv[:cap]})
    moe_op.set_timing(target.device, SEAM_TIMING)
    if ATTN_IKET:
        attn_build.TUNE['iket'] = 1
    attn_build.TUNE['qkv_ksplit'] = int(QKV_KSPLIT)
    # qkv split (QKV_SPLIT): this rank's column tiles of the root GEMM and the gather of the others'
    if QKV_SPLIT:
        width = cfg.q_lora + cfg.kv_lora + cfg.rope
        t0, t1 = attn_build.qkv_split_tiles(width // 64, bufs.world, bufs.rank)
        attn_build.QKV_SPLIT_WORLD, attn_build.QKV_SPLIT_RANK = bufs.world, bufs.rank
        attn_build.QKV_SPLIT_PUSH = int(QKV_SPLIT_PUSH or QKV_SPLIT_FUSE)
        attn_build.QKV_SPLIT_FUSE = int(QKV_SPLIT_FUSE)
        gather = GatherOp(group, target.device, width, t0 * 64, (t1 - t0) * 64, pushed=bool(QKV_SPLIT_PUSH or QKV_SPLIT_FUSE))
        attn_pkg.GATHER_HOOK = gather
        attn_pkg.GATHER_ADDR = torch.tensor([gather.mc_base, gather.local_base], dtype=torch.int64, device=target.device)
        _STATE['gather'] = gather
    # speculative prefetch v2 (SPEC2): the expert weight regions (byte address, per-expert byte stride) and the static
    # regions' addresses, as one Int64[10] tensor; the per-expert / static 4 KB chunk counts are compile-time
    regs, chunks = [], []
    for t in (mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale):
        assert t.is_contiguous() and t.shape[0] == 256
        stride = t.numel() * t.element_size() // 256
        assert stride % 4096 == 0, stride
        regs += [t.data_ptr(), stride]
        chunks.append(stride // 4096)
    statics = (mlp.router_w, mlp.shared_gate_up.weight)
    regs += [t.data_ptr() for t in statics]
    static_chunks = tuple((t.numel() * t.element_size()) // 4096 for t in statics) if SPEC2_STATIC else (0, 0)
    _STATE['spec2'] = (tuple(chunks), static_chunks, torch.tensor(regs, dtype=torch.int64, device=target.device))
    if ROOT_AR:
        width = cfg.q_lora + cfg.kv_lora + cfg.rope
        root = RootAR(group, target.device, cfg.hidden, width, nts=ROOT_NTS)
        for i, lay in enumerate(target.layers):
            root.add_layer(i, lay.qkv.weight)
        _STATE['root'] = root
    _STATE.update(
        bufs=bufs,
        seam=SeamOp(bufs, timing=SEAM_TIMING),
        attn=attn,
        dummy=torch.zeros(16, dtype=torch.int32, device=target.device),
        ready=torch.zeros(1, dtype=torch.int32, device=target.device),     # the seam -> MoE release counter
        spec=SpecPrefetch(mlp, layer.norm_post, float(target.eps), target.device, nexp_cap=SPEC_NEXP),
    )


@torch.inference_mode()
def run(target, i, pre, residual, positions, selection):
    st = _STATE
    layer, M = target.layers[i], pre.shape[0]
    mlp = layer.mlp
    cap = ENGINE_CAPACITY if target.length + M <= ENGINE_CAPACITY else target.capacity
    attn_w, attn_md, caches = st['attn'][i, cap]
    eps = float(target.eps)
    dev = pre.device
    bufs = st['bufs']
    spec2 = None
    if SPEC2 and PUSH_IN_GEMMO and not FUSE_ATTN_SEAM:
        chunks, static_chunks, regions = st['spec2']
        cfg = SpecCfg(SPEC2_CTAS, chunks, static_chunks if SPEC2_STATIC else (0, 0), SPEC2_BUDGET_MB * 256, eps,
                      nexp=SPEC2_NEXP, evict_first=SPEC2_EVICT_FIRST)
        spec2 = (cfg, mlp.router_w, mlp.router_bias, regions)
    # 0. speculative expert prefetch on a side stream (joined before the return): overlaps the attention block
    join = st['spec'].launch(residual) if (SPEC_PREFETCH and M <= SPEC_MAX_M) else None
    # 1. attention block over the shared selection; its output GEMM pushes this rank's partial [M, 6144] into every
    #    rank's slot buffer (multicast). The post-attention seam (all-reduce + residual add + RMSNorm(norm_post)) runs
    #    either in gemm_o's last M CTAs or as its own kernel: `normed` is the MoE input, `residual_out` the residual
    #    stream after the attention.
    attn_build.PUSH_SEAM_WORLD = bufs.world if FUSE_ATTN_SEAM else 0
    attn_build.PUSH_HID = HID if PUSH_IN_GEMMO else 0
    moe_op.set_push(target.device, bufs.push_base('moe') if MOE_PUSH else 0, bufs.push_local_base('moe') if SEAM_OWN_BUF else 0)
    root = st.get('root') if ROOT_AR else None
    nt = int(ROOT_NT_SMALL) if (ROOT_NT_SMALL and M <= 8) else int(ROOT_NT)
    evl = bool(ROOT_EVL)
    pfr = st.setdefault('pfr', {}).get((i, M, cap, ROOT_PF_MASK, ROOT_PF_CHUNK)) if ROOT_PF else None
    attn_pkg.ROOT_HOOK = ((lambda x, u, MP: root(i, x, u, MP, nt=nt, evl=evl, pf=pfr, pf_chunk=ROOT_PF_CHUNK))
                          if root is not None else None)
    attn_build.TUNE['uks_dsmem'] = int(ATTN_UKS_DSMEM)
    attn_build.TUNE['uks_par'] = int(ATTN_UKS_PAR)
    if FUSE_ATTN_SEAM:
        normed = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        residual_out = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        attn_pkg.SEAM_ARGS = (bufs.slots['attn'], residual.view(-1), layer.norm_post, residual_out.view(-1),
                              normed.view(-1), st['dummy'][:1])
        attn_op.run_attention({'pre': pre, 'positions': positions, 'selection': selection},
                              attn_w[M], caches, attn_md[M])
    else:
        attended = attn_op.run_attention({'pre': pre, 'positions': positions, 'selection': selection},
                                         attn_w[M], caches, attn_md[M])
        normed, residual_out = st['seam']('attn', M, attended, residual, layer.norm_post, eps, pushed=PUSH_IN_GEMMO,
                                          prefetch=(mlp.router_w, mlp.shared_gate_up.weight) if PREFETCH_SEAM else (),
                                          npf=NPF, trig_late=SEAM_TRIG_LATE, nowait=SEAM_NOWAIT and PUSH_IN_GEMMO,
                                          min_blocks=SEAM_MINB,
                                          threads=768 if SEAM_T768 else (256 if SEAM_T256 else 384), seq=SEAM_SEQ,
                                          light=SEAM_LIGHT, sleep_ns=SEAM_SLEEP, own_local=SEAM_OWN_LOCAL and PUSH_IN_GEMMO,
                                          ready=st['ready'] if MOE_READY_WAIT else None,
                                          split=SEAM_SPLIT_A if PUSH_IN_GEMMO else 0,
                                          xmode='global' if SEAM_XGLOBAL else 'dsmem', spec=spec2,
                                          own_buf=SEAM_OWN_BUF and SEAM_OWN_LOCAL and PUSH_IN_GEMMO,
                                          refill=((st['gather'].buf, st['gather'].width, max(M, attn_build.TUNE['m1_rows']) if M == 1 else M)
                                                  if (QKV_SPLIT and QKV_SPLIT_FUSE) else ()))
    # 2. MoE block; its finalize pushes this rank's partial. The next layer's input seam (all-reduce + residual add +
    #    RMSNorm(next_norm_in) -> pre_next, residual_next) runs in the MoE kernel's tail or as its own kernel.
    if FUSE_MOE_SEAM:
        pre_next = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        residual_next = torch.empty(M, HID, dtype=torch.bfloat16, device=dev)
        moe_op.run(normed, mlp.router_w, mlp.router_bias, mlp.act_scale_inv,
                   mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
                   mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas,
                   mlp.shared_gate_up.weight, mlp.shared_down.weight,
                   seam=(bufs.slots['moe'], residual_out, layer.next_norm_in, pre_next, residual_next, eps))
        if join is not None:
            torch.cuda.current_stream(dev).wait_event(join)
        return pre_next, residual_next
    moe_op.TMA_POLICY = ("evict_last" if M <= MOE_EXPERT_EVICT_LAST_MAXM else "evict_first") if MOE_EVICT_FIRST else "none"
    if M >= MOE_LARGE_MINM and MOE_LARGE_POLICY:
        moe_op.TMA_POLICY = {1: "evict_last", 2: "none"}[MOE_LARGE_POLICY]
    moe_op.TMA_POLICY_SHARED = "evict_last" if MOE_SHARED_EVICT_LAST else "none"
    moe_op.PUSH16 = bool(MOE_PUSH16)
    moe_op.ROUTE_ASSIGN = int(MOE_ROUTE_ASSIGN_SMALL_VALUE if (MOE_ROUTE_ASSIGN_SMALL and M <= 5) else MOE_ROUTE_ASSIGN)
    moe_op.G1_SPLIT_OVER = int(MOE_G1_SPLIT_OVER)
    moe_op.G1_SPLIT_MAX = int(MOE_G1_SPLIT_MAX_M1) if M == 1 else 6
    moe_op.G1_SPLIT_BUDGET = int(MOE_G1_BUDGET)
    moe_op.SETUP_EARLY = bool(MOE_SETUP_EARLY)
    hidden = moe_op.run(normed, mlp.router_w, mlp.router_bias, mlp.act_scale_inv,
                        mlp.w13, mlp.w13_scale, mlp.w2, mlp.w2_scale,
                        mlp.g1_scale_c, mlp.g1_alphas, mlp.g2_alphas,
                        mlp.shared_gate_up.weight, mlp.shared_down.weight,
                        ready=st['ready'] if (MOE_READY_WAIT and not FUSE_ATTN_SEAM) else None)
    pins = _pinned_blobs(M, attn_w[M]) if ((PIN_QKV and not ROOT_AR) or PIN_QB or PIN_O) else ()
    pre_next, residual_next = st['seam']('moe', M, hidden, residual_out, layer.next_norm_in, eps, pushed=MOE_PUSH,
                                         trig_late=SEAM_TRIG_LATE, nowait=SEAM_NOWAIT and MOE_PUSH, min_blocks=SEAM_MINB,
                                         threads=768 if SEAM_T768 else (256 if SEAM_T256 else 384), seq=SEAM_SEQ,
                                          light=SEAM_LIGHT, sleep_ns=SEAM_SLEEP, own_local=SEAM_OWN_LOCAL and MOE_PUSH,
                                          reset_ready=st['ready'] if (MOE_READY_WAIT and not FUSE_ATTN_SEAM) else None,
                                          split=SEAM_SPLIT_B if MOE_PUSH else 0, resid_late=SEAM_RESID_LATE,
                                          xmode='global' if SEAM_XGLOBAL else 'dsmem',
                                          own_buf=SEAM_OWN_BUF and SEAM_OWN_LOCAL and MOE_PUSH, pin=pins,
                                          npf=PIN_CTAS if pins else 0, pin_mode=PIN_MODE, pin_wait=PIN_WAIT)
    if join is not None:
        torch.cuda.current_stream(dev).wait_event(join)
    pkey = (i, M, cap, ROOT_PF_MASK, ROOT_PF_CHUNK)
    if ROOT_PF and pkey not in st.setdefault('pfr', {}) and not torch.cuda.is_current_stream_capturing():
        # the plan exists once the attention ran: its packed blobs for the next calls' root-kernel prefetch (a setup-time
        # tensor of addresses, made on the first eager call of each (layer, M, plan); graph replays only read it)
        blobs = _plan_blobs(M, attn_w[M], tuple(n for b, n in ((1, 'q2'), (2, 'kc'), (4, 'vc'), (8, 'o')) if ROOT_PF_MASK & b))
        if blobs:
            words = []
            for t in blobs:
                words += [t.data_ptr(), (t.numel() * t.element_size()) // ROOT_PF_CHUNK * ROOT_PF_CHUNK]
            st['pfr'][pkey] = torch.tensor(words, dtype=torch.int64, device=dev)
    return pre_next, residual_next


def _plan_blobs(M, weights, names):
    """The attention plan's packed weight blobs `names` (those it has), once the plan exists (the pre-normalized entry
    keeps its M > 1 plans in its own module dict, the padded single-row ones in the package's _PLANS_M1)."""
    plans = attn_pkg._PLANS_M1 if M == 1 else attn_op._PLANS
    plan = None
    for p in plans.values():
        if p.owner is weights:
            plan = p
    if plan is None:
        return ()
    return tuple(plan.bf[n] for n in names if plan.bf.get(n) is not None)


def _pinned_blobs(M, weights):
    """The attention plan's packed weight blobs selected by PIN_* (the plan exists: the attention ran this call)."""
    plans = attn_pkg._PLANS_M1 if M == 1 else attn_pkg._PLANS
    plan = None
    for p in plans.values():
        if p.owner is weights:
            plan = p
    if plan is None:
        return ()
    out = []
    for name, on in (('qkv', PIN_QKV), ('q2', PIN_QB), ('o', PIN_O)):
        t = plan.bf.get(name) if on else None
        if t is not None:
            out.append(t)
    return tuple(out)


def moe_stamps():
    """Diagnostic (SEAM_TIMING): the MoE finalize pushes' %globaltimer stamps per W2 row block [12] of the last call."""
    return moe_op.finalize_stamps(_STATE['bufs'].device)[:12].clone()


def seam_stats(name='moe'):
    """Diagnostic (SEAM_TIMING): the last `name` seam kernel's per-row stamps [MAXR, 16] ('attn': post-attention, 'moe':
    the next layer's input seam) -- columns 0..3 = start, push issued, slots complete, end; 8 + r = the first time rank
    r's slot read valid (thread 0's chunks) -- in ns of %globaltimer."""
    return _STATE['seam'].stamps(name).view(-1, 16).clone()
