"""    prepare(draft)                     collective, once: weights re-laid out, symmetric seam buffers, kernels compiled
    run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table) -> (hidden [M, 6144], selection)
"""
from __future__ import annotations

import os

import torch

from .mtpk import attn, common, eh, finorm, gemm, moe, seam

H = 6144
MMAX = 128
# sglang custom_all_reduce_v2's eager SM100 world-8 config: 1shot_push up to 0.75 MB, NVLS 2shot_pull beyond
ONESHOT_MAX_BYTES = 768 * 1024
# the input RMSNorm in the gather seam / the head norm in the output seam (seam._cute_rmsnorm: FlashInfer's CuTe
# kernels' bits) instead of the separate finorm kernels
FUSE_NORMS = int(os.environ.get("MTP_FUSE_NORMS", "1"))
# the post-attention seam's two-shot exchange from this many rows (seam.Reduce2; numerically the same as one-shot)
REDUCE2_MIN = int(os.environ.get("MTP_REDUCE2_MIN", "33"))
_STATE = {}


def _addr(t):
    return int(t.data_ptr())


def _fake_args(obj, cute, Int32, Int64):
    """Placeholder arguments for compiling a kernel object's __call__ from its annotations (a GPU tensor first, so
    the TVM-FFI environment stream is found; Int64 addresses and Int32 scalars after it)."""
    import inspect
    fn = type(obj).__call__
    fn = getattr(fn, '__wrapped__', fn)
    args = []
    for name, par in inspect.signature(fn).parameters.items():
        if name in ('self', 'stream'):
            continue
        ann = str(par.annotation)
        if 'Tensor' in ann:
            args.append(cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,),
                                                              assumed_align=16))
        else:
            args.append(Int64(0) if 'Int64' in ann else Int32(1))
    return args


def _compile_addr(obj):
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(obj, *_fake_args(obj, cute, Int32, Int64), stream,
                        options=f"--enable-tvm-ffi --gpu-arch {common.ARCH}")


class _State:
    pass


def _gemm_fn(st, key, factory, out_f32=False):
    fn = st.gemms.get(key)
    if fn is None:
        from cutlass import BFloat16, Float32, Int32
        g = factory()
        fn = common.compile_fn(g, common.flat(BFloat16), common.flat(BFloat16),
                               common.flat(Float32 if out_f32 else BFloat16), Int32(1))
        st.gemms[key] = fn
    return fn


def _build(draft):
    from cutlass import BFloat16, Float32, Int32
    tp, layer, dev = draft.tp, draft.layer, draft.device
    assert draft.cfg.hidden == H and draft.local_heads == 8 and tp.world == 8
    st = _State()
    st.rank = tp.rank
    st.eps = float(draft.eps)
    st.scale = float(draft.softmax_scale)
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    z = lambda *s, dt=bf16: torch.zeros(*s, dtype=dt, device=dev)
    attn.setup(dev)
    st.sms = torch.cuda.get_device_properties(dev).multi_processor_count
    # ---------------- weights
    st.pack = attn.LayerPack(layer)
    full = draft.eh_proj_full
    assert full.shape == (H, 2 * H) and full.dtype == bf16
    st.w_eh = gemm.tile_weights(full[768 * st.rank: 768 * (st.rank + 1)].contiguous())
    mlp = layer.mlp
    assert mlp.router_w.shape == (moe.E, H) and mlp.shared_gate_up.weight.shape == (2 * moe.INTER, H)
    st.w_router = mlp.router_w.contiguous()                                  # the SIMT router (M <= 16)
    st.w_router_t = gemm.tile_weights(st.w_router)
    st.w_sh = gemm.tile_weights(mlp.shared_gate_up.weight.contiguous())
    st.bias = mlp.router_bias.float().contiguous()
    st.W1t, st.W2t = moe.pack_experts(mlp, dev)
    st.embed = draft.embed
    assert st.embed.is_contiguous() and st.embed.dtype == bf16
    st.enorm, st.hnorm = draft.enorm.contiguous(), draft.hnorm.contiguous()
    st.norm_in, st.norm_post = layer.norm_in.contiguous(), layer.norm_post.contiguous()
    st.head_norm = draft.head_norm.contiguous()
    st.cos_sin = draft.cos_sin.contiguous()
    # ---------------- buffers (M <= 128)
    st.combined = z(MMAX, 2 * H)
    st.eh_out = z(MMAX, 768)
    st.x0, st.pre, st.attended = z(MMAX, H), z(MMAX, H), z(MMAX, H)
    st.x1, st.normed = z(MMAX, H), z(MMAX, H)
    st.rs = z(MMAX, 768, dt=f32)
    st.meta = z(moe.META, dt=i32)
    st.explist = z(moe.NEX + 3, dt=i32)
    st.seg = z(moe.NEX + 3, dt=i32)
    st.cnt = z(moe.NEX + 3, dt=i32)
    st.slot_tok = z(moe.SLOTS, dt=i32)
    st.tab = z(moe.TAB, dt=i32)
    st.h = z(moe.SLOTS, moe.INTER)
    st.y = z(moe.SLOTS, H)
    st.dummy = z(4, dt=i32)
    st.outs = {}
    st.bufs = seam.Buffers(tp, dev)
    # ---------------- kernels (shape-generic ones now; the M-bucketed GEMMs on first use)
    st.f_ehnorm = _compile_addr(eh.EhNorm(st.eps))
    st.f_gather = _compile_addr(seam.Seam("gather", st.rank, st.eps, fuse_norm=bool(FUSE_NORMS)))
    st.f_reduce = {}
    for Mh in (4, 16, 20, 40, 80):              # one-shot / two-shot x the four reduction trees (seam.tree_for)
        key = (Mh <= 10, seam.tree_for(Mh))
        st.f_reduce[key] = _compile_addr(seam.Seam("reduce", st.rank, st.eps, Mh))
    st.f_reduce2 = {}
    for Mh in (16, 20, 40, 80):                 # the two-shot exchange (M >= REDUCE2_MIN) x its arithmetic / trees
        st.f_reduce2[seam.tree_for(Mh)] = _compile_addr(seam.Reduce2(st.rank, st.eps, Mh))
    st.f_final = _compile_addr(seam.Seam("final", st.rank, st.eps, fuse_norm=bool(FUSE_NORMS)))
    st.f_final_mc = _compile_addr(seam.FinalMC2(st.eps, fuse_norm=bool(FUSE_NORMS)))
    st.f_rmsnorm = finorm.compile_rmsnorm(H)
    st.f_addnorm = finorm.compile_fused_add_rmsnorm(H)
    st.f_route = _compile_addr(moe.Route(float(draft.cfg.routed_scale)))
    st.f_router = common.compile_fn(moe.RouterSimt(), common.flat(BFloat16), common.flat(BFloat16),
                                    common.flat(Float32), Int32(1))
    fl = common.flat
    st.grouped = {}
    st.gemms = {}
    return st


def prepare(draft):
    _STATE[id(draft)] = _build(draft)
    torch.cuda.synchronize()


def _get(draft):
    st = _STATE.get(id(draft))
    if st is None:
        st = _STATE[id(draft)] = _build(draft)
    return st


def _outputs(st, M, dev):
    o = st.outs.get(M)
    if o is None:
        o = (torch.empty(M, H, dtype=torch.bfloat16, device=dev), torch.empty(M, 2048, dtype=torch.int32, device=dev))
        st.outs[M] = o
    return o


def _eh_gemm(st, M):
    S = 3 if M <= 100 else 1
    return _gemm_fn(st, ("eh_g", S), lambda: gemm.GemmSwapAB(768, 2 * H, 2 * H, 2 * H, 768, 16, S, wtiled=True,
                                                             push=0, max_stages=attn.MAXSTG, mgroup=True))


def _eh(st, ids, hid, M):
    """embedding + enorm | hnorm, this rank's eh_proj columns, the all-gather + input RMSNorm -> st.x0, st.pre."""
    d, A, b = st.dummy, _addr, st.bufs
    st.f_ehnorm(d, A(ids), A(hid), A(st.embed), A(st.enorm), A(st.hnorm), A(st.combined), M)
    _eh_gemm(st, M)(st.w_eh.view(-1), st.combined.view(-1), st.eh_out.view(-1), M)
    st.f_gather(d, A(st.eh_out), b.mc("gather"), b.local("gather"), 0, A(st.norm_in), A(st.x0), A(st.pre), 0, M)
    if not FUSE_NORMS:
        st.f_rmsnorm(st.x0[:M], st.norm_in, st.pre[:M], M, st.eps)


def _attention(st, layer, positions, out_cache_loc, seq_lens, block_table, selection, M):
    """the attention block (this rank's heads; replicated indexer / selection; both caches written) -> st.attended."""
    attn.run(st.pack, layer, st.cos_sin, st.eps, st.scale, st.pre[:M], positions, out_cache_loc, seq_lens,
             block_table, st.attended[:M], selection)


def _post(st, M):
    """post-attention seam: st.attended (+ st.x0) -> st.x1, st.normed (one-shot exchange below REDUCE2_MIN rows,
    two-shot above: the same bits)."""
    d, A, b = st.dummy, _addr, st.bufs
    if M >= REDUCE2_MIN:
        st.f_reduce2[seam.tree_for(M)](d, A(st.attended), b.local("rs"), *b.peers("rs"), b.mc("x1g"), b.local("x1g"),
                                       A(st.x0), A(st.norm_post), A(st.x1), A(st.normed), M)
    else:
        st.f_reduce[(M <= 10, seam.tree_for(M))](d, A(st.attended), b.mc("reduce"), b.local("reduce"), A(st.x0),
                                                 A(st.norm_post), A(st.x1), A(st.normed), 0, M)


SPLIT_SH = {4: 3, 5: 3, 16: 3, 20: 3, 32: 3, 40: 2, 48: 3, 50: 2, 60: 2, 64: 3, 80: 3, 96: 3, 100: 1, 120: 3}
SPLIT_ROUTER = {20: 3, 32: 4, 40: 3, 48: 3, 50: 3, 60: 2, 64: 4, 80: 3, 96: 3, 100: 2, 120: 2}


def _split(table, M, default):
    return table.get(M, default)


def _grouped(st, mode, M):
    """The grouped expert GEMM of `mode` built for ceil(M / 16) token chunks per expert (more A stages at small M).
    (W, X, meta, explist, seg, cnt, slot_tok, tab, dst, M): g1's dst = the SwiGLU rows h, g2's = the expert rows y."""
    nch = min(8, (M + 15) // 16)
    fn = st.grouped.get((mode, nch))
    if fn is None:
        from cutlass import BFloat16, Float32, Int32
        fl = common.flat
        fn = common.compile_fn(moe.Grouped(mode, st.sms, nch=nch), fl(BFloat16), fl(BFloat16), fl(Int32), fl(Int32),
                               fl(Int32), fl(Int32), fl(Int32), fl(Int32), fl(BFloat16), Int32(1))
        st.grouped[(mode, nch)] = fn
    return fn


def _router_gemm(st, M):
    """M > 16: the router logits as torch.mm(out fp32) accumulates them (cuBLAS: SPLIT_ROUTER), 32-row groups."""
    npad = attn._bucket(M)
    ks = _split(SPLIT_ROUTER, M, 3)
    mg = ks == 1 or M > 32
    npr = 32 if mg else npad
    return _gemm_fn(st, ("router", npr, ks, mg), lambda: gemm.GemmSwapAB(moe.E, H, H, H, 768, npr, ks, wtiled=True,
                                                                         max_stages=attn.MAXSTG, out_f32=True,
                                                                         mgroup=mg), out_f32=True)


def _shared_gemm(st, M):
    """The shared expert's gate | up (cuBLAS split-K SPLIT_SH) into rs[:, 256:768], 32-row groups above M = 32.
    normed is 2 grids back and the router writes rs[:, :256] only: the whole GEMM runs before its PDL wait
    (b_prewait), concurrently with the router."""
    npad = attn._bucket(M)
    ks = _split(SPLIT_SH, M, 3)
    mg = M > 32
    nps = 32 if mg else npad
    return _gemm_fn(st, ("shared", nps, ks, mg), lambda: gemm.GemmSwapAB(2 * moe.INTER, H, H, H, 768, nps, ks,
                                                                         wtiled=True, max_stages=attn.MAXSTG,
                                                                         out_f32=True, mgroup=mg, b_prewait=True),
                    out_f32=True)


def _moe(st, M):
    """st.normed -> the bf16 expert output rows st.y (routed pairs, then the shared expert's rows)."""
    d, A = st.dummy, _addr
    # rs fp32 [M, 768] = router logits | shared gate | shared up, each in the reference's accumulation structure
    if M <= 16:
        st.f_router(st.w_router.view(-1), st.normed.view(-1), st.rs.view(-1), M)
    else:
        _router_gemm(st, M)(st.w_router_t.view(-1), st.normed.view(-1), st.rs.view(-1), M)
    _shared_gemm(st, M)(st.w_sh.view(-1), st.normed.view(-1), st.rs.view(-1)[moe.E:], M)
    st.f_route(d, A(st.rs), A(st.bias), A(st.meta), A(st.explist), A(st.seg), A(st.cnt), A(st.slot_tok),
               A(st.tab), A(st.h), M)
    _grouped(st, 1, M)(st.W1t.view(-1), st.normed.view(-1), st.meta, st.explist, st.seg, st.cnt, st.slot_tok,
                       st.tab, st.h.view(-1), M)
    _grouped(st, 2, M)(st.W2t.view(-1), st.h.view(-1), st.meta, st.explist, st.seg, st.cnt, st.slot_tok, st.tab,
                       st.y.view(-1), M)


def moe_partial(st, M):
    """Diagnostics only (torch): this rank's MoE partial as the final seam forms it, bf16 [M, 6144]."""
    tab = st.tab
    sl = tab[: 8 * M].view(M, 8).long()
    w = tab[moe.TAB_W: moe.TAB_W + 8 * M].view(torch.float32).view(M, 8)
    acc = torch.zeros(M, H, dtype=torch.float32, device=tab.device)
    for k in range(8):
        acc = torch.addcmul(acc, w[:, k:k + 1], st.y[sl[:, k]].float())
    sh = st.y[int(st.meta[1]): int(st.meta[1]) + M].float()
    return (acc.bfloat16().float() + sh).bfloat16()


def _final(st, M, hidden):
    """output seam + shared_head.norm: the finalized expert rows' all-reduce + st.x1 -> hidden (st.x1 clobbered)."""
    d, A, b = st.dummy, _addr, st.bufs
    if M * H * 2 <= ONESHOT_MAX_BYTES:
        st.f_final(d, A(st.y), b.mc("final"), b.local("final"), A(st.tab), A(st.meta), A(st.x1), A(hidden),
                   A(st.head_norm), M)
    else:
        st.f_final_mc(d, A(st.y), A(st.tab), A(st.meta), b.local("final_mc"), b.mc("final_mc"), b.local("flags"),
                      b.mc("flags"), A(hidden), b.local("final_out"), b.mc("final_out"), A(st.x1), A(st.head_norm),
                      st.rank, M)
    if not FUSE_NORMS:
        st.f_addnorm(hidden, st.x1[:M], st.head_norm, M, st.eps)


@torch.inference_mode()
def run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table):
    st = _get(draft)
    M = int(ids.numel())
    assert 1 <= M <= MMAX
    hidden, selection = _outputs(st, M, ids.device)
    hid = prev_hidden if prev_hidden.is_contiguous() else prev_hidden.contiguous()
    _eh(st, ids, hid, M)
    _attention(st, draft.layer, positions, out_cache_loc, seq_lens, block_table, selection, M)
    _post(st, M)
    _moe(st, M)
    _final(st, M, hidden)
    return hidden, selection
