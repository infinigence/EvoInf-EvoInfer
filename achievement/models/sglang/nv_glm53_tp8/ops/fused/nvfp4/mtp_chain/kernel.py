"""GLM-5.3 MTP draft step (NextN layer 78, TP8) on eight sm103 GPUs: CuTe-DSL kernels, NVLS one-shot seams.

    prepare(draft)                                  once per rank (all ranks together): weights re-laid out,
                                                    buffers, symmetric seam memory, kernels compiled
    run(draft, ids, positions, prev_hidden)         one draft step -> hidden [M, 6144] BF16 (+ both cache rows)

The step is one stream of PDL-chained kernels (see each module for the kernels):

    EhExact -> seam0 (+ norm_in) -> qkv|wk GEMV -> KSide (+ q_norm) -> q_b|wq_b GEMV -> QPrep -> w_kc GEMV
    -> IndexScore -> TopK -> Mla -> MlaCombine -> w_vc GEMV -> o_proj GEMV -> seam1 (+ norm_post)
    -> router|shared GEMV -> MoeUp (routes) -> MoeDown -> seam2 (+ shared_head.norm)

Every weight is streamed by the same engine (gemv.StreamGemv: 1-D TMA bulk copies into a shared-memory ring,
warp-level BF16 MMA); the three all-reduces are lamport one-shots over NVLS multicast (comm.py), their producers
pushing their output tiles straight from the GEMV epilogues.
"""
from __future__ import annotations

import os
import sys

import torch

from . import attn, comm, eh, linears, moe  # noqa: E402
from .gemv import pack_tiles  # noqa: E402

H = 6144
MMAX = 8
_STATE = {}


# ----------------------------------------------------------------------------- weight re-layout (prepare only)
_BLK32 = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
          4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31]


def _shuffle_rows(n):
    """FlashInfer's get_shuffle_matrix_a_row_indices(epilogue_tile_m=128): new row -> old row."""
    old = torch.arange(n, dtype=torch.long)
    new = (old // 32) * 32 + torch.tensor(_BLK32, dtype=torch.long)[old % 32]
    idx = torch.empty(n, dtype=torch.long)
    idx[new] = old
    return idx


def _gated_rows(n):
    """FlashInfer's get_reorder_rows_for_gated_act_gemm_row_indices: [r0, rN/2, r1, rN/2+1, ...]."""
    rows = torch.arange(n, dtype=torch.long)
    out = torch.empty(n, dtype=torch.long)
    out[0::2] = rows[: n // 2]
    out[1::2] = rows[n // 2:]
    return out


def unshuffle_w13(w13):
    """[E, 96, 512, 64] block-major shuffled (up | gate) -> [E, 512, 6144] in (up | gate) row order."""
    E, nb, n, bk = w13.shape
    rows = _gated_rows(n)[_shuffle_rows(n)].to(w13.device)
    out = torch.empty(E, n, nb * bk, dtype=w13.dtype, device=w13.device)
    for e in range(E):
        out[e][rows] = w13[e].permute(1, 0, 2).reshape(n, nb * bk)
    return out


def unshuffle_w2(w2):
    """[E, 4, 6144, 64] block-major shuffled -> [E, 6144, 256]."""
    E, nb, n, bk = w2.shape
    rows = _shuffle_rows(n).to(w2.device)
    out = torch.empty(E, n, nb * bk, dtype=w2.dtype, device=w2.device)
    for e in range(E):
        out[e][rows] = w2[e].permute(1, 0, 2).reshape(n, nb * bk)
    return out


def _pack_up(w13e):
    """[512, 6144] (up 0..255 | gate 256..511) -> packed tiles with row tile r = gate 8r..8r+7 | up 8r..8r+7."""
    up, gate = w13e[:256], w13e[256:]
    w = torch.stack((gate.view(32, 8, H), up.view(32, 8, H)), dim=1).reshape(512, H)
    return pack_tiles(w)


def _addr(t):
    return int(t.data_ptr())


class _State:
    pass


def _build(draft):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    tp, layer, dev = draft.tp, draft.layer, draft.device
    cfg = draft.cfg
    assert cfg.hidden == H and draft.local_heads == 8 and tp.world == 8
    st = _State()
    st.rank = tp.rank
    bf16 = torch.bfloat16

    # ---------------- weights
    w = {}
    w['eh'] = eh.pack_eh(draft.eh_proj)
    # The carried seed skips the DSA query/key projections.  Stream only the
    # MLA projections needed by this step (q_a|kv_a and q_b), rather than the
    # refresh's qkv|wk and q_b|wq_b concatenations.
    w['qkv'] = pack_tiles(layer.qkv.weight)
    w['q2'] = pack_tiles(layer.q_b.weight)
    w['kc'] = torch.stack([pack_tiles(layer.w_kc[h].t().contiguous()) for h in range(8)]).contiguous()
    w['vc'] = torch.stack([pack_tiles(layer.w_vc[h].t().contiguous()) for h in range(8)]).contiguous()
    w['o'] = pack_tiles(layer.o_proj.weight)
    mlp = layer.mlp
    w['rs'] = pack_tiles(torch.cat((mlp.router_w, mlp.shared_gate_up.weight), dim=0))
    w['sd'] = pack_tiles(mlp.shared_down.weight)
    w13 = unshuffle_w13(mlp.w13)
    w['up'] = torch.stack([_pack_up(w13[e]) for e in range(w13.shape[0])]).contiguous()
    del w13
    w2 = unshuffle_w2(mlp.w2)
    w['dn'] = torch.stack([pack_tiles(w2[e]) for e in range(w2.shape[0])]).contiguous()
    del w2
    st.w = w
    st.enorm, st.hnorm = draft.enorm.contiguous(), draft.hnorm.contiguous()
    st.norm_in, st.norm_post, st.head_norm = layer.norm_in.contiguous(), layer.norm_post.contiguous(), \
        draft.head_norm.contiguous()
    st.q_norm, st.k_norm = layer.q_norm.contiguous(), layer.k_norm.contiguous()
    st.lnw, st.lnb = layer.indexer.k_norm_w.contiguous(), layer.indexer.k_norm_b.contiguous()
    st.bias = mlp.router_bias.contiguous()
    st.cos_sin = draft.cos_sin.contiguous()
    st.embed = draft.embed
    assert st.embed.is_contiguous() and st.embed.dtype == bf16

    # ---------------- buffers (sized for M <= 8)
    f32, i32, u8 = torch.float32, torch.int32, torch.uint8
    z = lambda *s, dt=bf16: torch.zeros(*s, dtype=dt, device=dev)
    st.x0, st.x1 = z(MMAX, H), z(MMAX, H)
    st.pre0, st.pre1 = z(MMAX, H), z(MMAX, H)          # the seams' normalized outputs (norm_in / norm_post)
    st.rstd0, st.rstd1 = z(MMAX, dt=f32), z(MMAX, dt=f32)
    st.qn = z(MMAX, 2048)                               # the normalized q latent (KSide)
    st.u, st.v = z(MMAX, attn.U_W), z(MMAX, attn.V_W)
    st.iq16, st.gates, st.mq8 = z(MMAX * 8192, dt=u8), z(MMAX * 32, dt=f32), z(MMAX * 8 * 576, dt=u8)
    st.ldscore = draft.capacity
    st.score = z(MMAX, st.ldscore, dt=f32)
    st.sel = z(MMAX, attn.TOPK, dt=i32)
    st.mpart = z(MMAX * attn.Mla.S * 8 * 512, dt=f32)
    st.mstats = z(MMAX * attn.Mla.S * 8 * 2, dt=f32)
    st.comp, st.o_in = z(MMAX, 8, 512), z(MMAX, 2048)
    st.logits, st.sh = z(MMAX, 256, dt=f32), z(MMAX, 512)
    st.hp = z(moe.PAIRS, moe.PROW)                      # the routed pairs' (pre-scaled) activations + the shared rows
    st.meta = z(1 + 64 + 8 * moe.SLOTS, dt=i32)         # ns | slot -> expert | [slot, token] -> pair
    st.meta[0] = -1                                     # ns: -1 until MoeUp publishes it (seam 2 re-arms it)
    st.dummy = z(4, dt=i32)
    st.symm = comm.Symm(tp, dev)

    # ---------------- kernels
    eps = float(draft.eps)
    st.k = k = {}
    # 128 CTAs leaves one CTA per SM slot while reducing the split/fixup tail
    # on these one-row GEMVs; retain an override for profiling A/B tests.
    gemv_g = int(os.environ.get('GLM_MTP_G', '128'))
    if gemv_g < 1 or gemv_g > 148:
        raise ValueError('GLM_MTP_G must be in 1..148')
    k['eh'] = eh.EhExact()
    k['seam0'] = comm.Seam(False, False, eps)
    k['seam1'] = comm.Seam(True, False, eps)
    k['seam2'] = comm.Seam(True, True, eps)
    k['qkv'] = linears.NormGemv(attn.U_W, 6, G=gemv_g, ST=8)
    # A chain step is handed the refresh row's selection.  Its DSA indexer is
    # skipped, so KSide only writes the MLA row and normalizes q_latent.
    # Selection reuse removes KSide's indexer half.  Fold its remaining
    # latent normalizations and KV write into q2's staged activation so the
    # normal path has one fewer launch.
    fuse_kside = os.environ.get('GLM_MTP_FUSE_KSIDE', '1') == '1'
    if not fuse_kside:
        k['kside'] = attn.KSideChain(eps)
    # q2 also normalizes its activation in each CTA; use a smaller grid to
    # balance the duplicated prologue against weight-streaming parallelism.
    q2_g = int(os.environ.get('GLM_MTP_G_Q2', '80'))
    q2_st = int(os.environ.get('GLM_MTP_Q2_ST', '10'))
    q2_pf = int(os.environ.get('GLM_MTP_Q2_PF', str(q2_st)))
    q2_ch = int(os.environ.get('GLM_MTP_Q2_CH', '32'))
    k['q2'] = linears.Q2Gemv(attn.V_W, MMAX, G=q2_g, CH=q2_ch, ST=q2_st, PREFETCH=q2_pf,
                             fuse_kside=fuse_kside, eps=eps)
    # Fold the eight-head query RoPE/FP8 write into the absorption GEMV's
    # epilogue; this removes a standalone launch from the chain.
    kc_g = int(os.environ.get('GLM_MTP_G_KC', '128'))
    k['kc'] = linears.HeadGemvRope(192, 512, 8, 256, 2048, attn.V_W, MMAX, True, 0, G=kc_g)
    k['mla'] = attn.Mla(float(draft.softmax_scale))
    k['comb'] = attn.MlaCombine()
    vc_g = int(os.environ.get('GLM_MTP_G_VC', '128'))
    k['vc'] = linears.HeadGemv(512, 256, 8, 512, 4096, 4096, MMAX, False, 2048, G=vc_g)
    k['o'] = linears.PlainGemv(H, 2048, 2048, MMAX, True, G=gemv_g)
    k['rs'] = moe.RouterShared(6, G=gemv_g, ST=8)
    k['up'] = moe.MoeUp(6, float(cfg.routed_scale), G=gemv_g)
    k['dn'] = moe.MoeDown(G=gemv_g)

    # split-K scratch per GEMV: partials [NRT * CPR * 128] f32 armed with the NaN sentinel 0xFFFFFFFF (gemv.flush)
    def scratch(nrt, cpr):
        return torch.full((nrt * cpr * 128,), -1, dtype=i32, device=dev), z(nrt, dt=i32)
    st.sc = {
        'qkv': scratch(k['qkv'].NRT, k['qkv'].CPR),
        'q2': scratch(k['q2'].NRT, k['q2'].CPR), 'kc': scratch(k['kc'].NRT, k['kc'].CPR),
        'vc': scratch(k['vc'].NRT, k['vc'].CPR), 'o': scratch(k['o'].NRT, k['o'].CPR),
        'rs': scratch(k['rs'].NRT, k['rs'].CPR), 'up': scratch(64 * moe.UP_RT, k['up'].CPR),
        'dn': scratch(moe.DN_RT, 65),
    }

    # L2 prefetch plan: each kernel pulls the weights of the next DRAM-heavy phase into L2 while it runs
    rng = lambda t: (int(t.data_ptr()), int(t.numel() * t.element_size()))
    plan = os.environ.get('GLM_MTP_PF', 'none')
    if plan != 'none':
        for item in plan.split(';'):
            issuer, targets = item.split(':')
            k[issuer].PF_RANGES = tuple(rng(w[t]) for t in targets.split(','))
        if os.environ.get('GLM_MTP_PFSELF', '0') == '1':
            for name in ('qkv', 'q2', 'o', 'rs', 'kc', 'vc'):
                k[name].PF_SELF = True
    # timeline probes (debug only, GLM_MTP_PROBE=1): per kernel (first start, first past wait, last past wait, end)
    st.probe = None
    if os.environ.get('GLM_MTP_PROBE') == '1':
        st.probe = torch.zeros(len(k) * 4, dtype=torch.int64, device=dev)
        st.probe_names = list(k)          # creation order (see the run order in _stage_*)
        for i, name in enumerate(k):
            k[name].PROBE = (int(st.probe.data_ptr()), i)
    # in-kernel marks of one kernel (debug only, GLM_MTP_MARK=<kernel name>): u64 [64] at st.mark
    st.mark = None
    mark_name = os.environ.get('GLM_MTP_MARK')
    if mark_name:
        st.mark = torch.zeros(64, dtype=torch.int64, device=dev)
        k[mark_name].MARK = int(st.mark.data_ptr())
    # per-CTA stamps of one GEMV (debug only, GLM_MTP_DBG=<kernel name>): [G][8] u64 (gemv.StreamGemv.stream)
    st.dbg = None
    dbg_name = os.environ.get('GLM_MTP_DBG')
    if dbg_name:
        st.dbg = torch.zeros(k[dbg_name].G * 8, dtype=torch.int64, device=dev)
        k[dbg_name].DBG = int(st.dbg.data_ptr())
    fake = lambda dt: cute.runtime.make_fake_compact_tensor(dt, (cute.sym_int(),), stride_order=(0,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    st.f = {}
    for name, obj in k.items():
        st.f[name] = cute.compile(obj, *_fake_args(obj, fake, cute, Int32, Int64), stream, options='--enable-tvm-ffi')
    return st


def _fake_args(obj, fake, cute, Int32, Int64):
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
        args.append(fake(Int32) if 'Tensor' in ann else (Int64(0) if 'Int64' in ann else Int32(1)))
    return args


def probe_reset(st):
    """Debug: re-arm the probe slots (min slots to +inf, max slots to 0)."""
    p = st.probe.view(-1, 4)
    p[:, 0:2] = torch.iinfo(torch.int64).max
    p[:, 2:4] = 0


def prepare(draft):
    _STATE[id(draft)] = _build(draft)
    torch.cuda.synchronize()


def _get(draft):
    st = _STATE.get(id(draft))
    if st is None:
        st = _STATE[id(draft)] = _build(draft)
    return st


@torch.inference_mode()
def run(draft, ids, positions, prev_hidden, selection):
    st = _get(draft)
    M = int(ids.numel())
    assert 1 <= M <= 6, M
    out = torch.empty(M, H, dtype=torch.bfloat16, device=ids.device)
    hid = prev_hidden if prev_hidden.is_contiguous() else prev_hidden.contiguous()
    _stage_eh(st, draft, ids, hid, M)
    _stage_attn(st, draft, positions, selection, M)
    _stage_moe(st, draft, M, out)
    return out


def _stage_eh(st, draft, ids, hid, M):
    """embedding + enorm | hnorm + this rank's eh_proj slice -> seam 0 -> x0 (residual), pre0 (norm_in)."""
    f, w, sc, sy, d, A = st.f, st.w, st.sc, st.symm, st.dummy, _addr
    r = st.rank
    sel_half, col0 = r // 4, (r % 4) * 1536
    gamma = st.enorm if sel_half == 0 else st.hnorm
    f['eh'](d, A(w['eh']), A(ids), A(hid), A(st.embed), A(gamma), sy.seam_mc_slot(0), M, sel_half, col0)
    f['seam0'](d, sy.seam_local(0), 0, A(st.x0), A(st.rstd0), A(st.norm_in), A(st.pre0), 0, M)


def _stage_attn(st, draft, positions, selection, M):
    """the attention block -> seam 1 -> x1 (residual), pre1 (norm_post) (and both cache rows)."""
    f, w, sc, sy, d, A = st.f, st.w, st.sc, st.symm, st.dummy, _addr
    layer = draft.layer
    kv, ixc = A(layer.kv), A(layer.indexer.cache)
    pos = A(positions)
    f['qkv'](d, A(w['qkv']), A(st.pre0), A(st.u), A(sc['qkv'][0]), A(sc['qkv'][1]), M)
    if 'kside' in f:
        f['kside'](d, A(st.u), pos, A(st.cos_sin), A(st.k_norm), kv, A(st.q_norm), A(st.qn), M)
        f['q2'](d, A(w['q2']), A(st.qn), A(st.v), A(sc['q2'][0]), A(sc['q2'][1]), M,
                0, 0, 0, 0, 0)
    else:
        f['q2'](d, A(w['q2']), A(st.u), A(st.v), A(sc['q2'][0]), A(sc['q2'][1]), M,
                pos, A(st.cos_sin), A(st.q_norm), A(st.k_norm), kv)
    f['kc'](d, A(w['kc']), A(st.v), A(st.mq8), A(sc['kc'][0]), A(sc['kc'][1]), pos, A(st.cos_sin), M)
    # The handed seed is a graph input and is read directly by every MLA
    # replay; never synthesize or cache a selection here.
    f['mla'](d, A(st.mq8), kv, A(selection), pos, A(st.mpart), A(st.mstats), M)
    f['comb'](d, A(st.mpart), A(st.mstats), A(st.comp), M)
    f['vc'](d, A(w['vc']), A(st.comp), A(st.o_in), A(sc['vc'][0]), A(sc['vc'][1]), M)
    f['o'](d, A(w['o']), A(st.o_in), sy.seam_mc_slot(1), A(sc['o'][0]), A(sc['o'][1]), M)
    f['seam1'](d, sy.seam_local(1), A(st.x0), A(st.x1), A(st.rstd1), A(st.norm_post), A(st.pre1), 0, M)


def _stage_moe(st, draft, M, out):
    """router | shared -> routed experts (routing in their prologue) -> seam 2 + shared_head.norm -> out."""
    f, w, sc, sy, d, A = st.f, st.w, st.sc, st.symm, st.dummy, _addr
    f['rs'](d, A(w['rs']), A(st.pre1), A(st.logits), A(st.sh), A(sc['rs'][0]), A(sc['rs'][1]), M)
    f['up'](d, A(w['up']), A(st.pre1), A(st.logits), A(st.bias), A(st.sh), A(st.hp), A(st.meta), A(sc['up'][0]),
            A(sc['up'][1]), M)
    f['dn'](d, A(w['dn']), A(w['sd']), A(st.meta), A(st.hp), sy.seam_mc_slot(2), A(sc['dn'][0]), A(sc['dn'][1]), M)
    f['seam2'](d, sy.seam_local(2), A(st.x1), A(out), 0, A(st.head_norm), 0, A(st.meta), M)
