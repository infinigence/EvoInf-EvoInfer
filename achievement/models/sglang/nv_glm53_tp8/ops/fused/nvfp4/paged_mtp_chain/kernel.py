"""GLM NextN paged chain step in CuTe-DSL on TP8 sm103.

Checkpoint BF16 arithmetic uses fixed-order accumulation, asynchronous TMA weight
rings, persistent routed/shared experts, FP8 tcgen05 attention, and NVLS seams.
Attention reads KV only at the live physical selection's slots, normalized as the
reference's trtllm-gen MLA does (numTokens = min(position + 1, 2048); a -1 entry inside
that window is a zero KV row). Logical positions drive RoPE; writes use out_cache_loc.
Plans use (B, n) keys.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('CUTE_DSL_ARCH', 'sm_103a')
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch  # noqa: E402

import cutlass.cute as cute  # noqa: E402
from cutlass import Int32, Int64  # noqa: E402

from .mtpc import comm, eh, mla, xgemm, xmoe, xnorm, xrope, xseam  # noqa: E402

H = 6144
NH = 8
U_W = 2624
MMAX = 24
SHAPES = (1, 4, 8, 10, 12, 16, 20, 24)
FUSE = os.environ.get('MTPC_FUSE', '1') != '0'   # LatentNorms (+ KV row) and the fused MLA (Q staging + merge)

_ST = {}


# ----------------------------------------------------------------------------- weight re-layout (prepare only)
_BLK32 = [0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
          4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31]


def _shuffle_rows(n):
    """FlashInfer's get_shuffle_matrix_a_row_indices(epilogue_tile_m=128): new row -> old row (mtp_chain)."""
    old = torch.arange(n, dtype=torch.long)
    new = (old // 32) * 32 + torch.tensor(_BLK32, dtype=torch.long)[old % 32]
    idx = torch.empty(n, dtype=torch.long)
    idx[new] = old
    return idx


def _gated_rows(n):
    """FlashInfer's get_reorder_rows_for_gated_act_gemm_row_indices: [r0, rN/2, r1, rN/2+1, ...] (mtp_chain)."""
    rows = torch.arange(n, dtype=torch.long)
    out = torch.empty(n, dtype=torch.long)
    out[0::2] = rows[: n // 2]
    out[1::2] = rows[n // 2:]
    return out


def _unshuffle_w13(w13e):
    """One expert [96, 512, 64] block-major shuffled (up | gate) -> [512, 6144] in (up | gate) row order."""
    nb, n, bk = w13e.shape
    rows = _gated_rows(n)[_shuffle_rows(n)].to(w13e.device)
    out = torch.empty(n, nb * bk, dtype=w13e.dtype, device=w13e.device)
    out[rows] = w13e.permute(1, 0, 2).reshape(n, nb * bk)
    return out


def _unshuffle_w2(w2e):
    """One expert [4, 6144, 64] block-major shuffled -> [6144, 256]."""
    nb, n, bk = w2e.shape
    rows = _shuffle_rows(n).to(w2e.device)
    out = torch.empty(n, nb * bk, dtype=w2e.dtype, device=w2e.device)
    out[rows] = w2e.permute(1, 0, 2).reshape(n, nb * bk)
    return out


# ----------------------------------------------------------------------------- compile helpers
def _fake():
    return cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


_COMPILED = {}


def _compiled(key, obj, *args):
    hit = _COMPILED.get(key)
    if hit is None:
        hit = _COMPILED[key] = cute.compile(obj, _fake(), *args, _stream(), options='--enable-tvm-ffi')
    return hit


I, L = Int32(1), Int64(0)


def _a(t):
    return int(t.data_ptr())


class _G:
    """One XGemm of a plan: compiled kernel, packed weight (shared between plans of the same structure), scratch."""

    def __init__(self, st, op, M, logical, mc=False):
        g = xgemm.build(op, M, mc=mc)
        self.g = g
        self.fn = xgemm.compiled(g)
        key = ('pack', op, g.S, g.NC, g.KT, g.R, g.CH)
        if key not in st['packs']:
            st['packs'][key] = g.pack(logical())
        self.w = st['packs'][key]
        self.part, self.cnt = g.workspace(st['dev'])

    def __call__(self, d, x, ldx, xb, out, ldo, ob, M):
        self.fn(d, _a(self.w), x, ldx, xb, out, ldo, ob, _a(self.part), _a(self.cnt), M)


class _Plan:
    def __init__(self, st, M):
        self.M = M
        W = st['wl']
        self.eh = _G(st, 'eh', M, W['eh'], mc=True)
        self.qkv = _G(st, 'qkv', M, W['qkv'])
        self.qb = _G(st, 'qb', M, W['qb'])
        self.kc = _G(st, 'kc', M, W['kc'])
        self.vc = _G(st, 'vc', M, W['vc'])
        self.o = _G(st, 'o', M, W['o'], mc=True)            # tiles multicast into seam 1's slot[me]
        if M <= 16:
            self.router = _compiled(('router16', M, True), xmoe.Router16(M, route=True), L, L, L, L, L, L, L)
        else:
            self.router_g = _G(st, 'router', M, W['router'])
        self.seam1 = _compiled(('seam1', M, True), xseam.Seam1(M, pushed=True), L, L, L, L, L, L, L, L, L, I)
        nsm = torch.cuda.get_device_properties(st['dev']).multi_processor_count
        if M <= 8:
            up = xmoe.MoeUpP(M, R=1, CH=16, ST=4, G=3 * nsm)
        else:
            up = xmoe.MoeUpP(M, R=2, CH=32, ST=2, G=2 * nsm)
        self.up = _compiled(('moeupP', M, up.R, up.CH, up.ST, up.G), up, L, L, L, L, L, I)
        if M <= 4:
            dn = xmoe.MoeDownP(M, W=4, T=16, ST=2, G=2 * nsm)
        else:
            dn = xmoe.MoeDownP(M, W=8, T=16, ST=2, G=nsm)
        self.dn = _compiled(('moednP', M, dn.W, dn.T, dn.ST, dn.G), dn, L, L, L, L, L, L, I)
        # L2 prefetch tables: the MLA (latency-bound) pulls in the vc / o weights, seam 1 the router / shared ones
        dev = st['dev']
        g = lambda gg: (_a(gg.w), gg.w.numel() * gg.w.element_size())
        rg_mla = [g(self.vc), g(self.o)]
        mk = lambda rgs: torch.tensor([len(rgs)] + [v for r in rgs for v in r], dtype=torch.int64, device=dev)
        self.pf_mla = mk(rg_mla)
        self.pf_seam1 = torch.zeros(1, dtype=torch.int64, device=dev)


def _build(draft):
    tp, layer, dev = draft.tp, draft.layer, draft.device
    assert draft.cfg.hidden == H and draft.local_heads == NH and tp.world == 8
    assert abs(float(draft.softmax_scale) - 0.0625) < 1e-12 and float(draft.cfg.routed_scale) == 2.5
    st = {'dev': dev, 'rank': tp.rank, 'eps': float(draft.eps), 'packs': {}}
    r = tp.rank
    mlp = layer.mlp
    # logical [N, K] weights of the GEMMs (callables: only materialized when first packed)
    st['wl'] = {
        'eh': lambda: draft.eh_proj_full[r * 768:(r + 1) * 768].contiguous(),
        'qkv': lambda: layer.qkv.weight.contiguous(),
        'qb': lambda: layer.q_b.weight.contiguous(),
        'kc': lambda: layer.w_kc.transpose(1, 2).reshape(NH * 512, 192).contiguous(),
        'vc': lambda: layer.w_vc.transpose(1, 2).reshape(NH * 256, 512).contiguous(),
        'o': lambda: layer.o_proj.weight.contiguous(),
        'gu': lambda: mlp.shared_gate_up.weight.contiguous(),
        'sd': lambda: mlp.shared_down.weight.contiguous(),
        'router': lambda: mlp.router_w.contiguous(),
    }
    st['router_w'] = mlp.router_w.contiguous()
    st['bias'] = mlp.router_bias.contiguous().float()
    # routed experts: unshuffled per expert, then packed in mma fragment order
    E = mlp.w13.shape[0]
    up = torch.empty(E + 1, 32, 384, 32, 8, dtype=torch.bfloat16, device=dev)      # + the shared gate|up
    dn = torch.empty(E + 1, 384, 16, 32, 8, dtype=torch.bfloat16, device=dev)      # + the shared expert
    for e in range(E):
        up[e] = xmoe.pack_up(_unshuffle_w13(mlp.w13[e]).unsqueeze(0))[0]
        dn[e] = xmoe.pack_down(_unshuffle_w2(mlp.w2[e]).unsqueeze(0))[0]
    dn[E] = xmoe.pack_down(mlp.shared_down.weight.contiguous().unsqueeze(0))[0]
    sgu = mlp.shared_gate_up.weight                                     # [gate 256 | up 256, 6144]
    up[E] = xmoe.pack_up(torch.cat((sgu[256:], sgu[:256])).unsqueeze(0))[0]
    st['up'], st['dn'] = up, dn
    st['enorm'], st['hnorm'] = draft.enorm.contiguous(), draft.hnorm.contiguous()
    st['norm_in'], st['norm_post'] = layer.norm_in.contiguous(), layer.norm_post.contiguous()
    st['head_norm'] = draft.head_norm.contiguous()
    st['qn'], st['kn'] = layer.q_norm.contiguous(), layer.k_norm.contiguous()
    st['cs'] = draft.cos_sin.contiguous()
    st['embed'] = draft.embed
    assert st['embed'].is_contiguous() and st['embed'].dtype == torch.bfloat16
    eps = st['eps']
    st['c6144'] = xnorm.constants(eps, 6144).to(dev)
    st['c2048'] = xnorm.constants(eps, 2048).to(dev)
    st['c512'] = xnorm.constants(eps, 512).to(dev)
    st['cmla'] = mla.constants(0.0625).to(dev)

    # ---------------- buffers (MMAX rows)
    bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    z = lambda *s, dt=bf: torch.zeros(*s, dtype=dt, device=dev)
    st['comb'] = z(MMAX, 2 * H)
    st['x0'], st['pre0'] = z(MMAX, H), z(MMAX, H)
    st['qkvo'] = z(MMAX, U_W)
    st['ql'], st['kl'] = z(MMAX, 2048), z(MMAX, 512)
    st['q'] = z(MMAX, NH * 256)
    st['absorbed'] = z(MMAX, NH * 512)
    st['q8'] = z(MMAX * NH * 576, dt=torch.uint8)
    st['comp'] = z(MMAX, NH * 512)
    st['vco'] = z(MMAX, NH * 256)
    st['attn'] = z(MMAX, H)
    st['x1'], st['pre1'] = z(MMAX, H), z(MMAX, H)
    st['logits'] = z(MMAX, 256, dt=f32)
    st['wts'] = z(MMAX * 8)
    st['rt'] = z(xmoe.RT_INTS, dt=i32)
    st['rcnt'] = z(4, dt=i32)
    st['gu'] = z(MMAX, 512)
    st['sact'] = z(MMAX, 256)
    st['shared'] = z(MMAX, H)
    st['act'] = z(MMAX * 8, 256)
    st['g2'] = z(MMAX * 8, H)
    st['outs'] = [z(MMAX, H), z(MMAX, H)]
    st['flip'] = 0
    st['mla_part'] = z(MMAX * 512 * 8 * 8)
    st['mla_stats'] = z(MMAX * 4 * 8 * 8 * 2, dt=f32)
    st['dummy'] = z(4, dt=i32)
    st['symm'] = comm.Symm(tp, dev)

    # ---------------- shared kernels
    st['ehnorm'] = _compiled(('ehnorm',), eh.EhNorm(eps), L, L, L, L, L, L, L, I)
    st['gnorm'] = _compiled(('gnorm',), xseam.GatherNorm(), L, L, L, L, L, I)
    st['qnorm'] = _compiled(('rms', 2048), xnorm.RmsNorm(2048, eps), L, I, L, I, L, L, I, L, I)
    st['knorm'] = _compiled(('rms', 512), xnorm.RmsNorm(512, eps), L, I, L, I, L, L, I, L, I)
    st['rope'] = _compiled(('rope',), xrope.RopeQuant(), L, I, L, I, L, I, L, I, L, L, L, L, L, I)
    st['latent'] = _compiled(('latent',), xnorm.LatentNorms(eps), L, L, L, L, L, L, L, L, L, L, L, I)
    st['mla_cnt'] = z(MMAX * 4, dt=i32)
    st['routing'] = _compiled(('routing',), xmoe.Routing(), L, L, L, L, I)
    st['final'] = _compiled(('final',), xseam.FinalSeam(), L, L, L, L, L, L, L, L, L, I)
    st['mla'] = {}
    st['plans'] = {}
    for B in SHAPES:
        st['plans'][(B, 1)] = _Plan(st, B)
        for win in (64, 256, 512, 768, 1024, 1280, 1536, 1792, 2048):      # every numCtasKv the plan can pick
            _mla(st, *mla.plan(B, win))
    return st


def _mla(st, hv, kv):
    k = (hv, kv, FUSE)
    if k not in st['mla']:
        sp = _compiled(('mla_split', hv, kv, FUSE), mla.MlaSplit(hv, kv, 0.0625, fuse=FUSE, pf=FUSE), L, L, L, L, L,
                       L, L, L, L, L, L, L, I)
        mg = None if FUSE else _compiled(('mla_merge', hv, kv), mla.MlaMerge(hv, kv), L, L, L, L, L, I)
        st['mla'][k] = (sp, mg)
    return st['mla'][k]


def prepare(model):
    _ST[id(model)] = _build(model)
    torch.cuda.synchronize()


def _get(draft):
    st = _ST.get(id(draft))
    if st is None:
        st = _ST[id(draft)] = _build(draft)
    return st


def _plan(st, M):
    P = st['plans'].get((M, 1))
    if P is None:
        P = st['plans'][(M, 1)] = _Plan(st, M)
    return P


def launches(st, P, M, ids, positions, prev_hidden, out_cache_loc, block_table, selection, out):
    """The step as a list of (name, thunk): run() executes them in order; dev tools may run them one by one."""
    d = st['dummy']
    sy = st['symm']
    hid = prev_hidden if prev_hidden.is_contiguous() else prev_hidden.contiguous()
    kv = st['kv']
    sel = selection if selection.is_contiguous() else selection.contiguous()
    max_seq = int(block_table.shape[1]) * 64
    hv, nkv = mla.plan(M, max_seq)
    sp, mg = _mla(st, hv, nkv)
    a = _a
    L_ = [
        ('ehnorm', lambda: st['ehnorm'](d, a(ids), a(hid), a(st['embed']), a(st['enorm']), a(st['hnorm']),
                                        a(st['comb']), a(st['c6144']), M)),
        ('eh', lambda: P.eh(d, a(st['comb']), 2 * H, 0, sy.gather_mc() + st['rank'] * 768 * 2, H, 0, M)),
        ('gnorm', lambda: st['gnorm'](d, sy.gather_local(), a(st['norm_in']), a(st['x0']), a(st['pre0']),
                                      a(st['c6144']), M)),
        ('qkv', lambda: P.qkv(d, a(st['pre0']), H, 0, a(st['qkvo']), U_W, 0, M)),
    ]
    if FUSE:
        L_ += [
            ('latent', lambda: st['latent'](d, a(st['qkvo']), a(st['qn']), a(st['kn']), a(st['ql']), a(st['kl']),
                                            a(st['c2048']), a(st['c512']), a(positions), a(out_cache_loc),
                                            a(st['cs']), a(kv), M)),
            ('qb', lambda: P.qb(d, a(st['ql']), 2048, 0, a(st['q']), 2048, 0, M)),
            ('kc', lambda: P.kc(d, a(st['q']), 2048, 256, a(st['absorbed']), NH * 512, 512, M)),
            ('mla', lambda: sp(d, a(st['absorbed']), a(kv), a(sel), a(positions), a(st['mla_part']),
                               a(st['mla_stats']), a(st['cmla']), a(P.pf_mla), a(st['q']), a(st['cs']),
                               a(st['mla_cnt']), a(st['comp']), M)),
        ]
    else:
        L_ += [
            ('qnorm', lambda: st['qnorm'](d, a(st['qkvo']), U_W, 0, 0, a(st['qn']), a(st['ql']), 2048,
                                          a(st['c2048']), M)),
            ('knorm', lambda: st['knorm'](d, a(st['qkvo']) + 2048 * 2, U_W, 0, 0, a(st['kn']), a(st['kl']), 512,
                                          a(st['c512']), M)),
            ('qb', lambda: P.qb(d, a(st['ql']), 2048, 0, a(st['q']), 2048, 0, M)),
            ('kc', lambda: P.kc(d, a(st['q']), 2048, 256, a(st['absorbed']), NH * 512, 512, M)),
            ('rope', lambda: st['rope'](d, a(st['absorbed']), NH * 512, a(st['q']), 2048, a(st['kl']), 512,
                                        a(st['qkvo']) + 2560 * 2, U_W, a(positions), a(out_cache_loc), a(st['cs']),
                                        a(st['q8']), a(kv), M)),
            ('mla_split', lambda: sp(d, a(st['q8']), a(kv), a(sel), a(positions), a(st['mla_part']),
                                     a(st['mla_stats']), a(st['cmla']), 0, 0, 0, 0, 0, M)),
            ('mla_merge', lambda: mg(d, a(positions), a(st['mla_part']), a(st['mla_stats']), a(st['cmla']),
                                     a(st['comp']), M)),
        ]
    L_ += [
        ('vc', lambda: P.vc(d, a(st['comp']), NH * 512, 512, a(st['vco']), NH * 256, 256, M)),
        ('o', lambda: P.o(d, a(st['vco']), NH * 256, 0, sy.seam_mc_slot(1), H, 0, M)),
        ('seam1', lambda: P.seam1(d, a(st['attn']), sy.seam_mc_slot(1), sy.seam_local(1), a(st['x0']),
                                  a(st['norm_post']), a(st['x1']), a(st['pre1']), a(st['c6144']), a(P.pf_seam1), M)),
    ]
    if M <= 16:
        L_.append(('router', lambda: P.router(d, a(st['pre1']), a(st['router_w']), a(st['logits']), a(st['bias']),
                                              a(st['wts']), a(st['rt']), a(st['rcnt']))))
    else:
        L_ += [
            ('router', lambda: P.router_g(d, a(st['pre1']), H, 0, a(st['logits']), 256, 0, M)),
            ('routing', lambda: st['routing'](d, a(st['logits']), a(st['bias']), a(st['wts']), a(st['rt']), M)),
        ]
    L_ += [
        ('moeup', lambda: P.up(d, a(st['up']), a(st['pre1']), a(st['rt']), a(st['act']), a(st['gu']), M)),
        ('moedn', lambda: P.dn(d, a(st['dn']), a(st['act']), a(st['rt']), a(st['g2']), a(st['gu']), a(st['shared']),
                               M)),
        ('final', lambda: st['final'](d, a(st['g2']), a(st['wts']), a(st['shared']), sy.seam_mc_slot(2),
                                      sy.seam_local(2), a(st['x1']), a(st['head_norm']), a(out), a(st['c6144']),
                                      M)),
    ]
    return L_


@torch.inference_mode()
def run(draft, ids, positions, prev_hidden, out_cache_loc, seq_lens, block_table, selection):
    st = _get(draft)
    M = int(ids.numel())
    assert M == seq_lens.numel() and 1 <= M <= MMAX, 'one row per request, M <= 24'
    P = _plan(st, M)
    st['kv'] = draft.layer.kv
    out = st['outs'][st['flip']]
    st['flip'] ^= 1
    for _, fn in launches(st, P, M, ids, positions, prev_hidden, out_cache_loc, block_table, selection, out):
        fn()
    return out[:M]
