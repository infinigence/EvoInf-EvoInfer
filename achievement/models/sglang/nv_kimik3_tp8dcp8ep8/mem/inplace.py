"""The k3layer trees' expert layouts and the KDA layers' front rows, re-laid IN PLACE in SGLang's own storage
(K3_WLAYOUT, K3_FRONT_INPLACE) instead of being copied; the helpers that check each step bit for bit and give SGLang's
own forwards their original layout back. ops/adapters.py (K3Layer.finish) calls front_in_place / relay_in_place."""
from __future__ import annotations

import logging
import os

import torch

from .. import config

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------- the experts' layouts in SGLang's storage
CHUNK_EXPERTS = 16                # experts per in-place step: the temporary is one chunk (~176 MB of w13)


def _tile_formula(w):
    """[E, R, C] uint8 row-major -> the trees' layout, a new tensor: (expert, R / 128, C / 64, 128, 64), every
    128-row x 64-byte TMA box one contiguous 8 KB block (kda _to_blocks, mla tiled_weights: the same permutation)."""
    E, R, C = w.shape
    return w.view(E, R // 128, 128, C // 64, 64).permute(0, 1, 3, 2, 4).reshape(E, R, C)


@torch.no_grad()
def relayout_experts(w, inverse=False):
    """``w`` [E, R, C] uint8 re-laid in place, CHUNK_EXPERTS experts at a time (each expert's bytes stay in its own
    slice): row-major -> tiled, or back with ``inverse``. A byte permutation: values and precision untouched."""
    E, R, C = w.shape
    assert w.dtype == torch.uint8 and w.is_contiguous() and R % 128 == 0 and C % 64 == 0, (w.dtype, w.shape)
    for s in range(0, E, CHUNK_EXPERTS):
        part = w[s:s + CHUNK_EXPERTS]
        n = part.shape[0]
        src = part.view(n, R // 128, C // 64, 128, 64) if inverse else part.view(n, R // 128, 128, C // 64, 64)
        part.copy_(src.permute(0, 1, 3, 2, 4).contiguous().view(n, R, C))


def _tree_transform(kind, kernel, ref):
    """The tree's own re-layout of ``ref`` (a new tensor), to check relayout_experts against."""
    if kind == 'kda':
        return kernel._to_blocks(ref)
    E, R, C = ref.shape
    def tile(w, rows, kbytes):                       # mla op_moe.kernel.tiled_weights' body, on a lone tensor
        e = w.numel() // (rows * kbytes)
        return w.view(torch.uint8).reshape(e, rows // 128, 128, kbytes // 64, 64).permute(0, 1, 3, 2, 4).contiguous()
    return tile(ref, R, C).view(E, R, C)


class _trees_take_relaid:
    """During the tree's prepare: hand it SGLang's re-laid tensors instead of letting it build its copies (kda: its
    _to_blocks is the identity for them; mla: its tiled_weights cache holds them under their own addresses)."""

    def __init__(self, kind, kernel, layers):
        self.kind, self.kernel, self.layers = kind, kernel, layers

    def __enter__(self):
        if self.kind == 'kda':
            assert not self.kernel.moe_op.BALANCED_EP and not self.kernel.WBLOCKS_AB, \
                'in-place block layout: K3_BALANCED_EP=0 and K3_WBLOCKS_AB=0 only'
            self.saved = self.kernel._to_blocks
            relaid = {w[name].data_ptr() for _, w in self.layers for name in ('w13', 'w2')}

            def already(t):
                assert t.data_ptr() in relaid, 'k3layer kda: _to_blocks on a tensor not re-laid in place'
                return t
            self.kernel._to_blocks = already
        else:
            assert self.kernel.moe_op.k3m_moe.W_TILED
            for _, w in self.layers:
                self.kernel.moe_op._TILED[(w['w13'].data_ptr(), w['w2'].data_ptr())] = (w['w13'].view(-1),
                                                                                         w['w2'].view(-1))
        return self

    def __exit__(self, *exc):
        if self.kind == 'kda':
            self.kernel._to_blocks = self.saved
        return False


def _check_no_copies(kind, kernel, target):
    """After prepare: the tree reads SGLang's storage, no copy of its own."""
    for i, w in enumerate(target.layers):
        if kind == 'kda':
            shard = target.k3_shard[i]
            got = (shard['w13_blk'].data_ptr(), shard['w2_blk'].data_ptr())
        else:
            got = tuple(t.data_ptr() for t in kernel.moe_op.tiled_weights(w['w13'], w['w2']))
        assert got == (w['w13'].data_ptr(), w['w2'].data_ptr()), f'{kind} layer {w["layer_id"]}: a copy was made'


# -------------------------------------------------------------- the kda front rows in SGLang's _front_w (K3_FRONT_INPLACE)
FRONT_GU, FRONT_NE, FRONT_LAT = 1536, 896, 3584           # _front_w: shared gate | up, the router, the latent down-proj
FRONT_ROWS = FRONT_GU + FRONT_NE + FRONT_LAT               # 6016
NE_LOCAL, LAT_LOCAL = FRONT_NE // config.TP, FRONT_LAT // config.TP
FRONT_LOCAL = FRONT_GU + NE_LOCAL + LAT_LOCAL              # 2096: the tree's k3_front_local rows of rank r


def front_on(wlayout):
    """K3_FRONT_INPLACE: on unless 0, on every node (a mixed one too: SGLang's own forwards read the re-ordered rows
    through _install_front_gemm, no restore). ``wlayout`` is kept for the call sites."""
    return os.environ.get('K3_FRONT_INPLACE', '1') != '0'


def front_perm(rank, device=None):
    """The row order of _front_w with rank r's 2096 rows first, as the kda tree cats them (kernel.py prepare):
    gate | up, its 112 router rows, its 448 latent rows; then the other ranks' router rows, then their latent rows,
    each in SGLang's order. new[j] = old[perm[j]]."""
    ne0, lat0 = FRONT_GU + NE_LOCAL * rank, FRONT_GU + FRONT_NE + LAT_LOCAL * rank
    local = list(range(FRONT_GU)) + list(range(ne0, ne0 + NE_LOCAL)) + list(range(lat0, lat0 + LAT_LOCAL))
    taken = set(local)
    rest = [j for j in range(FRONT_GU, FRONT_ROWS) if j not in taken]
    return torch.tensor(local + rest, dtype=torch.int64, device=device)


@torch.no_grad()
def permute_rows(t, idx):
    """t[:] = t[idx] in place (one temporary of t's size)."""
    t.copy_(t.index_select(0, idx))


def _front_fallback_order(moe, inv):
    """The kda tree's replicated front GEMM (run_front without the rank split: N <= 64) reads the whole _front_w,
    now in front_perm's row order, so its F columns come out permuted: put them back in SGLang's order right after
    it, in the same stream (F: [k_split, N, 6016] fp32, k3m_route's split_stride). The tree's code is unchanged;
    its module function _gemm is wrapped."""
    if getattr(moe, 'aa_front_wrapped', False):
        return
    orig = moe._gemm

    def _gemm(kind, N, act_wait=False):
        fn = orig(kind, N, act_wait) if act_wait else orig(kind, N)
        if kind != 'front':
            return fn
        ks = moe._plan('front', N)[2] if moe.GEMM_2SM else moe.FRONT_SPLIT

        def run(*args):
            out = fn(*args)
            F = moe._ws(torch.device('cuda', torch.cuda.current_device()))['F'][:ks * N * FRONT_ROWS]
            Fv = F.view(ks * N, FRONT_ROWS)
            Fv.copy_(Fv.index_select(1, inv))
            return out
        return run

    moe._gemm, moe.aa_front_wrapped = _gemm, True


_FRONT_INV = {}         # data_ptr of a _front_w in front_perm's row order -> the inverse permutation


def _install_front_gemm():
    """SGLang's kimi_k3._k3_bf16_gemm (the only GEMM that reads _front_w: KimiK3MoE._forward_fused) wrapped: on a
    re-ordered _front_w its output columns are put back in SGLang's order (each column is the same row's dot product,
    so the values are SGLang's bit for bit -- checked at bind). Returns the wrapper (.orig: SGLang's)."""
    from sglang.srt.models import kimi_k3 as _sgl
    have = getattr(_sgl, 'aa_front_gemm', None)
    if have is not None:
        return have
    orig = _sgl._k3_bf16_gemm

    def gemm(x, weight, out=None, out_dtype=None):
        inv = _FRONT_INV.get(weight.data_ptr())
        if inv is None or weight.shape[0] != FRONT_ROWS:
            return orig(x, weight, out=out, out_dtype=out_dtype)
        assert out is None, 'the front GEMM writes into out='
        return orig(x, weight, out_dtype=out_dtype).index_select(-1, inv)

    gemm.orig = orig
    _sgl._k3_bf16_gemm = _sgl.aa_front_gemm = gemm
    return gemm


def _guard_moe_op(mlp, front, perm, inv):
    from ..ops.adapters import _fb, _verify_bs
    """The k3dcpep_moe operator bound on a layer whose _front_w is re-ordered (it reads the rows by position: its
    rank's router / latent slices): a call it serves -- one the k3layer operator declined -- gets SGLang's row order
    back around it. Its cheap declines are tested first, so a call it declines touches nothing."""
    run = getattr(mlp, 'aa_run', None)
    if run is None or getattr(mlp, 'aa_front_guard', False):
        return
    rows = run.args[1]

    def guarded(hidden_states, *args, prefix_sum=None, forward_batch=None, **kwargs):
        forward_batch = _fb(forward_batch)
        if forward_batch is None or prefix_sum is None or _verify_bs(forward_batch, hidden_states.shape[0], rows) is None:
            return None
        permute_rows(front, inv)
        try:
            return run(hidden_states, *args, prefix_sum=prefix_sum, forward_batch=forward_batch, **kwargs)
        finally:
            permute_rows(front, perm)

    mlp.aa_run, mlp.aa_front_guard = guarded, True


def _restored_forward(adapter, layer_id, tensors, front, orig, *args, **kwargs):
    """SGLang's decoder layer forward on a layer the k3layer route re-laid (its experts, its _front_w rows): its MoE
    (and the k3dcpep_moe role operator) read SGLang's layouts, so restore the bytes around the call and re-lay them
    after (experts ~2.5 ms a layer, the front rows ~0.05 ms)."""
    adapter.restores += 1
    from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
    serving = not get_in_autotune_dummy_run()       # FlashInfer's start-up autotune forward is not served
    if serving:
        adapter.restores_serving = getattr(adapter, 'restores_serving', 0) + 1
    n = getattr(adapter, 'restores_serving', 0)
    if (adapter.restores <= 3 or adapter.restores % 610 == 0 or torch.cuda.is_current_stream_capturing()
            or (serving and (n <= 3 or n % 61 == 0))):
        fb = kwargs.get('forward_batch')
        logger.warning('nv_kimik3_tp8dcp8ep8 k3layer: SGLang forward on re-laid layer %d (%s, capturing=%s, autotune=%s; '
                       '%d so far, %d outside the autotune): restoring its experts / front rows around it', layer_id,
                       getattr(getattr(fb, 'forward_mode', None), 'name', '?'),
                       torch.cuda.is_current_stream_capturing(), not serving, adapter.restores, n)
    for t in tensors:
        relayout_experts(t, inverse=True)
    if front is not None:
        permute_rows(front[0], front[2])
    try:
        return orig(*args, **kwargs)
    finally:
        for t in tensors:
            relayout_experts(t)
        if front is not None:
            permute_rows(front[0], front[1])


def front_in_place(layer, kernel, target):
    """The kda tree's k3_front_local (rank r's 2096 front rows, torch.cat-ed at prepare: 1.83 GB on 61 layers)
    replaced by the first rows of SGLang's own _front_w, whose rows are re-ordered in place so that rank r's come
    first (front_perm). Checked per layer: the moved rows equal the tree's copy byte for byte. The tree's
    replicated front GEMM (N <= 64) reads the whole re-ordered matrix: its output columns are put back in SGLang's
    order right after it (_front_fallback_order). SGLang's own forwards of the layer (prefill, the widths the
    operators decline: bs < 20 on a mixed node) read the re-ordered matrix as it is, through the one GEMM SGLang
    reads _front_w with (KimiK3MoE._forward_fused), whose output columns are put back the same way
    (_install_front_gemm: checked bit for bit against the unpermuted GEMM at bind); the k3dcpep_moe operator,
    which reads the rows by position, gets them back in SGLang's order around the calls it serves
    (_guard_moe_op)."""
    moe = kernel.moe_op
    assert moe.FRONT_RSPLIT, 'K3_FRONT_RSPLIT=0: the tree never reads k3_front_local'
    perm = front_perm(target.rank, target.device)
    inv = torch.argsort(perm)
    gemm = _install_front_gemm()
    probe = {}
    for i, (layer_id, w) in enumerate(layer.layers['kda']):
        front = w['w_front']
        local = target.k3_front_local[i]
        assert tuple(front.shape) == (FRONT_ROWS, config.HIDDEN) and front.is_contiguous(), tuple(front.shape)
        assert tuple(local.shape) == (FRONT_LOCAL, config.HIDDEN), tuple(local.shape)
        if i == 0:                            # SGLang's front GEMM at a decode, a verify and a prefill width
            g = torch.Generator(device=target.device).manual_seed(0)
            for n in (1, 9, 160, 2048):
                x = torch.randn(n, config.HIDDEN, generator=g, device=target.device).to(torch.bfloat16)
                probe[n] = (x, gemm.orig(x, front, out_dtype=torch.float32), gemm.orig(x, front))
        permute_rows(front, perm)
        assert torch.equal(front[:FRONT_LOCAL], local), f'layer {layer_id}: moved front rows differ from the copy'
        target.k3_front_local[i] = front[:FRONT_LOCAL]
        layer.front[layer_id] = (front, perm, inv)
        _FRONT_INV[front.data_ptr()] = inv
        if i == 0:
            for n, (x, ref32, ref16) in probe.items():
                assert torch.equal(gemm(x, front, out_dtype=torch.float32), ref32), f'front GEMM fp32 n={n}'
                assert torch.equal(gemm(x, front), ref16), f'front GEMM bf16 n={n}'
            probe.clear()
        _guard_moe_op(layer.mods[layer_id].mlp, front, perm, inv)
    _front_fallback_order(moe, inv)


def relay_in_place(layer, kind, kernel):
    """Every layer's w13 / w2 of the tree re-laid in SGLang's storage, each checked byte for byte on two experts
    against the tree's own transform (first layer) and the formula, and inverted back on a copy."""
    for n, (layer_id, w) in enumerate(layer.layers[kind]):
        for name in ('w13', 'w2'):
            t = w[name]
            ref = t[:2].clone()
            relayout_experts(t)
            want = _tile_formula(ref)
            if n == 0:
                tree = _tree_transform(kind, kernel, ref)
                assert torch.equal(tree, want), f'{kind} {name}: the tree\'s layout is not the formula'
            assert torch.equal(t[:2], want), f'layer {layer_id} {name}: in-place layout differs'
            back = t[:2].clone()
            relayout_experts(back, inverse=True)
            assert torch.equal(back, ref), f'layer {layer_id} {name}: the restore does not invert the layout'
        layer.relaid[layer_id] = (w['w13'], w['w2'])
