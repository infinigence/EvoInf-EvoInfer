"""Draft fixmem: both draft operators read one re-laid copy of the BF16 experts, the chain shares the extend's other
weights, and SGLang's NextN experts / eh_proj / attention are released and rebuilt bit for bit only around a NextN
forward SGLang runs itself (GLM53_DRAFT_FIXMEM, GLM53_DRAFT_FIXMEM_GLUE; ops/draft.py binds the operators)."""
from __future__ import annotations

import os

import torch

from .. import config

DRAFT_FIXMEM = os.environ.get('GLM53_DRAFT_FIXMEM', '1') != '0'
# its non-expert half (the chain's weights shared with the extend, SGLang's NextN eh_proj / attention released): on
# unless 0 (A/B against the experts-only form)
DRAFT_FIXMEM_GLUE = DRAFT_FIXMEM and os.environ.get('GLM53_DRAFT_FIXMEM_GLUE', '1') != '0'


def _unshuffle_experts(experts):
    """SGLang's flashinfer_trtllm BF16 experts -> the checkpoint's layout (exact: row permutations and a block
    re-layout of the bytes)."""
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache
    H, I, E = config.HIDDEN, config.MOE_INTER // config.TP, experts.w13_weight.shape[0]
    s13, s2 = experts.w13_weight, experts.w2_weight
    assert s13.dtype == s2.dtype == torch.bfloat16, (s13.dtype, s2.dtype)
    assert tuple(s13.shape) == (E, H * 2 // 128, 2 * I, 64), tuple(s13.shape)
    assert tuple(s2.shape) == (E, I * 2 // 128, H, 64), tuple(s2.shape)
    cache, dev = {}, s13.device
    p13 = _maybe_get_cached_w3_w1_permute_indices(cache, torch.empty(2 * I, 2 * H, dtype=torch.uint8), 128,
                                                  is_gated_act_gemm=True).to(dev)
    p2 = get_w2_permute_indices_with_cache(cache, torch.empty(H, 2 * I, dtype=torch.uint8), 128).to(dev)
    w13 = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=dev)
    w2 = torch.empty(E, H, I, dtype=torch.bfloat16, device=dev)
    for e in range(E):
        w13[e].view(torch.uint8)[p13] = s13[e].view(torch.uint8).permute(1, 0, 2).reshape(2 * I, 2 * H)
        w2[e].view(torch.uint8)[p2] = s2[e].view(torch.uint8).permute(1, 0, 2).reshape(H, 2 * I)
    return w13, w2


def _shuffle_indices(dev):
    """FlashInfer's TRT-LLM row permutations SGLang applied to w13 / w2 (unquant.py): row i of the shuffled matrix is
    row p[i] of the checkpoint's."""
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache
    H, I = config.HIDDEN, config.MOE_INTER // config.TP
    cache = {}
    p13 = _maybe_get_cached_w3_w1_permute_indices(cache, torch.empty(2 * I, 2 * H, dtype=torch.uint8), 128,
                                                  is_gated_act_gemm=True).to(dev)
    p2 = get_w2_permute_indices_with_cache(cache, torch.empty(H, 2 * I, dtype=torch.uint8), 128).to(dev)
    return p13.long(), p2.long()


class _Experts:
    """SGLang's routed NextN experts (FlashInfer TRT-LLM BF16: w13 [E, 2H / 128, 2I, 64], w2 [E, 2I / 128, H, 64], the
    rows permuted, 128-byte K blocks) rebuilt from the operators' tiles (W1t [E (+1) x 8, H / 64, 128, 64]: tile t of an
    expert = gate rows 64 t .. + 63 then up rows 64 t .. + 63; W2t [(E + 1) x 48, I / 64, 128, 64]: rows 128 t .. + 127).
    Both are K-blocked by 64 BF16 already, so a rebuild is one row gather per tensor: shuffled row i of block kb =
    tile row (t, r) of block kb."""

    CHUNK = 16                                       # experts per gather (the temporary is CHUNK x 200 MB)

    def __init__(self, experts, W1t, W2t):
        self.mod, E = experts, experts.w13_weight.shape[0]
        H, I = config.HIDDEN, config.MOE_INTER // config.TP
        dev = W1t.device
        self.E, self.shape13, self.shape2 = E, tuple(experts.w13_weight.shape), tuple(experts.w2_weight.shape)
        p13, p2 = _shuffle_indices(dev)
        j = torch.arange(2 * I, device=dev)
        # checkpoint row j of w13 (up rows 0 .. I - 1, gate rows I .. 2I - 1) -> its row in the gated tile order
        gated = torch.where(j < I, 128 * (j // 64) + 64 + j % 64, 128 * ((j - I) // 64) + (j - I) % 64)
        m13 = gated[p13]
        self.t13, self.r13 = m13 // 128, m13 % 128
        self.t2, self.r2 = p2 // 128, p2 % 128
        # [E, K blocks, tiles, 128 rows, 64]: views of the operators' copies
        self.v13 = W1t.view(-1, 2 * I // 128, H // 64, 128, 64)[:E].permute(0, 2, 1, 3, 4)
        self.v2 = W2t.view(-1, H // 128, I // 64, 128, 64)[:E].permute(0, 2, 1, 3, 4)
        ph = torch.zeros(1, dtype=torch.bfloat16, device=dev)
        self.ph13, self.ph2 = ph.expand(*self.shape13), ph.expand(*self.shape2)
        self.released, self.pinned = False, []

    def _fill(self, out13, out2, e0, e1):
        out13[e0:e1] = self.v13[e0:e1][:, :, self.t13, self.r13]
        out2[e0:e1] = self.v2[e0:e1][:, :, self.t2, self.r2]

    def check(self):
        """Every expert's rebuild against SGLang's tensors, bit for bit (before the release)."""
        s13, s2 = self.mod.w13_weight, self.mod.w2_weight
        for e0 in range(0, self.E, self.CHUNK):
            e1 = min(self.E, e0 + self.CHUNK)
            a = self.v13[e0:e1][:, :, self.t13, self.r13]
            b = self.v2[e0:e1][:, :, self.t2, self.r2]
            if not (torch.equal(a.view(torch.int16), s13[e0:e1].view(torch.int16))
                    and torch.equal(b.view(torch.int16), s2[e0:e1].view(torch.int16))):
                raise AssertionError(f'draft fixmem: experts {e0} .. {e1 - 1} do not rebuild SGLang\'s tensors')

    def release(self):
        before = torch.cuda.memory_allocated()
        self.mod.w13_weight.data, self.mod.w2_weight.data = self.ph13, self.ph2
        torch.cuda.empty_cache()
        self.released = True
        return (before - torch.cuda.memory_allocated()) / 2**30

    def restore(self):
        """SGLang's two tensors rebuilt into fresh tensors and put back on its parameters; returns them."""
        out13 = torch.empty(self.shape13, dtype=torch.bfloat16, device=self.v13.device)
        out2 = torch.empty(self.shape2, dtype=torch.bfloat16, device=self.v13.device)
        for e0 in range(0, self.E, self.CHUNK):
            self._fill(out13, out2, e0, min(self.E, e0 + self.CHUNK))
        self.mod.w13_weight.data, self.mod.w2_weight.data = out13, out2
        return out13, out2

    def drop(self):
        self.mod.w13_weight.data, self.mod.w2_weight.data = self.ph13, self.ph2


def _pool(op, skip=()):
    """The extend operator's BF16 device tensors (its state and its attention layer's copies), skip excluded."""
    st = op._ST.get('st')
    lay = getattr(getattr(op, 'attn', None), '_LAYERS', {}).get(0)
    out, seen = [], {id(t) for t in skip}

    def add(t):
        if isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous() \
                and t.numel() >= 4096 and id(t) not in seen:
            seen.add(id(t))
            out.append(t)
    for o in (st, lay):
        if o is None:
            continue
        for v in vars(o).values():
            for t in (v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else (v,)):
                add(t)
    return out


class _Dedup:
    """A weight the chain re-laid out, replaced by the extend's tensor (or aligned slice of one) holding the same
    bytes: the result of block_weight (flat, contiguous BF16) matched by torch.equal; the copy dropped."""

    def __init__(self, pool):
        self.pool, self.seen, self.shared, self.saved, self.kept = pool, 0, 0, 0, []

    def __call__(self, res):
        self.seen += 1
        n = res.numel()
        flat = res.view(-1)
        probe = min(n, 4096)
        for e in self.pool:
            f = e.view(-1)
            if f.numel() < n:
                continue
            for off in range(0, f.numel() - n + 1, n):
                v = f[off:off + n]
                if torch.equal(v[:probe], flat[:probe]) and torch.equal(v, flat):
                    self.shared += 1
                    self.saved += n * res.element_size()
                    return v
        self.kept.append(f'{n * res.element_size() / 2**20:.0f} MiB')
        return res


class _Glue:
    """SGLang's NextN eh_proj and attention tensors (``targets``), rebuilt from the extend's tiled copies: the
    dp4_attn_idx layer's (ops/fixmem.py fast_pairs / restore_fast into a transient Scratch, kv_b_proj composed) and
    the eh_proj tiles (ops/untile.py)."""

    def __init__(self, nextn, attn, lay, w_eh):
        from ..mem.fixmem import _sgl_tensors
        self.lay, self.w_eh = lay, w_eh
        self.targets = _sgl_tensors(attn, True) + [(nextn.eh_proj, 'weight', 'eh')]
        self.dev = w_eh.device
        self.eh_shape = tuple(nextn.eh_proj.weight.shape)
        ph = torch.zeros(1, dtype=torch.bfloat16, device=self.dev)
        self.ph = {name: ph.expand(*getattr(owner, attr).shape) for owner, attr, name in self.targets}
        self.pinned = []

    def _fill(self):
        from ..mem.fixmem import Scratch, restore_fast
        from ..mem.untile import untile
        S = Scratch(self.dev)
        restore_fast(self.lay, S)
        S.compose_kv_b(fast=True)
        eh = torch.empty(self.eh_shape, dtype=torch.bfloat16, device=self.dev)
        untile(self.w_eh, eh, 0)
        return S, eh

    @staticmethod
    def _view(S, eh, name):
        from ..mem.fixmem import _scratch_view
        return eh if name == 'eh' else _scratch_view(S, name)

    def check(self):
        """None when every target rebuilds bit for bit (shape, strides, values), else why not."""
        try:
            S, eh = self._fill()
        except Exception as exc:                      # noqa: BLE001
            return f'rebuild failed ({exc})'
        torch.cuda.synchronize()
        for owner, attr, name in self.targets:
            t, v = getattr(owner, attr), self._view(S, eh, name)
            if tuple(t.shape) != tuple(v.shape) or t.stride() != v.stride():
                return f'{name}: {tuple(t.shape)} / {t.stride()} vs the rebuild\'s {tuple(v.shape)} / {v.stride()}'
            if not torch.equal(t, v):
                return f'{name}: the rebuild differs from SGLang\'s'
        return None

    def _point(self, views):
        for owner, attr, name in self.targets:
            v = views[name]
            t = getattr(owner, attr)
            if isinstance(t, torch.nn.Parameter):
                t.data = v
            else:
                setattr(owner, attr, v)

    def release(self, layer_ns, st_lay):
        """Point SGLang's parameters at placeholders and drop the other references to its tensors (the draft
        namespace's and the extend's view of the layer: read only by prepare). Returns the GiB freed."""
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        self._point(self.ph)
        for ns in (layer_ns, st_lay):
            if ns is None:
                continue
            for k in ('w_kc', 'w_vc'):
                if hasattr(ns, k):
                    setattr(ns, k, self.ph[k])
        torch.cuda.empty_cache()
        return (before - torch.cuda.memory_allocated()) / 2**30

    def restore(self):
        S, eh = self._fill()
        self._point({name: self._view(S, eh, name) for _, _, name in self.targets})
        return S, eh

    def drop(self):
        self._point(self.ph)
