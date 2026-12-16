"""memfix (``GLM53_MEMFIX``, on unless ``0``): the batch-1 route's memory, lossless only -- the operators read the same
bytes from fewer copies; no weight is re-quantized, re-laid, released for a restore, or computed differently.

  chain        mtp_chain's re-laid-out NextN weights (~2.52 GB per rank) are the same bytes as mtp_draft's: the two trees
               share their packers byte for byte (eh / gemv.pack_tiles / _pack_up / unshuffle), and the chain's qkv and
               q_b are row prefixes of the draft's qkv | wk and q_b | wq_b concatenations (pack_tiles is row-tile
               major). Each chain entry is replaced by the draft's tensor (or its prefix view) after checking it is
               equal byte for byte; the chain reads ``st.w[...]`` on every call, so this happens before any capture.
  embed        the NextN model's vocab shard of embed_tokens (0.24 GB) becomes a row view of the full table the
               draft operators gather (ops/weights.full_embedding), after an exact comparison.
  rope         ops/weights.cos_sin builds one fp32 table per rotary configuration and hands out prefix views
               (the target attention, the shared-layer and indexed-layer operators and the draft each built their own,
               at 33.6 MB each at 128k, 268 MB at 1M); a reused table is compared with a fresh one once.
  empty_cache  after the route's bind: the operators' build temporaries (the unshuffled NextN experts, the packers'
               per-expert lists, the embedding shards, the cat inputs: several GB) go back to the device instead of
               staying in torch's cache.

Not here (they cost a restore or a precision change; the user decides): releasing SGLang's attention or NextN expert
tensors behind a restore, the folded q_b.
"""
from __future__ import annotations

import importlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

MEMFIX = os.environ.get('GLM53_MEMFIX', '1') != '0'


def _kernel(module):
    """The operator package's kernel module (where its _STATE lives)."""
    return importlib.import_module(module.__name__ + '.kernel')


def _fit(src, like):
    """``src`` as a tensor of ``like``'s shape and dtype: itself, or its flat prefix (pack_tiles of a row prefix)."""
    if src.dtype != like.dtype or not src.is_contiguous():
        return None
    if tuple(src.shape) == tuple(like.shape):
        return src
    if src.numel() >= like.numel():
        return src.view(-1)[:like.numel()].view(like.shape)
    return None


@torch.no_grad()
def share_chain_weights(step_module, chain_module, draft):
    """mtp_chain's weight copies replaced by mtp_draft's tensors where byte-identical. Returns the bytes released."""
    sw = _kernel(step_module)._STATE[id(draft)].w
    cw = _kernel(chain_module)._STATE[id(draft)].w
    freed, kept = 0, []
    for k in list(cw):
        src = sw.get(k)
        cand = _fit(src, cw[k]) if src is not None else None
        if cand is None or cand.data_ptr() == cw[k].data_ptr() or not torch.equal(cand, cw[k]):
            kept.append(k)
            continue
        freed += cw[k].numel() * cw[k].element_size()
        cw[k] = cand
    logger.info('nv_glm53_tp8 memfix: mtp_chain shares mtp_draft\'s weights (%.2f GB, byte-identical)%s', freed / 1e9,
                f'; kept its own {kept}' if kept else '')
    return freed


@torch.no_grad()
def share_embed_shard(embed_module, full):
    """The vocab shard of ``embed_module`` re-pointed at its rows of the gathered table ``full`` (exact)."""
    from sglang.srt.distributed import get_tp_group
    tp = get_tp_group()
    shard = embed_module.weight.data
    n = shard.shape[0]
    rows = full[tp.rank_in_group * n:(tp.rank_in_group + 1) * n]
    if tuple(rows.shape) != tuple(shard.shape) or rows.dtype != shard.dtype or not torch.equal(rows, shard):
        logger.warning('nv_glm53_tp8 memfix: the embed shard differs from its rows of the gathered table, kept')
        return 0
    if shard.data_ptr() == rows.data_ptr():
        return 0
    embed_module.weight.data = rows
    logger.info('nv_glm53_tp8 memfix: NextN embed_tokens shard is a view of the gathered table (%.2f GB)',
                shard.numel() * shard.element_size() / 1e9)
    return shard.numel() * shard.element_size()


_ROPE = {}


def _rope_key(rotary_emb, device):
    """The rotary configuration that determines its table (every scalar attribute of the module)."""
    items = tuple(sorted((k, v) for k, v in vars(rotary_emb).items()
                         if isinstance(v, (int, float, bool, str, type(None)))))
    return (type(rotary_emb).__name__, items, str(device))


def cached_cos_sin(build, rotary_emb, capacity, device):
    """``build(rotary_emb, capacity, device)`` once per rotary configuration: a smaller capacity is a prefix view of a
    table already built (rows past the rotary table are zeros in both), checked against a fresh build on first reuse."""
    key = _rope_key(rotary_emb, device)
    have = _ROPE.get(key)
    if have is not None and have['table'].shape[0] >= capacity:
        view = have['table'][:capacity]
        if capacity not in have['checked']:
            fresh = build(rotary_emb, capacity, device)
            if not torch.equal(fresh, view):
                logger.warning('nv_glm53_tp8 memfix: rope prefix differs at capacity %d, building its own', capacity)
                return fresh
            have['checked'].add(capacity)
            del fresh
        return view
    table = build(rotary_emb, capacity, device)
    _ROPE[key] = {'table': table, 'checked': {capacity}}
    return table


def release(what):
    """The bind's temporaries back to the device."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    logger.info('nv_glm53_tp8 memfix: %s: empty_cache released %.2f GB (allocated %.2f GB)', what,
                (before - torch.cuda.memory_reserved()) / 1e9, torch.cuda.memory_allocated() / 1e9)


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class Canon:
    """Byte-identical tensors held once. ``add`` registers a tensor as a candidate (SGLang's weights, a kept copy);
    ``share`` returns the registered tensor equal to its argument (same dtype, numel, bytes: torch.equal), viewed in
    the argument's shape, or registers the argument. Candidates are bucketed by a sampled byte sum."""

    def __init__(self):
        self.groups = {}
        self.saved = {}

    @staticmethod
    def _key(flat):
        step = max(1, flat.numel() // 4096)
        sample = flat[::step].contiguous().view(torch.uint8)
        return flat.numel(), flat.dtype, int(sample.long().sum().item())

    def add(self, t):
        if t is None or not t.is_contiguous() or t.numel() == 0:
            return
        flat = t.view(-1)
        group = self.groups.setdefault(self._key(flat), [])
        if all(c.data_ptr() != flat.data_ptr() for c in group):
            group.append(flat)

    def share(self, t, tag):
        if (not isinstance(t, torch.Tensor) or not t.is_contiguous() or t.numel() == 0
                or _capturing()):
            return t
        flat = t.view(-1)
        group = self.groups.setdefault(self._key(flat), [])
        for c in group:
            if c.data_ptr() == flat.data_ptr():
                return t
            if torch.equal(c, flat):
                self.saved[tag] = self.saved.get(tag, 0) + t.numel() * t.element_size()
                return c.view(t.shape)
        group.append(flat)
        return t

    def drop(self, owner, key, tag):
        t = owner.pop(key)
        self.saved[tag] = self.saved.get(tag, 0) + t.numel() * t.element_size()

    def report(self, what):
        total = sum(self.saved.values())
        by = {}
        for tag, n in self.saved.items():
            by[tag.split(' ')[0]] = by.get(tag.split(' ')[0], 0) + n
        logger.info('nv_glm53_tp8 memfix: %s: %.2f GB of copies shared or dropped (%s)', what, total / 1e9,
                    ', '.join(f'{k} {v / 1e9:.2f} GB' for k, v in sorted(by.items())))
        return total


CANON = Canon()
_PLAN_CLASSES = (('noidx_plan', 'nv_glm53_tp8.ops.fused.nvfp4.noidx_layer.attn_noidx.candidate', 'noidx_layer'),
                 ('attn_noidx_plan', 'nv_glm53_tp8.ops.fused.nvfp4.attn_noidx.candidate', None),
                 ('attn_full_plan', 'nv_glm53_tp8.ops.fused.nvfp4.attn_full.candidate', None))


def _hook_plan_class(cls, tag, drop):
    """cls.__init__ followed by CANON over its ``bf`` (and the unread entries ``drop`` names deleted)."""
    if getattr(cls, 'aa_memfix', False):
        return
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        bf = getattr(self, 'bf', None)
        if not isinstance(bf, dict):
            return
        for name in drop:
            if name in bf and not _capturing():
                CANON.drop(bf, name, f'{tag}-unread {name}')
        for name, t in list(bf.items()):
            bf[name] = CANON.share(t, f'{tag} {name}')

    cls.__init__, cls.aa_memfix = __init__, True


def _sgl_weights(lm):
    """SGLang's contiguous attention weights of every layer (and their transposed views that are contiguous): the
    first candidates, so an operator's raw clone becomes SGLang's own tensor."""
    for layer in lm.model.layers:
        attn = layer.self_attn
        for mod in ('fused_qkv_a_proj_with_mqa', 'q_b_proj', 'o_proj'):
            w = getattr(getattr(attn, mod, None), 'weight', None)
            if isinstance(w, torch.Tensor):
                CANON.add(w)
        for name in ('w_kc', 'w_vc'):
            w = getattr(attn, name, None)
            if isinstance(w, torch.Tensor):
                CANON.add(w)
                if w.dim() == 3:
                    CANON.add(w.transpose(1, 2))


@torch.no_grad()
def share_target(lm, route, verify_rows):
    """After the target route's bind (every rank): the packs shared, the unread copies dropped, the plan classes
    hooked for the plans the warm-up builds. ``verify_rows``: the widest target forward the route runs."""
    _sgl_weights(lm)
    idx = importlib.import_module('nv_glm53_tp8.ops.fused.nvfp4.idx_layer.kernel') if route.idx_ops is not None else None
    noidx = importlib.import_module('nv_glm53_tp8.ops.fused.nvfp4.noidx_layer.kernel') if route.layer_ops is not None else None
    if idx is not None:                                 # idx_layer's packs first: they are the kept copies
        for P in idx._STATE.get('packs', ()):
            if idx.ROOT_AR and 'qkv' in P.bf:
                CANON.drop(P.bf, 'qkv', 'idx_pack-unread qkv')
            for name, t in list(P.bf.items()):
                P.bf[name] = CANON.share(t, f'idx_pack {name}')
    import sys
    for op in {id(o): o for o in (getattr(getattr(L, 'self_attn', None), 'aa_sliced', None)
                                  for L in lm.model.layers) if o is not None}.values():
        for P in op.packs.values():
            for name, t in list(P.bf.items()):
                P.bf[name] = CANON.share(t, f'attn_full_1m_pack {name}')
    mod_1m = 'nv_glm53_tp8.ops.fused.nvfp4.attn_full_1m.kernel'
    if mod_1m in sys.modules:                           # the operator's own prepare, if a route ever calls it
        for P in sys.modules[mod_1m]._STATE.get('packs', ()):
            for name, t in list(P.bf.items()):
                P.bf[name] = CANON.share(t, f'attn_full_1m_pack {name}')
    for tree in (idx, noidx):                           # RootAR's NT = 2 layout: read at M = 9 only
        root = tree._STATE.get('root') if tree is not None else None
        if root is None or verify_rows >= 9:
            continue
        assert tree.ROOT_NT_SMALL != 2 and tree.ROOT_NT == 2, (tree.ROOT_NT, tree.ROOT_NT_SMALL)
        for key in [k for k in root.w if k[1] == 2]:
            CANON.drop(root.w, key, f'{tree.__name__.split(".")[-2]}_root-unread nt2')
    for tag, path, owner in _PLAN_CLASSES:
        if path not in sys.modules:
            continue
        drop = ('qkv',) if owner == 'noidx_layer' and noidx is not None and noidx.ROOT_AR else ()
        _hook_plan_class(sys.modules[path]._Plan, tag, drop)
    return CANON.report('target operators bound')
