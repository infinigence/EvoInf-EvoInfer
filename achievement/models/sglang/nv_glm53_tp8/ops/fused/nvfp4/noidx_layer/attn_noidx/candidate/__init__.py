"""The candidate: owned CuTe DSL implementation of the shared-layer attention island.

    run_attention(inputs, weights, caches, metadata) -> attended
"""
from __future__ import annotations

import torch

from . import build

IS_REFERENCE_PASSTHROUGH = False
FP8 = torch.float8_e4m3fn

_PLANS = {}

PUSH_ADDR = None
# seam (solution): the fused seam's per-call tensors -- (slots, residual, gamma, out_res, out_norm, epoch), set by
# solution/kernel.py before every call when build.PUSH_SEAM_WORLD is on
SEAM_ARGS = None
GATHER_HOOK = None
GATHER_ADDR = None        # v2 (build.QKV_SPLIT_PUSH): Int64 [2], the gather buffer's multicast and local byte bases for the GEMM's push
# root all-reduce (solution, v2): called as ROOT_HOOK(pre, u, M) in place of the qkv GEMM + GATHER_HOOK on the
# pre-normalized entry -- solution/root_ar.py's K-split-over-the-ranks root projection fused with its all-reduce,
# writing all M rows of `u` (solution/kernel.py sets it before every call when its ROOT_AR is on)
ROOT_HOOK = None


def _plan_key(weights, md):
    """Cache key of a plan: the `weights` dict's identity AND the static metadata it was built for."""
    return (id(weights), tuple(sorted((k, v) for k, v in md.items()
                                     if k != 'context' or build.TUNE['vacp9'] or build.TUNE['lumma'] or build.TUNE['lummasw'] or build.TUNE['lummadiv'] or build.TUNE['fattn'] or build.TUNE['vumma'] or build.TUNE['vummadiv'] or build.TUNE['tg4'] or build.TUNE['pkv'])),
            # push / seam / prefetch configuration (solution): a plan's gemm_o instance depends on them; and the TUNE
            # knobs solution/kernel.py flips at call time (kernels_for keys its cache on the whole TUNE dict already)
            build.PUSH_HID, build.PUSH_SEAM_WORLD, build.PUSH_NPF, build.PUSH_LOCAL, build.TUNE['uks_dsmem'], build.TUNE['uks_par'],
            build.QKV_SPLIT_WORLD, build.QKV_SPLIT_RANK, build.QKV_SPLIT_PUSH)


class _Plan:
    """Everything derived from `weights` / `metadata` only (setup, built on first use)."""

    def __init__(self, weights, md, *, prenormalized=False, single_row=False):
        self.owner = weights
        self.md = md
        dev = weights['q_norm'].device
        self.k = build.kernels_for(md, prenormalized=prenormalized, single_row=single_row)
        self.norm_in = weights['norm_in'].float().contiguous()
        self.nw = torch.cat((weights['q_norm'].float(), weights['k_norm'].float())).contiguous()
        self.cos_sin = weights['cos_sin'].reshape(-1)
        self.kc_t = weights['w_kc'].transpose(1, 2).contiguous().view(-1)
        # Tensor-Core BF16 GEMM weights: lane-packed, [batch, n_out, K] with K the contracted dim.
        # The three linears are batch 1 and arrive as [out, in] BF16 -- they are packed exactly like
        # w_kc / w_vc, which is the whole shape of this port on the host side. `w_kc` / `w_vc` are
        # transposed first because the spec stores them [H, in, out].
        self.bf = {}
        weight_items = [('qkv', weights['qkv']['weight']), ('q2', weights['q_b']['weight']),
                        ('kc', weights['w_kc'].transpose(1, 2))]
        if self.k.get('_vo_fuse'):
            # Structural probe: reassociate W_vc followed by o_proj at setup.  The
            # runtime still consumes a plain BF16 weight and keeps the UMMA output seam.
            hidden = int(md['hidden'])
            heads = int(md['local_heads'])
            vdim = int(md['v_dim'])
            kvdim = int(md['kv_lora'])
            op = weights['o_proj']['weight'].view(hidden, heads, vdim).float()
            vc = weights['w_vc'].float()
            vo = torch.einsum('ohv,hkv->ohk', op, vc).to(torch.bfloat16).contiguous()
            # Keep the original o_proj blob as a non-GEMM argument for FusedAttnRange's
            # optional weight-prefetch signature; the probe's actual GEMM uses `vo`.
            weight_items.extend([('o', weights['o_proj']['weight']),
                                 ('vo', vo.view(hidden, heads * kvdim))])
        else:
            weight_items.extend([
                ('o', weights['o_proj']['weight']),
                ('vc', weights['w_vc'] if self.k.get('_fa2mv') else weights['w_vc'].transpose(1, 2)),
            ])
        for name, w in weight_items:
            w = w.contiguous()
            if ('pack_w_' + name) not in self.k:              # tcgen05/UMMA gemm: TMA reads the raw matrix
                if name == 'qkv' and ('rmsinv' in self.k or self.k.get('_rfold') or self.k.get('_rsm')):
                    # nfold: norm_in commutes into the contraction (rfold: same fold, the
                    # per-row 1/rms computed inside gemm_qkv's own epilog)
                    w = (w.float() * weights['norm_in'].float()).to(torch.bfloat16)
                if name == 'q2' and self.k.get('_qfold'):     # qfold: q_norm commutes the same way
                    w = (w.float() * weights['q_norm'].float()).to(torch.bfloat16)
                if name == 'q2' and self.k.get('_q2wide'):
                    w = torch.cat((w, torch.zeros(self.k['_q2wide'] - w.shape[0], w.shape[1],
                                                  dtype=w.dtype, device=w.device)))
                ck = self.k.get('_w_tiled', {}).get(name)
                if ck:
                    w = w.view(w.shape[0], w.shape[1] // ck, ck).permute(1, 0, 2).contiguous()
                if name == 'qkv' and self.k.get('_qkv_split'):
                    # qkv split (solution): this rank's column tiles of the (folded) weight -- a contiguous row range
                    c0, n_local, _ = self.k['_qkv_split']
                    assert not ck
                    w = w[c0:c0 + n_local]
                self.bf[name] = w.contiguous().view(-1).clone()
                continue
            wp = torch.empty(w.numel(), dtype=torch.bfloat16, device=dev)
            self.k['pack_w_' + name](w.view(-1), wp)
            self.bf[name] = wp
        # vsplit scratch: per-(pair, half) lane partials + the per-lane split-K semaphore
        # (counters MUST start zeroed; the winner lane re-arms its slot to 0 every call)
        if 'attn_values_split' in self.k:
            tiles = md['kv_lora'] // 16
            self.vs_part = torch.empty(md['M'] * tiles * 2 * 32 * 4, dtype=torch.float32, device=dev)
            self.vs_sem = torch.zeros(md['M'] * tiles * 32, dtype=torch.int32, device=dev)
        if self.k.get('_vumma') or self.k.get('_vummadiv'):
            self.vu_part = torch.empty(md['M'] * 8 * 4 * 512, dtype=torch.float32, device=dev)
            self.vu_sem = torch.zeros(md['M'] * 8 * 128, dtype=torch.int32, device=dev)
        # ktail scratch (Bf16GemmKT): per-gemm K-split tail partials + per-output-column
        # semaphore (MUST start zeroed; the winning lane re-arms its slot to 0 every call)
        self.kt = {}
        for name, (np_, ns) in self.k.get('_kt', {}).items():
            self.kt[name] = (torch.empty(np_, dtype=torch.float32, device=dev),
                             torch.zeros(ns, dtype=torch.int32, device=dev))
        # UMMA split-K scratch (Bf16GemmUNKS / Bf16GemmUKS), per gemm: FP32 tile partials +
        # the per-(tile, epilog thread) semaphore (MUST start zeroed; the last-arriving
        # thread re-arms its slot to 0 every call)
        self.uks = {}
        for name, (np_, ns) in self.k.get('_uks', {}).items():
            self.uks[name] = (torch.empty(np_, dtype=torch.float32, device=dev),
                              torch.zeros(ns, dtype=torch.int32, device=dev))
        if self.k.get('_qkv_first'):
            rows_x = 1 if single_row else md['M']
            xw = torch.zeros(rows_x * md['hidden'], dtype=torch.bfloat16, device=dev)
            yw = torch.empty(md['M'] * md['hidden'], dtype=torch.bfloat16, device=dev)
            sw = torch.zeros(self.uks['qkv'][1].numel(), dtype=torch.int32, device=dev)
            self.k['rmsnorm'](xw, self.norm_in, yw, sw)
            torch.cuda.synchronize()
            del xw, yw, sw
        self.ln2q_sem = (torch.zeros(self.k['_ln2q'], dtype=torch.int32, device=dev)
                         if self.k.get('_ln2q') else None)
        self.fa2_flags = (torch.zeros(self.k['_fa2nflag'], dtype=torch.int32, device=dev)
                          if self.k.get('_fa2nflag') else None)
        self.xpad = (torch.zeros(md['M'] * md['hidden'], dtype=torch.bfloat16, device=dev)
                     if self.k.get('_m1_nopad') else None)
        self.po = self.k.get('_po')
        if self.k.get('_fa2mv'):
            from .kernels_fa2 import PO_SEM_WORDS
            self.po_sem = torch.zeros(PO_SEM_WORDS, dtype=torch.int32, device=dev)
            self.csg = torch.empty(md['M'] * md['local_heads'] * md['kv_lora'], dtype=torch.bfloat16, device=dev)
        else:
            self.po_sem = None
            self.csg = None
        if self.po:
            self.po_stream = torch.cuda.Stream(device=dev)
            self.po_fork = torch.cuda.Event()
            self.po_join = torch.cuda.Event()
        self.hold = self.k.get('_hold')
        if self.hold:
            self.hold_stream = torch.cuda.Stream(device=dev)
            self.hold_fork = torch.cuda.Event()
            self.hold_join = torch.cuda.Event()
            self.hold_out = torch.zeros(self.hold, dtype=torch.int32, device=dev)
        self.inv = self.invq = None
        if self.k.get('_szero'):
            rows16 = -(-md['M'] // 16) * 16
            self.inv = torch.zeros(rows16, dtype=torch.float32, device=dev)
            self.invq = torch.zeros(rows16, dtype=torch.float32, device=dev)
        self.logits = None
        if self.k.get('_lzero'):
            self.logits = torch.zeros(md['M'] * md['local_heads'] * md['topk'], dtype=torch.float32, device=dev)
        self.st = None
        if self.k.get('_sfree'):
            self.st = torch.zeros(self.k['_sfree'], dtype=torch.float32, device=dev)
        if self.k.get('_schedtrace'):
            self.schedule_trace = torch.empty(self.k['_schedtrace'], dtype=torch.int64, device=dev)
        # Every slot and byte is overwritten after the cache writer each call.
        # q2 waits on this producer; kc waits on q2 before triggering logits.
        if self.k.get('_pkv'):
            self.packed_kv = torch.empty(md['M'] * md['topk'] * 144, dtype=torch.int32, device=dev)


def _plan(weights, md):
    key = _plan_key(weights, md)
    hit = _PLANS.get(key)
    if hit is None or hit.owner is not weights:
        hit = _PLANS[key] = _Plan(weights, md)
    return hit


_PLANS_M1 = {}


def _run_attention_m1(inputs, weights, caches, metadata, *, prenormalized=False):
    rows = build.TUNE['m1_rows']
    md_pad = dict(metadata, M=rows)
    key = (_plan_key(weights, md_pad), bool(prenormalized))
    plan = _PLANS_M1.get(key)
    if plan is None or plan.owner is not weights:
        plan = _PLANS_M1[key] = _Plan(weights, md_pad, prenormalized=prenormalized, single_row=True)
    if plan.k.get('_m1_nopad'):
        return _run_attention(inputs, caches, md_pad, plan, hidden_src=None)[:1]
    pad = {name: torch.empty((rows, *value.shape[1:]), dtype=value.dtype, device=value.device)
           for name, value in inputs.items()}
    plan.k['pad_single_row'](inputs['hidden'].view(-1), inputs['positions'], inputs['selection'].view(-1),
                             pad['hidden'].view(-1), pad['positions'], pad['selection'].view(-1))
    return _run_attention(pad, caches, md_pad, plan, hidden_src=None if prenormalized else inputs['hidden'])[:1]


@torch.inference_mode()
def run_attention(inputs, weights, caches, metadata):
    if metadata['M'] == 1:
        return _run_attention_m1(inputs, weights, caches, metadata)
    return _run_attention(inputs, caches, metadata, _plan(weights, metadata))


def _scale_rows(M, dtype, dev, k, owned=None):
    if owned is not None:
        return owned[:M]
    if k.get('_spad'):
        return torch.empty(-(-M // 16) * 16, dtype=dtype, device=dev)[:M]
    return torch.empty(M, dtype=dtype, device=dev)


def _run_attention(inputs, caches, metadata, plan, hidden_src=None):
    d = metadata
    P = plan
    k = P.k
    hidden_t, pos, selection = inputs['hidden'], inputs['positions'], inputs['selection']
    kv = caches['kv']
    dev = hidden_t.device
    M, hidden, q_lora, kv_lora, rope = d['M'], d['hidden'], d['q_lora'], d['kv_lora'], d['rope']
    H, nope, v_dim, topk = d['local_heads'], d['nope'], d['v_dim'], d['topk']
    f32, bf16 = torch.float32, torch.bfloat16
    u_width, v_width, o_in = q_lora + kv_lora + rope, H * (nope + rope), H * v_dim
    v_width = k.get('_q2wide') or v_width

    invq_ln2f = _scale_rows(M, f32, dev, k, P.invq) if k.get('_ln2f') else None

    def _bf(name, x, y):                                          # ktail / UMMA split-K gemms take their scratch pair
        extra = P.kt.get(name) or P.uks.get(name)
        if name == 'qkv' and k.get('_qkv_split'):
            y = y.view(-1)[k['_qkv_split'][0]:]                   # qkv split: `u` from this rank's first column on
            if k.get('_qkv_push'):
                if P.xpad is not None:
                    k['gemm_qkv'](P.bf['qkv'], P.xpad, y, *extra, x, GATHER_ADDR)
                else:
                    k['gemm_qkv'](P.bf['qkv'], x, y, *extra, GATHER_ADDR)
                return
        if name == 'o' and k.get('_seam_o'):
            k['gemm_o'](P.bf['o'], x, y, PUSH_ADDR, *SEAM_ARGS)   # push + the fused all-reduce seam (solution)
        elif name == 'o' and k.get('_push_o'):
            k['gemm_o'](P.bf['o'], x, y, PUSH_ADDR)               # push (solution): the seam's multicast slot address
        elif extra is None:
            k['gemm_' + name](P.bf[name], x, y)
        elif name == 'qkv' and P.xpad is not None:
            k['gemm_' + name](P.bf[name], P.xpad, y, *extra, x)   # m1_nopad v2: the GEMM pads `x` (one row) itself
        elif name == 'qkv' and invq_ln2f is not None:
            k['gemm_' + name](P.bf[name], x, y, *extra, P.nw, P.cos_sin, pos, invq_ln2f, kv.view(-1).view(FP8))
        else:
            k['gemm_' + name](P.bf[name], x, y, *extra)

    # 0. the layer's input RMSNorm. nfold: only the per-row 1/rms is computed (the per-column
    # weight sits in the folded qkv UMMA weight), and gemm_qkv reads the UN-normalized hidden.
    # rfold: not even that — gemm_qkv's epilog computes the 1/rms itself into the same FP32
    # scratch (written then read inside the kernel; passed uninitialized).
    u = torch.empty(M * u_width, dtype=bf16, device=dev)
    if k.get('_prenormalized') and ROOT_HOOK is not None:
        ROOT_HOOK(hidden_t, u, M)                                 # root all-reduce (solution): every row of `u`
    elif k.get('_prenormalized'):
        _bf('qkv', hidden_t.view(-1), u)
        if k.get('_qkv_split') and not k.get('_qkv_fused'):
            GATHER_HOOK(u, M)                                     # qkv split: the other ranks' latent columns into `u`
    elif 'rmsinv' in k or k.get('_rfold') or k.get('_rsm'):
        inv = _scale_rows(M, f32, dev, k, P.inv)              # spad: 16-row-backed [:M] view; szero: the plan's
        if 'rmsinv' in k:
            k['rmsinv'](hidden_t.view(-1), inv)
        uq = P.uks.get('qkv')
        if k.get('_qnorm'):
            invq = _scale_rows(M, f32, dev, k, P.invq)
            k['gemm_qkv'](P.bf['qkv'], hidden_t.view(-1), inv, u, *uq,
                          P.nw, P.cos_sin, pos, invq, kv.view(-1).view(FP8))
        elif uq is not None and P.xpad is not None:           # m1_nopad v2: the GEMM pads the single row itself
            k['gemm_qkv'](P.bf['qkv'], P.xpad, inv, u, *uq, hidden_t.view(-1))
        elif uq is not None:                                  # qkv split-K: scratch pair appended
            k['gemm_qkv'](P.bf['qkv'], hidden_t.view(-1), inv, u, *uq)
        else:
            k['gemm_qkv'](P.bf['qkv'], hidden_t.view(-1), inv, u)
    else:
        # -> `pre` BF16 [M, hidden], row-major
        pre = torch.empty(M * hidden, dtype=bf16, device=dev)
        if k.get('_qkv_first'):
            _bf('qkv', pre, u)
            src = hidden_t if hidden_src is None else hidden_src
            k['rmsnorm'](src.view(-1), P.norm_in, pre, P.uks['qkv'][1])
        else:
            k['rmsnorm'](hidden_t.view(-1), P.norm_in, pre)
            # 1a. the q_a | kv_a linear
            _bf('qkv', pre, u)

    if P.hold and not k.get('_hold_at'):
        P.hold_fork.record(torch.cuda.current_stream())
        P.hold_stream.wait_event(P.hold_fork)
        with torch.cuda.stream(P.hold_stream):
            k['hold'](P.hold_out)
        P.hold_join.record(P.hold_stream)
    po = P.po
    if po and po['fork'] == 1:
        P.po_fork.record(torch.cuda.current_stream())

    # v3 (_qkv_fused): gemm_q2 and its norm CTAs read the local gather buffer (same row pitch as `u`) and poll it
    u_q2 = GATHER_HOOK.view(M) if k.get('_qkv_fused') else u

    # 1b. q / k norms, k rope, KV rows written at `positions` -- one launch. qfold: the q block
    # emits only the per-row FP32 1/rms; gemm_q2 reads the un-normalized q latent out of `u`
    # through its strided B view (q_norm sits in the folded q_b weight).
    v = torch.empty(M * v_width, dtype=bf16, device=dev)
    if k.get('_qfold'):
        invq = invq_ln2f if invq_ln2f is not None else _scale_rows(M, f32, dev, k, P.invq)   # spad / szero views
        if 'latent_norms2' in k:
            k['latent_norms2'](u, P.nw, P.cos_sin, pos, invq, kv.view(-1).view(FP8))
        for _ in range(k.get('_nopn', 0)):                    # turn-8 node-cost probe; touches no memory
            k['noop_node'](P.nw)
        if k.get('_pkv'):
            k['pack_kv'](kv.view(-1).view(torch.int32), selection.view(-1), pos, P.packed_kv)
        uq2 = P.uks.get('q2')
        if k.get('_kcq'):
            p3 = torch.empty(M * 3 * H * kv_lora, dtype=f32, device=dev)
            r8 = torch.empty(M * H * rope, dtype=FP8, device=dev)
        if k.get('_q2norm'):
            k['gemm_q2'](P.bf['q2'], u, invq, v, P.nw, P.cos_sin, pos, kv.view(-1).view(FP8))
        elif k.get('_kcq'):
            k['gemm_q2'](P.bf['q2'], u_q2, invq, v, P.nw, P.cos_sin, pos, kv.view(-1).view(FP8), P.ln2q_sem,
                         P.bf['kc'], p3, r8)
        elif k.get('_ln2q'):
            k['gemm_q2'](P.bf['q2'], u, invq, v, P.nw, P.cos_sin, pos, kv.view(-1).view(FP8), P.ln2q_sem)
        elif uq2 is not None:                                 # q2 split-K: scratch pair appended
            k['gemm_q2'](P.bf['q2'], u, invq, v, *uq2)
        else:
            k['gemm_q2'](P.bf['q2'], u, invq, v)
    else:
        ql = torch.empty(M * q_lora, dtype=bf16, device=dev)
        k['latent_norms2'](u, P.nw, P.cos_sin, pos, ql, kv.view(-1).view(FP8))
        # 1c. per-head query projection (q_b)
        _bf('q2', ql, v)

    # 2. w_kc absorption written directly as the FP8 attention query + query rope -- one launch.
    # kcu: one batched tcgen05 pass writes BF16 `absorbed` instead; the FP8 pack + query rope
    # are rebuilt inside attn_logits' post-wait fragment production (same launch count).
    if k.get('_fattn'):
        mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
        k['kc_mla'](P.bf['kc'], v, P.cos_sin, pos, mq8)
        partial = torch.empty(M * 8 * H * kv_lora, dtype=f32, device=dev)
        stats = torch.empty(M * 8 * H * 2, dtype=f32, device=dev)
        compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
        k['attn_fused'](mq8, kv.view(-1).view(torch.int32), selection.view(-1), pos, partial, stats)
        k['attn_merge'](partial, stats, compp)
    else:
        sel_flat = selection.view(-1)
        kv_attention = P.packed_kv if k.get('_pkv') else kv.view(-1).view(torch.int32)
        logits = P.logits if P.logits is not None else torch.empty(M * H * topk, dtype=f32, device=dev)
        if k.get('_kcu'):
            absorbed = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
            k['gemm_kc_u'](P.bf['kc'], v, absorbed)
            # 3a. logits over the INPUT selection (slots as given; -1 padding masked by the softmax)
            k['attn_logits'](absorbed, v, P.cos_sin, pos, kv.view(-1).view(torch.int32), sel_flat, logits)
        else:
            if k.get('_kcq'):
                mq8 = None
            elif k.get('_kcf'):
                mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
            else:
                mq8 = torch.empty(M * H * (kv_lora + rope), dtype=FP8, device=dev)
                k['kc_mla'](P.bf['kc'], v, P.cos_sin, pos, mq8)
            # 3a. logits over the INPUT selection (slots as given; -1 padding masked by the softmax)
            if k.get('_sfree'):
                k['attn_logits'](mq8, kv.view(-1).view(torch.int32), sel_flat, pos, logits, P.st)
                compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
                k['attn_values'](logits, P.st, kv.view(-1).view(torch.int32), sel_flat, pos, compp)
                o_in_t = torch.empty(M * o_in, dtype=bf16, device=dev)
                _bf('vc', compp, o_in_t)
                attended = torch.empty(M, hidden, dtype=bf16, device=dev)
                _bf('o', o_in_t, attended.view(-1))
                return attended
            if k.get('_fa2'):
                nb = k['_fa2']
                partial = torch.empty(M * nb * H * kv_lora, dtype=f32, device=dev)
                stats = torch.empty(M * nb * H * 2, dtype=f32, device=dev)
                flags = P.fa2_flags
                if po and po['fork'] == 0:
                    P.po_fork.record(torch.cuda.current_stream())   # po: gemm_o may launch once the attention's primary is done
                if P.hold and k.get('_hold_at'):
                    # hold_at=1: the holder forks right before the attention launch (its CTAs land as the attention's
                    # primary completes) -- does the attention co-reside with small resident CTAs of another stream?
                    P.hold_fork.record(torch.cuda.current_stream())
                    P.hold_stream.wait_event(P.hold_fork)
                    with torch.cuda.stream(P.hold_stream):
                        k['hold'](P.hold_out)
                    P.hold_join.record(P.hold_stream)
                o_in_t = torch.empty(M * o_in, dtype=bf16, device=dev)
                wvc_t = P.bf['vc'] if k.get('_fa2mv') else P.bf['o']
                if k.get('_kcq'):
                    k['attn_fa2'](p3, r8, kv.view(-1).view(torch.int32), sel_flat, pos, partial, stats, P.bf['o'], flags,
                                  v, P.kc_t, P.cos_sin, wvc_t, o_in_t)
                else:                                         # R8 is a dummy (Q again) outside kcq
                    k['attn_fa2'](mq8, mq8, kv.view(-1).view(torch.int32), sel_flat, pos, partial, stats, P.bf['o'], flags,
                                  v, P.kc_t, P.cos_sin, wvc_t, o_in_t)
                if k.get('_fa2tail'):
                    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
                    _bf('o', o_in_t, attended.view(-1))
                    if P.hold:
                        torch.cuda.current_stream().wait_event(P.hold_join)
                    return attended
                if k.get('_fa2mv'):
                    k['attn_fa2_mergevc'](partial, stats, pos, P.bf['vc'], o_in_t, flags, P.po_sem, P.csg, P.bf['o'])
                    if po:
                        attended = torch.empty(M, hidden, dtype=bf16, device=dev)
                        P.po_stream.wait_event(P.po_fork)
                        with torch.cuda.stream(P.po_stream):
                            k['gemm_o'](P.bf['o'], o_in_t, attended.view(-1), P.po_sem)
                        P.po_join.record(P.po_stream)
                        torch.cuda.current_stream().wait_event(P.po_join)
                        if P.hold:
                            torch.cuda.current_stream().wait_event(P.hold_join)
                        return attended
                elif k.get('_vo_fuse'):
                    compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
                    k['attn_fa2_merge'](partial, stats, pos, compp)
                    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
                    _bf('vo', compp, attended.view(-1))
                    return attended
                else:
                    compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
                    k['attn_fa2_merge'](partial, stats, pos, compp)
                    _bf('vc', compp, o_in_t)
                attended = torch.empty(M, hidden, dtype=bf16, device=dev)
                _bf('o', o_in_t, attended.view(-1))
                if P.hold:
                    torch.cuda.current_stream().wait_event(P.hold_join)   # hold: join the holder probe's stream
                return attended
            if k.get('_schedtrace'):
                k['attn_logits'](mq8, kv_attention, sel_flat, logits, P.schedule_trace)
            elif k.get('_lmask'):
                # lmask: the gather also takes `positions`; slots at or beyond min(pos + 1, topk) address row 0
                k['attn_logits'](mq8, kv.view(-1).view(torch.int32), sel_flat, pos, logits)
            else:
                k['attn_logits'](mq8, kv_attention, sel_flat, logits)
        digits = torch.empty(M * build.TUNE['digits'] * (topk // 32 * 256), dtype=FP8, device=dev)
        if k.get('_selmask'):
            # selmask: valid slot <=> sel >= 0 AND slot < min(pos + 1, topk) (spec step 3; reference.mla's mask)
            k['attn_softmax'](logits, sel_flat, pos, digits)
        else:
            k['attn_softmax'](logits, sel_flat, digits.view(torch.int32) if build.TUNE['softmax4'] else digits)
        # `compp` is row-major [M, H, kv_lora] -- gemm_vc reads it through Bf16Gemm's direct path
        compp = torch.empty(M * H * kv_lora, dtype=bf16, device=dev)
        if k.get('_vummadiv'):
            k['attn_values_div'](digits, kv.view(-1).view(torch.int32), sel_flat, pos, compp, P.vu_part, P.vu_sem)
        elif k.get('_vumma'):
            k['attn_values_umma'](digits, kv.view(-1).view(torch.int32), sel_flat, pos, compp, P.vu_part, P.vu_sem)
        elif 'attn_values_split' in k:                                  # vsplit: 2 CTAs per (row, tile), @10K only
            k['attn_values_split'](digits, kv.view(-1).view(torch.int32), sel_flat, pos, compp, P.vs_part, P.vs_sem)
        else:
            k['attn_values'](digits, kv_attention if build.TUNE['values_kind'] in (3, 4, 5, 6, 7) else kv.view(-1).view(FP8),
                             sel_flat, pos, compp)

    # 4. value + output projection
    o_in_t = torch.empty(M * o_in, dtype=bf16, device=dev)
    _bf('vc', compp, o_in_t)
    attended = torch.empty(M, hidden, dtype=bf16, device=dev)
    _bf('o', o_in_t, attended.view(-1))
    return attended
