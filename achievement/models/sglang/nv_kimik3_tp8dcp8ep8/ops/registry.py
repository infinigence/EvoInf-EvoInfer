"""The operators a route may bind, and the switches that bind them.

Roles -- where an operator stands in, and what SGLang module it replaces (sglang/srt/models/kimi_k3.py):

  mla    self_attn of the 24 MLA layers      KimiK3MLAAttention.forward (DCP-sharded MLA, its o_proj partial)
  kda    self_attn of the 69 KDA layers      KimiK3DeltaAttention.forward (conv, delta rule, gated norm, o_proj)
  moe    mlp of layers 1..92                 KimiK3MoE.forward (router, latent down, routed + shared experts, tail add)
  mlp    mlp of layer 0                      KimiK3MLP.forward
  layer  a whole decoder layer               KimiK3DecoderLayer.forward (both attn-res aggregations, attention, the
                                             o_proj reduce, the MLP), called by the route's loop in its place

Switches, read once at start-up ("on unless ``0``"):

  K3_FUSED          master switch; 0 is SGLang's forward everywhere (the route itself stays out)
  K3_FUSED_<ROLE>   the role's operator (MLA, KDA, MOE, MLP, LAYER)
  K3_OP_<ROLE>      which REGISTRY entry the role binds, in place of OPERATORS[role]
  K3_WLAYOUT        the k3layer trees' expert-weight layouts (K3_WBLOCKS kda, K3_W_TILED mla), re-laid in SGLang's
                    own storage (ops/adapters.py K3Layer): auto (default) on a PD decode node only, 0 / 1 off / on
  K3_MIN_BS         the smallest verify batch the operators serve: 20 by default, 1 where K3_WLAYOUT is on (SGLang's
                    modules would read the re-laid experts through a restore on every small verify)
"""
from __future__ import annotations

import importlib
import os

ROLES = ('mla', 'kda', 'moe', 'mlp', 'layer')

MIN_BS = int(os.environ.get('K3_MIN_BS', '20'))
CHECKED_BS = (*range(1, 9), *range(10, 33, 2), 36, 40, 44, 48)
VERIFY_BS = tuple(b for b in CHECKED_BS if b >= MIN_BS)
VERIFY_ROWS = tuple(8 * b for b in VERIFY_BS)
VERIFY = 'VERIFY'                 # a REGISTRY row spec: verify_rows() at bind time


# K3_WLAYOUT: the k3layer trees' expert-weight layouts (K3_WBLOCKS kda block-ordered, K3_W_TILED mla tile-major)
#   auto (default)  on a PD-disaggregated decode node only (server_args.disaggregation_mode == 'decode'): no prefill
#                   runs there, so SGLang's own MoE (which reads the row-major layout) is almost never called
#   0 / 1           off / on everywhere (an explicit K3_WBLOCKS or K3_W_TILED still wins for that one)
def wlayout_on(env=None, server_args=None):
    """(on, why) for the k3layer expert-weight layouts."""
    env = os.environ if env is None else env
    mode = env.get('K3_WLAYOUT', 'auto').strip().lower()
    if mode in ('0', '1'):
        return mode == '1', f'K3_WLAYOUT={mode}'
    assert mode == 'auto', f'K3_WLAYOUT={mode}: auto, 0 or 1'
    if server_args is None:
        from ..compat import disaggregation_mode
        dmode = disaggregation_mode()
    else:
        dmode = getattr(server_args, 'disaggregation_mode', 'null')
    dmode = str(dmode or 'null').lower()
    return dmode == 'decode', f'disaggregation_mode={dmode}'


def min_bs(env=None, server_args=None):
    """K3_MIN_BS if set, else 1 where the expert layouts are re-laid (wlayout_on), else 20."""
    env = os.environ if env is None else env
    if env.get('K3_MIN_BS'):
        return int(env['K3_MIN_BS'])
    return 1 if wlayout_on(env, server_args)[0] else 20


def verify_rows(env=None, server_args=None):
    """The verify row counts the operators serve (8 per request), decided at bind time."""
    lo = min_bs(env, server_args)
    return tuple(8 * b for b in CHECKED_BS if b >= lo)

# name -> (module, how its row counts are read: an attribute holding a tuple, or a tuple)
REGISTRY: dict[str, tuple[str, object]] = {
    'k3dcpep_mla': ('nv_kimik3_tp8dcp8ep8.ops.fused.k3dcpep.mla.kernel', VERIFY),
    'k3dcpep_kda': ('nv_kimik3_tp8dcp8ep8.ops.fused.k3dcpep.kda.kernel', VERIFY),
    'k3dcpep_moe': ('nv_kimik3_tp8dcp8ep8.ops.fused.k3dcpep.moe.kernel', VERIFY),
    'k3dcpep_mlp': ('nv_kimik3_tp8dcp8ep8.ops.fused.k3dcpep.ffn.kernel', VERIFY),
    'k3layer': ('nv_kimik3_tp8dcp8ep8.ops.fused.k3layer', VERIFY),
}

# role -> the REGISTRY entry it binds by default; None: SGLang's module
OPERATORS: dict[str, str | None] = {'mla': 'k3dcpep_mla', 'kda': 'k3dcpep_kda', 'moe': 'k3dcpep_moe',
                                    'mlp': 'k3dcpep_mlp', 'layer': 'k3layer'}


def load(name):
    """The operator module of a registry entry and the row counts it serves, as a tuple."""
    path, rows = REGISTRY[name]
    module = importlib.import_module(path)
    if rows == VERIFY:
        rows = verify_rows()
    elif isinstance(rows, str):
        rows = getattr(module, rows)
    rows = (rows,) if isinstance(rows, int) else tuple(rows)
    return module, rows


class FusedPolicy:
    """The switches above, parsed once. ``enabled`` is the master (the route runs); each role flag is already AND-ed
    with it; ``operators`` is role -> the REGISTRY name it binds (None: SGLang's module)."""

    def __init__(self, env=None):
        env = os.environ if env is None else env
        on = lambda name: env.get(name, '1') != '0'
        self.enabled = on('K3_FUSED')
        self.operators = {}
        for role in ROLES:
            setattr(self, role, self.enabled and on(f'K3_FUSED_{role.upper()}'))
            name = env.get(f'K3_OP_{role.upper()}', OPERATORS[role]) or None
            if name is not None and name not in REGISTRY:
                raise ValueError(f'K3_OP_{role.upper()}={name}: not in the registry {sorted(REGISTRY)}')
            self.operators[role] = name

    @classmethod
    def off(cls):
        return cls({'K3_FUSED': '0'})

    def as_dict(self):
        return {'enabled': self.enabled, **{r: getattr(self, r) for r in ROLES}, 'operators': self.operators}

    def __repr__(self):
        return f'FusedPolicy({self.as_dict()})'


def plan(role, policy):
    """The operator names the role binds under ``policy``: [] (SGLang's module) or [name]."""
    assert role in ROLES, role
    name = policy.operators[role]
    return [name] if name is not None and getattr(policy, role) else []
