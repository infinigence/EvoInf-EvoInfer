"""CuTe-DSL version glue for the vendored operator trees (they are read-only: the shim lives here).

The MLA trees (fused/k3dcpep/mla, fused/k3layer/mla/op_mla) carry ``dsl_attrs.py``: inside ``carveout(p)`` every
compiled kernel gets CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = p, through a wrapper of
``CuTeDSL.generate_func_op`` installed once (flag ``CuTeDSL._k3_carveout_hook``). The trees wrote it for
nvidia-cutlass-dsl 4.6.2 (SGLang 0.5.19's image), where ``generate_func_op`` is a staticmethod; in 4.8.0 (SGLang
0.5.23's venv) it is an instance method, so the trees' wrapper calls it without ``self`` and every MLA compile fails
("generate_func_op() missing 1 required positional argument: 'kernel_name'", out/port0523_k3/r1 try 1).

``install()`` (before any tree compiles: ops.bind, the draft round) puts the same attribute logic in front of the
4.8 method and sets the flag, so the trees' ``_install`` returns early; their ``carveout`` contexts keep writing
their module's ``_STATE``, read here (every loaded ``dsl_attrs`` module: the first non-None carveout). On 4.6.2
(staticmethod) nothing is done: the trees' own hook works as vendored.
"""
from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def _carveout():
    for name, mod in list(sys.modules.items()):
        if name == 'dsl_attrs' or name.endswith('.dsl_attrs'):
            state = getattr(mod, '_STATE', None)
            if isinstance(state, dict) and state.get('carveout') is not None:
                return state['carveout']
    return None


def install():
    try:
        from cutlass.cutlass_dsl.cutlass import CuTeDSL
    except ImportError:
        return
    raw = CuTeDSL.__dict__.get('generate_func_op')
    if raw is None or isinstance(raw, staticmethod) or getattr(CuTeDSL, '_k3_carveout_hook', False):
        return
    orig = raw

    def generate_func_op(self, arg_types, arg_attrs, kernel_name, loc=None):
        op = orig(self, arg_types, arg_attrs, kernel_name, loc=loc)
        value = _carveout()
        if value is not None and "cu_attrs" in op.attributes:     # kernels (4.8: host-side funcs carry none)
            from cutlass._mlir import ir
            from cutlass._mlir.dialects import cuda as cuda_dialect

            attrs = {a.name: a.attr for a in op.attributes["cu_attrs"]}
            attrs[str(cuda_dialect.CUFunctionAttribute.preferred_shared_memory_carveout)] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), value)
            op.attributes["cu_attrs"] = ir.DictAttr.get(attrs)
        return op

    CuTeDSL.generate_func_op = generate_func_op
    CuTeDSL._k3_carveout_hook = True
    logger.info('nv_kimik3_tp8dcp8ep8: CuTe-DSL carveout hook installed for the instance-method generate_func_op '
                '(cutlass-dsl >= 4.8)')
