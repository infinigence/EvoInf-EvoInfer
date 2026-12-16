"""CUDA function attributes for this solution's CuTe-DSL kernels.

An SM's L1 / shared-memory split is fixed while CTAs are resident, and the driver picks it per kernel from that
kernel's own shared-memory need: a smem-light kernel runs with a small carveout, and the next kernel's
big-smem CTAs (the GEMMs, PDL dependents) cannot start on its SMs until it drains.  Kernels compiled inside
``carveout(100)`` carry CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100 % in their ``cu_attrs`` (the
dict the DSL already uses for the max dynamic smem opt-in), so every SM keeps the full shared-memory config and
a dependent's CTAs co-reside with the tail of the previous kernel whenever smem / registers / threads allow.
(The LaunchConfig ``preferred_smem_carveout`` hint does not reach the TVM-FFI launch path.)

Only kernels compiled inside the context get the attribute: other CuTe-DSL kernels of the process are
untouched."""

from __future__ import annotations

import contextlib

_STATE = {"carveout": None, "priority": None}


def _install():
    from cutlass.cutlass_dsl.cutlass import CuTeDSL

    if getattr(CuTeDSL, "_k3_carveout_hook", False):
        return
    orig = CuTeDSL.generate_func_op

    def generate_func_op(arg_types, arg_attrs, kernel_name, loc=None):
        op = orig(arg_types, arg_attrs, kernel_name, loc=loc)
        value = _STATE["carveout"]
        if value is not None:
            from cutlass._mlir import ir
            from cutlass._mlir.dialects import cuda as cuda_dialect

            attrs = {a.name: a.attr for a in op.attributes["cu_attrs"]}
            attrs[str(cuda_dialect.CUFunctionAttribute.preferred_shared_memory_carveout)] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), value)
            op.attributes["cu_attrs"] = ir.DictAttr.get(attrs)
        return op

    CuTeDSL.generate_func_op = staticmethod(generate_func_op)
    CuTeDSL._k3_carveout_hook = True


@contextlib.contextmanager
def carveout(percent):
    """Kernels compiled in this context prefer ``percent`` % of the unified L1 / smem as shared memory
    (None: no attribute)."""
    _install()
    prev = _STATE["carveout"]
    _STATE["carveout"] = percent
    try:
        yield
    finally:
        _STATE["carveout"] = prev


def _install_priority():
    """Kernels launched from code compiled inside ``priority(p)`` carry cudaLaunchAttributePriority = p (a launch
    attribute, kept by graph capture as the kernel node's priority): when SMs free up, the block scheduler prefers
    their pending CTAs over a lower-priority grid's (e.g. the post-attention chain over the forked g_proj)."""
    from cutlass._mlir.dialects import cuda as cuda_dialect

    if getattr(cuda_dialect, "_k3_priority_hook", False):
        return
    orig = cuda_dialect.launch_ex

    def launch_ex(result_type, kernel, cfg, *args, **kwargs):
        value = _STATE["priority"]
        if value is not None:
            from cutlass import Int32

            cuda_dialect.launch_cfg_priority(cfg, Int32(value).ir_value(), loc=kwargs.get("loc"),
                                             ip=kwargs.get("ip"))
        return orig(result_type, kernel, cfg, *args, **kwargs)

    cuda_dialect.launch_ex = launch_ex
    cuda_dialect._k3_priority_hook = True


def greatest_priority() -> int:
    """The device's greatest (numerically lowest) stream / launch priority."""
    from cuda.bindings import runtime as cudart

    err, least, greatest = cudart.cudaDeviceGetStreamPriorityRange()
    return int(greatest)


@contextlib.contextmanager
def priority(value):
    """Launches compiled in this context get launch priority ``value`` (None: no attribute)."""
    _install_priority()
    prev = _STATE["priority"]
    _STATE["priority"] = value
    try:
        yield
    finally:
        _STATE["priority"] = prev
