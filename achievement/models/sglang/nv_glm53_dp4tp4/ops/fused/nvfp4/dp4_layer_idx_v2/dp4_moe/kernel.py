"""GLM-5.3-NVFP4 MoE block, rank 0 of the MoE's TP4 group in the DP4 TP4 layout, for the gathered verify rows of the
four DP ranks (M = 24 bs, bs = 1 .. 40: 24 .. 960 rows), CuTe-DSL on Blackwell.

Contract (moe_nvfp4's): run(pre, router_w, routing_bias, act_scale_inv, gemm1_weights, gemm1_weights_scale,
gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
shared_gate_up_weight, shared_down_weight) -> hidden [M, 6144] bf16 (this rank's partial); rearm(device) once per
forward (nothing to reset: the kernel's flag sets alternate by a device-side call epoch).

One persistent kernel per call (moe_dp4: see its docstring). Co-residency: one CTA per SM spinning on cross-CTA flags;
it assumes no other kernel runs concurrently on another stream (the engine runs the MoE block alone).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from . import moe_dp4  # noqa: E402

run = moe_dp4.run
rearm = moe_dp4.rearm
