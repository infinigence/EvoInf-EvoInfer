"""    q = e4m3(pre / s1_in);  [g | u] = bf16((q @ Wgu^T) * s1_in * s1_w)               [M, 24576]
    act = bf16(silu(g) * u)                                                         [M, 12288]
    hidden = bf16((e4m3(act / s2_in) @ Wd^T) * s2_in * s2_w)                        [M, 6144]

M >= FUSED_MIN: one persistent kernel per call (ffn4_fused2.py, clusters of 2, one CTA per SM, programmatic
dependent launch: the weights start streaming before griddepcontrol.wait): X_q quantization, gate|up GEMM (stream-K)
bit-exact vs the baseline's cuBLAS, SwiGLU and requant -> act_q, then the down GEMM on cluster pairs (one 128-column
tile per pair, the halves of K reduced through DSMEM) -> hidden, the down weights streamed right behind the gate|up
weights.  M < FUSED_MIN: the same work as two persistent kernels chained with PDL (ffn4_gu.py + ffn4_dn.py).  Weights
are the MMA A operand (128-row tiles), tokens the MMA N (M rounded up to 16).
"""
import os

import torch

try:
    from . import ffn4_common as fc
    from . import ffn4_dn as ffn_dn
    from . import ffn4_fused as ffn_fused
    from . import ffn4_fused2 as ffn_fused2
    from . import ffn4_gu as ffn_gu
except ImportError:
    from . import ffn4_common as fc
    from . import ffn4_dn as ffn_dn
    from . import ffn4_fused as ffn_fused
    from . import ffn4_fused2 as ffn_fused2
    from . import ffn4_gu as ffn_gu

HID = fc.HID
FUSED_MIN = int(os.environ.get("FFN_FUSED_MIN", "0"))
# the fused kernel's down phase: 2 = cluster pairs exchanging halves through DSMEM (ffn4_fused2.py), 1 = stream-K over
# all CTAs with a global split-K reduction (ffn4_fused.py)
FUSED_VER = int(os.environ.get("FFN_FUSED_VER", "2"))
_GRID = {}


def _grid(device):
    if device.index not in _GRID:
        _GRID[device.index] = min(fc.GMAX, int(os.environ.get("FFN_G", "0")) or
                                  torch.cuda.get_device_properties(device).multi_processor_count)
    return _GRID[device.index]


@torch.no_grad()
def run(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
        down_input_scale, **kwargs):
    M = pre.shape[0]
    assert 1 <= M <= fc.NTMAX and pre.shape[1] == HID
    assert gate_up_weight.shape == (2 * fc.INTER, HID) and down_weight.shape == (HID, fc.INTER)
    if not pre.is_contiguous() or pre.data_ptr() % 32:
        pre = pre.contiguous().clone()
    st = fc.state(pre.device)
    G = _grid(pre.device)
    hidden = torch.empty((M, HID), dtype=torch.bfloat16, device=pre.device)
    if M >= FUSED_MIN:
        (ffn_fused2 if FUSED_VER == 2 else ffn_fused).launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight,
                         down_weight_scale, down_input_scale, hidden, G)
        return hidden
    ffn_gu.launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale, G)
    ffn_dn.launch(st, down_weight, down_weight_scale, down_input_scale, hidden, G)
    return hidden


def rearm(device):
    # the fused kernel's flags are epoch-relative and never need a reset; the two-kernel path's are zeroed here
    fc.state(device).flags.zero_()
