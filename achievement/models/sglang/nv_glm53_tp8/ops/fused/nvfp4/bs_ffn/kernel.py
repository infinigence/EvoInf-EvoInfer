"""    q = e4m3(pre / s1_in);  projected = bf16((q @ Wgu^T) * s1_in * s1_w)           [M, 3072]
    act = bf16(silu(projected[:, :1536]) * projected[:, 1536:])                    [M, 1536]
    hidden = bf16((e4m3(act / s2_in) @ Wd^T) * s2_in * s2_w)                        [M, 6144]
"""
import os

import torch

from . import ffn16
from . import ffn_big
from . import ffn_common
from . import ffn_d
from . import ffn_dt
from . import ffn_p
from . import ffn_pt

HID = ffn16.HID
NTOK = ffn16.NTOK
PD_MIN = int(os.environ.get("FFN_PD_MIN", "9"))
BIG_MIN = int(os.environ.get("FFN_BIG_MIN", "999"))
if os.environ.get("FFN_BIG", "0") == "1":
    BIG_MIN = PD_MIN
# P/D with the weight tiles as the MMA A operand in tensor memory (ffn_pt / ffn_dt) for M >= TA_MIN
TA_MIN = int(os.environ.get("FFN_TA_MIN", "9"))


@torch.no_grad()
def run(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight, down_weight_scale,
        down_input_scale, **kwargs):
    M = pre.shape[0]
    hidden = torch.empty((M, HID), dtype=torch.bfloat16, device=pre.device)
    if M >= PD_MIN:
        if M >= BIG_MIN:
            ffn_big.launch(pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight,
                           down_weight_scale, down_input_scale, hidden)
        else:
            st = ffn_common.state(pre.device)
            if M >= TA_MIN:
                ffn_pt.launch(st, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale)
                ffn_dt.launch(st, down_weight, down_weight_scale, down_input_scale, hidden)
                st.slot = (st.slot + 1) % 16
                return hidden
            if st.flags_pending and ffn_p.EARLY_D:
                # rearm() deferred to the forward's first P/D call: no act_q tag of an earlier call may survive into it
                # (a captured call replayed twice in a row would otherwise see its own previous tags)
                st.flags.zero_()
                st.flags_pending = False
            st.calls += 1
            tag = (st.calls & 0x3FFFFFFF) + 1     # never 0 (the reset value), distinct for consecutive calls
            ffn_p.launch(st, tag, pre, gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_input_scale)
            ffn_d.launch(st, tag, down_weight, down_weight_scale, down_input_scale, hidden)
            st.slot = (st.slot + 1) % 16
        return hidden
    chunks = -(-M // NTOK)
    base, extra = divmod(M, chunks)
    m0 = 0
    for c in range(chunks):
        m1 = m0 + base + (1 if c < extra else 0)
        ffn16.launch(pre[m0:m1], gate_up_weight, gate_up_weight_scale, gate_up_input_scale, down_weight,
                     down_weight_scale, down_input_scale, hidden[m0:m1])
        m0 = m1
    return hidden


def rearm(device):
    # every path defers its scratch reset to its own first launch of the forward (no graph node unless it runs)
    ffn16.rearm(device)
    ffn_big.rearm(device)
    ffn_common.state(device).flags_pending = ffn_p.EARLY_D
