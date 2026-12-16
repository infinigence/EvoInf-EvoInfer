"""CPU checks of the paged route's whole-iteration and draft binding: layer roles, the draft plan, the batch arguments."""
import torch

from nv_glm53_tp8 import config
from nv_glm53_tp8.ops.registry import FusedPolicy, paged_draft_plan, paged_layer_plan


WHOLE = {'GLM53_PAGED_WHOLE': '1'}


def roles(**env):
    p = FusedPolicy({**WHOLE, **env})
    return [paged_layer_plan(config.indexed(i), i < config.DENSE_LAYERS, p) for i in range(config.LAYERS)]


def test_whole_iterations_off_by_default():
    p = FusedPolicy({})
    assert not p.paged_whole
    assert [paged_layer_plan(config.indexed(i), i < config.DENSE_LAYERS, p) for i in range(config.LAYERS)] == \
        [[]] * config.LAYERS                                                   # the bs_* blocks everywhere
    assert paged_draft_plan(p, True) == (None, None)                           # SGLang's draft forward
    assert not FusedPolicy({'GLM53_PAGED_WHOLE': '0'}).paged_whole
    assert not FusedPolicy({'GLM53_PAGED_WHOLE': '1', 'GLM53_FUSED': '0'}).paged_whole


def test_every_moe_layer_has_a_whole_iteration():
    r = roles()
    assert r[:config.DENSE_LAYERS] == [[]] * config.DENSE_LAYERS               # 0..2: bs_attn_idx + bs_ffn
    idx = [i for i, x in enumerate(r) if x == ['nvfp4/paged_idx_layer']]
    noidx = [i for i, x in enumerate(r) if x == ['nvfp4/paged_noidx_layer']]
    assert idx == list(range(6, 75, 4)) and len(idx) == 18
    assert noidx[:3] == [3, 4, 5] and noidx[-1] == config.LAYERS - 1 and len(noidx) == 57   # the last layer too
    assert sorted(idx + noidx) == list(range(config.DENSE_LAYERS, config.LAYERS))


def test_layer_switches():
    r = roles(GLM53_FUSED_IDX_LAYER='0')
    assert not any(x == ['nvfp4/paged_idx_layer'] for x in r) and r[7] == ['nvfp4/paged_noidx_layer']
    assert roles(GLM53_FUSED='0') == [[]] * config.LAYERS


def test_draft_plan():
    p = FusedPolicy(WHOLE)
    assert paged_draft_plan(p, True) == ('nvfp4/paged_mtp_draft', 'nvfp4/paged_mtp_chain')
    assert paged_draft_plan(p, False) == ('nvfp4/paged_mtp_draft', None)     # the chain needs the index share
    assert paged_draft_plan(FusedPolicy({**WHOLE, 'GLM53_FUSED_DRAFT': '0'}), True) == (None, 'nvfp4/paged_mtp_chain')
    assert paged_draft_plan(FusedPolicy({**WHOLE, 'GLM53_FUSED': '0'}), True) == (None, None)


def test_fit_cuts_and_pads_to_the_fixed_width():
    from nv_glm53_tp8.model.forward.paged.route import fit
    t = torch.arange(12, dtype=torch.int64).view(2, 6)
    cut = fit(t[:, ::1], 4)
    assert cut.dtype == torch.int32 and cut.is_contiguous() and cut.tolist() == [[0, 1, 2, 3], [6, 7, 8, 9]]
    pad = fit(t[:, :3], 5)
    assert pad.tolist() == [[0, 1, 2, 0, 0], [6, 7, 8, 0, 0]] and pad.dtype == torch.int32
    assert fit(t, None).shape == (2, 6)


def test_draft_seq_lens_take_the_first_row_and_sglang_padding():
    from nv_glm53_tp8.model.forward.paged.draft import PagedDraftRoute
    B, n = 3, 4
    pos = torch.tensor([100, 101, 102, 103, 7, 8, 9, 10, 0, 0, 0, 0])
    loc = torch.tensor([6500, 6501, 6502, 6503, 900, 901, 902, 903, 0, 0, 0, 0])   # request 2: a padding row
    s = PagedDraftRoute._seq_lens(pos, loc, B, n)
    assert s.dtype == torch.int32 and s.tolist() == [100, 7, 1]
    assert PagedDraftRoute._seq_lens(torch.tensor([5, 0]), torch.tensor([77, 0]), 2, 1).tolist() == [5, 1]
