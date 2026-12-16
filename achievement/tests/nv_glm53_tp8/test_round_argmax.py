"""spec_round.py's argmax without full logits equals argmax over the gathered logits (CPU, ties included)."""
import pytest
import torch

spec_round = pytest.importorskip('nv_glm53_tp8.model.forward.spec_round')


def sliced_argmax(logits, tp):
    per = logits.shape[1] // tp
    pairs = torch.stack([spec_round.local_pair(logits[:, r * per:(r + 1) * per], r * per) for r in range(tp)])
    return spec_round.combine_pairs(pairs).long()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_random(dtype):
    g = torch.Generator().manual_seed(0)
    for rows in (1, 5, 9):
        logits = torch.randn(rows, 8 * 64, generator=g).to(dtype)
        assert torch.equal(sliced_argmax(logits, 8), logits.float().argmax(-1))


def test_ties_within_and_across_slices():
    logits = torch.zeros(4, 8 * 16, dtype=torch.bfloat16)
    logits[0, [5, 9]] = 3            # tie inside slice 0
    logits[1, [20, 100]] = 3         # tie across slices 1 and 6
    logits[2, [127, 0]] = 2          # last id vs first id
    # row 3: every logit equal -> id 0
    want = logits.float().argmax(-1)
    assert want.tolist() == [5, 20, 0, 0]
    assert torch.equal(sliced_argmax(logits, 8), want)


def test_large_ids_exact():
    logits = torch.full((1, 154880), -1.0)
    logits[0, 154879] = 5
    assert sliced_argmax(logits, 8).item() == 154879
