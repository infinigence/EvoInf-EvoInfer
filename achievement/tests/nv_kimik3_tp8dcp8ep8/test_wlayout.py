"""CPU checks of the k3layer expert layouts in SGLang's storage: when they are on (K3_WLAYOUT), the verify widths that
go with them (K3_MIN_BS), and the in-place re-layout and its restore."""
import types

import torch

from nv_kimik3_tp8dcp8ep8.ops import registry as fused
from nv_kimik3_tp8dcp8ep8.ops import adapters
from nv_kimik3_tp8dcp8ep8.mem import inplace

DECODE, MIXED = types.SimpleNamespace(disaggregation_mode='decode'), types.SimpleNamespace(disaggregation_mode='null')


def test_auto_follows_the_decode_node():
    assert fused.wlayout_on({}, DECODE)[0] is True
    assert fused.wlayout_on({}, types.SimpleNamespace(disaggregation_mode='prefill'))[0] is False
    assert fused.wlayout_on({}, MIXED)[0] is False


def test_forced():
    assert fused.wlayout_on({'K3_WLAYOUT': '0'}, DECODE)[0] is False
    assert fused.wlayout_on({'K3_WLAYOUT': '1'}, MIXED)[0] is True


def test_min_bs_follows_the_layout_unless_set():
    assert fused.min_bs({}, MIXED) == 20 and fused.min_bs({}, DECODE) == 1
    assert fused.min_bs({'K3_MIN_BS': '20'}, DECODE) == 20 and fused.min_bs({'K3_MIN_BS': '4'}, MIXED) == 4
    assert fused.verify_rows({}, MIXED) == fused.VERIFY_ROWS               # the default as before (bs >= 20)
    rows = fused.verify_rows({}, DECODE)
    assert rows[0] == 8 and 8 * 44 in rows and 8 * 9 not in rows        # every CUDA-graph width, 9 is not one


def test_relayout_is_the_trees_permutation_and_inverts():
    g = torch.Generator().manual_seed(0)
    for shape in ((3, 256, 128), (17, 384, 192)):                         # 17 > CHUNK_EXPERTS: two chunks
        w = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
        ref = w.clone()
        inplace.relayout_experts(w)
        E, R, C = shape
        blocks = ref.view(E, R // 128, 128, C // 64, 64).permute(0, 1, 3, 2, 4).contiguous()
        assert torch.equal(w.view(-1), blocks.view(-1))                    # every 128 x 64 box contiguous
        assert torch.equal(inplace._tile_formula(ref), w)
        inplace.relayout_experts(w, inverse=True)
        assert torch.equal(w, ref)


def test_front_perm_moves_the_trees_local_rows_first_and_inverts():
    g = torch.Generator().manual_seed(1)
    for rank in (0, 3, 7):
        front = torch.randn(inplace.FRONT_ROWS, 32, generator=g)
        # the kda tree's k3_front_local (fused/k3layer/kda/kernel.py prepare)
        local = torch.cat((front[:1536], front[1536 + 112 * rank:1536 + 112 * (rank + 1)],
                           front[2432 + 448 * rank:2432 + 448 * (rank + 1)]))
        perm = inplace.front_perm(rank)
        assert sorted(perm.tolist()) == list(range(inplace.FRONT_ROWS))
        moved = front.clone()
        inplace.permute_rows(moved, perm)
        assert torch.equal(moved[:inplace.FRONT_LOCAL], local)
        inv = torch.argsort(perm)
        x = torch.randn(5, 32, generator=g)
        # the replicated front GEMM over the moved rows, its columns put back: SGLang's order
        assert torch.allclose((x @ moved.T).index_select(1, inv), x @ front.T)
        inplace.permute_rows(moved, inv)
        assert torch.equal(moved, front)


def test_front_on_everywhere_unless_0(monkeypatch):
    monkeypatch.delenv('K3_FRONT_INPLACE', raising=False)
    assert inplace.front_on(True) is True and inplace.front_on(False) is True
    monkeypatch.setenv('K3_FRONT_INPLACE', '0')
    assert inplace.front_on(True) is False and inplace.front_on(False) is False


def test_front_gemm_puts_columns_back():
    """SGLang's front GEMM on a re-ordered _front_w (fp32 here: F.linear) gives SGLang's columns."""
    from sglang.srt.models import kimi_k3 as _sgl
    gemm = inplace._install_front_gemm()
    assert _sgl._k3_bf16_gemm is gemm and inplace._install_front_gemm() is gemm
    front = torch.randn(inplace.FRONT_ROWS, 64)
    x = torch.randn(5, 64)
    want = gemm.orig(x, front)
    perm = inplace.front_perm(3)
    inv = torch.argsort(perm)
    inplace.permute_rows(front, perm)
    inplace._FRONT_INV[front.data_ptr()] = inv
    try:
        assert torch.equal(gemm(x, front), want)
        other = torch.randn(7, 64)
        assert torch.equal(gemm(x, other), gemm.orig(x, other))
    finally:
        inplace._FRONT_INV.pop(front.data_ptr())
