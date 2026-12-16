"""model/forward/paged/capture.py on CPU, with fakes: the trigger, the wrappers and what one recorded forward writes."""
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip('safetensors')
from safetensors.torch import load_file  # noqa: E402

from nv_glm53_tp8 import config  # noqa: E402
from nv_glm53_tp8.model.forward.paged import capture  # noqa: E402

P = config.PAGE_SIZE


class Module:
    """nn.Module's call: through the (instance-level) forward."""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Mode:
    def __init__(self, verify):
        self.verify, self.name = verify, 'TARGET_VERIFY' if verify else 'DECODE'

    def is_target_verify(self):
        return self.verify


def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, 'DIR', str(tmp_path))
    monkeypatch.setattr(capture, 'BS', 2)
    monkeypatch.setattr(capture, 'SKIP', 0)
    monkeypatch.setattr(capture, 'ATTN_LAYERS', (6, 7))
    monkeypatch.setattr(capture, 'MLP_LAYERS', (3,))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    real_empty = torch.empty
    monkeypatch.setattr(torch, 'empty', lambda *a, pin_memory=False, **k: real_empty(*a, **k))   # no pinning on CPU
    import sglang.srt.distributed as sd
    import torch.distributed as dist
    monkeypatch.setattr(sd, 'get_tp_group', lambda: SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None))
    monkeypatch.setattr(dist, 'all_gather_object', lambda out, obj, group=None: out.__setitem__(0, obj))

    def attn_forward(self, positions, hidden_states, forward_batch, zero_allocator, layer_scatter_modes=None,
                     llama_4_scaling=None, prev_topk_indices=None):
        sel = torch.full((hidden_states.shape[0], 2048), -1, dtype=torch.int32)
        return hidden_states * 2, (sel if prev_topk_indices is None else prev_topk_indices)

    layers = []
    for L in range(8):
        attn = Module()
        attn.forward = attn_forward.__get__(attn)
        mlp = Module()
        mlp.forward = (lambda self, x, fb=None, z=None: x + 1).__get__(mlp)
        layers.append(SimpleNamespace(self_attn=attn, mlp=mlp))
    lm = SimpleNamespace(model=SimpleNamespace(layers=layers))
    # two requests of 5 rows: request 0 holds pages 3, 1 (positions 0..69), request 1 page 5 (positions 0..9)
    N, slots = 5, 8 * P
    r2t = torch.zeros(4, 128, dtype=torch.int32)
    r2t[2, :70] = torch.cat((torch.arange(3 * P, 4 * P), torch.arange(P, P + 6)))
    r2t[0, :10] = torch.arange(5 * P, 5 * P + 10)
    seq_lens = torch.tensor([65, 5])
    positions = torch.cat((torch.arange(65, 70), torch.arange(5, 10)))
    loc = torch.cat((r2t[2, 65:70], r2t[0, 5:10])).to(torch.int64)
    kv = [torch.randint(0, 255, (slots, 1, config.KV_ROW_BYTES), dtype=torch.uint8) for _ in range(8)]
    ix = torch.randint(0, 255, (8, config.INDEX_PAGE_BYTES), dtype=torch.uint8)
    pool = SimpleNamespace(kv_buffer=kv, start_layer=0, get_index_k_with_scale_buffer=lambda L: ix)
    fb = SimpleNamespace(forward_mode=Mode(True), batch_size=2, positions=positions, out_cache_loc=loc,
                         seq_lens=seq_lens, req_pool_indices=torch.tensor([2, 0]),
                         req_to_token_pool=SimpleNamespace(req_to_token=r2t), token_to_kv_pool=pool)
    return lm, fb, kv, ix, N


def test_capture_one_forward(monkeypatch, tmp_path):
    lm, fb, kv, ix, N = fake(monkeypatch, tmp_path)
    r2t = fb.req_to_token_pool.req_to_token
    cap = capture.install(lm, fb.token_to_kv_pool, r2t)
    del fb.token_to_kv_pool, fb.req_to_token_pool          # SGLang's ForwardBatch carries neither (2026-10-13 crash)
    layers = lm.model.layers
    M = fb.positions.shape[0]
    for mode, bs in ((Mode(False), 2), (Mode(True), 3)):            # not a verify / not the batch size: nothing
        cap.begin(SimpleNamespace(**(fb.__dict__ | {'forward_mode': mode, 'batch_size': bs})))
        assert not cap.armed
    dummy = SimpleNamespace(**(fb.__dict__ | {'out_cache_loc': torch.zeros(M, dtype=torch.int64)}))
    cap.begin(dummy)
    assert not cap.armed                                            # a runner dummy batch
    cap.begin(fb)
    assert cap.armed
    h = torch.randn(M, config.HIDDEN).to(torch.bfloat16)
    _, sel = layers[6].self_attn(fb.positions, h, fb, None)
    layers[7].self_attn(positions=fb.positions, hidden_states=h + 1, forward_batch=fb, zero_allocator=None,
                        prev_topk_indices=sel)
    layers[3].mlp(h, fb, None)
    cap.end(fb)
    assert cap.done and not cap.armed
    cap.writer.join()
    cap.begin(fb)
    assert not cap.armed                                            # once only
    assert (tmp_path / 'DONE').exists()
    batch = load_file(str(tmp_path / 'batch.safetensors'))
    assert batch['pages'].tolist() == [1, 3, 5]
    assert batch['req_to_token'][0, :70].tolist() == r2t[2, :70].tolist()
    assert (batch['req_to_token'][1, 10:] == -1).all() and (batch['req_to_token'][0, 70:] == -1).all()
    a6, a7, m3 = (load_file(str(tmp_path / f'{n}.safetensors')) for n in ('attn_l6', 'attn_l7', 'mlp_l3'))
    assert torch.equal(a6['hidden'], h) and 'prev_topk' not in a6 and 'topk' in a6
    assert torch.equal(a7['prev_topk'], sel) and 'topk' not in a7 and torch.equal(a7['out'], (h + 1) * 2)
    assert torch.equal(m3['x'], h) and torch.equal(m3['out'], h + 1)
    k6 = load_file(str(tmp_path / 'kv_l6.safetensors'))['kv']
    assert k6.shape == (3, P, config.KV_ROW_BYTES)
    assert torch.equal(k6[1], kv[6][3 * P:4 * P, 0])                # row r of a page tensor is page pages[r]
    assert torch.equal(load_file(str(tmp_path / 'index_l6.safetensors'))['index'], ix[[1, 3, 5]])
    assert not (tmp_path / 'index_l7.safetensors').exists()         # a shared layer has no index cache
    meta = json.loads((tmp_path / 'meta.json').read_text())
    assert meta['bs'] == 2 and meta['rows_per_request'] == N and meta['seq_lens'] == [65, 5]
    assert set(meta['rank_input_sums'][0]) == {'attn_l6.hidden', 'attn_l7.hidden', 'attn_l7.prev_topk', 'mlp_l3.x'}
