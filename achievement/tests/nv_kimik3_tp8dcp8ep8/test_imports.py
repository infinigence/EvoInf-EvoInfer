"""The SGLang-side modules import against the container's SGLang 0.5.19 and see the names they use."""
import pytest

sgl = pytest.importorskip('sglang.srt.models.kimi_k3')


def test_sglang_names():
    from nv_kimik3_tp8dcp8ep8.compat import V0523
    names = ['KimiK3ForConditionalGeneration', 'KimiK3LinearForCausalLM', 'KimiK3DecoderLayer',
             'KimiK3MLAAttention', 'KimiK3DeltaAttention', 'KimiK3MoE', 'KimiK3MLP', '_cdiv', 'k3_sp_collective',
             '_k3_symm_o_proj_out', '_k3_bf16_gemm', 'get_parallel']
    # route.py's 0.5.23 forward reads these off SGLang's module; 0.5.19's the SP-MoE row helpers
    names += ['AuxHiddenStatePacker', 'AuxHiddenStateList'] if V0523 else ['_sp_all_gather_rows', '_sp_local_rows']
    for name in names:
        assert hasattr(sgl, name), name
    if V0523:
        m = sgl.KimiK3LinearModel
        assert isinstance(getattr(m, 'packs_aux_hidden_states', None), property)
        assert callable(getattr(m, '_dspark_capture_stream', None))
        from sglang.srt.layers.layer_boundary.residual import batch
        for name in ('start', 'fold', 'final_norm', 'snapshot', 'written_residual'):
            assert callable(getattr(batch, name, None)), name


def test_dspark_sampler_names():
    from nv_kimik3_tp8dcp8ep8.compat import V0523
    from sglang.srt.speculative.dspark_components import dspark_draft_sampler as mod
    import inspect
    src = inspect.getsource(mod.DsparkDraftSampler)
    want = (('self.params', 'self.step_logits', 'self.greedy_draft', 'self.verify_ids', 'self.confidence_out')
            if V0523 else ('self.folded_sampling', 'self.corrected_out', 'self.temperatures', 'self.greedy_mask'))
    for name in want:
        assert name in src, name


def test_model_classes_register_by_name():
    from nv_kimik3_tp8dcp8ep8.model import kimi_k3
    names = [c.__name__ for c in kimi_k3.EntryClass]
    assert names == ['KimiK3ForConditionalGeneration', 'DSparkDraftModel']
    from nv_kimik3_tp8dcp8ep8.model.forward import route
    assert route.TargetRoute.__init__.__code__.co_varnames[:4] == ("self", "top", "lm", "policy")
