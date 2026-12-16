"""The sglang.srt.plugins entry point: put a KV route in front of SGLang without forking it.

Loaded by SGLang's ``load_plugins()`` in the engine and in every scheduler process (0.5.19:
entrypoints/engine.py, managers/scheduler.py), before the model runner builds its allocator and tree cache.

Switch: ``GLM53_KV_ROUTE`` (``kv_route()``, read by the model classes too)

Only for its own model classes: with SGLANG_EXTERNAL_MODEL_PACKAGE naming another package (nv_glm53_dp4tp4.model,
nv_kimik3_tp8dcp8ep8.model: the other plugins of this repo) ``register`` does nothing, so an install carrying all three entry
points leaves those servers' allocator and tree cache alone. Unset keeps the old behaviour (the hooks go in).

  identity (default)  the batch-1 route (nv_glm53_tp8/model/forward/hooks.py ``install``): the identity allocator, the aa-segment
                      prefix cache, the graph gate and the long-plan graphs, the one-graph round
  paged               SGLang's allocator and tree cache, and no fused route in the model classes (SGLang's forward
                      everywhere) until the paged route for bs = 10 / 32 lands (nv_glm53_tp8/model/forward/paged) -- today the way to A/B
                      the identity route against stock SGLang on the same build
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

KV_ROUTES = ('identity', 'paged')

PROFILE_RUNNERS = {     # GLM53_PROFILE_MARKS=1: record_function ranges around each CUDA-graph runner's work (profile only)
    'sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner': 'verify',
    'sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner.EAGLEDraftExtendCudaGraphRunner': 'draft_extend',
    'sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner': 'draft_decode',
}


def kv_route():
    route = os.environ.get('GLM53_KV_ROUTE', 'identity')
    assert route in KV_ROUTES, f'GLM53_KV_ROUTE={route}: one of {KV_ROUTES}'
    return route


def register():
    package = os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE', '')
    if package and not package.startswith('nv_glm53_tp8.'):
        logger.info('nv_glm53_tp8: SGLANG_EXTERNAL_MODEL_PACKAGE=%s is not ours, nothing registered', package)
        return
    if os.environ.get('GLM53_STACK_DUMP'):
        # debug: every GLM53_STACK_DUMP seconds, every thread's Python stack to stderr (the server log) -- where a
        # process blocks when the GPUs sit idle (py-spy cannot attach in this container: no ptrace)
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ['GLM53_STACK_DUMP']), repeat=True)
    if os.environ.get('GLM53_PROFILE_MARKS', '0') != '0':
        _register_profile_marks()
    if kv_route() == 'paged':
        logger.info('nv_glm53_tp8: GLM53_KV_ROUTE=paged, SGLang\'s allocator and tree cache')
        return
    from .model.forward import hooks
    hooks.install()


def _register_profile_marks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def wrap(label):
        def around(original, self, *args, **kwargs):
            import torch
            with torch.profiler.record_function(label):
                return original(self, *args, **kwargs)
        return around

    for target, phase in PROFILE_RUNNERS.items():          # each runner class defines its own execute
        HookRegistry.register(f'{target}.execute', wrap(f'aa:{phase}'), HookType.AROUND)
    # load_batch is defined once, on the base class the draft runners inherit: label by the instance's class
    phases = {t.rsplit('.', 1)[1]: p for t, p in PROFILE_RUNNERS.items()}

    def load_around(original, self, *args, **kwargs):
        import torch
        with torch.profiler.record_function(f'aa:load:{phases.get(type(self).__name__, type(self).__name__)}'):
            return original(self, *args, **kwargs)

    base = next(t for t, p in PROFILE_RUNNERS.items() if p == 'verify')
    HookRegistry.register(f'{base}.load_batch', load_around, HookType.AROUND)
    logger.info('nv_glm53_tp8: profile marks on %s', sorted(PROFILE_RUNNERS.values()))
