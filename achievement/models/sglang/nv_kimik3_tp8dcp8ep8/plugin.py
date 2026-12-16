"""The sglang.srt.plugins entry point.

Loaded by SGLang's ``load_plugins()`` in the engine and in every scheduler process. The model classes come in by
name through SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model (scripts/k3/launch.sh), not from here: nothing of
SGLang's is patched globally today. Engine-side hooks an operator needs later (HookRegistry) are registered here.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def register():
    if os.environ.get('K3_STACK_DUMP'):
        # debug: every K3_STACK_DUMP seconds, every thread's Python stack to stderr (the server log) -- where a
        # process blocks when the GPUs sit idle
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ['K3_STACK_DUMP']), repeat=True)
    logger.info('nv_kimik3_tp8dcp8ep8: plugin loaded (model classes via SGLANG_EXTERNAL_MODEL_PACKAGE=%s)',
                os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE', ''))
