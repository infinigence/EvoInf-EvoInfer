"""The sglang.srt.plugins entry point.

The model classes come in by name through SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model (scripts/dp4/launch.sh), not
from here: nothing of SGLang's is patched globally. The launch scripts run this checkout's package from PYTHONPATH and
keep the container's other plugins out (SGLANG_PLUGINS=none), so this entry point only matters when the package is
installed; engine-side hooks an operator needs later (HookRegistry) are registered here.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def register():
    if os.environ.get('GLM53_STACK_DUMP'):
        # debug: every GLM53_STACK_DUMP seconds, every thread's Python stack to stderr (the server log) -- where a
        # process blocks when the GPUs sit idle
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ['GLM53_STACK_DUMP']), repeat=True)
    logger.info('nv_glm53_dp4tp4: plugin loaded (model classes via SGLANG_EXTERNAL_MODEL_PACKAGE=%s)',
                os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE', ''))
