"""config.py against the checkpoint's own HF config."""
import json
import os

import pytest

from nv_kimik3_tp8dcp8ep8 import config

CKPT = os.path.join(os.environ['K3_MODEL_PATH'], 'config.json') if os.environ.get('K3_MODEL_PATH') else ''


def test_roles_partition_layers():
    assert len(config.MLA_LAYERS) == 24 and len(config.KDA_LAYERS) == 69
    assert sorted(config.MLA_LAYERS + config.KDA_LAYERS) == list(range(config.LAYERS))
    assert config.mla(3) and config.mla(92) and not config.mla(0)
    assert config.dense(0) and not config.dense(1)


@pytest.mark.skipif(not CKPT or not os.path.exists(CKPT), reason='K3_MODEL_PATH not set or checkpoint not mounted')
def test_checkpoint_matches():
    config.check_hf_config(json.load(open(CKPT))['text_config'])


def test_mismatch_raises():
    with pytest.raises(AssertionError):
        config.check_hf_config({'hidden_size': 1})
