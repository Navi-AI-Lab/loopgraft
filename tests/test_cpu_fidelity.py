"""Cached grafted decode must match the cache-less full-forward reference at the
ungrafted noise floor, INCLUDING across sliding-window ring rollover
(sliding_window=8, prompts and decode both cross it many times).
"""
import pytest
from tiny_models import GEMMA4_LAYER_CADENCE, random_ids, tiny_gemma4, tiny_qwen3_5

from loopgraft import GraftConfig, sliding_only_window
from loopgraft.fidelity import verify_fidelity


def test_sliding_only_window():
    class Gemma4_12B:  # 48 layers, globals every 6th from 5
        num_hidden_layers = 48
        layer_types = GEMMA4_LAYER_CADENCE * 8
    assert sliding_only_window(Gemma4_12B, size=4) == (24, 28)

    class NoTypes:
        num_hidden_layers = 48
        layer_types = None
    assert sliding_only_window(NoTypes, size=4) == (22, 26)

    assert sliding_only_window(tiny_gemma4(), size=4) == (6, 10)  # globals at 5 and 11


@pytest.mark.parametrize("build_model, cfg", [
    pytest.param(tiny_gemma4, GraftConfig(window=(4, 8)), id="straddles-global"),
    pytest.param(tiny_gemma4, GraftConfig(window=(6, 10)), id="sliding-only"),
    pytest.param(tiny_gemma4, GraftConfig(window=(6, 10), mode="naive"), id="naive"),
    pytest.param(lambda: tiny_gemma4(kv_shared_layers=4), GraftConfig(window=(5, 9)), id="kv-donor-and-reader"),
    pytest.param(lambda: tiny_gemma4(kv_shared_layers=4), GraftConfig(window=(8, 12)), id="kv-readers-only"),
    pytest.param(tiny_qwen3_5, GraftConfig(window=(2, 6)), id="linear-attention-hybrid"),
])
def test_cached_decode_matches_full_forward(build_model, cfg):
    prompts = [random_ids(seed) for seed in range(3)]
    res = verify_fidelity(build_model(), prompts, {"floor": None, "graft": cfg}, n_steps=48)
    assert res["verdict"] == "PASS", res
    assert res["graft"]["max_abs_logit_diff"] < 1e-3, res
