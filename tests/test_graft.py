"""Installing, validating and removing a graft."""
import pytest
from tiny_models import random_ids, tiny_gemma4, tiny_paligemma

from loopgraft import GraftConfig, find_decoder_layers, graft, ungraft


@pytest.mark.parametrize("cfg, runs_per_forward", [
    (GraftConfig(window=(6, 10), K=1), 1),
    (GraftConfig(window=(6, 10), K=3), 3),
    (GraftConfig(window=(6, 10), K=3, mode="naive"), 2),
])
def test_window_runs_no_redundant_pass(cfg, runs_per_forward):
    model = tiny_gemma4()
    handle = graft(model, cfg)
    runs = []
    handle.originals[0].register_forward_hook(lambda *_: runs.append(1))
    model(random_ids(1))
    assert len(runs) == runs_per_forward


@pytest.mark.parametrize("invalid", [dict(K=0), dict(mode="niave")])
def test_invalid_config_raises(invalid):
    with pytest.raises(ValueError):
        GraftConfig(**invalid)


@pytest.mark.parametrize("window", [(8, 11), (10, 14), (3, 3)], ids=["overlap", "out-of-range", "empty"])
def test_invalid_window_raises_and_leaves_model_alone(window):
    model = tiny_gemma4()
    graft(model, GraftConfig(window=(6, 10)))
    before = list(model.model.layers)
    with pytest.raises(ValueError):
        graft(model, GraftConfig(window=window))
    assert list(model.model.layers) == before


def test_ungraft_restores_model_even_after_error():
    model = tiny_gemma4()
    before = list(model.model.layers)
    with pytest.raises(KeyError), graft(model, GraftConfig(window=(6, 10))):
        raise KeyError
    assert list(model.model.layers) == before


def test_disjoint_grafts_ungraft_in_any_order():
    model = tiny_gemma4()
    before = list(model.model.layers)
    first, second = (graft(model, GraftConfig(window=w)) for w in [(2, 4), (6, 10)])
    ungraft(first)
    ungraft(second)
    assert list(model.model.layers) == before


def test_deeper_vision_tower_is_not_mistaken_for_the_decoder():
    model = tiny_paligemma(vision_layers=8, text_layers=4)
    assert find_decoder_layers(model) is model.model.language_model.layers
