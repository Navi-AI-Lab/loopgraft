"""Replay caches must follow everything that happens to the main cache.

Reference throughout: a cache-less forward over the tokens the cache should hold.
"""
from copy import deepcopy

import pytest
import torch
from tiny_models import random_ids, tiny_gemma4, tiny_qwen3_5
from transformers import DynamicCache

from loopgraft import GraftConfig, graft

GEMMA_CFG = GraftConfig(window=(4, 8))


@torch.no_grad()
def step(model, ids, cache):
    return model(input_ids=ids, past_key_values=cache, use_cache=True).logits[:, -1]


@torch.no_grad()
def assert_next_step_matches(model, cache, history):
    next_ids = random_ids(99, length=1).repeat(history.shape[0], 1)
    reference = model(input_ids=torch.cat([history, next_ids], dim=1), use_cache=False).logits[:, -1]
    torch.testing.assert_close(step(model, next_ids, cache), reference, atol=1e-3, rtol=0)


def reorder(cache, ids):
    cache.reorder_cache(torch.tensor([1, 1, 0]))
    return cache, ids[[1, 1, 0]]


def crop(cache, ids):
    cache.crop(-3)
    return cache, ids[:, :-3]


def repeat(cache, ids):
    cache.batch_repeat_interleave(2)
    return cache, ids.repeat_interleave(2, dim=0)


def select(cache, ids):
    cache.batch_select_indices(torch.tensor([2, 0]))
    return cache, ids[[2, 0]]


def copy(cache, ids):
    return deepcopy(cache), ids


@pytest.mark.parametrize("operation", [reorder, crop, repeat, select, copy])
@pytest.mark.parametrize("prompt_length", [5, 20], ids=["within-ring", "past-ring"])
def test_replays_follow_cache_operation(operation, prompt_length):
    model = tiny_gemma4()
    graft(model, GEMMA_CFG)
    ids = random_ids(1, length=prompt_length, batch=3)
    cache = DynamicCache(config=model.config)
    if operation is crop:
        cache.activate_past_recording()  # as assisted decoding does, so that rings can be cropped
    step(model, ids, cache)
    assert_next_step_matches(model, *operation(cache, ids))


def test_replays_follow_reorder_in_linear_attention():
    model = tiny_qwen3_5()
    graft(model, GraftConfig(window=(2, 6)))
    ids = random_ids(1, batch=3)
    cache = DynamicCache(config=model.config)
    step(model, ids, cache)
    assert_next_step_matches(model, *reorder(cache, ids))


def test_copied_prefix_cache_continues_independently():
    model = tiny_gemma4()
    graft(model, GEMMA_CFG)
    prefix, continuations = random_ids(1), [random_ids(2, length=5), random_ids(3, length=5)]
    prefix_cache = DynamicCache(config=model.config)
    step(model, prefix, prefix_cache)
    for continuation in continuations:
        cache = deepcopy(prefix_cache)
        step(model, continuation, cache)
        assert_next_step_matches(model, cache, torch.cat([prefix, continuation], dim=1))


def test_beam_search_matches_uncached_beam_search():
    model = tiny_gemma4()
    graft(model, GEMMA_CFG)
    beams = dict(num_beams=4, num_return_sequences=4, max_new_tokens=16, min_new_tokens=16,
                 do_sample=False)
    cached = model.generate(random_ids(1), use_cache=True, **beams)
    uncached = model.generate(random_ids(1), use_cache=False, **beams)
    assert torch.equal(cached, uncached)


@pytest.mark.parametrize("cache_implementation", ["dynamic", "static"])
def test_generate_with_cache_implementation(cache_implementation):
    model = tiny_gemma4()
    graft(model, GEMMA_CFG)
    greedy = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False)
    cached = model.generate(random_ids(1), cache_implementation=cache_implementation, **greedy)
    assert torch.equal(cached, model.generate(random_ids(1), use_cache=False, **greedy))


def test_lazily_built_cache():
    """`DynamicCache()` without a config creates its layers on first write."""
    model = tiny_gemma4(sliding=512)
    graft(model, GEMMA_CFG)
    ids, cache = random_ids(1), DynamicCache()
    step(model, ids, cache)
    assert_next_step_matches(model, cache, ids)


def test_interleaved_sequences_do_not_leak():
    model = tiny_gemma4()
    graft(model, GEMMA_CFG)
    prompts = [random_ids(1), random_ids(2)]
    caches = [DynamicCache(config=model.config) for _ in prompts]
    for ids, cache in zip(prompts, caches):
        step(model, ids, cache)
    for ids, cache in zip(prompts, caches):
        assert_next_step_matches(model, cache, ids)


@pytest.mark.parametrize("first_cfg", [None, GraftConfig(window=(4, 8), K=2)],
                         ids=["ungrafted", "other-config"])
def test_cache_with_foreign_past_raises(first_cfg):
    model = tiny_gemma4()
    cache = DynamicCache(config=model.config)
    if first_cfg is None:
        step(model, random_ids(1), cache)
    else:
        with graft(model, first_cfg):
            step(model, random_ids(1), cache)
    graft(model, GEMMA_CFG)
    with pytest.raises(RuntimeError, match="did not see"):
        step(model, random_ids(2, length=1), cache)


def test_decoding_without_the_graft_midway_raises():
    model = tiny_gemma4()
    cache = DynamicCache(config=model.config)
    with graft(model, GEMMA_CFG):
        step(model, random_ids(1), cache)
    step(model, random_ids(2, length=1), cache)
    graft(model, GEMMA_CFG)
    with pytest.raises(RuntimeError, match="did not see"):
        step(model, random_ids(3, length=1), cache)
