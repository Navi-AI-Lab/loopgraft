"""Replay caches that live on the main cache's own layers.

Every pass of a looped layer needs its own past key/values, and those must follow
whatever happens to the main cache between forwards: beam reordering, cropping,
batch expansion, reset, deepcopy. So each looped cache layer carries its replay
layers with it and applies those operations to all of them.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache

_MIRRORED_OPERATIONS = (
    "activate_past_recording",
    "batch_repeat_interleave",
    "batch_select_indices",
    "crop",
    "reorder_cache",
    "reset",
)


@lru_cache(maxsize=None)
def _with_replays(layer_class):
    """Subclass of `layer_class` that mirrors cache operations onto `self.replays`."""
    def mirror(operation):
        def apply_to_every_pass(self, *args, **kwargs):
            for cache_layer in (self, *self.replays):
                operation(cache_layer, *args, **kwargs)
        return apply_to_every_pass

    namespace = {name: mirror(getattr(layer_class, name))
                 for name in _MIRRORED_OPERATIONS if hasattr(layer_class, name)}
    # transformers registers any subclass whose `_layer_type` is set as the default for that type.
    namespace["_layer_type"] = None
    return type(f"{layer_class.__name__}WithReplays", (layer_class,), namespace)


def _past(cache_layer):
    """Cached length, or for linear attention (which has none) whether any state exists."""
    if hasattr(cache_layer, "get_seq_length"):
        return cache_layer.get_seq_length()
    return any(cache_layer.has_previous_state.values())


def _attach_replays(cache_layer, cfg):
    if hasattr(cache_layer, "replays"):
        cache_layer.__class__ = type(cache_layer).__base__
        del cache_layer.replays, cache_layer.graft_config
    cache_layer.replays = [deepcopy(cache_layer) for _ in range(cfg.replay_passes)]
    cache_layer.graft_config = cfg
    cache_layer.__class__ = _with_replays(type(cache_layer))


def prepare_replays(cache, layer_idx, cfg):
    """Give `cache.layers[layer_idx]` one replay layer per replay pass of `cfg`.

    Must run before the layer writes to `cache` in the current forward. Raises
    RuntimeError when the layer already has a past that `cfg`'s passes did not see.
    """
    if cache.layer_class_to_replicate is not None:
        while len(cache.layers) <= layer_idx:
            cache.layers.append(cache.layer_class_to_replicate())
    if layer_idx >= len(cache.layers):
        return  # The layer reads another layer's key/values and caches nothing itself.

    cache_layer = cache.layers[layer_idx]
    past = _past(cache_layer)
    has_matching_replays = getattr(cache_layer, "graft_config", None) == cfg
    if has_matching_replays and all(_past(replay) == past for replay in cache_layer.replays):
        return
    if past:
        raise RuntimeError(
            f"cache layer {layer_idx} already holds a past that this graft did not see "
            "(it was written without the graft, or with another GraftConfig). "
            "Start again from an empty cache.")
    _attach_replays(cache_layer, cfg)


@contextmanager
def replaying(cache, layer_idx, pass_idx):
    """Within the block, `cache.layers[layer_idx]` is the replay layer of `pass_idx`."""
    if cache is None or layer_idx >= len(cache.layers):
        yield
        return
    main_layer = cache.layers[layer_idx]
    replay_layer = main_layer.replays[pass_idx]
    if cache.offloading:
        replay_layer.prefetch()
    cache.layers[layer_idx] = replay_layer
    try:
        yield
    finally:
        cache.layers[layer_idx] = main_layer
