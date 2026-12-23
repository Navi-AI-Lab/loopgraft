"""loopgraft: training-free latent iteration for HF decoder-only transformers.

Grafts a damped Runge-Kutta-style loop over a contiguous window of decoder
layers (block-mode recipe of "Training-Free Looped Transformers",
arXiv:2605.23872):

    capture pass:  g(x0) = window(x0)          (runs normally, writes main cache)
    K substeps:    x <- x + (window(x) - x)/K  (the first reuses g(x0); each
                                                later one uses its OWN replay
                                                KV cache -- see below)
    output:        beta * g(x0) + (1 - beta) * x_K

Per-pass replay caches make cached autoregressive decoding *exactly* equivalent
to the cache-less full-sequence formulation (up to attention-kernel numerics):
at step t, substep p attends to past tokens' pass-p key/values, which were
written when those tokens took their own substep p. They live on the main cache
(see `loopgraft.replay`), so they start, move and end with it. Verify with
`loopgraft.fidelity.verify_fidelity` before trusting generations.

Assumption (holds for llama/gemma/qwen-family models on transformers >= 5.x):
decoder layers live in one nn.ModuleList and receive the shared Cache.
"""
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from torch import nn
from transformers import Cache

from .replay import prepare_replays, replaying


@dataclass
class GraftConfig:
    window: tuple = (22, 26)   # [start, end) layer indices
    K: int = 3                 # damped substeps
    beta: float = 0.5          # blend: beta*g(x0) + (1-beta)*x_K
    mode: str = "rk"           # "rk" | "naive" (naive = window applied twice; usually destructive)

    def __post_init__(self):
        if self.K < 1:
            raise ValueError(f"K must be at least 1, got {self.K}")
        if self.mode not in ("rk", "naive"):
            raise ValueError(f'mode must be "rk" or "naive", got {self.mode!r}')

    @property
    def replay_passes(self) -> int:
        """Window passes per forward beyond the capture pass."""
        return 1 if self.mode == "naive" else self.K - 1


def find_decoder_layers(model):
    """The text decoder's layer list, also inside multimodal models."""
    layers = getattr(model.get_decoder(), "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise ValueError("no decoder-layer ModuleList found; pass layers= explicitly")
    return layers


def _text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _h(out):
    return out[0] if isinstance(out, tuple) else out


class _LayerCall(NamedTuple):
    """One window layer's call in the capture pass, kept so replay passes can repeat it."""
    layer: nn.Module
    args: tuple
    kwargs: dict
    cache: Cache | None
    cache_idx: int


class _State:
    """The forward in progress, shared by a graft's window layers."""

    def __init__(self, cfg: GraftConfig):
        self.cfg = cfg
        self.begin_forward(None)

    def begin_forward(self, x0):
        self.x0 = x0
        self.calls = []

    def end_forward(self):
        """Drop references that would otherwise keep the activations and cache alive."""
        self.begin_forward(None)

    def run_window(self, x, pass_idx):
        for call in self.calls:
            with replaying(call.cache, call.cache_idx, pass_idx):
                x = _h(call.layer(x, *call.args, **call.kwargs))
        return x


class _WindowLayer(nn.Module):
    """Index-preserving wrapper so the outer forward still hands each position
    its own per-layer masks/rope kwargs."""

    def __init__(self, layer, state, position, is_first, is_last):
        super().__init__()
        self.layer = layer
        self.state = state
        self.is_first = is_first
        self.is_last = is_last
        # `position` is off when the caller passed a slice of the model as `layers=`.
        self.cache_idx = next(
            (m.layer_idx for m in layer.modules() if hasattr(m, "layer_idx")), position)

    def forward(self, hidden_states, *args, **kwargs):
        st, cfg = self.state, self.state.cfg
        if self.is_first:
            st.begin_forward(hidden_states)
        cache = next((v for v in chain(args, kwargs.values()) if isinstance(v, Cache)), None)
        if cache is not None:
            prepare_replays(cache, self.cache_idx, cfg)
        st.calls.append(_LayerCall(self.layer, args, kwargs, cache, self.cache_idx))
        out = self.layer(hidden_states, *args, **kwargs)
        if not self.is_last:
            return out
        g_x0 = _h(out)
        if cfg.mode == "naive":
            final = st.run_window(g_x0, 0)
        else:
            x = st.x0 + (g_x0 - st.x0) / cfg.K
            for pass_idx in range(cfg.replay_passes):
                x = x + (st.run_window(x, pass_idx) - x) / cfg.K
            final = cfg.beta * g_x0 + (1.0 - cfg.beta) * x
        st.end_forward()
        if isinstance(out, tuple):
            return (final,) + out[1:]
        return final


@dataclass
class GraftHandle:
    """An installed graft. As a context manager, it ungrafts on exit."""
    model: object
    cfg: GraftConfig
    layers: nn.ModuleList
    originals: list
    state: _State = field(repr=False, default=None)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        ungraft(self)

    def new_sequence(self):
        """No-op, kept for code written for 0.1: every empty cache starts a new sequence."""


def graft(model, cfg: GraftConfig, layers=None) -> GraftHandle:
    layers = layers if layers is not None else find_decoder_layers(model)
    a, b = cfg.window
    if not 0 <= a < b <= len(layers):
        raise ValueError(f"window {cfg.window} out of range for {len(layers)} layers")
    originals = [layers[i] for i in range(a, b)]
    if any(isinstance(layer, _WindowLayer) for layer in originals):
        raise ValueError(f"window {cfg.window} overlaps an existing graft; ungraft that one first")
    state = _State(cfg)
    for i, layer in zip(range(a, b), originals):
        layers[i] = _WindowLayer(layer, state, position=i, is_first=(i == a), is_last=(i == b - 1))
    return GraftHandle(model=model, cfg=cfg, layers=layers, originals=originals, state=state)


def ungraft(handle: GraftHandle):
    a, b = handle.cfg.window
    for j, i in enumerate(range(a, b)):
        handle.layers[i] = handle.originals[j]


def sliding_only_window(model, size=4, frac_depth=0.5):
    """Best [start, end) window of `size` contiguous sliding-attention layers,
    nearest `frac_depth` fractional depth.

    Global (full-attention) layers are the expensive ones to loop: their replay
    caches grow with full context (times K-1 passes) instead of staying an
    O(sliding_window) ring, and on hardware with no fused kernel for the global
    head geometry the loop multiplies the slowest attention in the model.
    A sliding-only window keeps every replay cache a fixed-size ring.

    Accepts a model or a text config. Falls back to the centered window when
    the config has no `layer_types`. Quality is recipe-dependent — re-run the
    fidelity gate and your evals after moving the window.
    """
    cfg = model if hasattr(model, "num_hidden_layers") else _text_config(model)
    L = cfg.num_hidden_layers
    lt = getattr(cfg, "layer_types", None)
    if lt is None:
        a = min(max(0, round(L * frac_depth - size / 2)), L - size)
        return (a, a + size)
    starts = [i for i in range(L - size + 1)
              if all(t == "sliding_attention" for t in lt[i:i + size])]
    if not starts:
        raise ValueError(f"no global-free window of {size} layers in layer_types")
    a = min(starts, key=lambda i: abs((i + size / 2) / L - frac_depth))
    return (a, a + size)
