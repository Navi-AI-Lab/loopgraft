"""loopgraft: training-free latent iteration for HF decoder-only transformers.

Grafts a damped Runge-Kutta-style loop over a contiguous window of decoder
layers (block-mode recipe of "Training-Free Looped Transformers",
arXiv:2605.23872):

    capture pass:  g(x0) = window(x0)          (runs normally, writes main cache)
    K substeps:    x <- x + (window(x) - x)/K  (each substep p uses its OWN
                                                replay KV cache -- see below)
    output:        beta * g(x0) + (1 - beta) * x_K

Per-pass replay caches make cached autoregressive decoding *exactly* equivalent
to the cache-less full-sequence formulation (up to attention-kernel numerics):
at step t, substep p attends to past tokens' pass-p key/values, which were
written when those tokens took their own substep p. Verify with
`loopgraft.fidelity.verify_fidelity` before trusting generations.

Assumptions (hold for llama/gemma-family models on transformers >= 5.x):
  - decoder layers live in one nn.ModuleList and accept the shared Cache via a
    `past_key_values` kwarg;
  - replay caches are built with DynamicCache(config=<text config>) so
    per-layer geometry (sliding rings vs full) matches the main cache.
"""
from dataclasses import dataclass, field

import torch
from torch import nn
from transformers import DynamicCache


@dataclass
class GraftConfig:
    window: tuple = (22, 26)   # [start, end) layer indices
    K: int = 3                 # damped substeps
    beta: float = 0.5          # blend: beta*g(x0) + (1-beta)*x_K
    mode: str = "rk"           # "rk" | "naive" (naive = window applied twice; usually destructive)
    cache_kwarg: str = "past_key_values"


def find_decoder_layers(model):
    """Largest ModuleList whose members all look like decoder layers."""
    cands = [m for m in model.modules()
             if isinstance(m, nn.ModuleList) and len(m) >= 2
             and all(hasattr(l, "self_attn") or isinstance(l, _WindowLayer) for l in m)]
    if not cands:
        raise ValueError("no decoder-layer ModuleList found; pass layers= explicitly")
    return max(cands, key=len)


def _text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _h(out):
    return out[0] if isinstance(out, tuple) else out


class _State:
    def __init__(self, cfg: GraftConfig, cache_config):
        self.cfg = cfg
        self.cache_config = cache_config
        self.replay_caches = None
        self.x0 = None
        self.calls = []

    def new_sequence(self):
        k = max(1, self.cfg.K)
        self.replay_caches = [DynamicCache(config=self.cache_config) for _ in range(k)]


class _WindowLayer(nn.Module):
    """Index-preserving wrapper so the outer forward still hands each position
    its own per-layer masks/rope kwargs."""

    def __init__(self, layer, state, is_first, is_last):
        super().__init__()
        self.layer = layer
        self.state = state
        self.is_first = is_first
        self.is_last = is_last

    def _run_window(self, x, pass_idx):
        st = self.state
        ck = st.cfg.cache_kwarg
        h = x
        for lyr, a, kw in st.calls:
            if kw.get(ck) is not None:
                if st.replay_caches is None:
                    raise RuntimeError("call handle.new_sequence() before each cached forward chain")
                kw = {**kw, ck: st.replay_caches[pass_idx]}
            h = _h(lyr(h, *a, **kw))
        return h

    def forward(self, hidden_states, *args, **kwargs):
        st = self.state
        if self.is_first:
            st.x0, st.calls = hidden_states, []
        st.calls.append((self.layer, args, kwargs))
        out = self.layer(hidden_states, *args, **kwargs)
        if not self.is_last:
            return out
        g_x0 = _h(out)
        cfg = st.cfg
        if cfg.mode == "naive":
            final = self._run_window(g_x0, 0)
        else:
            x = st.x0
            for p in range(cfg.K):
                x = x + (self._run_window(x, p) - x) / cfg.K
            final = cfg.beta * g_x0 + (1.0 - cfg.beta) * x
        if isinstance(out, tuple):
            return (final,) + out[1:]
        return final


@dataclass
class GraftHandle:
    model: object
    cfg: GraftConfig
    layers: nn.ModuleList
    originals: list
    state: _State = field(repr=False, default=None)

    def new_sequence(self):
        """Reset per-pass replay caches. Call before every generate()/cached chain."""
        self.state.new_sequence()


def graft(model, cfg: GraftConfig, layers=None) -> GraftHandle:
    layers = layers if layers is not None else find_decoder_layers(model)
    a, b = cfg.window
    assert 0 <= a < b <= len(layers), f"window {cfg.window} out of range for {len(layers)} layers"
    state = _State(cfg, _text_config(model))
    originals = [layers[i] for i in range(a, b)]
    for j, i in enumerate(range(a, b)):
        layers[i] = _WindowLayer(originals[j], state, is_first=(j == 0), is_last=(i == b - 1))
    return GraftHandle(model=model, cfg=cfg, layers=layers, originals=originals, state=state)


def ungraft(handle: GraftHandle):
    a, b = handle.cfg.window
    for j, i in enumerate(range(a, b)):
        handle.layers[i] = handle.originals[j]


def sliding_only_window(model, size=4, frac_depth=0.5):
    """Best [start, end) window of `size` contiguous sliding-attention layers,
    nearest `frac_depth` fractional depth.

    Global (full-attention) layers are the expensive ones to loop: their replay
    caches grow with full context (times K passes) instead of staying an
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
