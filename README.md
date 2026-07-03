# loopgraft

An engine for loop transformers on GB10 (DGX Spark / SM121).

Grafts a damped Runge–Kutta loop over a window of decoder layers of a standard
HuggingFace decoder-only transformer — no retraining, no architecture change —
and makes it work under **KV-cached autoregressive generation**, not just
single-forward scoring.

Implements the block-mode recipe from **_Training-Free Looped Transformers_
(arXiv:2605.23872)**; all credit for the method to the original authors.
loopgraft adds the generation-side machinery: per-pass replay KV caches, a
fidelity gate, and a decode benchmark.

```
capture:  g(x0) = window(x0)            # runs normally, writes the main cache
substeps: x <- x + (window(x) - x)/K    # K damped steps, per-pass replay caches
output:   beta * g(x0) + (1-beta) * x_K
```

Per-pass replay caches keep cached decoding exactly equivalent to the paper's
full-sequence formulation: at step *t*, substep *p* attends to past tokens'
pass-*p* key/values, written when those tokens took their own substep *p*.

## Quickstart: gemma-4-12B-it on GB10

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from loopgraft import GraftConfig, graft, ungraft

MODEL = "google/gemma-4-12B-it"  # or a local snapshot
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval()

# paper recipe: 4-layer window at ~0.5 fractional depth, K=3, beta=0.5
handle = graft(model, GraftConfig(window=(22, 26), K=3, beta=0.5))

ids = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                              add_generation_prompt=True, return_tensors="pt").to("cuda")
handle.new_sequence()  # fresh replay caches — required before EVERY generate()
out = model.generate(ids, past_key_values=DynamicCache(config=model.config.get_text_config()),
                     max_new_tokens=256)
print(tok.decode(out[0, ids.shape[1]:]))

ungraft(handle)  # model restored in place
```

## Fidelity gate

Run before trusting generations. The cache-less full-sequence forward is the
exact reference; `verify_fidelity` teacher-forces continuations and compares
next-token logits between cached decode and that reference, calibrated against
the ungrafted noise floor (plain-model cached-vs-full disagreement is pure
attention-kernel numerics).

```python
from loopgraft import verify_fidelity
cfg = GraftConfig(window=(22, 26), K=3, beta=0.5)
verify_fidelity(model, prompt_ids, {"floor": None, "rk": cfg}, n_steps=48)
verify_fidelity(model, prompt_ids, {"floor": None, "rk": cfg},
                n_steps=1300, cmp_from=1000)  # long gate: cross the sliding-window size
```

## Decode benchmark

```bash
python -m loopgraft.bench --model /path/to/model --window 22 26 --batches 1 8 16 24
```

Reports plain vs grafted decode steps/s across batch sizes. On unified-memory
boxes like GB10 the decode ceiling is roughly `mem_bandwidth / weight_bytes`;
host overhead amortizes with batch — measure before attributing cost to the
loop. Expected loop cost ≈ `K × window_size / num_layers` extra layer passes
per token.

## Assumptions

- Decoder layers live in one `nn.ModuleList` and take the shared Cache as a
  `past_key_values` kwarg (llama/gemma-family, transformers ≥ 5.x; override
  `cache_kwarg` or pass `layers=` otherwise).
- Replay caches are `DynamicCache(config=text_config)` so per-layer sliding-ring
  vs full-length geometry matches the main cache.
- Models with cross-layer KV sharing: audit donor/reader layer positions before
  grafting a window that straddles a donor.

## Attribution

Method: _Training-Free Looped Transformers_, arXiv:2605.23872. This repo is an
independent implementation focused on GB10 inference; please cite the original
paper for the technique.

## License

Apache-2.0
