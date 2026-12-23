# loopgraft

Training-free looping for HuggingFace transformers, on any CUDA GPU.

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
substeps: x <- x + (window(x) - x)/K    # K damped steps; the first reuses g(x0),
                                        # the other K-1 use per-pass replay caches
output:   beta * g(x0) + (1-beta) * x_K
```

Per-pass replay caches keep cached decoding exactly equivalent to the paper's
full-sequence formulation: at step *t*, substep *p* attends to past tokens'
pass-*p* key/values, written when those tokens took their own substep *p*.

Replay caches live on the main cache's own layers, so they follow it through
beam search, cropping, batch expansion, `reset()` and `deepcopy`, and an empty
cache always starts a new sequence. A cache with a past the graft did not see
(e.g. prefilled before grafting) raises instead of decoding wrongly.

## Quickstart

Qwen3-4B needs about 8 GB of GPU memory at bf16.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loopgraft import GraftConfig, graft, ungraft

MODEL = "Qwen/Qwen3-4B"  # or a local snapshot
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval()

# paper recipe: 4-layer window at ~0.5 fractional depth, K=3, beta=0.5
handle = graft(model, GraftConfig(window=(15, 19), K=3, beta=0.5))

inputs = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True,
                                 return_tensors="pt", return_dict=True).to("cuda")
out = model.generate(**inputs, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:]))

ungraft(handle)  # model restored in place
```

## Quality: Qwen3-4B before and after

Accuracy in %, with the change from the plain model in points and its 95%
confidence interval (paired per question):

| Benchmark | Questions | Plain | `K=3, beta=0.5` (default) | `K=3, beta=0` | `mode="naive"` |
|---|---|---|---|---|---|
| MMLU-Pro, 5-shot | 12,032 | 43.08 | **+1.32** [+0.95, +1.70] | +1.62 [+1.09, +2.15] | -0.32 [-0.96, +0.33] |
| MMLU, 5-shot | 14,042 | 69.57 | **+0.80** [+0.47, +1.14] | +1.11 [+0.65, +1.57] | -0.45 [-1.02, +0.12] |
| CommonsenseQA, 7-shot | 1,221 | 79.12 | **+1.06** [+0.14, +1.98] | +0.74 [-0.52, +1.99] | -0.98 [-2.47, +0.50] |
| ARC-Challenge, 5-shot | 1,172 | 89.16 | **-0.85** [-1.60, -0.11] | -0.60 [-1.77, +0.57] | -1.96 [-3.29, -0.64] |

The gain is small but clear on the two large benchmarks, borderline on
CommonsenseQA, and a borderline loss on ARC-Challenge, so evaluate on your own
task. `beta=0` is not measurably different from the default on any of the four.

Setup: `Qwen/Qwen3-4B`, bf16, window `(15, 19)`, RTX 5090. Each question is
scored on the most likely answer letter, with no reasoning or chat template, so
the numbers are not directly comparable to scores from generated answers.

## Fidelity gate

Run before trusting generations. The cache-less full-sequence forward is the
exact reference; `verify_fidelity` teacher-forces continuations and compares
next-token logits between cached decode and that reference, calibrated against
the ungrafted noise floor (plain-model cached-vs-full disagreement is pure
attention-kernel numerics).

```python
from loopgraft import verify_fidelity
cfg = GraftConfig(window=(15, 19), K=3, beta=0.5)
verify_fidelity(model, prompt_ids, {"floor": None, "rk": cfg}, n_steps=48)
verify_fidelity(model, prompt_ids, {"floor": None, "rk": cfg},
                n_steps=1300, cmp_from=1000)  # long gate: cross the sliding-window size
```

## Decode benchmark

```bash
python -m loopgraft.bench --model Qwen/Qwen3-4B --window 15 19 \
    --batches 1 8 --ctx 1024 --mem-bw-gbs 1792
```

Reports plain vs grafted decode steps/s across batch sizes and context depths,
against the graft's **ideal overhead** `1 + (K-1) × window/num_layers` (its
irreducible extra weight traffic; 1.22× for 4 of 36 layers @ K=3). With
`--mem-bw-gbs` (1792 for an RTX 5090) it also prints the weight-bandwidth
ceiling, `mem_bandwidth / weight_bytes`.
`vs ideal` ≈ 1.0 means the loop costs only what it must; well above 1.0 is
host/cache overhead — batch amortizes it.

On an RTX 5090 the command above measured 1.24× at batch 1 and 1.22× at batch 8.

## Perf notes: window placement

Looping a **global (full-attention) layer** is disproportionately expensive:
its replay caches grow with full context (× K-1 passes) instead of staying an
O(sliding_window) ring, its cache KV is re-read K-1 extra times per token at
full length, and on hardware with no fused kernel for the global head geometry
(e.g. gemma-4's head_dim-512 MQA globals on GB10) the loop multiplies the
slowest attention in the model. The paper-recipe window (22, 26) on
gemma-4-12B straddles global layer 23 — gemma-4 places globals every 6th
layer (5, 11, …, 47).

`sliding_only_window(model)` picks the global-free window nearest 0.5
fractional depth instead — (24, 28) on gemma-4-12B — keeping every replay
cache a fixed ring:

```python
from loopgraft import sliding_only_window
handle = graft(model, GraftConfig(window=sliding_only_window(model), K=3, beta=0.5))
```

Perf-wise this is strictly better; quality is recipe-dependent, so re-run the
fidelity gate and your evals after moving the window.

## Tests

```bash
pip install -e ".[test]"
python -m pytest tests   # CPU-only, no downloads, under a minute
```

Builds tiny random models (gemma-4 with mixed sliding/global layers, MQA globals
and optional cross-layer KV sharing; a Qwen3.5 linear-attention hybrid) and
asserts that cached grafted decode matches the cache-less reference, across
sliding-ring rollover and after every cache operation `generate()` relies on.

## Assumptions and limits

- Decoder layers live in one `nn.ModuleList` and receive the shared `Cache`
  (llama/gemma/qwen-family, transformers ≥ 5.0). Pass `layers=` if
  `model.get_decoder().layers` is not the list to graft.
- Models with cross-layer KV sharing: when the window contains a donor layer,
  its readers after the window see the donor's last pass.
- `output_hidden_states` / `output_attentions` also record the replay passes, so
  a grafted model returns more entries than it has layers.
- Call `ungraft` before saving: grafting renames the window's `state_dict` keys.

## Attribution

Method: _Training-Free Looped Transformers_, arXiv:2605.23872. This repo is an
independent implementation focused on cached generation; please cite the original
paper for the technique.

## License

Apache-2.0
