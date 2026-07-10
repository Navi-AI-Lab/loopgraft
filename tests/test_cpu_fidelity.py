"""CPU regression test for the replay-cache machinery.

Builds a tiny random gemma-4-family model (mixed sliding/global layer_types,
MQA globals with their own head_dim, attention_k_eq_v — the full odd cache
geometry of the real 12B) and runs the fidelity gate on CPU: cached grafted
decode must match the cache-less full-forward reference at the ungrafted
noise floor, INCLUDING across sliding-window ring rollover (sliding_window=8,
prompts and decode both cross it many times).

No GPU, no downloads, ~1 min:

    python tests/test_cpu_fidelity.py        # or pytest tests/
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

torch.set_num_threads(4)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loopgraft import GraftConfig, sliding_only_window
from loopgraft.fidelity import verify_fidelity

PATTERN = ["sliding_attention"] * 5 + ["full_attention"]  # gemma-4's 5:1 cadence


def tiny_gemma4(layers=12, sliding=8, vocab=512):
    from transformers import AutoModelForCausalLM
    from transformers.models.gemma4_unified import Gemma4UnifiedTextConfig
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=vocab, hidden_size=128, intermediate_size=256,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, global_head_dim=64, num_global_key_value_heads=1,
        attention_k_eq_v=True, sliding_window=sliding,
        layer_types=(PATTERN * ((layers + len(PATTERN) - 1) // len(PATTERN)))[:layers],
        max_position_embeddings=512, final_logit_softcapping=30.0,
        tie_word_embeddings=True)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    return model.eval()


def test_sliding_only_window():
    class Cfg:  # gemma-4-12B text geometry: 48 layers, globals every 6th from 5
        num_hidden_layers = 48
        layer_types = (PATTERN * 8)[:48]
    assert sliding_only_window(Cfg, size=4) == (24, 28)

    class NoTypes:
        num_hidden_layers = 48
        layer_types = None
    assert sliding_only_window(NoTypes, size=4) == (22, 26)


def test_fidelity_cpu():
    model = tiny_gemma4()
    assert sliding_only_window(model, size=4) == (6, 10)  # globals at 5 and 11
    torch.manual_seed(1)
    prompts = [torch.randint(10, 500, (1, 12)) for _ in range(3)]
    cfgs = {
        "floor": None,
        "rk_straddles_global": GraftConfig(window=(4, 8), K=3, beta=0.5),
        "rk_sliding_only": GraftConfig(window=(6, 10), K=3, beta=0.5),
        "naive_mode": GraftConfig(window=(6, 10), K=1, mode="naive"),
    }
    res = verify_fidelity(model, prompts, cfgs, n_steps=48)
    for name in cfgs:
        r = res[name]
        print(f"{name:22s} top1 {r['top1_agreement']:.3f} "
              f"maxdiff {r['max_abs_logit_diff']:.2e}")
    print("verdict:", res["verdict"])
    assert res["verdict"] == "PASS", res


if __name__ == "__main__":
    test_sliding_only_window()
    print("sliding_only_window: OK")
    test_fidelity_cpu()
