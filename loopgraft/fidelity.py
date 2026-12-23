"""Fidelity gate: cached grafted decode must match the cache-less full-forward
reference at teacher-forced next-token logits.

The full-sequence forward (use_cache=False) IS the exact reference semantics of
block-mode RK (causality => row t equals a prefix forward), so any cache-shim
bug shows up as top-1 disagreement here. Always run BOTH a short gate and a
long gate that crosses your model's sliding-window size (ring-buffer rolling is
the regime a short gate never exercises). Calibrate against the ungrafted
noise floor: cached-vs-full disagreement on the plain model is pure attention-
kernel numerics, and the grafted arms should sit at that floor.
"""
from contextlib import nullcontext

import torch
from transformers import DynamicCache

from .graft import _text_config, graft


@torch.no_grad()
def _reference_logits(model, full_ids, prompt_len):
    n_compared = full_ids.shape[1] - prompt_len
    logits = model(input_ids=full_ids, use_cache=False, logits_to_keep=n_compared + 1).logits
    return logits[0, :-1].float()


@torch.no_grad()
def _cached_logits(model, full_ids, prompt_len):
    cache = DynamicCache(config=_text_config(model))
    out = model(input_ids=full_ids[:, :prompt_len], past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    rows = [out.logits[0, -1].float()]
    for t in range(prompt_len, full_ids.shape[1] - 1):
        out = model(input_ids=full_ids[:, t:t + 1], past_key_values=cache, use_cache=True)
        rows.append(out.logits[0, -1].float())
    return torch.stack(rows)


@torch.no_grad()
def verify_fidelity(model, prompt_ids_list, cfgs, n_steps=48, cmp_from=0,
                    floor_margin=0.02, floor_abs=0.95):
    """prompt_ids_list: list of [1, T] tensors. cfgs: {name: GraftConfig|None}
    (include None as the noise floor). Returns dict with per-cfg agreement and
    a PASS/FAIL verdict."""
    fulls = []
    for p in prompt_ids_list:
        out = model.generate(p, max_new_tokens=n_steps, min_new_tokens=n_steps, do_sample=True,
                             pad_token_id=model.generation_config.eos_token_id[0]
                             if isinstance(model.generation_config.eos_token_id, list)
                             else model.generation_config.eos_token_id)
        fulls.append(out[:, :p.shape[1] + n_steps])

    results = {}
    for name, cfg in cfgs.items():
        agree, maxd = [], []
        with graft(model, cfg) if cfg is not None else nullcontext():
            for p, full in zip(prompt_ids_list, fulls):
                plen = p.shape[1]
                ref = _reference_logits(model, full, plen)[cmp_from:]
                cac = _cached_logits(model, full, plen)[cmp_from:]
                agree.append((ref.argmax(-1) == cac.argmax(-1)).float().mean().item())
                maxd.append((ref - cac).abs().max().item())
        results[name] = {"top1_agreement": sum(agree) / len(agree),
                         "max_abs_logit_diff": max(maxd)}

    floors = [r["top1_agreement"] for n, r in results.items() if cfgs[n] is None]
    floor = min(floors) if floors else 1.0
    ok = all(r["top1_agreement"] >= max(floor_abs, floor - floor_margin)
             for n, r in results.items() if cfgs[n] is not None)
    results["verdict"] = "PASS" if ok else "FAIL"
    return results
