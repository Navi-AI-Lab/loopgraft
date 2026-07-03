"""Decode-throughput bench: grafted vs plain, across batch sizes.

Measures steady-state decode steps/s at a given context depth so you can see
(a) what the graft actually costs and (b) how far the host stack sits below the
weight-bandwidth ceiling (on unified-memory boxes the ceiling is roughly
mem_bandwidth / weight_bytes). Python/host overhead amortizes with batch; run
this before blaming the graft for slow generation.

Usage:
    python -m loopgraft.bench --model <dir> --window 22 26 --batches 1 8 16 24
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .graft import GraftConfig, _text_config, graft, ungraft


@torch.no_grad()
def decode_rate(model, handle, bs, ctx, steps, vocab_hint=1000):
    ids = torch.randint(10, vocab_hint, (bs, ctx), device="cuda")
    if handle is not None:
        handle.new_sequence()
    cache = DynamicCache(config=_text_config(model))
    model(input_ids=ids, past_key_values=cache, use_cache=True)
    tok = torch.randint(10, vocab_hint, (bs, 1), device="cuda")
    for _ in range(5):  # warmup
        model(input_ids=tok, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        model(input_ids=tok, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return steps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", nargs=2, type=int, default=[22, 26])
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8, 16])
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--attn", default="sdpa")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation=args.attn)
    model.eval()
    cfg = GraftConfig(window=tuple(args.window), K=args.K, beta=args.beta)

    print(f"{'bs':>4s} {'plain steps/s':>14s} {'graft steps/s':>14s} {'overhead':>9s} "
          f"{'plain tok/s':>12s} {'graft tok/s':>12s}")
    for bs in args.batches:
        plain = decode_rate(model, None, bs, args.ctx, args.steps)
        handle = graft(model, cfg)
        loop = decode_rate(model, handle, bs, args.ctx, args.steps)
        ungraft(handle)
        print(f"{bs:4d} {plain:14.2f} {loop:14.2f} {plain / loop:8.2f}x "
              f"{plain * bs:12.1f} {loop * bs:12.1f}")


if __name__ == "__main__":
    main()
