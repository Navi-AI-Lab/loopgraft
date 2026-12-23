"""Decode-throughput bench: grafted vs plain, across batch sizes and contexts.

Measures steady-state decode steps/s so you can see (a) what the graft
actually costs against its IDEAL overhead of `1 + (K-1) * window/num_layers`
extra weight traffic, and (b) how far the host stack sits below the
weight-bandwidth ceiling (on unified-memory boxes the ceiling is roughly
mem_bandwidth / weight_bytes). Python/host overhead amortizes with batch; run
this before blaming the graft for slow generation. `vs ideal` near 1.0 means
the graft costs only its irreducible weight re-reads; well above 1.0 means
host/cache overhead — try a bigger batch or a sliding-only window
(`loopgraft.sliding_only_window`) before touching the recipe.

Usage:
    python -m loopgraft.bench --model <dir> --window 22 26 --batches 1 8 16 24 \
        --ctx 1024 4096 --mem-bw-gbs 273
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from .graft import GraftConfig, _text_config, find_decoder_layers, graft


@torch.no_grad()
def decode_rate(model, bs, ctx, steps, vocab_hint=1000):
    ids = torch.randint(10, vocab_hint, (bs, ctx), device="cuda")
    cache = DynamicCache(config=_text_config(model))
    # Full-prompt logits would need batch * ctx * vocab memory: ~50 GB at 24 x 4096 on gemma-4.
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    tok = torch.randint(10, vocab_hint, (bs, 1), device="cuda")
    for _ in range(5):  # warmup
        model(input_ids=tok, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        model(input_ids=tok, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return steps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", nargs=2, type=int, default=[22, 26])
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8, 16])
    ap.add_argument("--ctx", nargs="+", type=int, default=[1024])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--mem-bw-gbs", type=float, default=273.0,
                    help="memory bandwidth for the ceiling estimate (GB10 LPDDR5X ~273)")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation=args.attn)
    model.eval()
    cfg = GraftConfig(window=tuple(args.window), K=args.K, beta=args.beta)

    n_layers = len(find_decoder_layers(model))
    wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    ideal = 1.0 + cfg.replay_passes * (cfg.window[1] - cfg.window[0]) / n_layers
    ceiling = args.mem_bw_gbs * 1e9 / wbytes
    print(f"weights {wbytes / 1e9:.1f} GB | bw ceiling ~{ceiling:.1f} tok/s "
          f"@{args.mem_bw_gbs:.0f} GB/s | ideal graft overhead {ideal:.3f}x "
          f"(K={cfg.K}, window {cfg.window[1] - cfg.window[0]}/{n_layers})")
    print(f"{'ctx':>6s} {'bs':>4s} {'plain steps/s':>14s} {'graft steps/s':>14s} "
          f"{'overhead':>9s} {'vs ideal':>9s} {'plain tok/s':>12s} {'graft tok/s':>12s}")
    for ctx in args.ctx:
        for bs in args.batches:
            plain = decode_rate(model, bs, ctx, args.steps)
            with graft(model, cfg):
                loop = decode_rate(model, bs, ctx, args.steps)
            print(f"{ctx:6d} {bs:4d} {plain:14.2f} {loop:14.2f} {plain / loop:8.2f}x "
                  f"{plain / loop / ideal:8.2f}x {plain * bs:12.1f} {loop * bs:12.1f}")


if __name__ == "__main__":
    main()
