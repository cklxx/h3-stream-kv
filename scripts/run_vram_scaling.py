"""Resident-GPU (no offload) VRAM scaling benchmark across 1..8 streaming chunks.

Measures ``torch.cuda.max_memory_allocated()`` across 1..8 streaming chunks
(up to 136 latent frames / ~19s at 768x448) for:
  1. ``streaming_full_kv`` (uncompressed 50-layer history KV cache)
  2. ``streaming_visual_shared_b12`` (flat O(1) KV cache, 12-frame budget)
  3. ``streaming_visual_shared_b8`` (flat O(1) KV cache, 8-frame budget)
  4. ``native_full_seq`` (offline full-sequence scaling across 1..8x chunk lengths)
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from h3_stream_kv.eviction import EvictionConfig
from h3_stream_kv.pipeline import H3StreamingRunner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--prompt-cache", default="outputs/prompt_cache.pt")
    p.add_argument("--outdir", default="outputs/vram_scaling")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--chunk-frames", type=int, default=56)
    p.add_argument("--max-chunks", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[vram_scaling] Loading resident 33B MiniMax-H3 (no offload) on {args.device}...", flush=True)
    runner = H3StreamingRunner(
        model_root=args.model_root,
        device=args.device,
        offload_transformer=False,
        tmp_index_dir="/tmp/h3_idx_vram_scaling",
    )
    obj = torch.load(args.prompt_cache, map_location="cpu", weights_only=True)
    prompt_embeds, text_tags = obj["prompt_embeds"], obj["text_token_tags"]
    print(f"[vram_scaling] Resident weights={runner.transformer_weights_gib:.2f} GiB", flush=True)

    results: dict[str, object] = {
        "transformer_weights_gib": round(runner.transformer_weights_gib, 2),
        "width": args.width,
        "height": args.height,
        "chunk_frames": args.chunk_frames,
        "max_chunks": args.max_chunks,
        "streaming_curves": {},
        "native_curve": [],
    }

    configs = [
        ("visual_shared_b8", EvictionConfig(algo="visual_shared", budget_frames=8, anchor_frames=1, recent_frames=2, cov_frac=0.25)),
        ("visual_shared_b12", EvictionConfig(algo="visual_shared", budget_frames=12, anchor_frames=1, recent_frames=3, cov_frac=0.25)),
        ("full_kv", EvictionConfig(algo="full_kv", budget_frames=99999)),
    ]

    for name, cfg in configs:
        print(f"\n[vram_scaling] === Running resident streaming: {name} ===", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        try:
            _, _, m = runner.run_streaming(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_tags,
                width=args.width,
                height=args.height,
                num_chunks=args.max_chunks,
                chunk_pixel_frames=args.chunk_frames,
                eviction_config=cfg,
                num_inference_steps=args.steps,
                seed=42,
                anchor_image=None,
                use_history_kv=True,
                decode=False,
            )
            results["streaming_curves"][name] = {
                "status": "OK",
                "peak_vram_allocated_gib": round(m.peak_vram_allocated_gib, 3),
                "peak_vram_reserved_gib": round(m.peak_vram_reserved_gib, 3),
                "peak_kv_cache_gib": round(m.peak_kv_cache_gib, 3),
                "final_kv_cache_gib": round(m.final_kv_cache_gib, 3),
                "per_chunk": m.per_chunk_stats,
            }
            print(
                f"[vram_scaling] {name}: OK | peak_alloc={m.peak_vram_allocated_gib:.2f} GiB "
                f"| peak_kv={m.peak_kv_cache_gib:.2f} GiB | final_kv={m.final_kv_cache_gib:.2f} GiB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            peak_before_oom = torch.cuda.max_memory_allocated(runner.device) / (1024 ** 3)
            print(f"[vram_scaling] {name}: OOM | peak_alloc={peak_before_oom:.2f} GiB", flush=True)
            results["streaming_curves"][name] = {
                "status": "OOM",
                "peak_vram_allocated_gib": round(peak_before_oom, 3),
            }
            gc.collect()
            torch.cuda.empty_cache()

    print("\n[vram_scaling] === Running resident native_full_seq scaling ===", flush=True)
    for mult in [1, 2, 3, 4, 5, 6, 8]:
        px = args.chunk_frames * mult
        gc.collect()
        torch.cuda.empty_cache()
        try:
            _, _, m_nat = runner.run_native(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_tags,
                width=args.width,
                height=args.height,
                num_pixel_frames=px,
                num_inference_steps=args.steps,
                seed=42,
                anchor_image=None,
                decode=False,
            )
            entry = {
                "chunk_equiv": mult,
                "total_pixel_frames": m_nat.total_pixel_frames,
                "total_latent_frames": m_nat.total_latent_frames,
                "status": "OK",
                "peak_vram_allocated_gib": round(m_nat.peak_vram_allocated_gib, 3),
                "peak_vram_reserved_gib": round(m_nat.peak_vram_reserved_gib, 3),
                "sec_per_step": round(m_nat.total_denoise_s / args.steps, 3),
            }
            results["native_curve"].append(entry)
            print(
                f"[vram_scaling] native {mult}x ({m_nat.total_latent_frames} lat): "
                f"peak_alloc={m_nat.peak_vram_allocated_gib:.2f} GiB | {entry['sec_per_step']:.2f}s/step",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"[vram_scaling] native {mult}x: OOM", flush=True)
            results["native_curve"].append({"chunk_equiv": mult, "status": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()
            break

    out_json = outdir / "vram_scaling_resident.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[vram_scaling] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
