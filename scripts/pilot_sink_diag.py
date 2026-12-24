"""Step 1 Pilot & 50-layer Sink Diagnostics on real MiniMax-H3 (33B MMDiT).

Measures:
  1. Real 50-layer attention-mass vs ||V||_2 sink distribution in native MiniMax-H3.
  2. Zero-shot chunked streaming visual quality check:
       - native_full_seq
       - i2v_no_kv (boundary keyframe only)
       - full_kv (uncompressed 50-layer history KV cache)
       - visual_shared (PR #1 adapted: vnorm + shared_all + anchor+temporal_cov + frame)
  3. Saves contact sheet PNG + JSON diagnostics for immediate visual inspection.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from PIL import Image

from h3_stream_kv.eviction import EvictionConfig
from h3_stream_kv.metrics import (
    color_histogram_drift,
    latent_cosine_and_l2,
    psnr_between,
    save_comparison_contact_sheet,
    ssim_between,
)
from h3_stream_kv.pipeline import H3StreamingRunner


DEFAULT_PROMPT = (
    "The woman in the bright yellow raincoat gently pushes open the heavy wooden glass cafe door "
    "and steps inside out of the pouring night rain, raindrops glistening on the glass, warm cozy "
    "amber light spilling onto the wet sidewalk. Cinematic handheld camera tracking smoothly inside."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--anchor-image", default="")
    p.add_argument("--outdir", default="outputs/pilot")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--chunk-frames", type=int, default=39)  # 17*2+5 = 39 px -> 12 lat frames
    p.add_argument("--num-chunks", type=int, default=2)
    p.add_argument("--budget-frames", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-offload", action="store_true")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    anchor = Image.open(args.anchor_image).convert("RGB") if args.anchor_image and Path(args.anchor_image).exists() else None

    print(f"[pilot] Loading MiniMax-H3 from {args.model_root} on {args.device} (offload={not args.no_offload})", flush=True)
    runner = H3StreamingRunner(
        model_root=args.model_root,
        device=args.device,
        offload_transformer=not args.no_offload,
        num_blocks_per_group=1,
    )
    print(f"[pilot] Transformer weights = {runner.transformer_weights_gib:.2f} GiB", flush=True)

    prompt_embeds, text_tags = runner.encode_prompt(
        DEFAULT_PROMPT, cache_path=outdir / "prompt_cache_raincoat.pt"
    )
    print(f"[pilot] Encoded prompt: {tuple(prompt_embeds.shape)}", flush=True)

    # 1. Native full-sequence (same total duration) + 50-layer sink diagnostics
    native_px = args.chunk_frames * args.num_chunks
    print(f"[pilot] Running native_full_seq (target_px={native_px}, steps={args.steps})...", flush=True)
    f_nat, lat_nat, m_nat = runner.run_native(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_tags,
        width=args.width,
        height=args.height,
        num_pixel_frames=native_px,
        num_inference_steps=args.steps,
        seed=args.seed,
        anchor_image=anchor,
        record_sink_diag=True,
    )
    print(
        f"[pilot] native_full_seq DONE: {m_nat.total_denoise_s:.1f}s | "
        f"peak_alloc={m_nat.peak_vram_allocated_gib:.2f} GiB | "
        f"res_equiv={m_nat.resident_equiv_peak_gib:.2f} GiB | frames={len(f_nat)}",
        flush=True,
    )

    # Summarize 50-layer sink diagnostics
    if m_nat.sink_diagnostics:
        layers = sorted(m_nat.sink_diagnostics.keys())
        shares = [m_nat.sink_diagnostics[l]["top1pct_attn_share"] for l in layers]
        vn_ratios = [m_nat.sink_diagnostics[l]["top1pct_vnorm_ratio"] for l in layers]
        corrs = [m_nat.sink_diagnostics[l]["log_attn_vnorm_corr"] for l in layers]
        low_vn_shares = [m_nat.sink_diagnostics[l]["low10pct_vnorm_attn_share"] for l in layers]
        print(
            f"[pilot] 50-layer Sink Diag: "
            f"mean top-1% attn share={sum(shares)/len(shares)*100:.1f}% (max={max(shares)*100:.1f}%), "
            f"mean top-1% V-norm/median={sum(vn_ratios)/len(vn_ratios):.3f} (min={min(vn_ratios):.3f}), "
            f"mean low-10% V-norm attn share={sum(low_vn_shares)/len(low_vn_shares)*100:.1f}%, "
            f"mean corr(log u, ||V||)={sum(corrs)/len(corrs):.3f}",
            flush=True,
        )

    # 2. Streaming Full-KV (uncompressed history KV)
    print(f"[pilot] Running streaming full_kv ({args.num_chunks} chunks x {args.chunk_frames}px)...", flush=True)
    f_full, lat_full, m_full = runner.run_streaming(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_tags,
        width=args.width,
        height=args.height,
        num_chunks=args.num_chunks,
        chunk_pixel_frames=args.chunk_frames,
        eviction_config=EvictionConfig(algo="full_kv", budget_frames=9999),
        num_inference_steps=args.steps,
        seed=args.seed,
        anchor_image=anchor,
        use_history_kv=True,
    )
    print(
        f"[pilot] full_kv DONE: denoise={m_full.total_denoise_s:.1f}s prefill={m_full.total_prefill_s:.1f}s | "
        f"peak_kv={m_full.peak_kv_cache_gib:.2f} GiB | peak_alloc={m_full.peak_vram_allocated_gib:.2f} GiB",
        flush=True,
    )

    # 3. Streaming visual_shared (PR #1 adapted)
    print(f"[pilot] Running streaming visual_shared (budget={args.budget_frames} frames)...", flush=True)
    f_vs, lat_vs, m_vs = runner.run_streaming(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_tags,
        width=args.width,
        height=args.height,
        num_chunks=args.num_chunks,
        chunk_pixel_frames=args.chunk_frames,
        eviction_config=EvictionConfig(
            algo="visual_shared",
            budget_frames=args.budget_frames,
            anchor_frames=1,
            recent_frames=2,
            cov_frac=0.25,
            vnorm_pow=1.0,
        ),
        num_inference_steps=args.steps,
        seed=args.seed,
        anchor_image=anchor,
        use_history_kv=True,
    )
    print(
        f"[pilot] visual_shared DONE: denoise={m_vs.total_denoise_s:.1f}s prefill={m_vs.total_prefill_s:.1f}s | "
        f"peak_kv={m_vs.peak_kv_cache_gib:.2f} GiB final_kv={m_vs.final_kv_cache_gib:.2f} GiB | "
        f"peak_alloc={m_vs.peak_vram_allocated_gib:.2f} GiB",
        flush=True,
    )

    # 4. Streaming I2V without history KV (control)
    print("[pilot] Running i2v_no_kv control...", flush=True)
    f_nokv, lat_nokv, m_nokv = runner.run_streaming(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_tags,
        width=args.width,
        height=args.height,
        num_chunks=args.num_chunks,
        chunk_pixel_frames=args.chunk_frames,
        eviction_config=EvictionConfig(algo="recent", budget_frames=0),
        num_inference_steps=args.steps,
        seed=args.seed,
        anchor_image=anchor,
        use_history_kv=False,
    )
    print(
        f"[pilot] i2v_no_kv DONE: denoise={m_nokv.total_denoise_s:.1f}s | "
        f"peak_alloc={m_nokv.peak_vram_allocated_gib:.2f} GiB",
        flush=True,
    )

    # Quality comparison
    summary = {
        "native_full_seq": {
            "metrics": dataclasses.asdict(m_nat),
            "drift": color_histogram_drift(f_nat),
        },
        "full_kv": {
            "metrics": dataclasses.asdict(m_full),
            "drift": color_histogram_drift(f_full),
        },
        "visual_shared": {
            "metrics": dataclasses.asdict(m_vs),
            "drift": color_histogram_drift(f_vs),
            "vs_full_kv": {
                "psnr": psnr_between(f_vs, f_full),
                "ssim": ssim_between(f_vs, f_full),
                **latent_cosine_and_l2(lat_vs, lat_full),
            },
        },
        "i2v_no_kv": {
            "metrics": dataclasses.asdict(m_nokv),
            "drift": color_histogram_drift(f_nokv),
            "vs_full_kv": {
                "psnr": psnr_between(f_nokv, f_full),
                "ssim": ssim_between(f_nokv, f_full),
                **latent_cosine_and_l2(lat_nokv, lat_full),
            },
        },
    }
    (outdir / "pilot_summary.json").write_text(json.dumps(summary, indent=2))

    sheet = save_comparison_contact_sheet(
        [
            ("Native H3 (Offline)", f_nat),
            ("Stream Full-KV", f_full),
            (f"H3-VisualShared (B={args.budget_frames})", f_vs),
            ("I2V No-KV Control", f_nokv),
        ],
        outdir / "pilot_contact_sheet.png",
        num_cols=6,
    )
    print(f"[pilot] Saved contact sheet -> {sheet}", flush=True)
    print(f"[pilot] visual_shared vs full_kv: {summary['visual_shared']['vs_full_kv']}", flush=True)
    print(f"[pilot] i2v_no_kv    vs full_kv: {summary['i2v_no_kv']['vs_full_kv']}", flush=True)


if __name__ == "__main__":
    main()
