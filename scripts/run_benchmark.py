"""Run a single MiniMax-H3 streaming/native benchmark configuration and persist artifacts.

Designed to run in parallel across multiple GPUs (one algorithm per GPU).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from pathlib import Path

import torch
from PIL import Image

from h3_stream_kv.eviction import EvictionConfig
from h3_stream_kv.metrics import anchor_latent_retention, color_histogram_drift
from h3_stream_kv.pipeline import H3StreamingRunner


PROMPTS = {
    "raincoat": (
        "The woman in the bright yellow raincoat gently pushes open the heavy wooden glass cafe door "
        "and steps inside out of the pouring night rain, raindrops glistening on the glass, warm cozy "
        "amber light spilling onto the wet sidewalk. Cinematic handheld camera tracking smoothly inside."
    ),
    "cyberpunk": (
        "A lone courier wearing a weathered crimson leather jacket walks steadily forward down a narrow "
        "neon-lit Tokyo alley in light drizzle, passing glowing ramen lanterns and steaming vents, "
        "reflections shimmering on wet asphalt. Smooth continuous forward Steadicam tracking shot."
    ),
}

STORYBOARDS = {
    "raincoat_story": [
        (
            "The woman in the bright yellow raincoat gently pushes open the heavy wooden glass cafe door "
            "inward and steps inside out of the pouring night rain into the warm amber cafe. "
            "Smooth continuous handheld camera following her forward through the doorway."
        ),
        (
            "Continuing smoothly inside the warm amber cafe, the wooden glass door swings shut behind her "
            "as the woman in the bright yellow raincoat walks calmly forward past small wooden tables "
            "under warm hanging pendant lights."
        ),
        (
            "Continuing smoothly inside the cozy warm-lit cafe, the woman in the bright yellow raincoat "
            "lowers her hood and walks steadily toward the wooden coffee counter, warm golden bokeh "
            "and soft cafe ambiance around her."
        ),
        (
            "Continuing smoothly inside the warm amber cafe, the woman in the bright yellow raincoat "
            "pauses calmly by the wooden counter looking toward the glowing espresso machine and pastries, "
            "raindrops softly visible on the cafe windows in the background."
        ),
    ],
}


def save_mp4(frames: list[Image.Image], out_mp4: Path, fps: int = 24) -> None:
    fdir = out_mp4.parent / "_tmp_frames"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("f_*.png"):
        old.unlink()
    for i, fr in enumerate(frames):
        fr.save(fdir / f"f_{i:04d}.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(fdir / "f_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    for old in fdir.glob("f_*.png"):
        old.unlink()
    fdir.rmdir()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--mode", choices=["native", "streaming", "i2v_no_kv"], default="streaming")
    p.add_argument("--algo", default="visual_shared")
    p.add_argument("--budget-frames", type=int, default=12)
    p.add_argument("--anchor-frames", type=int, default=1)
    p.add_argument("--recent-frames", type=int, default=3)
    p.add_argument("--cov-frac", type=float, default=0.25)
    p.add_argument("--vnorm-pow", type=float, default=1.0)
    p.add_argument("--scene", choices=list(PROMPTS.keys()) + list(STORYBOARDS.keys()), default="raincoat")
    p.add_argument("--anchor-image", default="")
    p.add_argument("--prompt-cache", default="outputs/prompt_cache.pt")
    p.add_argument("--model-root", default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--outdir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--chunk-frames", type=int, default=56)  # 17*3+5 = 56 px -> 17 latent frames
    p.add_argument("--num-chunks", type=int, default=5)
    p.add_argument("--overlap-lat", type=int, default=0, help="Clean prefix overlap frames (2 = exact (1,4) VAE phase)")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offload", action="store_true", help="Enable block-level transformer CPU offload")
    p.add_argument("--record-sink-diag", action="store_true")
    p.add_argument("--save-mp4", action="store_true")
    args = p.parse_args()

    run_dir = Path(args.outdir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    anchor = None
    if args.scene in ("raincoat", "raincoat_story") and args.anchor_image and Path(args.anchor_image).exists():
        anchor = Image.open(args.anchor_image).convert("RGB")

    print(
        f"[{args.run_name}] Starting mode={args.mode} algo={args.algo} B={args.budget_frames} "
        f"res={args.width}x{args.height} chunks={args.num_chunks}x{args.chunk_frames}px "
        f"overlap={args.overlap_lat} steps={args.steps} offload={args.offload}",
        flush=True,
    )
    runner = H3StreamingRunner(
        model_root=args.model_root,
        device=args.device,
        offload_transformer=args.offload,
        num_blocks_per_group=1,
        tmp_index_dir=f"/tmp/h3_idx_{args.run_name}",
    )

    chunk_prompts = None
    if args.scene in STORYBOARDS:
        sb = STORYBOARDS[args.scene]
        cp_base = Path(args.prompt_cache)
        chunk_prompts = [
            runner.encode_prompt(
                pr, cache_path=cp_base.with_name(f"{cp_base.stem}_c{idx}{cp_base.suffix}")
            )
            for idx, pr in enumerate(sb)
        ]
        prompt_embeds, text_tags = chunk_prompts[0]
    else:
        prompt = PROMPTS[args.scene]
        prompt_embeds, text_tags = runner.encode_prompt(prompt, cache_path=args.prompt_cache)

    if args.mode == "native":
        total_px = args.chunk_frames * args.num_chunks - (args.num_chunks - 1)
        frames, latents, metrics = runner.run_native(
            prompt_embeds=prompt_embeds,
            text_token_tags=text_tags,
            width=args.width,
            height=args.height,
            num_pixel_frames=total_px,
            num_inference_steps=args.steps,
            seed=args.seed,
            anchor_image=anchor,
            record_sink_diag=args.record_sink_diag,
            decode=True,
        )
    else:
        cfg = EvictionConfig(
            algo=args.algo,
            budget_frames=args.budget_frames,
            anchor_frames=args.anchor_frames,
            recent_frames=args.recent_frames,
            cov_frac=args.cov_frac,
            vnorm_pow=args.vnorm_pow,
        )
        frames, latents, metrics = runner.run_streaming(
            prompt_embeds=prompt_embeds,
            text_token_tags=text_tags,
            width=args.width,
            height=args.height,
            num_chunks=args.num_chunks,
            chunk_pixel_frames=args.chunk_frames,
            eviction_config=cfg,
            num_inference_steps=args.steps,
            seed=args.seed,
            anchor_image=anchor,
            use_history_kv=(args.mode != "i2v_no_kv"),
            decode=True,
            overlap_lat=args.overlap_lat,
            chunk_prompts=chunk_prompts,
        )

    # Save sampled keyframes (every 4th frame) + full latents for exact pairwise comparison
    kf_dir = run_dir / "frames"
    kf_dir.mkdir(exist_ok=True)
    for i, fr in enumerate(frames):
        fr.save(kf_dir / f"f_{i:04d}.png")

    torch.save(latents.to(torch.bfloat16), run_dir / "latents.pt")
    if args.save_mp4:
        save_mp4(frames, run_dir / f"{args.run_name}.mp4", fps=24)

    rec = {
        "run_name": args.run_name,
        "mode": args.mode,
        "scene": args.scene,
        "offload": args.offload,
        "metrics": dataclasses.asdict(metrics),
        "drift": color_histogram_drift(frames),
        "anchor_latent": anchor_latent_retention(latents),
    }
    (run_dir / "result.json").write_text(json.dumps(rec, indent=2))
    print(
        f"[{args.run_name}] DONE: denoise={metrics.total_denoise_s:.1f}s "
        f"prefill={metrics.total_prefill_s:.1f}s peak_alloc={metrics.peak_vram_allocated_gib:.2f} GiB "
        f"res_equiv={metrics.resident_equiv_peak_gib:.2f} GiB "
        f"peak_kv={metrics.peak_kv_cache_gib:.2f} GiB final_kv={metrics.final_kv_cache_gib:.2f} GiB "
        f"frames={len(frames)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
