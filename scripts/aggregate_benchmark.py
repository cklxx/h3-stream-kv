"""Aggregate multi-run MiniMax-H3 benchmark outputs, compute tail-only fidelity metrics
against full_kv, and render comparison contact sheets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from h3_stream_kv.metrics import (
    latent_cosine_and_l2,
    psnr_between,
    save_comparison_contact_sheet,
    ssim_between,
)


def _load_frames(run_dir: Path) -> list[Image.Image]:
    fdir = run_dir / "frames"
    paths = sorted(fdir.glob("f_*.png"))
    return [Image.open(p).convert("RGB") for p in paths]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--indir", required=True)
    p.add_argument("--ref", default="full_kv")
    p.add_argument("--order", nargs="*", default=None)
    p.add_argument("--sheet-out", default=None)
    args = p.parse_args()

    indir = Path(args.indir)
    runs = {}
    for sub in sorted(indir.iterdir()):
        rj = sub / "result.json"
        if rj.exists():
            runs[sub.name] = json.loads(rj.read_text())

    if args.ref not in runs:
        raise RuntimeError(f"Reference run {args.ref!r} not found in {list(runs.keys())}")

    ref_frames = _load_frames(indir / args.ref)
    ref_lat = torch.load(indir / args.ref / "latents.pt", map_location="cpu", weights_only=True)
    chunk_px = int(runs[args.ref]["metrics"]["chunk_pixel_frames"])
    num_chunks = int(runs[args.ref]["metrics"]["num_chunks"])
    chunk_lat = int(runs[args.ref]["metrics"]["total_latent_frames"]) // max(1, num_chunks)

    # Start indices for continuation-only (chunks >= 1) and far-tail (last 2 chunks)
    cont_px_start = chunk_px
    tail_px_start = max(chunk_px, len(ref_frames) - 2 * (chunk_px - 1))

    order = args.order if args.order else list(runs.keys())
    summary_rows = []
    sheet_rows = []

    for name in order:
        if name not in runs:
            continue
        r = runs[name]
        m = r["metrics"]
        frames = _load_frames(indir / name)
        lat = torch.load(indir / name / "latents.pt", map_location="cpu", weights_only=True)

        # Active KV cache during final chunk denoising (pre-last-chunk prefill)
        pstats = m.get("per_chunk_stats", [])
        active_kv_last = pstats[-2]["kv_gib_post_evict"] if len(pstats) >= 2 else m["final_kv_cache_gib"]
        mean_jacc = (
            sum(s["cross_layer_jaccard"] for s in pstats) / len(pstats) if pstats else 1.0
        )

        row = {
            "run_name": name,
            "algo": m["algo"],
            "budget_frames": m["budget_frames"],
            "active_kv_gib": round(float(active_kv_last), 2),
            "final_kv_gib": round(float(m["final_kv_cache_gib"]), 2),
            "peak_kv_gib": round(float(m["peak_kv_cache_gib"]), 2),
            "peak_alloc_gib": round(float(m["peak_vram_allocated_gib"]), 2),
            "res_equiv_gib": round(float(m["resident_equiv_peak_gib"]), 2),
            "denoise_s": round(float(m["total_denoise_s"]), 1),
            "cross_layer_jaccard": round(float(mean_jacc), 3),
            "anchor_hist_cos_tail": round(float(r["drift"]["anchor_hist_cos_tail"]), 4),
            "anchor_lat_cos_tail": round(float(r["anchor_latent"]["anchor_lat_cos_tail"]), 4),
            "temporal_l1_diff": round(float(r["drift"]["temporal_l1_diff"]), 4),
            "sharpness_lap": round(float(r["drift"]["sharpness_lap"]), 4),
        }

        if name != args.ref and r["mode"] != "native":
            lat_cmp = latent_cosine_and_l2(lat, ref_lat, start_lat=chunk_lat)
            row["psnr_cont"] = round(psnr_between(frames, ref_frames, start_idx=cont_px_start), 2)
            row["psnr_tail"] = round(psnr_between(frames, ref_frames, start_idx=tail_px_start), 2)
            row["ssim_cont"] = round(ssim_between(frames, ref_frames, start_idx=cont_px_start), 4)
            row["ssim_tail"] = round(ssim_between(frames, ref_frames, start_idx=tail_px_start), 4)
            row["lat_cos_cont"] = round(lat_cmp["latent_cos_cont"], 4)
            row["lat_cos_tail"] = round(lat_cmp["latent_cos_tail"], 4)
            row["lat_rmse_tail"] = round(lat_cmp["latent_rmse_tail"], 4)
        else:
            row["psnr_cont"] = None
            row["psnr_tail"] = None
            row["ssim_cont"] = None
            row["ssim_tail"] = None
            row["lat_cos_cont"] = 1.0 if name == args.ref else None
            row["lat_cos_tail"] = 1.0 if name == args.ref else None
            row["lat_rmse_tail"] = 0.0 if name == args.ref else None

        summary_rows.append(row)
        sheet_rows.append((f"{name}\n(KV {row['active_kv_gib']:.1f}G)", frames))

    (indir / "benchmark_summary.json").write_text(json.dumps(summary_rows, indent=2))

    # Print markdown table
    hdr = (
        "| Run | Budget | Active KV (GiB) | Final KV (GiB) | Res-Equiv Peak (GiB) | "
        "Jaccard | Tail PSNR | Tail SSIM | Tail LatCos | Anchor HistCos |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(hdr)
    print(sep)
    for r in summary_rows:
        ps = f"{r['psnr_tail']:.2f}" if r["psnr_tail"] is not None else "–"
        ss = f"{r['ssim_tail']:.4f}" if r["ssim_tail"] is not None else "–"
        lc = f"{r['lat_cos_tail']:.4f}" if r["lat_cos_tail"] is not None else "–"
        print(
            f"| `{r['run_name']}` | {r['budget_frames']} | {r['active_kv_gib']:.2f} | "
            f"{r['final_kv_gib']:.2f} | {r['res_equiv_gib']:.2f} | {r['cross_layer_jaccard']:.3f} | "
            f"{ps} | {ss} | {lc} | {r['anchor_hist_cos_tail']:.4f} |"
        )

    sheet_path = Path(args.sheet_out) if args.sheet_out else (indir / "benchmark_contact_sheet.png")
    save_comparison_contact_sheet(sheet_rows, sheet_path, num_cols=7, thumb_w=240)
    print(f"\nSaved contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
