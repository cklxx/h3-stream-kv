"""Generate publication-grade white-background figures for H3-StreamKV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
})


def plot_vram_scaling(vram_json: Path, oom_jsonl: Path, out_png: Path) -> None:
    data = json.loads(vram_json.read_text())
    oom_rows = [json.loads(line) for line in oom_jsonl.read_text().splitlines() if line.strip()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

    # Panel A: Resident Peak VRAM Scaling (hardware-agnostic)
    vs12 = data["streaming_curves"]["visual_shared_b12"]["per_chunk"]
    vs8 = data["streaming_curves"]["visual_shared_b8"]["per_chunk"]

    x_chunks = [r["chunk"] + 1 for r in vs12]
    y_vs12 = [r["peak_alloc_gib"] for r in vs12]
    y_vs8 = [r["peak_alloc_gib"] for r in vs8]

    ok_fkv = [r for r in oom_rows if r["status"] == "OK"]
    oom_fkv = [r for r in oom_rows if r["status"] == "OOM"]
    x_fkv = [r["num_chunks"] for r in ok_fkv]
    y_fkv = [r["peak_alloc_gib"] for r in ok_fkv]

    # Linear growth projection beyond single-card OOM (+7.626 GiB/chunk for 17 latent frames)
    x_proj = list(range(x_fkv[-1], 9))
    y_proj = [y_fkv[-1] + 7.626 * (c - x_fkv[-1]) for c in x_proj]

    ax1.plot(x_fkv, y_fkv, "o-", color="#DC2626", lw=2.3, ms=6.5, label="Streaming Full-KV (measured)")
    ax1.plot(x_proj, y_proj, "--", color="#DC2626", lw=1.6, alpha=0.55, label="Full-KV linear growth (OOM)")
    if oom_fkv:
        c_oom = oom_fkv[0]["num_chunks"]
        y_oom = oom_fkv[0]["peak_alloc_gib"]
        ax1.scatter([c_oom], [y_oom], marker="X", s=130, color="#B91C1C", zorder=6)
        ax1.annotate(
            f"OOM at Chunk {c_oom}\n(>93 GiB, ~9s)",
            xy=(c_oom, y_oom),
            xytext=(c_oom + 0.55, 104),
            fontsize=9,
            fontweight="bold",
            color="#B91C1C",
            arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.2),
        )

    ax1.plot(x_chunks, y_vs12, "s-", color="#2563EB", lw=2.3, ms=6, label="H3-VisualShared B=12 (5.4 GiB KV)")
    ax1.plot(x_chunks, y_vs8, "^-", color="#059669", lw=2.3, ms=6, label="H3-VisualShared B=8 (3.6 GiB KV)")

    ax1.set_title("Resident Peak VRAM Scaling (33B bf16, 768x448)")
    ax1.set_xlabel("Streaming Chunks (17 latent frames / chunk, ~2.3s each)")
    ax1.set_ylabel("Peak Allocated VRAM (GiB)")
    ax1.set_xticks(range(1, 9))
    ax1.set_ylim(60, 128)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.8)

    # Panel B: Native O(T^2) vs Streaming O(1) Step Latency
    nat = [r for r in data["native_curve"] if r["status"] == "OK"]
    x_nat = [r["chunk_equiv"] for r in nat]
    y_nat_step = [r["sec_per_step"] for r in nat]
    y_vs12_step = [r["denoise_s"] / 4.0 for r in vs12]
    y_vs8_step = [r["denoise_s"] / 4.0 for r in vs8]

    ax2.plot(x_nat, y_nat_step, "D-", color="#7C3AED", lw=2.3, ms=6, label="Native Offline H3 (O(T^2) full-seq)")
    ax2.plot(x_chunks, y_vs12_step, "s-", color="#2563EB", lw=2.3, ms=6, label="H3-VisualShared B=12 (O(1)/chunk)")
    ax2.plot(x_chunks, y_vs8_step, "^-", color="#059669", lw=2.3, ms=6, label="H3-VisualShared B=8 (O(1)/chunk)")

    ax2.annotate(
        f"{y_nat_step[-1]:.1f}s/step\n(14.8x per-step)",
        xy=(x_nat[-1], y_nat_step[-1]),
        xytext=(5.4, y_nat_step[-1] - 4.0),
        fontsize=9,
        fontweight="bold",
        color="#6D28D9",
        arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=1.2),
    )

    ax2.set_title("Denoising Step Latency Scaling (Resident 33B)")
    ax2.set_xlabel("Video Length (Chunk Equivalents, 1x = 2.3s, 8x = 19s)")
    ax2.set_ylabel("Seconds per Denoising Step (s/step)")
    ax2.set_xticks(range(1, 9))
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_sink_diagnostics(native_result_json: Path, out_png: Path) -> None:
    obj = json.loads(native_result_json.read_text())
    diag = obj["metrics"]["sink_diagnostics"]
    layers = sorted(int(k) for k in diag.keys())
    top1 = [diag[str(l)]["top1pct_attn_share"] * 100.0 for l in layers]
    low10 = [diag[str(l)]["low10pct_vnorm_attn_share"] * 100.0 for l in layers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=220)

    ax1.bar(layers, top1, color="#2563EB", alpha=0.82, width=0.75, label="Top-1% token attn share (%)")
    ax1.axhline(1.0, color="#6B7280", ls="--", lw=1.0, label="Uniform baseline (1%)")
    ax1.set_title("50-Layer Attention Concentration in Native MiniMax-H3 33B")
    ax1.set_xlabel("MMDiT Layer Index (0..49)")
    ax1.set_ylabel("Attention Mass Share (%)")
    ax1.grid(True, axis="y")
    ax1.legend(fontsize=8.8)

    ax2.plot(layers, low10, "o-", color="#DC2626", lw=1.8, ms=4, label="Bottom-10% ||V||_2 tokens' attn share (%)")
    ax2.axhline(10.0, color="#6B7280", ls="--", lw=1.0, label="Uniform baseline (10%)")
    ax2.fill_between(layers, 10.0, low10, where=[v > 10.0 for v in low10], color="#FCA5A5", alpha=0.35)
    ax2.set_title("Parasitic Low-||V||_2 Sink Share Across Depth")
    ax2.set_xlabel("MMDiT Layer Index (0..49)")
    ax2.set_ylabel("Attention Share on Bottom-10% ||V|| (%)")
    ax2.grid(True, axis="y")
    ax2.legend(fontsize=8.8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(summary_json: Path, out_png: Path) -> None:
    rows = json.loads(summary_json.read_text())
    comp = [r for r in rows if r["lat_cos_tail"] is not None and r["run_name"] != "full_kv"]
    names = [r["run_name"] for r in comp]
    lat_cos = [r["lat_cos_tail"] for r in comp]
    ssim = [r["ssim_tail"] for r in comp]
    jacc = [r["cross_layer_jaccard"] for r in comp]

    colors = []
    for n in names:
        if n.startswith("visual_shared"):
            colors.append("#2563EB")
        elif n.startswith("tubelet"):
            colors.append("#059669")
        elif n.startswith("vs_"):
            colors.append("#F59E0B")
        elif n in ("token_topk_b6", "frame_perlayer_b6"):
            colors.append("#DC2626")
        else:
            colors.append("#6B7280")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=220)
    y = np.arange(len(names))

    ax1.barh(y, lat_cos, color=colors, alpha=0.9, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Far-Tail Latent Cosine vs Full-KV (Higher = Better)")
    ax1.set_title("Long-Range Fidelity at -75% KV Budget (8.07 vs 32.30 GiB)")
    ax1.set_xlim(0.0, max(lat_cos) * 1.15)
    ax1.grid(True, axis="x")
    for idx, v in enumerate(lat_cos):
        ax1.text(v + 0.012, idx, f"{v:.3f}", va="center", fontsize=8.8)

    ax2.barh(y, ssim, color=colors, alpha=0.9, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{n} (J={j:.2f})" for n, j in zip(names, jacc)], fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Far-Tail Pixel SSIM vs Full-KV (Higher = Better)")
    ax2.set_title("Pixel Fidelity & 50-Layer Alignment Jaccard (J)")
    ax2.set_xlim(0.0, max(ssim) * 1.18)
    ax2.grid(True, axis="x")
    for idx, v in enumerate(ssim):
        ax2.text(v + 0.005, idx, f"{v:.3f}", va="center", fontsize=8.8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vram-json", required=True)
    p.add_argument("--oom-jsonl", required=True)
    p.add_argument("--native-result", required=True)
    p.add_argument("--summary-json", required=True)
    p.add_argument("--assets-dir", required=True)
    args = p.parse_args()

    assets = Path(args.assets_dir)
    plot_vram_scaling(Path(args.vram_json), Path(args.oom_jsonl), assets / "fig1_vram_scaling.png")
    plot_sink_diagnostics(Path(args.native_result), assets / "fig2_sink_diagnostics.png")
    plot_ablation_bars(Path(args.summary_json), assets / "fig3_ablation_bars.png")
    print(f"Generated all figures in {assets}")


if __name__ == "__main__":
    main()
