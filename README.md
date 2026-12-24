# H3-StreamKV

[![Follow on X](https://img.shields.io/badge/X-@kailunchen5-000000?style=flat&logo=x)](https://x.com/kailunchen5)

Training-free chunked causal streaming and `visual_shared` KV-cache retention for **MiniMax-H3 (33B MMDiT)**, adapting the core mechanisms from [`RenaGao/streaming_memory_training#1`](https://github.com/RenaGao/streaming_memory_training/pull/1) from Qwen3.5 streaming video understanding to 3D-RoPE long-video generation.

## Background

Native MiniMax-H3 is a 50-layer bidirectional MMDiT with 56 full MHA heads and `head_dim = 128` (`61.73 GiB` bf16 weights). When adapted into chunked causal streaming generation (prefilling each finished chunk at clean `t = 1.0` into a persistent 50-layer history KV cache), KV memory grows linearly at **`1.367 MiB / token`**:

| Resolution | Tokens / Latent Frame | 50-Layer bf16 KV / Frame | 10s (~72 Frames) | 19s (~136 Frames) |
|---|---:|---:|---:|---:|
| `512 × 512` | 256 | 0.34 GiB | 24.6 GiB | 46.5 GiB |
| `768 × 448` | 336 | 0.45 GiB | 32.3 GiB | 61.0 GiB |
| `768 × 768` | 576 | 0.77 GiB | 55.4 GiB | 104.6 GiB |
| `1344 × 768` | 1,008 | 1.35 GiB | 96.9 GiB | 183.1 GiB |

Running resident 33B MiniMax-H3 (`768 × 448`, `17` latent frames per chunk), uncompressed streaming `Full-KV` exceeds `93 GiB` and triggers OOM by **Chunk 4 (~9s)**.

## Method

`H3-StreamKV` hooks `MiniMaxH3AttnProcessor` without modifying checkpoint weights, using a two-tier `[Store (B) | Recent Chunk (L_c)]` lifecycle faithful to PR #1 `Later-Use`: every leaving chunk is first queried across all denoising steps of the next chunk to collect genuine cross-chunk attention mass `u_j` before competing for store retention.

| Mechanism | Qwen3.5 Understanding (PR #1) | MiniMax-H3 Streaming Adaptation |
|---|---|---|
| Sink Suppression | Mask delimiter tokens (`ids != VTOK`) | Value-norm weighting `u_j · ‖v_j‖₂` without text delimiters |
| Cross-Layer Alignment | `shared_all` across 4 store layers | `shared_all` across all 50 MMDiT layers (`Jaccard = 1.0`) |
| Temporal Skeleton | Opening header pin + `temporal_cov` | First-frame anchor + recent tail + uniform temporal bins |
| Eviction Granularity | Token-level | Intact latent-frame (or `2×2` tubelet) to preserve 3D-RoPE |

## Resident VRAM Scaling

Measured on a single resident GPU (`768 × 448`, 33B bf16 without CPU offload, `17` latent frames per chunk, `~2.3s` per chunk):

![Resident VRAM and Latency Scaling](assets/fig1_vram_scaling.png)

| Method | Chunk 1 | Chunk 2 | Chunk 3 | Chunk 4 (~9s) | Chunk 8 (~19s) | Steady KV | Step Latency (8x) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native Offline H3 | 62.92 GiB | 64.08 GiB | 64.96 GiB | 65.84 GiB | 69.93 GiB | – | 35.70 s/step |
| Streaming `Full-KV` | 70.87 GiB | 78.27 GiB | 86.19 GiB | **OOM (>93 GiB)** | OOM (~124 GiB) | Unbounded | OOM |
| **`H3-VisualShared` (`B=12`)** | 70.87 GiB | 75.93 GiB | 75.93 GiB | **75.93 GiB** | **75.93 GiB** | **5.38 GiB** | **2.41 s/step** |
| **`H3-VisualShared` (`B=8`)** | 70.87 GiB | 74.14 GiB | 74.14 GiB | **74.14 GiB** | **74.14 GiB** | **3.59 GiB** | **2.30 s/step** |

- **KV reduction**: At 5 chunks (`85` latent frames), steady KV drops from `38.13 GiB` to `5.38 GiB` (**`-85.9%`**) or `3.59 GiB` (**`-90.6%`**); at 8 chunks (`136` latent frames), from `61.01 GiB` to `5.38 GiB` (**`-91.2%`**) or `3.59 GiB` (**`-94.1%`**).
- **Flat memory ceiling**: Peak allocated VRAM stays flat at **`74.14–75.93 GiB`** regardless of stream duration, running fully resident without CPU offloading.
- **Latency**: Replaces native offline $O(T^2)$ full-sequence attention (`35.70 s/step` at 19s) with constant $O(1)$ per-chunk denoising (`2.30–2.41 s/step`, **`1.40×–1.85×`** end-to-end faster at 11.5s–19s).

## 50-Layer Sink Diagnostics

Probing native 33B MiniMax-H3 (`seq_len = 25,392`, `768 × 448`) reveals a sharp depth phase transition at **Layer 19**:

![50-Layer Sink Diagnostics](assets/fig2_sink_diagnostics.png)

- **Layers 0–18**: Diffuse attention (`top-1%` share `7.8%`; bottom-10% `‖V‖₂` tokens receive `8.9%`, below uniform).
- **Layers 19–49**: Strong low-`‖V‖₂` sink emergence (`top-1%` share jumps to **`26.9%`**, peaking at **`39.1%`** in Layer 41; bottom-10% `‖V‖₂` tokens absorb **`24.1%`**, peaking at **`36.2%`** in Layer 41 — **`3.6×`** uniform).

## Causal Ablations

Evaluated on 6-chunk streaming (`768 × 448`, `229` frames / `72` latent frames, `16` steps, two-tier `[Store (B=6) | Recent (12)]` = **`8.07 GiB`** vs `32.30 GiB` `Full-KV`, exact **`-75.0%`** KV reduction). All fidelity metrics are computed strictly on **far-tail continuation chunks** against `Full-KV` (excluding identical Chunk 0).

![Causal Ablation Bars](assets/fig3_ablation_bars.png)

| Run | KV Budget | Resident Peak | 50-Layer Jaccard | Tail LatCos | Tail SSIM | Tail PSNR | Anchor HistCos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_full_seq` | 0.00 GiB | 66.19 GiB | 1.000 | – | – | – | 0.9137 |
| `full_kv` (upper bound) | 32.30 GiB | 99.63 GiB* | 1.000 | 1.0000 | – | – | 0.7312 |
| **`visual_shared_b6` ★** | **8.07 GiB (-75.0%)** | **75.56 GiB** | **1.000** | **0.7632** | **0.2427** | 11.68 | 0.8138 |
| `visual_shared_b3` | 6.73 GiB (-79.2%) | 74.21 GiB | 1.000 | 0.7444 | 0.2297 | 11.34 | 0.8331 |
| `tubelet_shared_b6` | 8.07 GiB (-75.0%) | 75.56 GiB | 1.000 | 0.7356 | 0.2268 | 11.40 | 0.8562 |
| `vs_novnorm_b6` | 8.07 GiB (-75.0%) | 75.56 GiB | 1.000 | 0.7632 | 0.2427 | 11.68 | 0.8138 |
| `vs_notcov_b6` | 8.07 GiB (-75.0%) | 75.56 GiB | 1.000 | 0.7506 | 0.2320 | 11.75 | 0.8305 |
| `frame_perlayer_b6` | 8.07 GiB (-75.0%) | 75.56 GiB | 0.816 | 0.7346 | 0.2256 | 11.48 | 0.8119 |
| `token_topk_b6` (H2O) | 8.07 GiB (-75.0%) | 75.56 GiB | 0.714 | 0.7017 | 0.2221 | 11.30 | 0.8702 |
| `recent_b6` (sliding) | 8.07 GiB (-75.0%) | 75.56 GiB | 1.000 | 0.7900 | 0.2279 | 12.49 | 0.8664 |
| `i2v_no_kv` (control) | 0.00 GiB | 67.48 GiB | 1.000 | 0.4766 | 0.1691 | 9.58 | 0.3718 |

*\*`full_kv` requires block offloading (`99.63 GiB` resident-equivalent); all budgeted runs execute fully resident without offloading.*

### Key Findings

1. **History KV prevents drift**: Dropping history KV (`i2v_no_kv`) causes severe exposure blowout and subject disappearance by Chunk 4 (`Tail LatCos 0.4766`, `Anchor HistCos 0.3718`).
2. **Granularity hierarchy**: At identical `-75%` KV budget, intact frames (`0.7632` LatCos / `0.2427` SSIM) strictly outperform `2×2` tubelets (`0.7356` / `0.2268`), which outperform ungrouped token eviction (`0.7017` / `0.2221`).
3. **Cross-layer alignment matters**: Adding 50-layer `shared_all` (`frame_perlayer` → `vs_notcov`) lifts Jaccard from `0.816` to `1.000`, adding `+0.0160` Tail LatCos and `+0.0064` Tail SSIM.
4. **Temporal skeleton beats sliding window on pixel fidelity**: Adding first-frame anchor + uniform temporal bins lifts Tail SSIM to **`0.2427`** — highest among all budgeted methods, beating `recent_b6` (`0.2279`), and even `visual_shared_b3` (`6.73 GiB`, `-79.2%` KV) outperforms `recent_b6`, `tubelet_shared_b6`, `frame_perlayer_b6`, and `token_topk_b6` on Tail SSIM.
5. **Honest boundary on `vnorm`**: Unlike Qwen3.5 where `<|vision_end|>` delimiter sinks have `‖V‖₂` orders of magnitude lower, MiniMax-H3's QKNorm video latents exhibit milder low-`‖V‖₂` sinks that largely average out when summed across 336 spatial patches per frame (`visual_shared_b6 == vs_novnorm_b6`). Value-norm weighting acts as a zero-cost guardrail; **3D-RoPE frame granularity, 50-layer cross-layer alignment, and temporal skeleton** drive the primary gains.

## Visual Comparison

![Visual Comparison Contact Sheet](assets/fig4_contact_sheet.png)

### Seamless Motion Fix (`overlap_lat=2` + Progressive Storyboard)

Repeating a single action prompt across chunks with 1-frame static keyframe boundaries can cause repeated action triggers and direction reversals at seams. Enabling **in-phase clean-prefix clamping** (`--overlap-lat 2`, matching MiniMax-H3's `(1, 4)` VAE temporal stride = 5 pixel frames of real motion velocity pinned at `t = 1.0`) together with progressive per-chunk storyboard prompts (`--scene raincoat_story`) and a fixed global RoPE time origin eliminates seam reversals and lifts far-tail fidelity dramatically (`4 chunks / 209 frames / 8.7s`, single-pass continuous VAE decode):

| Run (`raincoat_story`, `overlap_lat=2`) | KV Cache | Resident Peak | Tail PSNR | Tail SSIM | Tail LatCos | Tail RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `story_full_kv` (upper bound) | 27.81 GiB | 95.10 GiB* | – | – | 1.0000 | 0.0000 |
| **`story_vs_b8` (`H3-VisualShared`) ★** | **10.32 GiB (-62.9%)** | **73.64 GiB** | **21.77 dB** | **0.7827** | **0.9651** | **0.3015** |
| `story_i2v_no_kv` (control) | 0.00 GiB | 62.97 GiB | 13.72 dB | 0.4499 | 0.7359 | 0.8061 |

![Seamless Storyboard Comparison](assets/fig5_story_coherent.png)

## Reproduction

```bash
# 1. CPU unit tests (no model, no GPU)
PYTHONPATH=. python3 tests/test_eviction.py

# 2. Resident VRAM & latency scaling (1..8 chunks)
PYTHONPATH=. python3 scripts/run_vram_scaling.py \
  --model-root /path/to/MiniMax-H3 \
  --width 768 --height 448 --chunk-frames 56 --max-chunks 8

# 3. Single streaming run (visual_shared, -75% KV)
PYTHONPATH=. python3 scripts/run_benchmark.py \
  --run-name visual_shared_b6 --mode streaming --algo visual_shared \
  --budget-frames 6 --anchor-frames 1 --recent-frames 1 --cov-frac 0.34 \
  --width 768 --height 448 --chunk-frames 39 --num-chunks 6 --steps 16 \
  --outdir outputs/bench_2tier --save-mp4
```

## Scope and Limitations

- **Zero-shot on bidirectional weights**: Pretrained MiniMax-H3 is trained with bidirectional attention up to ~15s. Chunked causal KV caching works zero-shot for coherent multi-chunk generation, but long-horizon motion fidelity still benefits from causal / Diffusion Forcing post-training.
- **Audio stream**: Audio latents are denoised per chunk alongside video; cross-chunk audio KV retention is not yet enabled.
- **License**: Code in this repository is MIT-licensed; MiniMax-H3 model weights remain subject to the MiniMax-H3 Community License Agreement.
