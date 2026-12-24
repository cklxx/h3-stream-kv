"""Quality, identity consistency, temporal stability, and contact-sheet utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def _to_float_tensor(frames: Sequence[Image.Image]) -> torch.Tensor:
    """Convert PIL frames to ``(T, 3, H, W)`` float32 tensor in ``[0, 1]``."""
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in frames]
    return torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).contiguous()


def psnr_between(
    frames_a: Sequence[Image.Image], frames_b: Sequence[Image.Image], start_idx: int = 0
) -> float:
    """Mean frame-level PSNR (dB) on frames ``[start_idx : min(len_a, len_b)]``."""
    n = min(len(frames_a), len(frames_b))
    if start_idx >= n:
        return 0.0
    a = _to_float_tensor(frames_a[start_idx:n])
    b = _to_float_tensor(frames_b[start_idx:n])
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return float((10.0 * torch.log10(1.0 / mse)).mean().item())


def ssim_between(
    frames_a: Sequence[Image.Image], frames_b: Sequence[Image.Image], start_idx: int = 0
) -> float:
    """Fast mean RGB SSIM on frames ``[start_idx : min(len_a, len_b)]``."""
    n = min(len(frames_a), len(frames_b))
    if start_idx >= n:
        return 0.0
    a = _to_float_tensor(frames_a[start_idx:n])
    b = _to_float_tensor(frames_b[start_idx:n])
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a = F.avg_pool2d(a, kernel_size=11, stride=1, padding=5)
    mu_b = F.avg_pool2d(b, kernel_size=11, stride=1, padding=5)
    sig_a = F.avg_pool2d(a * a, 11, 1, 5) - mu_a * mu_a
    sig_b = F.avg_pool2d(b * b, 11, 1, 5) - mu_b * mu_b
    sig_ab = F.avg_pool2d(a * b, 11, 1, 5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    ).clamp_min(1e-8)
    return float(ssim_map.mean().item())


def latent_cosine_and_l2(
    lat_a: torch.Tensor, lat_b: torch.Tensor, start_lat: int = 0
) -> dict[str, float]:
    """Compare clean video latents ``(1, C, F, H, W)`` directly in MiniMax-H3 latent space."""
    f = min(lat_a.shape[2], lat_b.shape[2])
    a = lat_a[:, :, :f].float()
    b = lat_b[:, :, :f].float()
    a_f = a.permute(2, 0, 1, 3, 4).reshape(f, -1)
    b_f = b.permute(2, 0, 1, 3, 4).reshape(f, -1)
    cos = F.cosine_similarity(a_f, b_f, dim=-1)
    # Continuation slice (chunks >= 1, excluding identical chunk 0)
    s = min(start_lat, f - 1)
    cont_cos = float(cos[s:].mean().item())
    cont_rmse = float(((a[:, :, s:] - b[:, :, s:]) ** 2).mean().sqrt().item())
    # Far-tail slice (last 40% of video, where long-range memory is tested hardest)
    tail_s = max(s, (3 * f) // 5)
    tail_cos = float(cos[tail_s:].mean().item())
    tail_rmse = float(((a[:, :, tail_s:] - b[:, :, tail_s:]) ** 2).mean().sqrt().item())
    return {
        "latent_cos_cont": cont_cos,
        "latent_cos_tail": tail_cos,
        "latent_rmse_cont": cont_rmse,
        "latent_rmse_tail": tail_rmse,
    }


def anchor_latent_retention(lat: torch.Tensor) -> dict[str, float]:
    """Cosine similarity between Chunk-0 anchor latent frame and tail chunks (self-consistency)."""
    f = int(lat.shape[2])
    flat = lat[0].float().permute(1, 0, 2, 3).reshape(f, -1)
    anchor = flat[0:1]
    cos = F.cosine_similarity(flat, anchor.expand_as(flat), dim=-1)
    tail_s = (3 * f) // 5
    return {
        "anchor_lat_cos_tail": float(cos[tail_s:].mean().item()),
        "anchor_lat_cos_last": float(cos[-1].item()),
    }


def color_histogram_drift(frames: Sequence[Image.Image], bins: int = 32) -> dict[str, float]:
    """Measure global appearance/palette drift from Chunk-0 anchor to the final quarter."""
    t = len(frames)
    if t < 4:
        return {"anchor_hist_cos_tail": 1.0, "temporal_l1_flicker": 0.0}
    x = _to_float_tensor(frames)  # (T, 3, H, W)

    def _hist(img_3hw: torch.Tensor) -> torch.Tensor:
        hs = [torch.histc(img_3hw[c], bins=bins, min=0.0, max=1.0) for c in range(3)]
        v = torch.cat(hs, dim=0)
        return v / v.norm().clamp_min(1e-8)

    anchor_h = _hist(x[0])
    tail_start = (3 * t) // 4
    tail_cos = [float(torch.dot(anchor_h, _hist(x[i])).item()) for i in range(tail_start, t)]
    # Temporal smoothness (mean absolute frame-to-frame difference)
    diffs = (x[1:] - x[:-1]).abs().mean(dim=(1, 2, 3))
    # Sharpness proxy (mean Laplacian energy)
    gray = x.mean(dim=1, keepdim=True)
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_k, padding=1).abs().mean().item()
    return {
        "anchor_hist_cos_tail": float(np.mean(tail_cos)),
        "temporal_l1_diff": float(diffs.mean().item()),
        "temporal_diff_std": float(diffs.std().item()),
        "sharpness_lap": float(lap),
    }


def save_comparison_contact_sheet(
    rows: list[tuple[str, Sequence[Image.Image]]],
    out_path: str | Path,
    num_cols: int = 6,
    thumb_w: int = 256,
) -> Path:
    """Render a clean white-background multi-row contact sheet comparing methods across time."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows must be non-empty")
    sample_im = rows[0][1][0]
    thumb_h = max(64, int(round(thumb_w * sample_im.height / sample_im.width)))
    label_w = 210
    pad = 8
    header_h = 34

    total_w = label_w + num_cols * (thumb_w + pad) + pad
    total_h = header_h + len(rows) * (thumb_h + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Column time headers
    ref_len = max(len(fr) for _, fr in rows)
    for c in range(num_cols):
        frac = c / max(1, num_cols - 1)
        f_idx = int(round(frac * (ref_len - 1)))
        t_sec = f_idx / 24.0
        x0 = label_w + c * (thumb_w + pad) + 4
        draw.text((x0, 10), f"t={t_sec:.1f}s (f{f_idx})", fill=(30, 30, 30))

    for r_idx, (label, frames) in enumerate(rows):
        y0 = header_h + r_idx * (thumb_h + pad)
        draw.text((12, y0 + thumb_h // 2 - 8), label, fill=(20, 20, 20))
        n_f = len(frames)
        for c in range(num_cols):
            frac = c / max(1, num_cols - 1)
            f_idx = min(n_f - 1, int(round(frac * (n_f - 1))))
            x0 = label_w + c * (thumb_w + pad)
            im = frames[f_idx].convert("RGB").resize((thumb_w, thumb_h), Image.BICUBIC)
            canvas.paste(im, (x0, y0))

    canvas.save(out_path)
    return out_path
