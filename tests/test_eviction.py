"""CPU unit tests for H3-StreamKV eviction algorithms and 50-layer KV cache compaction."""
from __future__ import annotations

import torch

from h3_stream_kv.cache import H3HistoryKVCache
from h3_stream_kv.eviction import (
    ALGOS,
    EvictionConfig,
    compute_vnorm_weighted_scores,
    select_history_indices,
)
from h3_stream_kv.pipeline import is_scene_cut_chunk


def test_vnorm_suppresses_parasitic_sinks() -> None:
    """High-attention, near-zero-V-norm sink tokens must be down-weighted below real tokens."""
    L, F, R = 4, 8, 4
    N = F * R
    attn = torch.ones(L, N)
    vnorm = torch.ones(L, N)
    # Frame 2 is a parasitic sink: 100x attention mass, 0.001x V-norm -> product 0.1 < 1.0
    attn[:, 2 * R : 3 * R] = 100.0
    vnorm[:, 2 * R : 3 * R] = 0.001
    # Frame 5 is a genuinely informative keyframe: 5x attention, 2x V-norm -> product 10.0
    attn[:, 5 * R : 6 * R] = 5.0
    vnorm[:, 5 * R : 6 * R] = 2.0

    raw = compute_vnorm_weighted_scores(attn, vnorm, vnorm_pow=0.0)
    suppressed = compute_vnorm_weighted_scores(attn, vnorm, vnorm_pow=1.0)
    assert raw[0, 2 * R] > raw[0, 5 * R]
    assert suppressed[0, 5 * R] > suppressed[0, 2 * R]

    # visual_shared should evict the sink frame 2 and retain informative frame 5
    cfg = EvictionConfig(algo="visual_shared", budget_frames=4, anchor_frames=1, recent_frames=1, cov_frac=0.0)
    dec = select_history_indices(attn, vnorm, list(range(F)), grid_h=2, grid_w=2, config=cfg)
    assert dec.kept_frame_ids is not None
    assert 0 in dec.kept_frame_ids, "Anchor frame 0 must be pinned"
    assert F - 1 in dec.kept_frame_ids, "Recent tail frame must be pinned"
    assert 5 in dec.kept_frame_ids, "Informative frame 5 must be kept"
    assert 2 not in dec.kept_frame_ids, "Parasitic low-V-norm sink frame 2 must be evicted"


def test_cross_layer_alignment_and_3d_rope_integrity() -> None:
    """visual_shared guarantees Jaccard=1.0 across all 50 layers and intact frame grids."""
    torch.manual_seed(0)
    L, F, H, W = 50, 20, 4, 4
    R = H * W
    N = F * R
    attn = torch.rand(L, N)
    vnorm = torch.rand(L, N) + 0.1
    fids = list(range(F))

    # 1. visual_shared -> exact cross-layer alignment + intact frames
    cfg_vs = EvictionConfig(algo="visual_shared", budget_frames=8, anchor_frames=1, recent_frames=2, cov_frac=0.25)
    dec_vs = select_history_indices(attn, vnorm, fids, grid_h=H, grid_w=W, config=cfg_vs)
    assert dec_vs.cross_layer_jaccard == 1.0
    assert dec_vs.keep_token_indices.shape == (L, 8 * R)
    # Every layer has bitwise identical kept indices
    for l in range(1, L):
        assert torch.equal(dec_vs.keep_token_indices[0], dec_vs.keep_token_indices[l])
    # Kept tokens form exact contiguous multiples of R (intact 3D-RoPE frames)
    idx0 = dec_vs.keep_token_indices[0].view(8, R)
    assert torch.all(idx0[:, 0] % R == 0)
    assert torch.all(idx0[:, -1] - idx0[:, 0] == R - 1)

    # 2. token_topk -> breaks both cross-layer alignment and intact frames
    cfg_tok = EvictionConfig(algo="token_topk", budget_frames=8)
    dec_tok = select_history_indices(attn, vnorm, fids, grid_h=H, grid_w=W, config=cfg_tok)
    assert dec_tok.cross_layer_jaccard < 0.5
    assert dec_tok.keep_token_indices.shape == (L, 8 * R)

    # 3. frame_perlayer -> intact frames per layer, but low cross-layer Jaccard
    cfg_fpl = EvictionConfig(algo="frame_perlayer", budget_frames=8)
    dec_fpl = select_history_indices(attn, vnorm, fids, grid_h=H, grid_w=W, config=cfg_fpl)
    assert dec_fpl.cross_layer_jaccard < 0.5
    assert dec_fpl.keep_token_indices.shape == (L, 8 * R)


def test_temporal_skeleton_prevents_myopia() -> None:
    """Even when all attention concentrates on recent chunks, temporal_cov preserves
    frames spread across the entire timeline."""
    L, F, R = 4, 40, 4
    N = F * R
    attn = torch.zeros(L, N)
    # Only the last 10 frames receive high attention (local myopia)
    attn[:, 30 * R :] = 100.0
    # Earlier frames have tiny uniform noise
    attn[:, : 30 * R] = torch.linspace(0.01, 0.05, 30 * R).unsqueeze(0)
    vnorm = torch.ones(L, N)

    cfg = EvictionConfig(algo="visual_shared", budget_frames=12, anchor_frames=1, recent_frames=2, cov_frac=0.5)
    dec = select_history_indices(attn, vnorm, list(range(F)), grid_h=2, grid_w=2, config=cfg)
    assert dec.kept_frame_ids is not None
    assert 0 in dec.kept_frame_ids
    # Must contain frames from early-middle [1..15] and mid [15..29], not just [30..39]
    early_mid = [f for f in dec.kept_frame_ids if 1 <= f <= 15]
    mid = [f for f in dec.kept_frame_ids if 16 <= f <= 29]
    assert len(early_mid) >= 1, f"Expected early-mid skeleton coverage, got {dec.kept_frame_ids}"
    assert len(mid) >= 1, f"Expected mid skeleton coverage, got {dec.kept_frame_ids}"


def test_exact_budget_and_physical_compaction_all_algos() -> None:
    """Verify every algorithm compacts physical KV cache bytes to exact budget."""
    L, H_heads, D = 6, 4, 16
    grid_h, grid_w = 4, 4
    R = grid_h * grid_w
    budget_frames = 5

    for algo in ALGOS:
        cfg = EvictionConfig(algo=algo, budget_frames=budget_frames, anchor_frames=1, recent_frames=1, cov_frac=0.25)
        cache = H3HistoryKVCache(
            num_layers=L,
            num_heads=H_heads,
            head_dim=D,
            grid_h=grid_h,
            grid_w=grid_w,
            config=cfg,
            store_device="cpu",
            dtype=torch.bfloat16,
        )
        # Stream 3 chunks of 4 frames each = 12 frames total
        for chunk_idx in range(3):
            fids = list(range(chunk_idx * 4, (chunk_idx + 1) * 4))
            for l in range(L):
                k = torch.randn(1, 4 * R, H_heads, D, dtype=torch.bfloat16)
                v = torch.randn(1, 4 * R, H_heads, D, dtype=torch.bfloat16)
                cache.append_layer_kv(l, k, v, new_frame_ids=fids if l == 0 else None)
                cache.add_layer_scores(l, torch.rand(cache.seq_len))
            cache.evict_if_needed()

        if algo == "full_kv":
            assert cache.seq_len == 12 * R
        else:
            assert cache.seq_len == budget_frames * R, f"{algo}: got {cache.seq_len} != {budget_frames * R}"
            expected_bytes = budget_frames * R * cache.bytes_per_token()
            assert cache.total_bytes() == expected_bytes, f"{algo}: physical bytes mismatch"


def test_scene_cut_chunk_detection() -> None:
    """Verify explicit cut_chunks and automatic prompt-change scene-cut detection."""
    p_a = (torch.ones(1, 4, 8), torch.zeros(4, dtype=torch.long))
    p_a_copy = (torch.ones(1, 4, 8), torch.zeros(4, dtype=torch.long))
    p_b = (torch.zeros(1, 6, 8), torch.ones(6, dtype=torch.long))

    # Default off: never triggers
    assert not is_scene_cut_chunk(0, cut_chunks={0, 3})
    assert not is_scene_cut_chunk(3, None, False, p_a, p_b)

    # Explicit cut_chunks
    assert not is_scene_cut_chunk(1, cut_chunks={3, 4}, prev_prompt=p_a, curr_prompt=p_b)
    assert is_scene_cut_chunk(3, cut_chunks={3, 4}, prev_prompt=p_a, curr_prompt=p_a)
    assert is_scene_cut_chunk(4, cut_chunks=[3, 4], prev_prompt=p_a, curr_prompt=p_b)

    # Automatic prompt-change detection
    assert not is_scene_cut_chunk(2, None, True, p_a, p_a)
    assert not is_scene_cut_chunk(2, None, True, p_a, p_a_copy)
    assert is_scene_cut_chunk(3, None, True, p_a, p_b)


if __name__ == "__main__":
    test_vnorm_suppresses_parasitic_sinks()
    test_cross_layer_alignment_and_3d_rope_integrity()
    test_temporal_skeleton_prevents_myopia()
    test_exact_budget_and_physical_compaction_all_algos()
    test_scene_cut_chunk_detection()
    print("ALL H3-StreamKV CPU UNIT TESTS PASSED!")
