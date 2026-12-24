"""KV-cache eviction algorithms for MiniMax-H3 chunked streaming generation.

Implements the baseline strategies and the four PR #1 -> DiT adaptations:
  - ``full_kv``: Keep all historical latent frames (uncompressed upper bound).
  - ``recent``: Sliding window keeping only the newest ``budget_frames`` frames.
  - ``token_topk``: Unadapted per-layer token-level top-K by raw attention ``u_j``
    (classic H2O-style token eviction; breaks 3D-RoPE grids and misaligns layers).
  - ``frame_perlayer``: Frame-level aggregation, but independent per-layer ranking
    (isolates the effect of cross-layer ``shared_all`` alignment).
  - ``visual_shared_novnorm``: Cross-layer ``shared_all`` + frame-level +
    anchor/temporal skeleton, with ``vnorm_pow=0.0`` (ablation of sink suppression).
  - ``visual_shared_notcov``: Cross-layer ``shared_all`` + frame-level +
    ``vnorm_pow=1.0``, with ``cov_frac=0.0`` and no anchor pin (ablation of skeleton).
  - ``visual_shared``: Full PR #1 adaptation for MiniMax-H3:
      (1) Value-norm sink suppression: ``s_{l,h,j} = u_{l,h,j} * ||v_{l,h,j}||_2^p``
      (2) Cross-layer shared ranking across all active DiT layers (``shared_all``)
      (3) First-frame anchor + recent tail + uniform temporal skeleton (``temporal_cov``)
      (4) Intact frame-level eviction granularity preserving 3D-RoPE ``(h, w)`` grids.
  - ``tubelet_shared``: Same as ``visual_shared``, but aggregates and evicts at
      ``(tubelet_h, tubelet_w)`` spatiotemporal tubelet granularity instead of full frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import torch


ALGOS = (
    "full_kv",
    "recent",
    "token_topk",
    "frame_perlayer",
    "visual_shared_novnorm",
    "visual_shared_notcov",
    "visual_shared",
    "tubelet_shared",
)

SINK_BOOST_MULT = 4.0


@dataclass
class EvictionConfig:
    """Configuration for history KV eviction."""

    algo: str = "visual_shared"
    budget_frames: int = 12
    anchor_frames: int = 1
    recent_frames: int = 3
    cov_frac: float = 0.25
    vnorm_pow: float = 1.0
    shared_all: bool = True
    granularity: str = "frame"  # "frame" | "tubelet" | "token"
    tubelet_hw: tuple[int, int] = (2, 2)
    score_layers: tuple[int, ...] | None = None  # None = all layers

    def __post_init__(self) -> None:
        if self.algo not in ALGOS:
            raise ValueError(f"Unknown algo {self.algo!r}; expected one of {ALGOS}")
        if self.budget_frames < 0:
            raise ValueError(f"budget_frames must be >= 0, got {self.budget_frames}")
        if self.vnorm_pow < 0.0:
            raise ValueError(f"vnorm_pow must be >= 0, got {self.vnorm_pow}")
        if not (0.0 <= self.cov_frac <= 1.0):
            raise ValueError(f"cov_frac must be in [0, 1], got {self.cov_frac}")

        # Canonical presets so CLI callers only need to specify algo + budget_frames
        if self.algo == "token_topk":
            self.granularity = "token"
            self.shared_all = False
            self.vnorm_pow = 0.0
            self.anchor_frames = 0
            self.recent_frames = 0
            self.cov_frac = 0.0
        elif self.algo == "frame_perlayer":
            self.granularity = "frame"
            self.shared_all = False
            self.vnorm_pow = 0.0
            self.anchor_frames = 0
            self.recent_frames = 0
            self.cov_frac = 0.0
        elif self.algo == "visual_shared_novnorm":
            self.granularity = "frame"
            self.shared_all = True
            self.vnorm_pow = 0.0
        elif self.algo == "visual_shared_notcov":
            self.granularity = "frame"
            self.shared_all = True
            self.anchor_frames = 0
            self.recent_frames = 0
            self.cov_frac = 0.0
        elif self.algo == "visual_shared":
            self.granularity = "frame"
            self.shared_all = True
        elif self.algo == "tubelet_shared":
            self.granularity = "tubelet"
            self.shared_all = True


@dataclass
class EvictionDecision:
    """Result of an eviction step.

    ``keep_token_indices`` has shape ``(L, K)`` giving sorted indices into the current
    history token buffer for each layer.
    """

    keep_token_indices: torch.Tensor  # (L, K) long, sorted ascending per layer
    kept_frame_ids: list[int] | None  # global frame IDs if shared frame-level, else None
    per_layer_kept_frame_ids: list[list[int]] | None = None
    cross_layer_jaccard: float = 1.0
    stats: dict[str, float] = field(default_factory=dict)


def compute_vnorm_weighted_scores(
    attn_scores: torch.Tensor,
    v_norms: torch.Tensor | None,
    vnorm_pow: float = 1.0,
) -> torch.Tensor:
    """Apply value-norm sink suppression: ``s = u * ||V||_2^p``.

    Args:
        attn_scores: ``(L, N)`` non-negative accumulated attention mass per layer and token
            (already summed/averaged over attention heads).
        v_norms: ``(L, N)`` mean per-head L2 norm of cached Value vectors, or ``None``.
        vnorm_pow: exponent ``p >= 0``. ``0.0`` returns ``attn_scores`` unchanged.
    """
    scores = attn_scores.float().clamp_min(0.0)
    if vnorm_pow <= 0.0 or v_norms is None:
        return scores
    vn = v_norms.float().clamp_min(1e-4)
    if vnorm_pow == 1.0:
        return scores * vn
    return scores * vn.pow(vnorm_pow)


def _select_units_with_skeleton(
    scores_1d: torch.Tensor,
    timestamps_1d: torch.Tensor,
    budget: int,
    anchor_count: int = 1,
    recent_count: int = 3,
    cov_frac: float = 0.25,
) -> torch.Tensor:
    """Select ``budget`` unit indices combining anchor + recent tail + uniform temporal
    skeleton + global top-score fill (faithful adaptation of PR #1 ``select_temporal``).

    Returns sorted ascending 1-D ``torch.long`` tensor of selected indices.
    """
    n = int(scores_1d.shape[0])
    device = scores_1d.device
    if budget <= 0 or n == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if budget >= n:
        return torch.arange(n, dtype=torch.long, device=device)

    selected = torch.zeros(n, dtype=torch.bool, device=device)

    # Sort order by global timestamp so anchor = earliest, recent = latest
    order = torch.argsort(timestamps_1d, stable=True)

    # 1. Pin anchor units (e.g., Chunk 0 frame 0)
    n_anchor = min(max(0, anchor_count), budget, n)
    if n_anchor > 0:
        selected[order[:n_anchor]] = True

    # 2. Pin recent tail units (for smooth local motion continuity)
    rem_budget = budget - int(selected.sum().item())
    n_recent = min(max(0, recent_count), rem_budget)
    if n_recent > 0:
        tail_candidates = order[~selected[order]]
        if tail_candidates.numel() > 0:
            take = min(n_recent, int(tail_candidates.numel()))
            selected[tail_candidates[-take:]] = True

    # 3. Uniform temporal coverage skeleton over the remaining middle span
    rem_budget = budget - int(selected.sum().item())
    if rem_budget <= 0:
        return torch.nonzero(selected, as_tuple=False).squeeze(-1).sort().values

    avail_mask = ~selected
    avail_idx = torch.nonzero(avail_mask, as_tuple=False).squeeze(-1)
    if avail_idx.numel() <= rem_budget:
        selected[avail_idx] = True
        return torch.nonzero(selected, as_tuple=False).squeeze(-1).sort().values

    c_cov = int(round(cov_frac * rem_budget))
    if c_cov > 0 and avail_idx.numel() > 0:
        t_avail = timestamps_1d[avail_idx].float()
        t_min = t_avail.min()
        t_span = (t_avail.max() - t_min).clamp_min(1e-6)
        bin_id = (((t_avail - t_min) / t_span) * float(c_cov)).long().clamp(0, c_cov - 1)
        s_avail = scores_1d[avail_idx].float()
        for b in range(c_cov):
            in_bin = torch.nonzero(bin_id == b, as_tuple=False).squeeze(-1)
            if in_bin.numel() == 0:
                continue
            best_local = in_bin[torch.argmax(s_avail[in_bin])]
            selected[avail_idx[best_local]] = True

    # 4. Fill remaining slots with global top-score units among unselected
    rem_budget = budget - int(selected.sum().item())
    if rem_budget > 0:
        avail_idx = torch.nonzero(~selected, as_tuple=False).squeeze(-1)
        if avail_idx.numel() > 0:
            k = min(rem_budget, int(avail_idx.numel()))
            topk_local = torch.topk(scores_1d[avail_idx].float(), k=k, largest=True).indices
            selected[avail_idx[topk_local]] = True

    return torch.nonzero(selected, as_tuple=False).squeeze(-1).sort().values


def _mean_pairwise_jaccard(indices_2d: torch.Tensor, total_n: int) -> float:
    """Measure cross-layer retention agreement across ``L`` layers (in [0, 1])."""
    L = int(indices_2d.shape[0])
    if L <= 1 or total_n == 0:
        return 1.0
    # Compare every layer against layer 0 (exact O(L*N) proxy; exact 1.0 when shared_all)
    masks = torch.zeros(L, total_n, dtype=torch.bool, device=indices_2d.device)
    masks.scatter_(1, indices_2d, True)
    # Sample up to 16 evenly spaced layers to compute mean all-pairs Jaccard quickly
    step = max(1, L // 16)
    sub = masks[::step].float()
    inter = sub @ sub.T
    sums = sub.sum(dim=-1, keepdim=True)
    union = sums + sums.T - inter
    valid = union > 0
    jacc = torch.where(valid, inter / union.clamp_min(1.0), torch.ones_like(inter))
    n_sub = sub.shape[0]
    if n_sub <= 1:
        return 1.0
    off_diag = (jacc.sum() - jacc.diagonal().sum()) / (n_sub * (n_sub - 1))
    return float(off_diag.item())


def _build_tubelet_groups(
    num_frames: int,
    grid_h: int,
    grid_w: int,
    tubelet_hw: tuple[int, int],
) -> tuple[torch.Tensor, int, int]:
    """Map every token ``0 .. num_frames*grid_h*grid_w - 1`` to a tubelet group ID.

    Each frame is partitioned into ``ceil(grid_h / th) * ceil(grid_w / tw)`` spatial
    patches; tokens within the same ``(frame, th_bin, tw_bin)`` share one group ID.
    """
    th, tw = tubelet_hw
    nh = math.ceil(grid_h / th)
    nw = math.ceil(grid_w / tw)
    groups_per_frame = nh * nw

    hh = torch.arange(grid_h).unsqueeze(1).expand(grid_h, grid_w) // th
    ww = torch.arange(grid_w).unsqueeze(0).expand(grid_h, grid_w) // tw
    spatial_gid = (hh * nw + ww).reshape(-1)  # (R,)
    frame_offsets = torch.arange(num_frames).unsqueeze(1) * groups_per_frame
    gid = (frame_offsets + spatial_gid.unsqueeze(0)).reshape(-1)  # (num_frames * R,)
    return gid, num_frames * groups_per_frame, groups_per_frame


def select_history_indices(
    attn_scores: torch.Tensor,
    v_norms: torch.Tensor | None,
    frame_ids: Sequence[int],
    grid_h: int,
    grid_w: int,
    config: EvictionConfig,
    per_layer_frame_ids: Sequence[Sequence[int]] | None = None,
    token_frame_ids: torch.Tensor | None = None,
    token_tubelet_ids: torch.Tensor | None = None,
) -> EvictionDecision:
    """Choose which historical KV tokens to retain across all ``L`` layers.

    Args:
        attn_scores: ``(L, N)`` accumulated query-to-history attention mass.
        v_norms: ``(L, N)`` mean per-head ``||V||_2`` of cached values, or ``None``.
        frame_ids: length-``F`` sequence of global latent frame IDs currently in cache
            (for shared frame-level caches where ``N == F * grid_h * grid_w``).
        grid_h: patchified latent height (``H_lat // patch_h``).
        grid_w: patchified latent width (``W_lat // patch_w``).
        config: ``EvictionConfig`` specifying algorithm & budget.
        per_layer_frame_ids: optional length-``L`` list of per-layer frame ID sequences
            (used by unaligned ``frame_perlayer`` across multiple eviction rounds).
        token_frame_ids: optional ``(N,)`` tensor of global frame ID per token (for multi-round
            ``tubelet_shared``).
        token_tubelet_ids: optional ``(N,)`` tensor of global unique tubelet ID per token.

    Returns:
        ``EvictionDecision`` with sorted ``keep_token_indices`` of shape ``(L, K)``.
    """
    L, N = attn_scores.shape
    device = attn_scores.device
    tokens_per_frame = grid_h * grid_w
    budget_tokens = int(config.budget_frames) * tokens_per_frame

    # 1. Full uncompressed KV or already within budget
    if config.algo == "full_kv" or N <= budget_tokens:
        keep = torch.arange(N, dtype=torch.long, device=device).unsqueeze(0).expand(L, -1).contiguous()
        return EvictionDecision(
            keep_token_indices=keep,
            kept_frame_ids=list(frame_ids) if N == len(frame_ids) * tokens_per_frame else None,
            per_layer_kept_frame_ids=[list(x) for x in per_layer_frame_ids] if per_layer_frame_ids is not None else None,
            cross_layer_jaccard=1.0,
            stats={"kept_tokens": float(N), "evicted_tokens": 0.0},
        )

    # 2. Recent sliding window (newest budget_frames frames)
    if config.algo == "recent":
        start = max(0, N - budget_tokens)
        keep = torch.arange(start, N, dtype=torch.long, device=device).unsqueeze(0).expand(L, -1).contiguous()
        kept_fids = list(frame_ids[-config.budget_frames :]) if N == len(frame_ids) * tokens_per_frame else None
        return EvictionDecision(
            keep_token_indices=keep,
            kept_frame_ids=kept_fids,
            per_layer_kept_frame_ids=[list(kept_fids) for _ in range(L)] if kept_fids is not None else None,
            cross_layer_jaccard=1.0,
            stats={"kept_tokens": float(keep.shape[1]), "evicted_tokens": float(N - keep.shape[1])},
        )

    # Compute Value-norm weighted token scores (L, N)
    weighted = compute_vnorm_weighted_scores(attn_scores, v_norms, vnorm_pow=config.vnorm_pow)
    score_layer_idx = (
        list(range(L))
        if config.score_layers is None
        else [i for i in config.score_layers if 0 <= i < L]
    )

    # 3. Token-level eviction (unadapted LLM H2O / per-layer top-K)
    if config.granularity == "token":
        if config.shared_all:
            shared_s = weighted[score_layer_idx].sum(dim=0)
            topk = torch.topk(shared_s, k=budget_tokens, largest=True).indices.sort().values
            keep = topk.unsqueeze(0).expand(L, -1).contiguous()
        else:
            topk = torch.topk(weighted, k=budget_tokens, dim=1, largest=True).indices
            keep = torch.sort(topk, dim=1).values
        jacc = _mean_pairwise_jaccard(keep, N)
        return EvictionDecision(
            keep_token_indices=keep,
            kept_frame_ids=None,
            cross_layer_jaccard=jacc,
            stats={"kept_tokens": float(keep.shape[1]), "evicted_tokens": float(N - keep.shape[1])},
        )

    # 4. Frame-level eviction (preserves intact 3D-RoPE spatial grids!)
    if config.granularity == "frame":
        if N % tokens_per_frame != 0:
            raise ValueError(f"Frame eviction requires N divisible by R (got N={N}, R={tokens_per_frame})")
        num_frames = N // tokens_per_frame
        frame_scores = weighted.view(L, num_frames, tokens_per_frame).sum(dim=-1)
        offsets = torch.arange(tokens_per_frame, device=device).unsqueeze(0)

        if config.shared_all:
            if len(frame_ids) != num_frames:
                raise ValueError(f"Shared frame eviction requires len(frame_ids)=={num_frames}, got {len(frame_ids)}")
            frame_ts = torch.tensor(frame_ids, dtype=torch.float32, device=device)
            agg_scores = frame_scores[score_layer_idx].sum(dim=0)  # (F,)
            kept_f_idx = _select_units_with_skeleton(
                agg_scores,
                frame_ts,
                budget=config.budget_frames,
                anchor_count=config.anchor_frames,
                recent_count=config.recent_frames,
                cov_frac=config.cov_frac,
            )
            tok_idx = (kept_f_idx.unsqueeze(1) * tokens_per_frame + offsets).reshape(-1)
            keep = tok_idx.unsqueeze(0).expand(L, -1).contiguous()
            kept_fids = [int(frame_ids[int(i)]) for i in kept_f_idx.tolist()]
            return EvictionDecision(
                keep_token_indices=keep,
                kept_frame_ids=kept_fids,
                per_layer_kept_frame_ids=[list(kept_fids) for _ in range(L)],
                cross_layer_jaccard=1.0,
                stats={
                    "kept_tokens": float(keep.shape[1]),
                    "evicted_tokens": float(N - keep.shape[1]),
                    "kept_frames": float(len(kept_fids)),
                },
            )
        else:
            per_layer_tok = []
            per_layer_kept: list[list[int]] = []
            for l in range(L):
                fids_l = (
                    list(per_layer_frame_ids[l])
                    if per_layer_frame_ids is not None and len(per_layer_frame_ids[l]) == num_frames
                    else (list(frame_ids) if len(frame_ids) == num_frames else list(range(num_frames)))
                )
                ts_l = torch.tensor(fids_l, dtype=torch.float32, device=device)
                kf = _select_units_with_skeleton(
                    frame_scores[l],
                    ts_l,
                    budget=config.budget_frames,
                    anchor_count=config.anchor_frames,
                    recent_count=config.recent_frames,
                    cov_frac=config.cov_frac,
                )
                tok_l = (kf.unsqueeze(1) * tokens_per_frame + offsets).reshape(-1)
                per_layer_tok.append(tok_l)
                per_layer_kept.append([int(fids_l[int(i)]) for i in kf.tolist()])
            keep = torch.stack(per_layer_tok, dim=0)
            jacc = _mean_pairwise_jaccard(keep, N)
            return EvictionDecision(
                keep_token_indices=keep,
                kept_frame_ids=None,
                per_layer_kept_frame_ids=per_layer_kept,
                cross_layer_jaccard=jacc,
                stats={"kept_tokens": float(keep.shape[1]), "evicted_tokens": float(N - keep.shape[1])},
            )

    # 5. Spatiotemporal tubelet-level eviction (preserves local (th, tw) spatial blocks)
    if config.granularity == "tubelet":
        th, tw = config.tubelet_hw
        groups_per_frame = math.ceil(grid_h / th) * math.ceil(grid_w / tw)
        if token_tubelet_ids is not None and token_frame_ids is not None and token_tubelet_ids.numel() == N:
            raw_gid = token_tubelet_ids.to(device=device, dtype=torch.long)
            t_fids = token_frame_ids.to(device=device, dtype=torch.float32)
            uniq_g, inv_gid = torch.unique(raw_gid, sorted=True, return_inverse=True)
            num_groups = int(uniq_g.numel())
            # Timestamp of each unique group = frame ID of its tokens
            group_ts = torch.zeros(num_groups, dtype=torch.float32, device=device)
            group_ts.scatter_(0, inv_gid, t_fids)
            gid = inv_gid
        else:
            num_frames = len(frame_ids)
            if N != num_frames * tokens_per_frame:
                raise ValueError(
                    f"Tubelet eviction without token_tubelet_ids requires N==F*R (got N={N}, F={num_frames}, R={tokens_per_frame})"
                )
            gid, num_groups, groups_per_frame = _build_tubelet_groups(
                num_frames, grid_h, grid_w, config.tubelet_hw
            )
            gid = gid.to(device)
            frame_ts = torch.tensor(frame_ids, dtype=torch.float32, device=device)
            group_ts = frame_ts.repeat_interleave(groups_per_frame)

        agg_tok = weighted[score_layer_idx].sum(dim=0)  # (N,)
        group_scores = torch.zeros(num_groups, dtype=torch.float32, device=device)
        group_scores.scatter_add_(0, gid, agg_tok)

        budget_groups = config.budget_frames * groups_per_frame
        kept_g = _select_units_with_skeleton(
            group_scores,
            group_ts,
            budget=budget_groups,
            anchor_count=config.anchor_frames * groups_per_frame,
            recent_count=config.recent_frames * groups_per_frame,
            cov_frac=config.cov_frac,
        )
        keep_group_mask = torch.zeros(num_groups, dtype=torch.bool, device=device)
        keep_group_mask[kept_g] = True
        tok_idx = torch.nonzero(keep_group_mask[gid], as_tuple=False).squeeze(-1)
        if tok_idx.numel() > budget_tokens:
            tok_idx = tok_idx[:budget_tokens]
        keep = tok_idx.unsqueeze(0).expand(L, -1).contiguous()
        return EvictionDecision(
            keep_token_indices=keep,
            kept_frame_ids=None,
            cross_layer_jaccard=1.0,
            stats={"kept_tokens": float(keep.shape[1]), "evicted_tokens": float(N - keep.shape[1])},
        )

    raise ValueError(f"Unsupported granularity {config.granularity!r}")
