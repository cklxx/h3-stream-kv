"""50-layer History KV Cache with physical compaction and exact VRAM accounting.

For MiniMax-H3 (50 layers, 56 heads, head_dim=128, bf16):
  1 cached token across 50 layers = 50 * 56 * 128 * 2 (K,V) * 2 B = 1,433,600 B (1.367 MiB).
  At 768x448 (336 tokens/latent frame): 1 latent frame = 459.4 MiB (0.449 GiB).
  At 768x768 (576 tokens/latent frame): 1 latent frame = 787.5 MiB (0.769 GiB).
  At 1344x768 (1008 tokens/latent frame): 1 latent frame = 1.346 GiB.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .eviction import EvictionConfig, EvictionDecision, select_history_indices


@dataclass
class H3HistoryKVCache:
    """Stores post-RoPE, post-QKNorm clean historical (K, V) tensors across all DiT layers."""

    num_layers: int
    num_heads: int
    head_dim: int
    grid_h: int
    grid_w: int
    config: EvictionConfig = field(default_factory=EvictionConfig)
    store_device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        self.keys: list[torch.Tensor | None] = [None] * self.num_layers
        self.values: list[torch.Tensor | None] = [None] * self.num_layers
        # Per-layer accumulated attention importance u_{l,j} (summed over heads & queries)
        self.attn_scores: list[torch.Tensor | None] = [None] * self.num_layers
        # Per-layer cached mean per-head ||V_{l,h,j}||_2
        self.v_norms: list[torch.Tensor | None] = [None] * self.num_layers
        # Global latent frame IDs when cache is frame-aligned (shared across layers)
        self.frame_ids: list[int] = []
        # Per-layer frame IDs (for unaligned frame_perlayer across multiple rounds)
        self.per_layer_frame_ids: list[list[int]] = [[] for _ in range(self.num_layers)]
        # Per-token metadata for multi-round tubelet_shared
        self.token_frame_ids: torch.Tensor | None = None
        self.token_tubelet_ids: torch.Tensor | None = None
        self.eviction_history: list[dict[str, Any]] = []
        self.sink_diagnostics: list[dict[str, float]] = []

    @property
    def tokens_per_frame(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def seq_len(self) -> int:
        if self.keys[0] is None:
            return 0
        return int(self.keys[0].shape[1])

    def total_bytes(self) -> int:
        """Exact physical byte size of currently stored K and V tensors."""
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total

    def total_gib(self) -> float:
        return self.total_bytes() / (1024 ** 3)

    def bytes_per_token(self) -> int:
        elem = torch.tensor([], dtype=self.dtype).element_size()
        return self.num_layers * self.num_heads * self.head_dim * 2 * elem

    def append_layer_kv(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        new_frame_ids: list[int] | None = None,
    ) -> None:
        """Append clean post-RoPE (K, V) of shape ``(1, S_new, H, D)`` to ``layer_idx``."""
        k_store = k_new.detach().to(device=self.store_device, dtype=self.dtype).contiguous()
        v_store = v_new.detach().to(device=self.store_device, dtype=self.dtype).contiguous()
        s_new = int(k_store.shape[1])

        # Compute mean per-head L2 norm of V_new: (S_new,)
        vn_new = v_store[0].float().norm(dim=-1).mean(dim=-1)  # (S_new,)
        sc_new = torch.zeros(s_new, dtype=torch.float32, device=self.store_device)

        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k_store
            self.values[layer_idx] = v_store
            self.v_norms[layer_idx] = vn_new
            self.attn_scores[layer_idx] = sc_new
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k_store], dim=1)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v_store], dim=1)
            self.v_norms[layer_idx] = torch.cat([self.v_norms[layer_idx], vn_new], dim=0)
            self.attn_scores[layer_idx] = torch.cat([self.attn_scores[layer_idx], sc_new], dim=0)

        if layer_idx == 0 and new_frame_ids is not None:
            fids_int = [int(f) for f in new_frame_ids]
            self.frame_ids.extend(fids_int)
            for pl in self.per_layer_frame_ids:
                pl.extend(fids_int)
            # Build per-token frame_id and global tubelet_id for tubelet_shared
            th, tw = self.config.tubelet_hw
            import math
            nh = math.ceil(self.grid_h / th)
            nw = math.ceil(self.grid_w / tw)
            gpf = nh * nw
            hh = torch.arange(self.grid_h).unsqueeze(1).expand(self.grid_h, self.grid_w) // th
            ww = torch.arange(self.grid_w).unsqueeze(0).expand(self.grid_h, self.grid_w) // tw
            sp_gid = (hh * nw + ww).reshape(-1)  # (R,)
            f_tensor = torch.tensor(fids_int, dtype=torch.long)
            new_tf = f_tensor.repeat_interleave(self.tokens_per_frame)
            new_tg = (f_tensor.unsqueeze(1) * gpf + sp_gid.unsqueeze(0)).reshape(-1)
            if self.token_frame_ids is None:
                self.token_frame_ids = new_tf
                self.token_tubelet_ids = new_tg
            else:
                self.token_frame_ids = torch.cat([self.token_frame_ids, new_tf], dim=0)
                self.token_tubelet_ids = torch.cat([self.token_tubelet_ids, new_tg], dim=0)

    def get_layer_kv(
        self, layer_idx: int, device: torch.device | str, dtype: torch.dtype
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        k = self.keys[layer_idx]
        v = self.values[layer_idx]
        if k is None or v is None:
            return None, None
        if k.device != torch.device(device) or k.dtype != dtype:
            return k.to(device=device, dtype=dtype, non_blocking=True), v.to(
                device=device, dtype=dtype, non_blocking=True
            )
        return k, v

    def add_layer_scores(self, layer_idx: int, delta_scores: torch.Tensor) -> None:
        """Accumulate query-to-history attention mass ``delta_scores`` of shape ``(S_hist,)``."""
        if self.attn_scores[layer_idx] is None:
            return
        d = delta_scores.detach().to(device=self.store_device, dtype=torch.float32)
        if d.shape != self.attn_scores[layer_idx].shape:
            raise ValueError(
                f"Score shape mismatch at layer {layer_idx}: {d.shape} vs {self.attn_scores[layer_idx].shape}"
            )
        self.attn_scores[layer_idx].add_(d)

    def decay_scores(self, factor: float = 0.85) -> None:
        """Gentle exponential decay across chunks so old scores stay calibrated with fresh chunks."""
        for l in range(self.num_layers):
            if self.attn_scores[l] is not None:
                self.attn_scores[l].mul_(factor)

    def collect_sink_stats(self) -> dict[str, float]:
        """Compute empirical sink statistics on current cache: correlation between
        attention mass ``u_j`` and Value norm ``||V_j||_2``, and top-1% sink share."""
        if self.seq_len == 0:
            return {}
        u = torch.stack([s for s in self.attn_scores if s is not None], dim=0)  # (L, N)
        vn = torch.stack([v for v in self.v_norms if v is not None], dim=0)  # (L, N)
        u_flat = u.reshape(-1)
        vn_flat = vn.reshape(-1)
        if float(u_flat.sum()) <= 0.0:
            return {}

        # Per-layer top-1% attention tokens' V-norm ratio vs median V-norm
        L, N = u.shape
        k_top = max(1, N // 100)
        top_idx = torch.topk(u, k=k_top, dim=1).indices
        top_vn = torch.gather(vn, 1, top_idx).mean(dim=1)
        med_vn = vn.median(dim=1).values.clamp_min(1e-6)
        vn_ratio = (top_vn / med_vn).mean().item()

        # Share of total attention mass absorbed by top-1% tokens
        top_mass = torch.gather(u, 1, top_idx).sum(dim=1) / u.sum(dim=1).clamp_min(1e-8)
        top1_share = float(top_mass.mean().item())

        # Pearson correlation between log(u+eps) and ||V|| across all layers
        lu = torch.log(u_flat + 1e-8)
        lu_c = lu - lu.mean()
        vn_c = vn_flat - vn_flat.mean()
        corr = float((lu_c * vn_c).sum() / (lu_c.norm() * vn_c.norm()).clamp_min(1e-8))

        rec = {
            "seq_len": float(N),
            "top1pct_attn_share": top1_share,
            "top1pct_vnorm_vs_median": float(vn_ratio),
            "log_attn_vnorm_corr": corr,
        }
        self.sink_diagnostics.append(rec)
        return rec

    def evict_if_needed(self) -> EvictionDecision | None:
        """Physically compact K/V tensors across all layers if above budget."""
        if self.seq_len == 0 or self.config.algo == "full_kv":
            return None
        budget_tokens = self.config.budget_frames * self.tokens_per_frame
        if self.seq_len <= budget_tokens:
            return None

        before_bytes = self.total_bytes()
        before_len = self.seq_len

        attn_mat = torch.stack(self.attn_scores, dim=0)  # (L, N)
        vnorm_mat = torch.stack(self.v_norms, dim=0)  # (L, N)

        decision = select_history_indices(
            attn_scores=attn_mat,
            v_norms=vnorm_mat,
            frame_ids=self.frame_ids,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            config=self.config,
            per_layer_frame_ids=self.per_layer_frame_ids,
            token_frame_ids=self.token_frame_ids,
            token_tubelet_ids=self.token_tubelet_ids,
        )

        # Physically gather and replace tensors so evicted memory is freed!
        for l in range(self.num_layers):
            idx = decision.keep_token_indices[l].to(self.store_device)
            self.keys[l] = self.keys[l].index_select(1, idx).contiguous()
            self.values[l] = self.values[l].index_select(1, idx).contiguous()
            self.attn_scores[l] = self.attn_scores[l].index_select(0, idx).contiguous()
            self.v_norms[l] = self.v_norms[l].index_select(0, idx).contiguous()

        if decision.kept_frame_ids is not None:
            self.frame_ids = list(decision.kept_frame_ids)
        if decision.per_layer_kept_frame_ids is not None:
            self.per_layer_frame_ids = [list(x) for x in decision.per_layer_kept_frame_ids]
        if self.token_frame_ids is not None and self.token_tubelet_ids is not None:
            idx0_cpu = decision.keep_token_indices[0].cpu()
            self.token_frame_ids = self.token_frame_ids.index_select(0, idx0_cpu).contiguous()
            self.token_tubelet_ids = self.token_tubelet_ids.index_select(0, idx0_cpu).contiguous()

        after_bytes = self.total_bytes()
        rec = {
            "algo": self.config.algo,
            "before_tokens": before_len,
            "after_tokens": self.seq_len,
            "before_gib": before_bytes / (1024 ** 3),
            "after_gib": after_bytes / (1024 ** 3),
            "cross_layer_jaccard": decision.cross_layer_jaccard,
            "kept_frame_ids": decision.kept_frame_ids,
        }
        self.eviction_history.append(rec)
        return decision
