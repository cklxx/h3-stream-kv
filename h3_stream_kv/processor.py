"""Drop-in MiniMaxH3AttnProcessor with causal History KV Cache and lightweight u_j scoring."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .cache import H3HistoryKVCache


@dataclass
class StreamKVState:
    """Mutable per-forward control state shared across all 50 H3StreamKVAttnProcessors."""

    cache: H3HistoryKVCache
    mode: str = "passthrough"  # "passthrough" | "prefill_clean" | "denoise_cached"
    # Slice of rows in the current packed sequence belonging to target video tokens
    curr_video_slice: slice = field(default_factory=lambda: slice(0, 0))
    # Global latent frame IDs for the current chunk's video tokens (used during prefill_clean)
    curr_frame_ids: list[int] = field(default_factory=list)
    # Whether to accumulate query-to-history attention mass u_j on this forward pass
    collect_scores: bool = False
    num_probe_queries: int = 64
    # Optional history attention logit bias / scale (default 0.0 = unmodified softmax)
    hist_attn_bias: float = 0.0
    # Optional sink diagnostic collector (records per-layer top-1% attn share & V-norm ratio)
    diag_records: dict[int, dict[str, float]] = field(default_factory=dict)
    record_native_sink_diag: bool = False


def _probe_attention_mass(
    query: torch.Tensor,
    key_all: torch.Tensor,
    hist_len: int,
    video_slice: slice,
    num_probes: int = 64,
    query_chunk: int = 16,
) -> torch.Tensor:
    """Estimate exact softmax-normalized attention mass from current video queries to
    every historical key ``0 .. hist_len - 1``.

    Uses uniformly strided probe queries from ``query[:, video_slice]`` against full
    ``key_all`` (``[K_hist, K_curr]``) so the softmax denominator includes both history
    and current-chunk keys, with < 50 MB transient memory and < 0.2 ms overhead.

    Returns:
        ``(hist_len,)`` float32 tensor of summed attention mass across heads & probes.
    """
    q_vid = query[0, video_slice]  # (S_vid, H, D)
    s_vid = int(q_vid.shape[0])
    if s_vid == 0 or hist_len == 0:
        return torch.zeros(hist_len, dtype=torch.float32, device=query.device)

    n_q = min(num_probes, s_vid)
    idx = torch.linspace(0, s_vid - 1, steps=n_q, device=query.device).long()
    q_sub = q_vid.index_select(0, idx).permute(1, 0, 2).float()  # (H, n_q, D)
    k_t = key_all[0].permute(1, 2, 0).float()  # (H, D, S_all)
    scale = 1.0 / (float(query.shape[-1]) ** 0.5)

    acc = torch.zeros(hist_len, dtype=torch.float32, device=query.device)
    for start in range(0, n_q, query_chunk):
        q_blk = q_sub[:, start : start + query_chunk, :]  # (H, qc, D)
        logits = torch.bmm(q_blk, k_t) * scale  # (H, qc, S_all)
        probs = F.softmax(logits, dim=-1)
        acc.add_(probs[:, :, :hist_len].sum(dim=(0, 1)))
    return acc / float(n_q)


def _native_sink_diag(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    num_probes: int = 64,
    query_chunk: int = 16,
) -> dict[str, float]:
    """Measure attention-mass vs Value-norm sink concentration in a single native forward."""
    s_all = int(query.shape[1])
    n_q = min(num_probes, s_all)
    idx = torch.linspace(0, s_all - 1, steps=n_q, device=query.device).long()
    q_sub = query[0].index_select(0, idx).permute(1, 0, 2).float()  # (H, n_q, D)
    k_t = key[0].permute(1, 2, 0).float()  # (H, D, S_all)
    scale = 1.0 / (float(query.shape[-1]) ** 0.5)

    attn_mass = torch.zeros(s_all, dtype=torch.float32, device=query.device)
    for start in range(0, n_q, query_chunk):
        logits = torch.bmm(q_sub[:, start : start + query_chunk, :], k_t) * scale
        probs = F.softmax(logits, dim=-1)
        attn_mass.add_(probs.sum(dim=(0, 1)))
    attn_mass = attn_mass / float(n_q * query.shape[2])  # mean prob per token, sums to 1

    vn = value[0].float().norm(dim=-1).mean(dim=-1)  # (S_all,)
    k1 = max(1, s_all // 100)
    top_vals, top_idx = torch.topk(attn_mass, k=k1)
    top_vn = vn.index_select(0, top_idx).mean().item()
    med_vn = vn.median().clamp_min(1e-6).item()
    # Bottom-10% V-norm tokens' share of attention mass
    k10 = max(1, s_all // 10)
    low_vn_idx = torch.topk(vn, k=k10, largest=False).indices
    low_vn_attn_share = attn_mass.index_select(0, low_vn_idx).sum().item()

    lu = torch.log(attn_mass + 1e-8)
    lu_c = lu - lu.mean()
    vn_c = vn - vn.mean()
    corr = float((lu_c * vn_c).sum() / (lu_c.norm() * vn_c.norm()).clamp_min(1e-8))
    return {
        "seq_len": float(s_all),
        "top1pct_attn_share": float(top_vals.sum().item()),
        "top1pct_vnorm_ratio": float(top_vn / med_vn),
        "low10pct_vnorm_attn_share": float(low_vn_attn_share),
        "log_attn_vnorm_corr": corr,
    }


class H3StreamKVAttnProcessor:
    """Drop-in replacement for ``MiniMaxH3AttnProcessor`` enabling causal History KV Cache."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, layer_idx: int, state: StreamKVState) -> None:
        self.layer_idx = layer_idx
        self.state = state

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        if getattr(attn, "fused_projections", False):
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        st = self.state

        if st.record_native_sink_diag and st.mode == "passthrough":
            st.diag_records[self.layer_idx] = _native_sink_diag(
                query, key, value, num_probes=st.num_probe_queries
            )

        if st.mode == "passthrough":
            out = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            out = out.flatten(2, 3).type_as(query)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

        # Fetch existing history KV (if any) before appending new clean chunk
        k_hist, v_hist = st.cache.get_layer_kv(self.layer_idx, device=query.device, dtype=query.dtype)
        hist_len = int(k_hist.shape[1]) if k_hist is not None else 0

        if hist_len > 0:
            key_all = torch.cat([k_hist, key], dim=1)
            val_all = torch.cat([v_hist, value], dim=1)
        else:
            key_all = key
            val_all = value

        # Optional lightweight u_j scoring during denoising
        if st.mode == "denoise_cached" and st.collect_scores and hist_len > 0:
            delta_u = _probe_attention_mass(
                query=query,
                key_all=key_all,
                hist_len=hist_len,
                video_slice=st.curr_video_slice,
                num_probes=st.num_probe_queries,
            )
            st.cache.add_layer_scores(self.layer_idx, delta_u)

        # Clean prefill: save current chunk's clean video (K, V) into history cache
        if st.mode == "prefill_clean":
            k_vid = key[:, st.curr_video_slice]
            v_vid = value[:, st.curr_video_slice]
            st.cache.append_layer_kv(
                self.layer_idx,
                k_vid,
                v_vid,
                new_frame_ids=st.curr_frame_ids if self.layer_idx == 0 else None,
            )

        # Optional attention bias on history keys (default 0.0 -> zero-overhead FlashAttention path)
        attn_mask = attention_mask
        if hist_len > 0 and st.hist_attn_bias != 0.0 and attn_mask is None:
            s_q = int(query.shape[1])
            s_k = int(key_all.shape[1])
            attn_mask = torch.zeros((1, 1, s_q, s_k), device=query.device, dtype=query.dtype)
            attn_mask[..., :hist_len] = st.hist_attn_bias

        out = dispatch_attention_fn(
            query,
            key_all,
            val_all,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


def install_stream_kv_processors(transformer: Any, state: StreamKVState) -> list[Any]:
    """Attach ``H3StreamKVAttnProcessor`` to all blocks of ``MiniMaxH3Transformer3DModel``."""
    originals = []
    for idx, block in enumerate(transformer.transformer_blocks):
        originals.append(block.attn.processor)
        block.attn.set_processor(H3StreamKVAttnProcessor(idx, state))
    return originals


def restore_processors(transformer: Any, originals: list[Any]) -> None:
    """Restore original attention processors."""
    for block, proc in zip(transformer.transformer_blocks, originals):
        block.attn.set_processor(proc)
