"""H3-StreamKV: Training-free streaming KV-cache retention for MiniMax-H3 (33B MMDiT).

Adapts the visual_shared KV retention mechanism from
RenaGao/streaming_memory_training#1 to chunked causal video DiT generation:
  1. Value-norm sink suppression (u_j * ||v_j||_2^p) without text delimiter IDs.
  2. Cross-layer shared ranking (shared_all) across all 50 MMDiT layers.
  3. First-frame anchor + uniform temporal skeleton (temporal_cov).
  4. Frame / tubelet-level eviction granularity preserving 3D-RoPE spatial grids.
"""

from .eviction import (
    ALGOS,
    EvictionConfig,
    EvictionDecision,
    compute_vnorm_weighted_scores,
    select_history_indices,
)
from .cache import H3HistoryKVCache

__all__ = [
    "ALGOS",
    "EvictionConfig",
    "EvictionDecision",
    "compute_vnorm_weighted_scores",
    "select_history_indices",
    "H3HistoryKVCache",
]
