"""
tools/similarity.py — Pairwise cosine similarity and near-duplicate detection.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_DUP_THRESHOLD = 0.97   # cosine sim ≥ this → near-duplicate
_WARN_DUP_RATIO = 0.10           # >10% near-dups is a warning sign


def run_similarity(
    embeddings: np.ndarray,
    dup_threshold: float = _DEFAULT_DUP_THRESHOLD,
    subsample: int = 2000,
    **kwargs,
) -> Dict[str, Any]:
    """
    Compute pairwise cosine similarity statistics and detect near-duplicates.

    For large N the computation is O(N²); we subsample to keep it tractable.

    Returns:
        {
          mean_similarity, std_similarity, near_dup_count,
          near_dup_ratio, near_dup_pairs_sample, interpretation
        }
    """
    n = embeddings.shape[0]
    if n < 2:
        return {
            "tool": "similarity",
            "mean_similarity": 1.0,
            "near_dup_count": 0,
            "near_dup_ratio": 0.0,
            "interpretation": "Too few samples for similarity analysis.",
        }

    # ── Subsample ─────────────────────────────────────────────────────────────
    rng = np.random.default_rng(42)
    if n > subsample:
        idx = rng.choice(n, subsample, replace=False)
        emb = embeddings[idx]
        logger.info(f"Similarity: subsampled {subsample}/{n} for speed.")
    else:
        idx = np.arange(n)
        emb = embeddings

    # ── Cosine similarity matrix (embeddings are already L2-normed) ───────────
    sim_matrix: np.ndarray = emb @ emb.T
    np.fill_diagonal(sim_matrix, -1.0)  # exclude self

    upper = sim_matrix[np.triu_indices(len(emb), k=1)]
    mean_sim = float(np.mean(upper))
    std_sim = float(np.std(upper))
    p25, p50, p75 = np.percentile(upper, [25, 50, 75]).tolist()

    # ── Near-duplicate pairs ──────────────────────────────────────────────────
    dup_mask = upper >= dup_threshold
    near_dup_count = int(np.sum(dup_mask))
    total_pairs = len(upper)
    near_dup_ratio = round(near_dup_count / max(total_pairs, 1), 4)

    # Sample up to 5 near-dup pairs for the report
    pair_indices = np.argwhere(
        sim_matrix >= dup_threshold
    )[:10]
    near_dup_pairs_sample: List[Dict] = []
    for pi, pj in pair_indices[:5]:
        near_dup_pairs_sample.append(
            {"i": int(idx[pi]), "j": int(idx[pj]), "sim": round(float(sim_matrix[pi, pj]), 4)}
        )

    interpretation = _interpret(mean_sim, near_dup_ratio, std_sim)

    return {
        "tool": "similarity",
        "n_compared": len(emb),
        "mean_similarity": round(mean_sim, 4),
        "std_similarity": round(std_sim, 4),
        "percentiles": {"p25": round(p25, 4), "p50": round(p50, 4), "p75": round(p75, 4)},
        "near_dup_threshold": dup_threshold,
        "near_dup_count": near_dup_count,
        "near_dup_ratio": near_dup_ratio,
        "near_dup_pairs_sample": near_dup_pairs_sample,
        "interpretation": interpretation,
    }


def _interpret(mean_sim: float, dup_ratio: float, std_sim: float) -> str:
    parts: List[str] = []

    if mean_sim > 0.90:
        parts.append(
            f"Very high mean cosine similarity ({mean_sim:.3f}) — "
            "dataset appears visually repetitive or collapsed."
        )
    elif mean_sim > 0.75:
        parts.append(
            f"Moderately high similarity ({mean_sim:.3f}) — "
            "some redundancy present."
        )
    else:
        parts.append(
            f"Good visual diversity (mean sim={mean_sim:.3f})."
        )

    if dup_ratio > _WARN_DUP_RATIO:
        parts.append(
            f"WARNING: {dup_ratio*100:.1f}% of pairs are near-duplicates — "
            "deduplication recommended."
        )
    elif dup_ratio > 0.02:
        parts.append(f"Minor near-duplicate rate ({dup_ratio*100:.1f}%).")
    else:
        parts.append("Near-duplicate rate is negligible.")

    if std_sim < 0.05:
        parts.append("Low variance in similarity scores — uniform, possibly mode-collapsed dataset.")

    return " ".join(parts)
