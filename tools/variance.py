"""
tools/variance.py — Embedding variance and mode-collapse indicators.

Uses PCA explained-variance ratio and per-dimension statistics to quantify
how "spread out" the dataset is in embedding space.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


def run_variance(
    embeddings: np.ndarray,
    n_components: int = 50,
    **kwargs,
) -> Dict[str, Any]:
    """
    Measure the spread of embeddings using PCA explained-variance ratio.

    Key signal: if the top-k components explain ≥ 90% of variance with very
    small k, the dataset lives in a low-dimensional manifold → mode collapse.

    Returns:
        {
          total_variance_top10, dims_for_90pct,
          per_dim_std_mean, per_dim_std_min,
          effective_rank, interpretation
        }
    """
    n, d = embeddings.shape
    n_components = min(n_components, n - 1, d)

    if n_components < 2:
        return {
            "tool": "variance",
            "interpretation": "Too few samples or dimensions for variance analysis.",
        }

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(embeddings)

    evr = pca.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    # How many PCA dims are needed to explain ≥ 90% of variance?
    dims_90 = int(np.searchsorted(cumulative, 0.90)) + 1

    # How much variance do the top-10 PCs explain?
    top10_var = float(np.sum(evr[:10])) if len(evr) >= 10 else float(np.sum(evr))

    # Per-dimension std across all original dims (how homogeneous are dims?)
    per_dim_std = np.std(embeddings, axis=0)
    std_mean = float(np.mean(per_dim_std))
    std_min = float(np.min(per_dim_std))
    std_max = float(np.max(per_dim_std))

    # Effective rank: sum(evr) / max(evr) — sensitive to collapse
    effective_rank = float(np.sum(evr) / np.max(evr)) if np.max(evr) > 0 else 0.0

    interpretation = _interpret(dims_90, top10_var, effective_rank, std_min)

    return {
        "tool": "variance",
        "n_components_analyzed": n_components,
        "explained_variance_top10": round(top10_var, 4),
        "dims_for_90pct_variance": dims_90,
        "effective_rank": round(effective_rank, 2),
        "per_dim_std": {
            "mean": round(std_mean, 5),
            "min": round(std_min, 5),
            "max": round(std_max, 5),
        },
        "cumulative_evr_top20": [round(float(x), 4) for x in cumulative[:20].tolist()],
        "interpretation": interpretation,
    }


def _interpret(dims_90: int, top10_var: float, eff_rank: float, std_min: float) -> str:
    parts = []

    if dims_90 <= 3:
        parts.append(
            f"CRITICAL: 90% of variance explained by only {dims_90} PCA dimension(s) — "
            "strong evidence of mode collapse."
        )
    elif dims_90 <= 10:
        parts.append(
            f"Low intrinsic dimensionality ({dims_90} dims for 90% variance) — "
            "limited diversity in embedding space."
        )
    else:
        parts.append(
            f"Good intrinsic dimensionality ({dims_90} dims for 90% variance)."
        )

    if top10_var > 0.95:
        parts.append(
            "Top-10 PCA components capture >95% of variance — extremely low-dimensional."
        )
    elif top10_var > 0.80:
        parts.append(f"Top-10 components capture {top10_var*100:.0f}% of variance — moderate spread.")
    else:
        parts.append(f"Spread across many dimensions (top-10 = {top10_var*100:.0f}% variance).")

    if eff_rank < 5:
        parts.append("Effective rank is very low — dataset is nearly rank-deficient.")

    if std_min < 1e-5:
        parts.append("Some embedding dimensions have near-zero std — dead dimensions detected.")

    return " ".join(parts)
