"""
tools/clustering.py — KMeans clustering with automatic k selection.

Returns structured evidence dict consumed by the Evaluator and Thinker.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


def run_clustering(
    embeddings: np.ndarray,
    max_k: int = 12,
    subsample: int = 3000,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run KMeans with automatic k selection via silhouette score.

    Returns:
        {
          n_clusters, labels, silhouette_score,
          cluster_sizes, inertia, interpretation
        }
    """
    n = embeddings.shape[0]

    if n < 4:
        return _trivial_result(n, reason="too_few_samples")

    # ── Subsample for speed ───────────────────────────────────────────────────
    if subsample and n > subsample:
        idx = np.random.default_rng(42).choice(n, subsample, replace=False)
        emb_s = embeddings[idx]
    else:
        emb_s = embeddings

    # ── Sweep k values ────────────────────────────────────────────────────────
    upper = min(max_k + 1, max(3, len(emb_s) // 5))
    best_k, best_score, best_labels = 2, -1.0, None
    inertia_map: Dict[int, float] = {}

    for k in range(2, upper):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
            labels = km.fit_predict(emb_s)
            inertia_map[k] = float(km.inertia_)
            if len(set(labels)) < 2:
                continue
            ss = silhouette_score(
                emb_s, labels,
                sample_size=min(800, len(emb_s)),
                random_state=42,
            )
            if ss > best_score:
                best_score, best_k, best_labels = ss, k, labels
        except Exception as exc:
            logger.debug(f"k={k} sweep failed: {exc}")

    if best_labels is None:
        return _trivial_result(n, reason="clustering_failed")

    # ── Fit final model on full embeddings ────────────────────────────────────
    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10, max_iter=300)
    full_labels = km_final.fit_predict(embeddings)
    cluster_sizes = {
        str(i): int(np.sum(full_labels == i)) for i in range(best_k)
    }
    largest = max(cluster_sizes.values())
    smallest = min(cluster_sizes.values())
    imbalance_ratio = round(largest / max(smallest, 1), 2)

    interpretation = _interpret(best_k, best_score, imbalance_ratio, n)

    return {
        "tool": "clustering",
        "n_clusters": best_k,
        "silhouette_score": round(float(best_score), 4),
        "inertia": round(float(km_final.inertia_), 2),
        "cluster_sizes": cluster_sizes,
        "imbalance_ratio": imbalance_ratio,
        "cluster_labels": full_labels.tolist(),
        "interpretation": interpretation,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _trivial_result(n: int, reason: str) -> Dict[str, Any]:
    return {
        "tool": "clustering",
        "n_clusters": 1,
        "silhouette_score": 0.0,
        "cluster_sizes": {"0": n},
        "imbalance_ratio": 1.0,
        "cluster_labels": [0] * n,
        "interpretation": f"Clustering skipped: {reason}",
    }


def _interpret(k: int, sil: float, imbalance: float, n: int) -> str:
    parts: List[str] = []

    if sil > 0.6:
        parts.append(f"Well-separated clusters (silhouette={sil:.2f})")
    elif sil > 0.35:
        parts.append(f"Moderately distinct clusters (silhouette={sil:.2f})")
    else:
        parts.append(f"Overlapping or poorly separated clusters (silhouette={sil:.2f})")

    if k == 1 or (k < 3 and n > 50):
        parts.append("Very few clusters — possible mode collapse or low diversity.")
    elif k >= 8:
        parts.append(f"High cluster count ({k}) — rich semantic variety.")
    else:
        parts.append(f"{k} clusters found.")

    if imbalance > 5:
        parts.append(
            f"Severe imbalance (largest cluster {imbalance}x smallest) — "
            "dominant modes may overshadow rare samples."
        )
    elif imbalance > 2:
        parts.append(f"Moderate imbalance (ratio={imbalance}).")

    return " ".join(parts)
