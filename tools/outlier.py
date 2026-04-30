"""
tools/outlier.py — Outlier detection using Isolation Forest + Local Outlier Factor.

Returns structured evidence with outlier indices, scores, and interpretation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

logger = logging.getLogger(__name__)

_CONTAMINATION = 0.05   # expect ~5% outliers by default


def run_outlier_detection(
    embeddings: np.ndarray,
    contamination: float = _CONTAMINATION,
    subsample: int = 5000,
    **kwargs,
) -> Dict[str, Any]:
    """
    Detect outlier samples using Isolation Forest and Local Outlier Factor.

    Returns:
        {
          outlier_count, outlier_ratio, outlier_indices,
          method_scores, interpretation
        }
    """
    n = embeddings.shape[0]
    if n < 10:
        return {
            "tool": "outlier",
            "outlier_count": 0,
            "outlier_ratio": 0.0,
            "interpretation": "Too few samples for outlier detection.",
        }

    # ── Subsample ─────────────────────────────────────────────────────────────
    rng = np.random.default_rng(42)
    if n > subsample:
        idx = rng.choice(n, subsample, replace=False)
        emb = embeddings[idx]
        logger.info(f"Outlier: subsampled {subsample}/{n}.")
    else:
        idx = np.arange(n)
        emb = embeddings

    results: Dict[str, Any] = {"tool": "outlier"}

    # ── Isolation Forest ──────────────────────────────────────────────────────
    try:
        iso = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
        )
        iso_labels = iso.fit_predict(emb)       # -1 = outlier, 1 = inlier
        iso_scores = iso.decision_function(emb)  # lower = more anomalous
        iso_outlier_idx = idx[iso_labels == -1].tolist()
        results["isolation_forest"] = {
            "outlier_count": len(iso_outlier_idx),
            "outlier_ratio": round(len(iso_outlier_idx) / n, 4),
            "outlier_indices_sample": iso_outlier_idx[:20],
            "mean_score": round(float(np.mean(iso_scores)), 4),
        }
    except Exception as exc:
        logger.error(f"IsolationForest failed: {exc}")
        results["isolation_forest"] = {"error": str(exc)}

    # ── Local Outlier Factor ──────────────────────────────────────────────────
    lof_n = min(3000, n)
    lof_idx = rng.choice(n, lof_n, replace=False) if n > 3000 else np.arange(n)
    lof_emb = embeddings[lof_idx]
    try:
        lof = LocalOutlierFactor(
            n_neighbors=min(20, lof_n - 1),
            contamination=contamination,
        )
        lof_labels = lof.fit_predict(lof_emb)
        lof_outlier_idx = lof_idx[lof_labels == -1].tolist()
        results["local_outlier_factor"] = {
            "outlier_count": len(lof_outlier_idx),
            "outlier_ratio": round(len(lof_outlier_idx) / n, 4),
            "outlier_indices_sample": lof_outlier_idx[:20],
        }
    except Exception as exc:
        logger.error(f"LOF failed: {exc}")
        results["local_outlier_factor"] = {"error": str(exc)}

    # ── Aggregate ─────────────────────────────────────────────────────────────
    all_outlier_ratios: List[float] = []
    for method_result in [results.get("isolation_forest"), results.get("local_outlier_factor")]:
        if method_result and "outlier_ratio" in method_result:
            all_outlier_ratios.append(method_result["outlier_ratio"])

    avg_ratio = float(np.mean(all_outlier_ratios)) if all_outlier_ratios else contamination
    results["outlier_ratio"] = round(avg_ratio, 4)
    results["interpretation"] = _interpret(avg_ratio, n)

    return results


def _interpret(ratio: float, n: int) -> str:
    if ratio > 0.20:
        return (
            f"High outlier rate ({ratio*100:.1f}%) — dataset contains many anomalous samples. "
            "This may indicate GAN artifacts, corrupted images, or labeling errors."
        )
    elif ratio > 0.10:
        return (
            f"Moderate outlier presence ({ratio*100:.1f}%) — worth inspecting flagged samples."
        )
    elif ratio > 0.03:
        return (
            f"Low but non-trivial outlier rate ({ratio*100:.1f}%) — "
            "a few anomalous images detected."
        )
    else:
        return f"Outlier rate is within normal range ({ratio*100:.1f}%)."
