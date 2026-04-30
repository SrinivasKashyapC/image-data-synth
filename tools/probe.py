"""
tools/probe.py — Linear probe to test semantic separability of embeddings.

Trains a lightweight linear SVM on cluster labels to measure whether
the clusters are semantically meaningful and linearly separable.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def run_probe(
    embeddings: np.ndarray,
    labels: list | None = None,
    subsample: int = 3000,
    cv_folds: int = 3,
    **kwargs,
) -> Dict[str, Any]:
    """
    Train a linear logistic regression on cluster labels (from clustering tool)
    to measure how well embeddings encode distinct semantic categories.

    If no labels are provided, KMeans is run automatically.

    Returns:
        {
          probe_accuracy, probe_std, n_classes,
          chance_accuracy, lift_over_chance, interpretation
        }
    """
    n = embeddings.shape[0]

    # ── Obtain labels ─────────────────────────────────────────────────────────
    if labels is None:
        from tools.clustering import run_clustering
        logger.info("Probe: running auto-clustering to get labels …")
        cluster_result = run_clustering(embeddings)
        labels = cluster_result.get("cluster_labels", [0] * n)

    if len(labels) != n:
        logger.warning("Label count mismatch — rerunning clustering.")
        from tools.clustering import run_clustering
        cluster_result = run_clustering(embeddings)
        labels = cluster_result.get("cluster_labels", [0] * n)

    y = np.array(labels)
    n_classes = len(np.unique(y))

    if n_classes < 2:
        return {
            "tool": "probe",
            "interpretation": "Only one class — cannot train probe.",
            "n_classes": 1,
            "probe_accuracy": 1.0,
            "chance_accuracy": 1.0,
        }

    # ── Subsample ─────────────────────────────────────────────────────────────
    if n > subsample:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, subsample, replace=False)
        X, y = embeddings[idx], y[idx]
        logger.info(f"Probe: subsampled {subsample}/{n}.")
    else:
        X = embeddings

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # ── Linear probe (logistic regression) ────────────────────────────────────
    try:
        clf = LogisticRegression(
            max_iter=500,
            C=1.0,
            solver="lbfgs",
            multi_class="auto",
            random_state=42,
        )
        scores = cross_val_score(clf, X, y_enc, cv=min(cv_folds, n_classes), scoring="accuracy")
        probe_acc = float(np.mean(scores))
        probe_std = float(np.std(scores))
    except Exception as exc:
        logger.error(f"Probe CV failed: {exc}")
        return {
            "tool": "probe",
            "error": str(exc),
            "interpretation": "Linear probe failed to train.",
        }

    chance_acc = 1.0 / n_classes
    lift = round((probe_acc - chance_acc) / max(chance_acc, 1e-6), 3)

    interpretation = _interpret(probe_acc, chance_acc, lift, n_classes)

    return {
        "tool": "probe",
        "n_classes": n_classes,
        "probe_accuracy": round(probe_acc, 4),
        "probe_std": round(probe_std, 4),
        "chance_accuracy": round(chance_acc, 4),
        "lift_over_chance": lift,
        "cv_folds": cv_folds,
        "interpretation": interpretation,
    }


def _interpret(acc: float, chance: float, lift: float, n_classes: int) -> str:
    parts = []

    if lift > 1.5:
        parts.append(
            f"High probe accuracy ({acc*100:.1f}%) with {lift:.1f}x lift over chance — "
            "embeddings encode semantically distinct clusters."
        )
    elif lift > 0.5:
        parts.append(
            f"Moderate probe accuracy ({acc*100:.1f}%, lift={lift:.1f}x) — "
            "clusters have some semantic coherence."
        )
    else:
        parts.append(
            f"Low probe accuracy ({acc*100:.1f}%, near chance={chance*100:.1f}%) — "
            "clusters may not be semantically meaningful."
        )

    if n_classes >= 8:
        parts.append(f"Tested across {n_classes} clusters.")

    return " ".join(parts)
