"""
tools/distribution.py — Density coverage and distribution gap analysis.

Uses KDE-based density estimation and grid coverage to measure whether
the dataset fills the embedding space well or has systematic gaps.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


def run_distribution_analysis(
    embeddings: np.ndarray,
    n_proj_dims: int = 2,
    grid_bins: int = 30,
    subsample: int = 3000,
    **kwargs,
) -> Dict[str, Any]:
    """
    Project embeddings to 2D PCA space and measure coverage via a grid.

    Metrics:
        - coverage_ratio: fraction of grid cells containing at least one sample
        - density_entropy: entropy of cell-count distribution (high = uniform)
        - peak_density_ratio: max cell / mean cell (high = spiky / collapsed)

    Returns a structured evidence dict.
    """
    n = embeddings.shape[0]
    if n < 10:
        return {
            "tool": "distribution",
            "interpretation": "Too few samples for distribution analysis.",
        }

    # ── Subsample ─────────────────────────────────────────────────────────────
    rng = np.random.default_rng(42)
    if n > subsample:
        idx = rng.choice(n, subsample, replace=False)
        emb = embeddings[idx]
    else:
        emb = embeddings

    # ── Project to 2D via PCA ─────────────────────────────────────────────────
    n_comp = min(n_proj_dims, emb.shape[0] - 1, emb.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    proj = pca.fit_transform(emb)   # [N, 2]
    evr = float(np.sum(pca.explained_variance_ratio_))

    # ── Grid coverage ─────────────────────────────────────────────────────────
    x_min, x_max = proj[:, 0].min(), proj[:, 0].max()
    y_min, y_max = proj[:, 1].min(), proj[:, 1].max()

    H, xedges, yedges = np.histogram2d(
        proj[:, 0], proj[:, 1],
        bins=grid_bins,
        range=[[x_min, x_max], [y_min, y_max]],
    )
    total_cells = grid_bins ** 2
    occupied_cells = int(np.sum(H > 0))
    coverage_ratio = round(occupied_cells / total_cells, 4)

    # ── Density entropy ───────────────────────────────────────────────────────
    flat = H.flatten()
    flat_norm = flat / (flat.sum() + 1e-12)
    # Shannon entropy (ignore zero cells)
    nonzero = flat_norm[flat_norm > 0]
    density_entropy = float(-np.sum(nonzero * np.log(nonzero + 1e-12)))
    max_entropy = float(np.log(occupied_cells + 1e-12))
    normalized_entropy = round(density_entropy / max(max_entropy, 1e-6), 4)

    # ── Spikiness ─────────────────────────────────────────────────────────────
    mean_density = float(np.mean(flat[flat > 0])) if occupied_cells > 0 else 1.0
    peak_density = float(np.max(flat))
    peak_ratio = round(peak_density / max(mean_density, 1e-6), 2)

    interpretation = _interpret(coverage_ratio, normalized_entropy, peak_ratio)

    return {
        "tool": "distribution",
        "pca_variance_captured": round(evr, 4),
        "grid_bins": grid_bins,
        "total_cells": total_cells,
        "occupied_cells": occupied_cells,
        "coverage_ratio": coverage_ratio,
        "density_entropy_normalized": normalized_entropy,
        "peak_density_ratio": peak_ratio,
        "interpretation": interpretation,
    }


def _interpret(coverage: float, entropy: float, peak_ratio: float) -> str:
    parts = []

    if coverage < 0.15:
        parts.append(
            f"Very sparse coverage ({coverage*100:.1f}% of grid) — "
            "dataset is concentrated in a tiny region of embedding space."
        )
    elif coverage < 0.35:
        parts.append(f"Low coverage ({coverage*100:.1f}%) — limited diversity.")
    else:
        parts.append(f"Good spatial coverage ({coverage*100:.1f}% of embedding grid).")

    if entropy < 0.4:
        parts.append(
            f"Low density entropy ({entropy:.2f}) — distribution is highly uneven."
        )
    elif entropy > 0.75:
        parts.append(f"High density entropy ({entropy:.2f}) — distribution is relatively uniform.")
    else:
        parts.append(f"Moderate density uniformity (entropy={entropy:.2f}).")

    if peak_ratio > 20:
        parts.append(
            f"Peak density is {peak_ratio:.0f}x the mean — strong density spikes suggest "
            "mode dominance or repeated samples."
        )
    elif peak_ratio > 5:
        parts.append(f"Moderate peak-to-mean ratio ({peak_ratio:.1f}x).")

    return " ".join(parts)
