"""
nodes/global_scan.py — Node 3: Global Scan

Responsibilities:
- Load all images and compute embeddings (full dataset pass)
- Detect global structure: clusters, dense/sparse regions, outliers, near-duplicates
- Produce a rich summary consumed by the Chunking and Thinker nodes
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor

from state import AgentState
from utils.embeddings import compute_clip_embeddings, load_images_from_directory

logger = logging.getLogger("image_eval.global_scan")

_MAX_IMAGES = int(os.getenv("MAX_SCAN_IMAGES", "0"))
_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))


def global_scan_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Global Scan.
    Computes CLIP embeddings for the full dataset and extracts
    cluster structure, outliers, and near-duplicate information.
    """
    logger.info("=== global_scan_node START ===")

    dataset_path = state["dataset_path"]
    embedding_model = state.get("embedding_model", "clip")

    # ── 1. Discover images ────────────────────────────────────────────────────
    logger.info(f"Discovering images in: {dataset_path}")
    all_paths = load_images_from_directory(dataset_path, max_images=_MAX_IMAGES)
    logger.info(f"Found {len(all_paths)} images.")

    # ── 2. Compute embeddings ─────────────────────────────────────────────────
    logger.info(f"Computing {embedding_model.upper()} embeddings (batch={_BATCH_SIZE})…")
    embeddings, valid_paths = compute_clip_embeddings(
        all_paths, batch_size=_BATCH_SIZE
    )
    n, d = embeddings.shape
    logger.info(f"Embeddings: shape={embeddings.shape}, valid={n}/{len(all_paths)}")

    # ── 3. Global clustering ──────────────────────────────────────────────────
    cluster_info = _auto_cluster(embeddings)
    logger.info(f"Clusters found: {cluster_info['n_clusters']}, sil={cluster_info['silhouette']:.3f}")

    # ── 4. Outlier detection (LOF, lightweight) ───────────────────────────────
    outlier_info = _detect_outliers(embeddings)
    logger.info(f"Outlier indices count: {len(outlier_info['outlier_indices'])}")

    # ── 5. Near-duplicate detection ───────────────────────────────────────────
    dup_info = _detect_near_dups(embeddings, threshold=0.97, max_pairs=50)
    logger.info(f"Near-dup pairs found: {dup_info['near_dup_count']}")

    # ── 6. Density per cluster ────────────────────────────────────────────────
    cluster_densities = _compute_cluster_densities(embeddings, cluster_info["labels"])

    # ── 7. Build summary ──────────────────────────────────────────────────────
    embeddings_summary = {
        "model": embedding_model,
        "n_images": n,
        "embedding_dim": d,
        "n_clusters": cluster_info["n_clusters"],
        "global_silhouette": round(cluster_info["silhouette"], 4),
        "outlier_count": len(outlier_info["outlier_indices"]),
        "outlier_ratio": round(len(outlier_info["outlier_indices"]) / max(n, 1), 4),
        "near_dup_count": dup_info["near_dup_count"],
        "near_dup_ratio": dup_info["near_dup_ratio"],
    }

    global_scan_result = {
        "n_images": n,
        "cluster_labels": cluster_info["labels"],
        "n_clusters": cluster_info["n_clusters"],
        "cluster_sizes": cluster_info["cluster_sizes"],
        "cluster_densities": cluster_densities,  # {cluster_id: {mean_intra_sim, std_intra_sim}}
        "outlier_indices": outlier_info["outlier_indices"],
        "near_dup_pairs": dup_info["near_dup_pairs"],
        "near_dup_indices": dup_info["near_dup_indices"],
        "near_dup_count": dup_info["near_dup_count"],
        "near_dup_ratio": dup_info["near_dup_ratio"],
        "silhouette": cluster_info["silhouette"],
    }

    logger.info("=== global_scan_node END ===")

    return {
        "image_paths": valid_paths,
        "embeddings": embeddings,
        "embeddings_summary": embeddings_summary,
        "global_scan_result": global_scan_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _auto_cluster(embeddings: np.ndarray, max_k: int = 12) -> Dict[str, Any]:
    n = embeddings.shape[0]
    if n < 4:
        return {"n_clusters": 1, "labels": [0] * n, "silhouette": 0.0, "cluster_sizes": {"0": n}}

    sub = min(4000, n)
    rng = np.random.default_rng(42)
    idx = rng.choice(n, sub, replace=False) if n > sub else np.arange(n)
    emb_s = embeddings[idx]

    best_k, best_sil = 2, -1.0
    upper = min(max_k + 1, max(3, sub // 5))

    for k in range(2, upper):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
            labels = km.fit_predict(emb_s)
            if len(set(labels)) < 2:
                continue
            sil = silhouette_score(emb_s, labels, sample_size=min(500, sub), random_state=42)
            if sil > best_sil:
                best_sil, best_k = sil, k
        except Exception:
            pass

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10, max_iter=300)
    all_labels = km_final.fit_predict(embeddings).tolist()
    cluster_sizes = {str(i): int(sum(1 for l in all_labels if l == i)) for i in range(best_k)}

    return {
        "n_clusters": best_k,
        "labels": all_labels,
        "silhouette": best_sil,
        "cluster_sizes": cluster_sizes,
    }


def _detect_outliers(
    embeddings: np.ndarray,
    contamination: float = 0.05,
    max_n: int = 5000,
) -> Dict[str, Any]:
    n = embeddings.shape[0]
    rng = np.random.default_rng(42)
    idx = rng.choice(n, max_n, replace=False) if n > max_n else np.arange(n)
    emb = embeddings[idx]

    try:
        lof = LocalOutlierFactor(n_neighbors=min(20, len(emb) - 1), contamination=contamination)
        preds = lof.fit_predict(emb)
        outlier_local_idx = np.where(preds == -1)[0]
        outlier_global_idx = idx[outlier_local_idx].tolist()
    except Exception as exc:
        logger.warning(f"Outlier detection failed: {exc}")
        outlier_global_idx = []

    return {"outlier_indices": outlier_global_idx}


def _detect_near_dups(
    embeddings: np.ndarray,
    threshold: float = 0.97,
    max_pairs: int = 100,
    max_n: int = 2000,
) -> Dict[str, Any]:
    n = embeddings.shape[0]
    rng = np.random.default_rng(42)
    if n > max_n:
        idx = rng.choice(n, max_n, replace=False)
        emb = embeddings[idx]
    else:
        idx = np.arange(n)
        emb = embeddings

    sim = emb @ emb.T
    np.fill_diagonal(sim, 0.0)
    rows, cols = np.where(sim >= threshold)
    # Only keep upper triangle pairs
    mask = rows < cols
    rows, cols = rows[mask], cols[mask]

    pairs = [
        {"i": int(idx[r]), "j": int(idx[c]), "sim": round(float(sim[r, c]), 4)}
        for r, c in zip(rows[:max_pairs], cols[:max_pairs])
    ]
    dup_indices = list(set([p["i"] for p in pairs] + [p["j"] for p in pairs]))

    return {
        "near_dup_pairs": pairs,
        "near_dup_indices": dup_indices,
        "near_dup_count": len(pairs),
        "near_dup_ratio": round(len(pairs) / max(n * (n - 1) / 2, 1), 6),
    }


def _compute_cluster_densities(
    embeddings: np.ndarray,
    labels: List[int],
) -> Dict[str, Dict[str, float]]:
    labels_arr = np.array(labels)
    cluster_ids = np.unique(labels_arr)
    densities: Dict[str, Dict[str, float]] = {}

    for cid in cluster_ids:
        idx = np.where(labels_arr == cid)[0]
        if len(idx) < 2:
            densities[str(cid)] = {"mean_intra_sim": 1.0, "std_intra_sim": 0.0, "size": len(idx)}
            continue
        sub = embeddings[idx]
        # Sample for speed
        if len(sub) > 500:
            sub = sub[np.random.default_rng(42).choice(len(sub), 500, replace=False)]
        sim = sub @ sub.T
        upper = sim[np.triu_indices(len(sub), k=1)]
        densities[str(cid)] = {
            "mean_intra_sim": round(float(np.mean(upper)), 4),
            "std_intra_sim": round(float(np.std(upper)), 4),
            "size": int(len(idx)),
        }

    return densities
