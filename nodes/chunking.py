"""
nodes/chunking.py — Node 4: Stratified Chunking

Responsibilities:
- Create structure-aware chunks from global scan results
- Each chunk represents a meaningful region of the embedding space
- Ensures representation of: major clusters, outliers, near-duplicates, dense/sparse regions
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from state import AgentState

logger = logging.getLogger("image_eval.chunking")


def chunking_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Stratified Chunking.
    Reads global_scan_result, image_paths, embeddings.
    Writes chunk_definitions.
    """
    logger.info("=== chunking_node START ===")

    scan = state["global_scan_result"]
    image_paths: List[str] = state["image_paths"]
    embeddings: np.ndarray = state["embeddings"]
    n = len(image_paths)

    chunk_definitions: List[Dict[str, Any]] = []
    chunk_id = 0

    cluster_labels = np.array(scan.get("cluster_labels", [0] * n))
    cluster_sizes = scan.get("cluster_sizes", {})
    cluster_densities = scan.get("cluster_densities", {})
    outlier_indices = set(scan.get("outlier_indices", []))
    near_dup_indices = set(scan.get("near_dup_indices", []))
    n_clusters = scan.get("n_clusters", 1)

    # ── 1. One chunk per major cluster ────────────────────────────────────────
    for cid in range(n_clusters):
        members = np.where(cluster_labels == cid)[0].tolist()
        if not members:
            continue

        density_info = cluster_densities.get(str(cid), {})
        size = len(members)
        total = sum(int(v) for v in cluster_sizes.values()) or 1
        pct = round(100 * size / total, 1)
        mean_sim = density_info.get("mean_intra_sim", 0.0)

        # Classify density
        if mean_sim > 0.90:
            density_label = "high-density (tight)"
        elif mean_sim > 0.75:
            density_label = "medium-density"
        else:
            density_label = "sparse (diverse)"

        chunk_definitions.append({
            "id": f"chunk_{chunk_id}",
            "label": f"cluster_{cid}",
            "type": "cluster",
            "cluster_id": cid,
            "indices": members,
            "image_paths": [image_paths[i] for i in members],
            "size": size,
            "percent_of_dataset": pct,
            "density": density_label,
            "mean_intra_sim": mean_sim,
            "rationale": (
                f"Major cluster {cid} ({pct}% of dataset). "
                f"Density: {density_label}. "
                f"Mean intra-sim={mean_sim:.3f}. "
                "Testing representativeness and internal consistency."
            ),
        })
        chunk_id += 1

    # ── 2. Outlier chunk ──────────────────────────────────────────────────────
    outlier_members = [i for i in outlier_indices if 0 <= i < n]
    # Exclude any already in near-dup chunk
    if outlier_members:
        chunk_definitions.append({
            "id": f"chunk_{chunk_id}",
            "label": "outliers",
            "type": "outlier",
            "indices": outlier_members,
            "image_paths": [image_paths[i] for i in outlier_members],
            "size": len(outlier_members),
            "percent_of_dataset": round(100 * len(outlier_members) / n, 1),
            "rationale": (
                f"Outlier region: {len(outlier_members)} samples flagged as anomalous by LOF. "
                "Inspecting for GAN artifacts, corrupted images, or label errors."
            ),
        })
        chunk_id += 1

    # ── 3. Near-duplicate chunk ───────────────────────────────────────────────
    dup_members = [i for i in near_dup_indices if 0 <= i < n]
    if dup_members:
        chunk_definitions.append({
            "id": f"chunk_{chunk_id}",
            "label": "near_duplicates",
            "type": "near_duplicate",
            "indices": dup_members,
            "image_paths": [image_paths[i] for i in dup_members],
            "size": len(dup_members),
            "percent_of_dataset": round(100 * len(dup_members) / n, 1),
            "rationale": (
                f"{len(dup_members)} images involved in near-duplicate pairs (cosine sim ≥ 0.97). "
                "Inspecting for dataset repetition and deduplication needs."
            ),
        })
        chunk_id += 1

    # ── 4. Sparse region chunk (if global silhouette is low) ──────────────────
    sil = scan.get("silhouette", 1.0)
    if sil < 0.25 and n > 20:
        # Sample from all clusters to represent the blurry boundary region
        rng = np.random.default_rng(42)
        boundary_sample_size = min(100, n // 5)
        boundary_indices = rng.choice(n, boundary_sample_size, replace=False).tolist()
        chunk_definitions.append({
            "id": f"chunk_{chunk_id}",
            "label": "boundary_region",
            "type": "boundary",
            "indices": boundary_indices,
            "image_paths": [image_paths[i] for i in boundary_indices],
            "size": len(boundary_indices),
            "percent_of_dataset": round(100 * len(boundary_indices) / n, 1),
            "rationale": (
                f"Low global silhouette ({sil:.3f}) suggests poorly separated clusters. "
                "This boundary chunk samples the ambiguous region between clusters "
                "to check for distribution blending or mode merging."
            ),
        })
        chunk_id += 1

    logger.info(f"Created {len(chunk_definitions)} stratified chunks:")
    for c in chunk_definitions:
        logger.info(f"  {c['id']} [{c['label']}]: {c['size']} images — {c['rationale'][:80]}…")

    logger.info("=== chunking_node END ===")

    return {"chunk_definitions": chunk_definitions}
