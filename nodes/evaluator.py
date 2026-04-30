"""
nodes/evaluator.py — Node 6: Evaluator Agent

Responsibilities:
- Receive actions_planned from the Thinker
- Dispatch each action to the appropriate tool in the registry
- Return structured evidence (evaluator_outputs)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np

from state import AgentState
from tools import TOOL_REGISTRY

logger = logging.getLogger("image_eval.evaluator")


def evaluator_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Evaluator Agent.
    Reads actions_planned; dispatches to tool registry.
    Returns evaluator_outputs (accumulated via operator.add).
    """
    logger.info("=== evaluator_node START ===")

    actions_planned: List[Dict[str, Any]] = state.get("actions_planned", [])
    chunks: List[Dict[str, Any]] = state.get("chunk_definitions", [])
    embeddings: np.ndarray = state.get("embeddings")
    image_paths: List[str] = state.get("image_paths", [])
    all_labels: List[int] = state.get("global_scan_result", {}).get("cluster_labels", [])

    if embeddings is None:
        logger.error("No embeddings in state — cannot evaluate.")
        return {"evaluator_outputs": [], "actions_taken": []}

    # Build chunk lookup
    chunk_map: Dict[str, Dict] = {c["id"]: c for c in chunks}

    new_outputs: List[Dict[str, Any]] = []
    new_actions: List[Dict[str, Any]] = []

    for action in actions_planned:
        tool_name = action.get("tool", "")
        chunk_id = action.get("chunk_id", "")
        params = action.get("params", {})
        rationale = action.get("rationale", "")

        if tool_name not in TOOL_REGISTRY:
            logger.warning(f"Unknown tool '{tool_name}' — skipping.")
            continue

        # ── Resolve embeddings for this chunk ────────────────────────────────
        chunk_embeddings, chunk_labels = _get_chunk_data(
            chunk_id, chunk_map, embeddings, all_labels
        )

        if chunk_embeddings is None or len(chunk_embeddings) < 2:
            logger.warning(f"Chunk '{chunk_id}' has too few samples — skipping {tool_name}.")
            continue

        logger.info(f"Running tool={tool_name} on chunk={chunk_id} (n={len(chunk_embeddings)})…")

        # ── Execute tool ──────────────────────────────────────────────────────
        try:
            tool_fn = TOOL_REGISTRY[tool_name]
            # Pass labels to probe tool for semantic separability
            if tool_name == "probe" and chunk_labels:
                result = tool_fn(chunk_embeddings, labels=chunk_labels, **params)
            else:
                result = tool_fn(chunk_embeddings, **params)

            logger.info(f"Tool result [{tool_name}]: {str(result.get('interpretation', ''))[:200]}")
        except Exception as exc:
            logger.error(f"Tool '{tool_name}' failed on chunk '{chunk_id}': {exc}")
            result = {"tool": tool_name, "error": str(exc), "interpretation": f"Tool failed: {exc}"}

        # ── Record output ─────────────────────────────────────────────────────
        output = {
            "tool": tool_name,
            "chunk_id": chunk_id,
            "chunk_label": chunk_map.get(chunk_id, {}).get("label", chunk_id),
            "rationale": rationale,
            "result": result,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        new_outputs.append(output)

        action_record = {
            "tool": tool_name,
            "chunk_id": chunk_id,
            "timestamp": output["timestamp"],
        }
        new_actions.append(action_record)

    logger.info(f"Evaluator completed {len(new_outputs)}/{len(actions_planned)} actions.")
    logger.info("=== evaluator_node END ===")

    # These fields use operator.add reducer → they accumulate across iterations
    return {
        "evaluator_outputs": new_outputs,
        "actions_taken": new_actions,
        "actions_planned": [],   # clear planned actions after execution
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_chunk_data(
    chunk_id: str,
    chunk_map: Dict[str, Dict],
    full_embeddings: np.ndarray,
    all_labels: List[int],
):
    """Extract the embedding subset for a given chunk."""
    if chunk_id not in chunk_map:
        logger.warning(f"chunk_id='{chunk_id}' not found in chunk_map.")
        return None, None

    chunk = chunk_map[chunk_id]
    indices = chunk.get("indices", [])

    if not indices:
        return None, None

    # Guard against out-of-range indices
    n = full_embeddings.shape[0]
    valid_idx = [i for i in indices if 0 <= i < n]

    if not valid_idx:
        return None, None

    chunk_emb = full_embeddings[valid_idx]
    chunk_labels = [all_labels[i] for i in valid_idx] if all_labels else []

    return chunk_emb, chunk_labels
