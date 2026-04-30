"""
nodes/intent_planner.py — Node 1: Intent + Strategy Planner (LLM)

Responsibilities:
- Understand dataset type from metadata + user intent
- Identify failure modes and risks to investigate
- Generate initial hypotheses to drive the ReAct loop
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

from state import AgentState
from nodes.llm_client import get_llm, invoke_with_retry, parse_json_response
from utils.embeddings import load_images_from_directory

logger = logging.getLogger("image_eval.intent_planner")

_SYSTEM_PROMPT = """\
You are an expert in synthetic image dataset quality evaluation.
You reason carefully about dataset characteristics before recommending analysis strategies.
Always respond with valid JSON only — no markdown, no commentary outside the JSON block.
"""

_USER_PROMPT = """\
A synthetic image dataset is being evaluated.

Dataset Path: {dataset_path}
Dataset Metadata:
{metadata_str}

User Intent: "{user_intent}"

Your task:
1. Identify what TYPE of synthetic dataset this likely is (faces, medical, objects, scenes, etc.)
2. List the most likely quality failure modes to investigate (e.g., mode collapse, low diversity,
   distribution shift, near-duplicates, GAN artifacts, label inconsistency)
3. Propose 3–5 concrete, testable hypotheses about this dataset's quality

Respond in this exact JSON format:
{{
  "intent_summary": "One concise paragraph describing the dataset type and evaluation context.",
  "risks_identified": [
    "Risk 1: brief description",
    "Risk 2: brief description"
  ],
  "initial_hypotheses": [
    "Hypothesis 1: Testable statement about a specific quality concern",
    "Hypothesis 2: ...",
    "Hypothesis 3: ..."
  ]
}}
"""


def intent_planner_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Intent + Strategy Planner.
    Reads dataset_path and user_intent; writes intent_summary,
    risks_identified, initial_hypotheses, dataset_metadata.
    """
    logger.info("=== intent_planner_node START ===")

    dataset_path = state["dataset_path"]
    user_intent = state.get("user_intent", "Evaluate this synthetic image dataset.")

    # ── Collect dataset metadata ───────────────────────────────────────────────
    metadata = _collect_metadata(dataset_path)
    logger.info(f"Metadata collected: {metadata}")

    metadata_str = "\n".join(f"  {k}: {v}" for k, v in metadata.items())

    # ── Call LLM ──────────────────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _USER_PROMPT.format(
                dataset_path=dataset_path,
                metadata_str=metadata_str,
                user_intent=user_intent,
            ),
        },
    ]

    response = invoke_with_retry(None, messages)
    raw_text = response.content if hasattr(response, "content") else str(response)
    logger.info(f"LLM response (intent_planner): {raw_text[:300]}…")

    parsed = parse_json_response(raw_text)

    intent_summary = parsed.get("intent_summary", "Unknown dataset type.")
    risks_identified = parsed.get("risks_identified", ["Unable to identify risks."])
    initial_hypotheses = parsed.get("initial_hypotheses", [])

    logger.info(f"Intent: {intent_summary[:100]}")
    logger.info(f"Risks: {risks_identified}")
    logger.info(f"Hypotheses: {initial_hypotheses}")
    logger.info("=== intent_planner_node END ===")

    return {
        "dataset_metadata": metadata,
        "intent_summary": intent_summary,
        "risks_identified": risks_identified,
        "initial_hypotheses": initial_hypotheses,
        "hypotheses": initial_hypotheses,  # seed the active hypotheses list
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _collect_metadata(dataset_path: str) -> Dict[str, Any]:
    """Quickly scan the dataset directory for basic metadata."""
    try:
        image_paths = load_images_from_directory(dataset_path)
    except Exception as exc:
        return {"error": str(exc)}

    extensions: Dict[str, int] = {}
    total_bytes = 0

    for p in image_paths:
        ext = Path(p).suffix.lower()
        extensions[ext] = extensions.get(ext, 0) + 1
        try:
            total_bytes += os.path.getsize(p)
        except OSError:
            pass

    return {
        "image_count": len(image_paths),
        "extensions": extensions,
        "total_size_mb": round(total_bytes / (1024 ** 2), 2),
        "avg_size_kb": round(total_bytes / max(len(image_paths), 1) / 1024, 2),
    }
