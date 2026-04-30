"""
nodes/representation.py — Node 2: Representation Strategy

Responsibilities:
- Decide which embedding model to use based on planner output
- Output a concrete representation plan consumed by global_scan
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from state import AgentState
from nodes.llm_client import get_llm, invoke_with_retry, parse_json_response

logger = logging.getLogger("image_eval.representation")

_SYSTEM_PROMPT = """\
You are an expert in visual representation learning for synthetic image evaluation.
You select embedding models and strategies based on dataset characteristics.
Always respond with valid JSON only.
"""

_USER_PROMPT = """\
You must choose an embedding strategy for evaluating a synthetic image dataset.

Dataset Summary: {intent_summary}
Identified Risks: {risks_str}

Available embedding models:
- "clip" (openai/clip-vit-base-patch32):
    Best for: semantic diversity, concept coverage, text-image alignment
    Use when: evaluating semantic variety, concept distribution, diversity across categories
    
- "dino" (facebook/dino-vits8):
    Best for: fine-grained structural/texture features, patch-level analysis
    Use when: detecting GAN artifacts, texture repetition, low-level quality issues

- "clip+dino":
    Both: Run CLIP for semantic analysis AND DINO for structural analysis
    Use when: both semantic diversity AND structural quality are critical concerns

Choose the most appropriate strategy and explain your reasoning.

Respond in this exact JSON format:
{{
  "embedding_model": "clip",
  "focus_areas": [
    "What specific aspects of the embedding space to examine",
    "..."
  ],
  "rationale": "Why this model is appropriate for the identified risks",
  "analysis_priority": ["clustering", "variance", "similarity", "outlier", "distribution", "probe"]
}}

Note: "analysis_priority" is ordered list of tools — most important first.
"""


def representation_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Representation Strategy.
    Reads intent_summary and risks_identified; writes
    embedding_model and representation_plan.
    """
    logger.info("=== representation_node START ===")

    intent_summary = state.get("intent_summary", "")
    risks_identified = state.get("risks_identified", [])
    risks_str = "\n".join(f"  - {r}" for r in risks_identified)

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _USER_PROMPT.format(
                intent_summary=intent_summary,
                risks_str=risks_str,
            ),
        },
    ]

    response = invoke_with_retry(None, messages)
    raw_text = response.content if hasattr(response, "content") else str(response)
    logger.info(f"LLM response (representation): {raw_text[:300]}…")

    parsed = parse_json_response(raw_text)

    # Validate — default to clip if LLM output is unexpected
    valid_models = {"clip", "dino", "clip+dino"}
    embedding_model = parsed.get("embedding_model", "clip")
    if embedding_model not in valid_models:
        logger.warning(f"Unknown model '{embedding_model}', defaulting to 'clip'.")
        embedding_model = "clip"

    # clip+dino → clip only for now (DINO support can be added later)
    if embedding_model == "clip+dino":
        logger.info("clip+dino requested — using clip as primary (DINO is secondary).")
        embedding_model = "clip"

    representation_plan = {
        "embedding_model": embedding_model,
        "focus_areas": parsed.get("focus_areas", []),
        "rationale": parsed.get("rationale", ""),
        "analysis_priority": parsed.get(
            "analysis_priority",
            ["clustering", "variance", "similarity", "outlier", "distribution", "probe"],
        ),
    }

    logger.info(f"Chosen model: {embedding_model}")
    logger.info(f"Focus areas: {representation_plan['focus_areas']}")
    logger.info("=== representation_node END ===")

    return {
        "embedding_model": embedding_model,
        "representation_plan": representation_plan,
    }
