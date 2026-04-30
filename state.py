"""
state.py — Shared AgentState for the LangGraph multi-agent image evaluator.

All nodes read from and write to this single TypedDict.
No hidden memory. No implicit behavior. Full observability.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # ─────────────────────────────────────────────────────────────────────────
    # INPUT
    # ─────────────────────────────────────────────────────────────────────────
    dataset_path: str                        # Path to image directory
    user_intent: str                         # Free-text intent from user
    dataset_metadata: Dict[str, Any]         # image count, formats, sizes

    # ─────────────────────────────────────────────────────────────────────────
    # INTENT PLANNER OUTPUT
    # ─────────────────────────────────────────────────────────────────────────
    intent_summary: str                      # Parsed dataset type + context
    risks_identified: List[str]              # Likely failure modes
    initial_hypotheses: List[str]            # Starting hypotheses to test

    # ─────────────────────────────────────────────────────────────────────────
    # REPRESENTATION STRATEGY
    # ─────────────────────────────────────────────────────────────────────────
    embedding_model: str                     # "clip", "dino", etc.
    representation_plan: Dict[str, Any]      # Model + focus areas + rationale

    # ─────────────────────────────────────────────────────────────────────────
    # GLOBAL SCAN (numpy arrays stored as Any; not serialized)
    # ─────────────────────────────────────────────────────────────────────────
    image_paths: List[str]                   # Valid image paths after scan
    embeddings: Any                          # np.ndarray [N, D]
    embeddings_summary: Dict[str, Any]       # shape, model, stats
    global_scan_result: Dict[str, Any]       # clusters, outliers, near-dups

    # ─────────────────────────────────────────────────────────────────────────
    # STRATIFIED CHUNKS
    # ─────────────────────────────────────────────────────────────────────────
    chunk_definitions: List[Dict[str, Any]]  # [{id, label, indices, rationale}]

    # ─────────────────────────────────────────────────────────────────────────
    # ReAct LOOP — these fields ACCUMULATE across iterations
    # ─────────────────────────────────────────────────────────────────────────
    hypotheses: List[str]                    # Active hypotheses (replaced each turn)
    actions_planned: List[Dict[str, Any]]    # Thinker's requested tool calls
    # Accumulated via operator.add reducer:
    actions_taken: Annotated[List[Dict[str, Any]], operator.add]
    evaluator_outputs: Annotated[List[Dict[str, Any]], operator.add]

    # ─────────────────────────────────────────────────────────────────────────
    # REFLEXION
    # ─────────────────────────────────────────────────────────────────────────
    critic_feedback: str                     # Critique of current reasoning
    reflection_count: int                    # Loop counter
    should_reflect: bool                     # Routing flag: True → Thinker

    # ─────────────────────────────────────────────────────────────────────────
    # FINAL OUTPUT
    # ─────────────────────────────────────────────────────────────────────────
    final_verdict: str                       # GOOD | BAD | MIXED | NEEDS REVIEW
    confidence_score: float                  # 0.0 – 1.0
    final_reasoning: str                     # Evidence-based explanation
    limitations: List[str]                   # What the system couldn't verify
    eval_report: Dict[str, Any]             # Full structured report


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def initial_state(dataset_path: str, user_intent: str) -> AgentState:
    """Build the starting AgentState with safe defaults."""
    return AgentState(
        dataset_path=dataset_path,
        user_intent=user_intent,
        dataset_metadata={},
        intent_summary="",
        risks_identified=[],
        initial_hypotheses=[],
        embedding_model="clip",
        representation_plan={},
        image_paths=[],
        embeddings=None,
        embeddings_summary={},
        global_scan_result={},
        chunk_definitions=[],
        hypotheses=[],
        actions_planned=[],
        actions_taken=[],
        evaluator_outputs=[],
        critic_feedback="",
        reflection_count=0,
        should_reflect=False,
        final_verdict="",
        confidence_score=0.0,
        final_reasoning="",
        limitations=[],
        eval_report={},
    )
