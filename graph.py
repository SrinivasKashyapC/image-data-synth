"""
graph.py — LangGraph StateGraph wiring for the multi-agent image evaluator.

Flow:
  START
    → intent_planner
    → representation
    → global_scan
    → chunking
    → thinker          ←──────────────────────────────────────────┐
    → evaluator                                                    │
    → critic  ── should_reflect=True, count < MAX ────────────────┘
             └── should_reflect=False  → judge → END
"""

from __future__ import annotations

import os
import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph

from state import AgentState
from nodes.intent_planner import intent_planner_node
from nodes.representation import representation_node
from nodes.global_scan import global_scan_node
from nodes.chunking import chunking_node
from nodes.thinker import thinker_node
from nodes.evaluator import evaluator_node
from nodes.critic import critic_node
from nodes.judge import judge_node

logger = logging.getLogger("image_eval.graph")

MAX_REFLECTIONS = int(os.getenv("MAX_REFLECTIONS", "3"))


# ─────────────────────────────────────────────────────────────────────────────
# Conditional edge router
# ─────────────────────────────────────────────────────────────────────────────

def route_after_critic(
    state: AgentState,
) -> Literal["thinker", "judge"]:
    """
    Route after the Critic node:
    - If critic says reflect AND we haven't hit the cap → back to Thinker
    - Otherwise → Judge
    """
    should_reflect = state.get("should_reflect", False)
    reflection_count = state.get("reflection_count", 0)

    if should_reflect and reflection_count < MAX_REFLECTIONS:
        logger.info(
            f"Routing: CRITIC → THINKER (reflection {reflection_count}/{MAX_REFLECTIONS})"
        )
        return "thinker"

    logger.info(f"Routing: CRITIC → JUDGE (finalize after {reflection_count} reflections)")
    return "judge"


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph StateGraph."""

    graph = StateGraph(AgentState)

    # ── Register all nodes ────────────────────────────────────────────────────
    graph.add_node("intent_planner", intent_planner_node)
    graph.add_node("representation", representation_node)
    graph.add_node("global_scan", global_scan_node)
    graph.add_node("chunking", chunking_node)
    graph.add_node("thinker", thinker_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("critic", critic_node)
    graph.add_node("judge", judge_node)

    # ── Linear pipeline: START → intent_planner → ... → chunking → thinker ──
    graph.add_edge(START, "intent_planner")
    graph.add_edge("intent_planner", "representation")
    graph.add_edge("representation", "global_scan")
    graph.add_edge("global_scan", "chunking")
    graph.add_edge("chunking", "thinker")

    # ── ReAct loop: thinker → evaluator → critic ──────────────────────────────
    graph.add_edge("thinker", "evaluator")
    graph.add_edge("evaluator", "critic")

    # ── Conditional edge: critic → thinker (reflect) OR critic → judge (done) ─
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "thinker": "thinker",
            "judge": "judge",
        },
    )

    # ── Terminal edge ─────────────────────────────────────────────────────────
    graph.add_edge("judge", END)

    return graph


def compile_graph():
    """Build and compile the graph. Returns the runnable app."""
    graph = build_graph()
    app = graph.compile()
    logger.info("LangGraph compiled successfully.")
    return app
