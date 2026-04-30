"""
nodes/thinker.py — Node 5: Thinker Agent (ReAct Core)

Responsibilities:
- Observe full current state (global scan + chunk summaries + evidence so far)
- Reason about what to investigate next
- Select concrete tool actions (does NOT execute them)

Pattern: Observation → Reasoning → Action Selection
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from state import AgentState
from nodes.llm_client import get_llm, invoke_with_retry, parse_json_response

logger = logging.getLogger("image_eval.thinker")

_SYSTEM_PROMPT = """\
You are a ReAct agent evaluating the quality of a synthetic image dataset.
Your role is to REASON about what you observe and DECIDE what to investigate next.
You do NOT execute tools yourself — you select which tools to call and on which chunks.

Always respond with valid JSON only.
"""

_USER_PROMPT = """\
=== CURRENT STATE ===

Intent: {intent_summary}
Identified Risks: {risks_str}
Reflection #{reflection_count}

--- Global Scan Summary ---
{embeddings_summary_str}

--- Chunk Definitions ---
{chunks_str}

--- Active Hypotheses ---
{hypotheses_str}

--- Evidence Gathered So Far ---
{evidence_str}

--- Critic Feedback (if any) ---
{critic_feedback}

=== YOUR TASK ===

1. OBSERVE: What do you see in the current evidence? What patterns stand out?
2. REASON: What do these observations mean for dataset quality? 
   Which hypotheses are supported or refuted?
3. ACT: Which tools should run next, and on which chunks?
   - Choose 2–4 actions. Do not repeat actions already taken with the same parameters.
   - Use chunk IDs from the Chunk Definitions above.
   - If evidence is already sufficient for a hypothesis, skip that hypothesis.

Available tools: clustering, similarity, variance, outlier, distribution, probe

Respond in this exact JSON format:
{{
  "observation": "What I observe from current evidence...",
  "reasoning": "What this means for dataset quality and which hypotheses are supported/refuted...",
  "updated_hypotheses": [
    "Refined hypothesis 1 based on evidence",
    "New hypothesis 2 that emerged from observations"
  ],
  "actions_planned": [
    {{
      "tool": "clustering",
      "chunk_id": "chunk_0",
      "params": {{}},
      "rationale": "Why this action, on this chunk"
    }},
    {{
      "tool": "variance",
      "chunk_id": "chunk_1",
      "params": {{}},
      "rationale": "..."
    }}
  ]
}}
"""


def thinker_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Thinker (ReAct Core).
    Reads full state; writes updated hypotheses and actions_planned.
    """
    logger.info("=== thinker_node START ===")

    # ── Build context strings ─────────────────────────────────────────────────
    risks_str = "\n".join(f"  - {r}" for r in state.get("risks_identified", []))

    embeddings_summary = state.get("embeddings_summary", {})
    embeddings_summary_str = json.dumps(embeddings_summary, indent=2)

    chunks = state.get("chunk_definitions", [])
    chunks_str = _format_chunks(chunks)

    hypotheses = state.get("hypotheses") or state.get("initial_hypotheses", [])
    hypotheses_str = "\n".join(f"  {i+1}. {h}" for i, h in enumerate(hypotheses))

    prev_outputs = state.get("evaluator_outputs", [])
    evidence_str = _format_evidence(prev_outputs)

    critic_feedback = state.get("critic_feedback", "No prior reflection.")
    reflection_count = state.get("reflection_count", 0)

    # ── LLM Call ──────────────────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _USER_PROMPT.format(
                intent_summary=state.get("intent_summary", ""),
                risks_str=risks_str,
                reflection_count=reflection_count,
                embeddings_summary_str=embeddings_summary_str,
                chunks_str=chunks_str,
                hypotheses_str=hypotheses_str,
                evidence_str=evidence_str,
                critic_feedback=critic_feedback,
            ),
        },
    ]

    response = invoke_with_retry(None, messages)
    raw_text = response.content if hasattr(response, "content") else str(response)
    logger.info(f"Thinker LLM response: {raw_text[:400]}…")

    parsed = parse_json_response(raw_text)

    observation = parsed.get("observation", "")
    reasoning = parsed.get("reasoning", "")
    updated_hypotheses = parsed.get("updated_hypotheses", hypotheses)
    actions_planned = parsed.get("actions_planned", [])

    # ── Validate actions (ensure required fields) ─────────────────────────────
    valid_tools = {"clustering", "similarity", "variance", "outlier", "distribution", "probe"}
    valid_chunk_ids = {c["id"] for c in chunks}
    cleaned_actions: List[Dict[str, Any]] = []

    for action in actions_planned:
        tool = action.get("tool", "")
        chunk_id = action.get("chunk_id", "")
        if tool not in valid_tools:
            logger.warning(f"Thinker requested unknown tool '{tool}' — skipping.")
            continue
        if chunk_id not in valid_chunk_ids:
            # If thinker hallucinated chunk id, use the first chunk
            logger.warning(f"Unknown chunk_id '{chunk_id}' — using chunk_0.")
            chunk_id = chunks[0]["id"] if chunks else "chunk_0"
        cleaned_actions.append({
            "tool": tool,
            "chunk_id": chunk_id,
            "params": action.get("params", {}),
            "rationale": action.get("rationale", ""),
        })

    logger.info(f"Observation: {observation[:150]}")
    logger.info(f"Actions planned: {[a['tool'] for a in cleaned_actions]}")
    logger.info("=== thinker_node END ===")

    return {
        "hypotheses": updated_hypotheses,
        "actions_planned": cleaned_actions,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_chunks(chunks: List[Dict]) -> str:
    if not chunks:
        return "  (none)"
    lines = []
    for c in chunks:
        lines.append(
            f"  {c['id']} [{c['label']}] — {c['size']} images, type={c['type']}. "
            f"Rationale: {c.get('rationale', '')[:100]}"
        )
    return "\n".join(lines)


def _format_evidence(outputs: List[Dict]) -> str:
    if not outputs:
        return "  (no evidence gathered yet)"
    lines = []
    for i, ev in enumerate(outputs):
        tool = ev.get("tool", "?")
        chunk = ev.get("chunk_id", "?")
        interp = ev.get("result", {}).get("interpretation", "no interpretation")
        lines.append(f"  [{i+1}] tool={tool} on chunk={chunk}: {str(interp)[:200]}")
    return "\n".join(lines)
