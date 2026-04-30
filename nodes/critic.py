"""
nodes/critic.py — Node 7: Critic / Reflection Node (Reflexion pattern)

Responsibilities:
- Critically evaluate reasoning quality and evidence alignment
- Detect missing checks or logical contradictions
- Decide whether to loop back (should_reflect=True) or finalize (should_reflect=False)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

from state import AgentState
from nodes.llm_client import get_llm, invoke_with_retry, parse_json_response

logger = logging.getLogger("image_eval.critic")

MAX_REFLECTIONS = int(os.getenv("MAX_REFLECTIONS", "3"))

_SYSTEM_PROMPT = """\
You are a rigorous scientific critic reviewing the quality of a synthetic image dataset evaluation.
Your job is to find weaknesses in the current reasoning and evidence — not to be harsh, but to
ensure the final verdict is well-supported and reliable.
Always respond with valid JSON only.
"""

_USER_PROMPT = """\
=== EVALUATION STATE TO CRITIQUE ===

Dataset Intent: {intent_summary}
Identified Risks: {risks_str}
Current Hypotheses: {hypotheses_str}

--- Evidence Gathered ---
{evidence_str}

--- Actions Taken (summary) ---
{actions_summary}

Reflection Count: {reflection_count} / {max_reflections}

=== YOUR CRITIQUE TASK ===

Evaluate the current state of the evaluation:

1. REASONING QUALITY: Is the reasoning logically sound and well-evidenced?
2. EVIDENCE GAPS: Are there risks or hypotheses that have NOT been tested yet?
3. CONTRADICTIONS: Is any evidence contradicting other evidence or the hypotheses?
4. COVERAGE: Have all chunk types (clusters, outliers, near-dups) been analyzed adequately?
5. CONFIDENCE: Is there enough evidence to reach a reliable final verdict?

DECISION RULE:
- should_reflect = true: if there are significant evidence gaps, contradictions, OR untested risks
- should_reflect = false: if evidence is sufficient and reasoning is coherent
- ALWAYS set should_reflect = false if reflection_count >= {max_reflections}

Respond in this exact JSON format:
{{
  "critique": "Overall assessment of the current reasoning and evidence quality.",
  "evidence_gaps": [
    "Gap 1: what is missing",
    "Gap 2: ..."
  ],
  "contradictions": [
    "Contradiction 1: ...",
    "..."
  ],
  "reasoning_quality": "high | medium | low",
  "untested_risks": ["Risk that hasn't been investigated yet", "..."],
  "should_reflect": true,
  "reflection_rationale": "Why another reflection loop is (or is not) needed."
}}
"""


def critic_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Critic / Reflexion.
    Reads full state; writes critic_feedback, should_reflect, reflection_count.
    """
    logger.info("=== critic_node START ===")

    reflection_count = state.get("reflection_count", 0)
    hypotheses = state.get("hypotheses") or state.get("initial_hypotheses", [])
    risks_identified = state.get("risks_identified", [])
    evaluator_outputs = state.get("evaluator_outputs", [])

    # ── Force finalization if max reflections reached ──────────────────────────
    if reflection_count >= MAX_REFLECTIONS:
        logger.info(f"Max reflections ({MAX_REFLECTIONS}) reached — forcing finalization.")
        return {
            "critic_feedback": (
                f"Maximum reflections ({MAX_REFLECTIONS}) reached. "
                "Finalizing with current evidence."
            ),
            "should_reflect": False,
            "reflection_count": reflection_count,
        }

    # ── Build prompt context ───────────────────────────────────────────────────
    risks_str = "\n".join(f"  - {r}" for r in risks_identified)
    hypotheses_str = "\n".join(f"  {i+1}. {h}" for i, h in enumerate(hypotheses))
    evidence_str = _format_evidence(evaluator_outputs)
    actions_summary = _format_actions_summary(evaluator_outputs)

    # ── LLM Call ──────────────────────────────────────────────────────────────
    llm = get_llm(temperature=0.0)  # critic needs to be deterministic
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _USER_PROMPT.format(
                intent_summary=state.get("intent_summary", ""),
                risks_str=risks_str,
                hypotheses_str=hypotheses_str,
                evidence_str=evidence_str,
                actions_summary=actions_summary,
                reflection_count=reflection_count,
                max_reflections=MAX_REFLECTIONS,
            ),
        },
    ]

    response = invoke_with_retry(None, messages)
    raw_text = response.content if hasattr(response, "content") else str(response)
    logger.info(f"Critic LLM response: {raw_text[:400]}…")

    parsed = parse_json_response(raw_text)

    critique = parsed.get("critique", "")
    evidence_gaps = parsed.get("evidence_gaps", [])
    contradictions = parsed.get("contradictions", [])
    reasoning_quality = parsed.get("reasoning_quality", "medium")
    untested_risks = parsed.get("untested_risks", [])
    should_reflect = bool(parsed.get("should_reflect", False))
    reflection_rationale = parsed.get("reflection_rationale", "")

    # ── Safety check ──────────────────────────────────────────────────────────
    if reflection_count + 1 >= MAX_REFLECTIONS:
        should_reflect = False

    new_reflection_count = reflection_count + 1 if should_reflect else reflection_count

    critic_feedback = (
        f"[Reflection {reflection_count + 1}] "
        f"Quality: {reasoning_quality}. "
        f"Critique: {critique} "
        f"Gaps: {evidence_gaps}. "
        f"Contradictions: {contradictions}. "
        f"Untested: {untested_risks}. "
        f"Decision: {'REFLECT' if should_reflect else 'FINALIZE'} — {reflection_rationale}"
    )

    logger.info(f"Critic decision: should_reflect={should_reflect} (count={new_reflection_count})")
    logger.info(f"Reasoning quality: {reasoning_quality}")
    logger.info("=== critic_node END ===")

    return {
        "critic_feedback": critic_feedback,
        "should_reflect": should_reflect,
        "reflection_count": new_reflection_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_evidence(outputs: List[Dict]) -> str:
    if not outputs:
        return "  (no evidence gathered yet)"
    lines = []
    for i, ev in enumerate(outputs):
        tool = ev.get("tool", "?")
        chunk = ev.get("chunk_id", "?")
        result = ev.get("result", {})
        interp = result.get("interpretation", "(no interpretation)")
        lines.append(f"  [{i+1}] {tool} on {chunk}:\n    {interp}")
    return "\n".join(lines)


def _format_actions_summary(outputs: List[Dict]) -> str:
    if not outputs:
        return "  (none)"
    seen = set()
    lines = []
    for ev in outputs:
        key = f"{ev.get('tool', '?')}:{ev.get('chunk_id', '?')}"
        if key not in seen:
            seen.add(key)
            lines.append(f"  - {key}")
    return "\n".join(lines)
