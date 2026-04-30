"""
nodes/judge.py — Node 8: Final Judge

Responsibilities:
- Synthesize ALL evidence from the ReAct loop
- Produce a final evidence-based verdict: GOOD | BAD | MIXED | NEEDS REVIEW
- Include confidence score and limitations
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from state import AgentState
from nodes.llm_client import get_llm, invoke_with_retry, parse_json_response

logger = logging.getLogger("image_eval.judge")

VALID_VERDICTS = {"GOOD", "BAD", "MIXED", "NEEDS REVIEW"}

_SYSTEM_PROMPT = """\
You are the final arbiter of synthetic image dataset quality.
You synthesize all gathered evidence and deliver a well-justified, calibrated verdict.
You acknowledge uncertainty honestly and never overstate confidence.
Always respond with valid JSON only.
"""

_USER_PROMPT = """\
=== COMPLETE EVALUATION DOSSIER ===

Dataset: {dataset_path}
User Intent: {user_intent}
Reflection Loops Completed: {reflection_count}

--- Intent Analysis ---
{intent_summary}

--- Risks Identified ---
{risks_str}

--- Final Hypotheses ---
{hypotheses_str}

--- Complete Evidence Record ---
{evidence_str}

--- Final Critic Feedback ---
{critic_feedback}

=== YOUR VERDICT TASK ===

Based on ALL evidence above, produce a final evaluation verdict.

Verdict options:
- GOOD: Dataset is high quality, diverse, low duplication, suitable for training
- BAD: Dataset has critical quality failures making it unsuitable as-is
- MIXED: Some portions are high quality, others have significant issues
- NEEDS REVIEW: Evidence is conflicting or insufficient — human review needed

Be specific. Cite actual evidence (tool names, numbers, interpretations).
Do NOT make up data not present in the evidence record.

Respond in this exact JSON format:
{{
  "final_verdict": "GOOD | BAD | MIXED | NEEDS REVIEW",
  "confidence_score": 0.0,
  "final_reasoning": "Multi-paragraph evidence-based explanation of the verdict.",
  "key_evidence": [
    "Evidence item 1: specific finding from tool X on chunk Y",
    "Evidence item 2: ...",
    "..."
  ],
  "positive_findings": [
    "What the dataset does well"
  ],
  "critical_issues": [
    "Critical problems found (empty list if verdict is GOOD)"
  ],
  "limitations": [
    "What this evaluation could not verify",
    "..."
  ],
  "recommendations": [
    "Actionable recommendation 1",
    "..."
  ]
}}
"""


def judge_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node: Final Judge.
    Reads full state; writes final_verdict, confidence_score,
    final_reasoning, limitations, eval_report.
    """
    logger.info("=== judge_node START ===")

    hypotheses = state.get("hypotheses") or state.get("initial_hypotheses", [])
    evaluator_outputs = state.get("evaluator_outputs", [])
    risks_identified = state.get("risks_identified", [])

    # ── Build context ──────────────────────────────────────────────────────────
    risks_str = "\n".join(f"  - {r}" for r in risks_identified)
    hypotheses_str = "\n".join(f"  {i+1}. {h}" for i, h in enumerate(hypotheses))
    evidence_str = _format_full_evidence(evaluator_outputs)

    # ── LLM Call ──────────────────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _USER_PROMPT.format(
                dataset_path=state.get("dataset_path", ""),
                user_intent=state.get("user_intent", ""),
                reflection_count=state.get("reflection_count", 0),
                intent_summary=state.get("intent_summary", ""),
                risks_str=risks_str,
                hypotheses_str=hypotheses_str,
                evidence_str=evidence_str,
                critic_feedback=state.get("critic_feedback", "No critic feedback."),
            ),
        },
    ]

    response = invoke_with_retry(None, messages)
    raw_text = response.content if hasattr(response, "content") else str(response)
    logger.info(f"Judge LLM response: {raw_text[:600]}…")

    parsed = parse_json_response(raw_text)

    # ── Extract and validate verdict ───────────────────────────────────────────
    final_verdict = str(parsed.get("final_verdict", "NEEDS REVIEW")).strip().upper()
    if final_verdict not in VALID_VERDICTS:
        logger.warning(f"Invalid verdict '{final_verdict}' — defaulting to NEEDS REVIEW.")
        final_verdict = "NEEDS REVIEW"

    raw_confidence = parsed.get("confidence_score", 0.5)
    try:
        confidence_score = float(raw_confidence)
        confidence_score = max(0.0, min(1.0, confidence_score))
    except (ValueError, TypeError):
        confidence_score = 0.5

    final_reasoning = parsed.get("final_reasoning", "")
    key_evidence = parsed.get("key_evidence", [])
    positive_findings = parsed.get("positive_findings", [])
    critical_issues = parsed.get("critical_issues", [])
    limitations = parsed.get("limitations", [])
    recommendations = parsed.get("recommendations", [])

    # ── Build full report ──────────────────────────────────────────────────────
    eval_report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_path": state.get("dataset_path", ""),
        "user_intent": state.get("user_intent", ""),
        "final_verdict": final_verdict,
        "confidence_score": round(confidence_score, 3),
        "final_reasoning": final_reasoning,
        "key_evidence": key_evidence,
        "positive_findings": positive_findings,
        "critical_issues": critical_issues,
        "limitations": limitations,
        "recommendations": recommendations,
        "evaluation_metadata": {
            "reflection_loops": state.get("reflection_count", 0),
            "tools_executed": len(evaluator_outputs),
            "embedding_model": state.get("embedding_model", "clip"),
            "n_images": state.get("embeddings_summary", {}).get("n_images", 0),
            "n_clusters": state.get("embeddings_summary", {}).get("n_clusters", 0),
        },
        "full_evidence": evaluator_outputs,
    }

    logger.info(f"FINAL VERDICT: {final_verdict} (confidence={confidence_score:.2f})")
    logger.info(f"Key evidence points: {len(key_evidence)}")
    logger.info("=== judge_node END ===")

    return {
        "final_verdict": final_verdict,
        "confidence_score": confidence_score,
        "final_reasoning": final_reasoning,
        "limitations": limitations,
        "eval_report": eval_report,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_full_evidence(outputs: List[Dict]) -> str:
    if not outputs:
        return "  (no evidence gathered)"
    lines = []
    for i, ev in enumerate(outputs):
        tool = ev.get("tool", "?")
        chunk = ev.get("chunk_id", "?")
        chunk_label = ev.get("chunk_label", "")
        result = ev.get("result", {})
        interp = result.get("interpretation", "(no interpretation)")
        # Include key numeric results if available
        nums = _extract_key_numbers(tool, result)
        lines.append(
            f"  [{i+1}] {tool} on {chunk} ({chunk_label}):\n"
            f"      Interpretation: {interp}\n"
            f"      Key numbers: {nums}"
        )
    return "\n".join(lines)


def _extract_key_numbers(tool: str, result: Dict) -> str:
    mapping = {
        "clustering": ["n_clusters", "silhouette_score", "imbalance_ratio"],
        "similarity": ["mean_similarity", "near_dup_ratio"],
        "variance": ["dims_for_90pct_variance", "effective_rank", "explained_variance_top10"],
        "outlier": ["outlier_ratio"],
        "distribution": ["coverage_ratio", "density_entropy_normalized", "peak_density_ratio"],
        "probe": ["probe_accuracy", "lift_over_chance"],
    }
    keys = mapping.get(tool, [])
    parts = []
    for k in keys:
        if k in result:
            parts.append(f"{k}={result[k]}")
    return ", ".join(parts) if parts else "n/a"
