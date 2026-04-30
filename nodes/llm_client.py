"""
nodes/llm_client.py — Shared LLM factory with free-model cascade fallback.

Tries each model in FREE_MODEL_CASCADE in order until one succeeds.
Handles 429 (rate limit), 404 (model not found), 402 (credits) gracefully.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Free model cascade — tried top to bottom until one works
# ─────────────────────────────────────────────────────────────────────────────
FREE_MODEL_CASCADE: List[str] = [
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "google/gemma-4-31b-it:free",
    "openai/gpt-oss-120b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "nvidia/nemotron-nano-9b-v2:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
    "google/gemma-4-26b-a4b-it:free",
    "minimax/minimax-m2.5:free",
    "allenai/olmo-3.1-32b-instruct:free",
    "poolside/laguna-m.1:free",
    "poolside/laguna-xs.2:free",
    "meta-llama/llama-3.1-8b-instruct",   # very cheap fallback (~$0.02/M)
    "mistralai/mistral-nemo",              # very cheap fallback (~$0.02/M)
]

# Errors that mean "try the next model"
_SKIP_CODES = {"404", "402", "401"}
# Errors that mean "wait and retry the same model"
_RETRY_CODES = {"429", "503", "500", "502"}


def get_llm(model: str, temperature: float | None = None) -> ChatOpenAI:
    """Return a ChatOpenAI client for a specific model slug."""
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and fill in your key."
        )

    temp = temperature if temperature is not None else float(
        os.getenv("LLM_TEMPERATURE", "0.1")
    )

    return ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temp,
        max_tokens=2048,
        default_headers={
            "HTTP-Referer": "https://github.com/image-eval",
            "X-Title": "Synthetic Image Dataset Evaluator",
        },
    )


def invoke_with_retry(
    _unused_llm,          # kept for backward compat — ignored
    messages: list,
    temperature: float | None = None,
    max_retries_per_model: int = 2,
) -> Any:
    """
    Try each model in FREE_MODEL_CASCADE in order.
    - 404 / 402 / 401  → skip immediately to next model
    - 429 / 503 / 5xx  → wait with backoff, retry same model up to max_retries_per_model
    - Any other error  → skip to next model

    Returns the first successful response, or raises if all models are exhausted.
    """
    # Allow env override to push a preferred model to the front
    env_model = os.getenv("OPENROUTER_MODEL", "")
    cascade = list(FREE_MODEL_CASCADE)
    if env_model and env_model not in cascade:
        cascade.insert(0, env_model)
    elif env_model and env_model in cascade:
        cascade.remove(env_model)
        cascade.insert(0, env_model)

    errors_seen: List[str] = []

    for model_slug in cascade:
        llm = get_llm(model_slug, temperature=temperature)
        delay = 8

        for attempt in range(max_retries_per_model):
            try:
                logger.info(f"Trying model: {model_slug} (attempt {attempt+1})")
                result = llm.invoke(messages)
                logger.info(f"SUCCESS with model: {model_slug}")
                return result

            except Exception as exc:
                err_str = str(exc)
                code = _extract_code(err_str)

                if code in _SKIP_CODES:
                    logger.warning(f"Model {model_slug} unavailable (code={code}) — skipping.")
                    errors_seen.append(f"{model_slug}: {code}")
                    break  # try next model immediately

                elif code in _RETRY_CODES:
                    if attempt < max_retries_per_model - 1:
                        wait = min(delay * (2 ** attempt), 45)
                        logger.warning(
                            f"Rate limited on {model_slug} (code={code}). "
                            f"Waiting {wait}s before retry {attempt+2}/{max_retries_per_model}..."
                        )
                        time.sleep(wait)
                        continue
                    else:
                        logger.warning(f"Model {model_slug} exhausted retries — skipping.")
                        errors_seen.append(f"{model_slug}: rate-limited")
                        break

                else:
                    # Unknown error — log and try next model
                    logger.warning(f"Model {model_slug} error: {err_str[:120]} — skipping.")
                    errors_seen.append(f"{model_slug}: {err_str[:80]}")
                    break

    raise RuntimeError(
        f"All models in cascade failed. Errors:\n" + "\n".join(errors_seen)
    )


def _extract_code(err_str: str) -> str:
    """Extract HTTP status code string from error message."""
    for code in ["404", "402", "401", "429", "503", "500", "502"]:
        if code in err_str:
            return code
    return "unknown"


def parse_json_response(text: str) -> Dict[str, Any]:
    """
    Robustly extract a JSON object from an LLM response.
    Tries: direct parse → markdown block → first brace block → raw fallback.
    """
    text = text.strip()

    # Strip Qwen3 <think>...</think> reasoning blocks before parsing
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        try:
            return json.loads(md_match.group(1))
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return {"raw": text, "_parse_error": True}
