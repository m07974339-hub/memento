"""
gpt_manager.py — Drop-in replacement for QwenManager using Azure GPT (LLMClient).

Mimics QwenManager.call() interface so it can be injected into ReverseTree:
    rt.actor   = GPTManager()
    rt.critique = GPTManager()

Scaling: all GPTManager instances share ONE round-robin pool of LLMClients, built once and
reused across threads (the openai SDK client is thread-safe). Previously a brand-new
LLMClient was constructed on every call (thousands of .env walks / client objects) and every
call hit a single Azure deployment. Point the pool at multiple deployments/resources to raise
throughput:

    # Several deployments on the SAME Azure resource (shared endpoint + key):
    export AZURE_OPENAI_DEPLOYMENTS_5_mini="gpt-5-mini,gpt-5-mini-2,gpt-5-mini-3"

    # Fully separate resources (own endpoint / key / deployment per entry):
    export LLM_ENDPOINTS_JSON='[{"endpoint":"https://a...","api_key":"...","deployment":"gpt-5-mini"},
                               {"endpoint":"https://b...","api_key":"...","deployment":"gpt-5-mini"}]'

    # Cap output length (was hardcoded to 128000 — slow + TPM-hungry for short answers):
    export GPT_MAX_OUTPUT_TOKENS=16000
"""
from __future__ import annotations

import json
import os
import threading
from typing import Dict, List, Optional, Union

from llm_client import LLMClient, _load_env_file


# Default reasoning effort for gpt-5-mini. Override via env var GPT_REASONING_EFFORT.
# Allowed: "minimal" | "low" | "medium" | "high"  (Azure responses API: `reasoning.effort`)
DEFAULT_REASONING_EFFORT = os.environ.get("GPT_REASONING_EFFORT", "low")
# Cap the response length. The old hardcoded 128000 made every reasoning call slow and
# TPM-hungry; these tasks emit short JSON / prose answers.
DEFAULT_MAX_OUTPUT_TOKENS = int(os.environ.get("GPT_MAX_OUTPUT_TOKENS", "16000"))


# ── Shared, round-robin pool of LLMClients (built once, reused across all managers) ──
_POOL: List[LLMClient] = []
_POOL_LOCK = threading.Lock()
_RR_COUNTER = 0


def _build_pool() -> List[LLMClient]:
    """Construct the LLMClient pool from env (see module docstring). Called once."""
    _load_env_file()  # ensure .env is loaded before we read the pool config

    raw_json = os.environ.get("LLM_ENDPOINTS_JSON", "").strip()
    if raw_json:
        try:
            specs = json.loads(raw_json)
            pool = [
                LLMClient(
                    api_key=s.get("api_key"),
                    endpoint=s.get("endpoint"),
                    model=s.get("model"),
                    deployment=s.get("deployment"),
                    api_version=s.get("api_version"),
                )
                for s in specs
            ]
            if pool:
                print(f"[GPTManager] LLM pool: {len(pool)} endpoint(s) from LLM_ENDPOINTS_JSON")
                return pool
        except Exception as e:
            print(f"[GPTManager] Bad LLM_ENDPOINTS_JSON ({e}); falling back to single client")

    deployments = os.environ.get("AZURE_OPENAI_DEPLOYMENTS_5_mini", "").replace(",", " ").split()
    if deployments:
        pool = [LLMClient(deployment=d) for d in deployments]
        print(f"[GPTManager] LLM pool: {len(pool)} deployment(s): {', '.join(deployments)}")
        return pool

    return [LLMClient()]


def _get_client() -> LLMClient:
    """Return the next client in the shared pool (round-robin, thread-safe)."""
    global _RR_COUNTER
    if not _POOL:
        with _POOL_LOCK:
            if not _POOL:
                _POOL.extend(_build_pool())
    with _POOL_LOCK:
        client = _POOL[_RR_COUNTER % len(_POOL)]
        _RR_COUNTER += 1
    return client


class GPTManager:
    """
    Wraps LLMClient to match QwenManager.call() interface.
    - When thinking is set (True/False): returns dict {reasoning, message, full_text}
    - When thinking is None (omitted):   returns str
    """

    def __init__(self, system_prompt: str = "You are a helpful assistant.", base_urls=None, **kwargs):
        # base_urls is accepted (QwenManager-compat) but ignored; Azure GPT uses its own pool.
        self._system_prompt = system_prompt

    def call(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,           # ignored — GPT model set in LLMClient
        system_prompt: Optional[str] = None,
        thinking: Optional[bool] = None,
        max_retries: int = 2,
        **kwargs,
    ) -> Optional[Union[str, Dict[str, Optional[str]]]]:
        sys = system_prompt if system_prompt is not None else self._system_prompt

        timeout = kwargs.pop("timeout", 600) + 30  # +30s buffer regardless of caller's value
        # Reasoning effort — pop and forward (was previously dropped). Default = DEFAULT_REASONING_EFFORT.
        reasoning_effort = kwargs.pop("reasoning_effort", DEFAULT_REASONING_EFFORT)
        # Honour a caller-supplied cap if smaller, else the (env-tunable) default.
        max_output_tokens = (
            kwargs.pop("max_output_tokens", None)
            or kwargs.pop("max_tokens", None)
            or DEFAULT_MAX_OUTPUT_TOKENS
        )
        # Drop kwargs that LLMClient/Azure don't accept directly
        kwargs.pop("temperature", None)
        kwargs.pop("extra_body", None)

        client = _get_client()
        text = client.call(
            messages=messages,
            system_prompt=sys,
            max_retries=max_retries,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            **kwargs,
        )

        if thinking is not None:
            return {
                "reasoning": None,
                "message": text,
                "full_text": text,
            }
        return text
