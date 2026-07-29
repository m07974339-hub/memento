"""
gpt_4o_mini_manager.py — Drop-in replacement for QwenManager using Azure GPT-4o-mini.

Same Azure resource as gpt-5-mini, just a different model/deployment name.
GPT-4o-mini is NOT a reasoning model, so reasoning_effort is not sent.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Union

# Include parent directory in sys.path to import llm_client from root
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from llm_client import LLMClient


class GPT4oMiniManager:
    """
    Wraps LLMClient to match QwenManager.call() interface for GPT-4o-mini.
    - When thinking is set (True/False): returns dict {reasoning, message, full_text}
    - When thinking is None (omitted):   returns str
    """

    def __init__(self, system_prompt: str = "You are a helpful assistant.", base_urls=None, **kwargs):
        # base_urls is accepted (QwenManager-compat) but ignored.
        self._system_prompt = system_prompt

    def call(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        thinking: Optional[bool] = None,
        max_retries: int = 2,
        **kwargs,
    ) -> Optional[Union[str, Dict[str, Optional[str]]]]:
        sys = system_prompt if system_prompt is not None else self._system_prompt

        timeout = kwargs.pop("timeout", 600) + 30
        # GPT-4o-mini is NOT a reasoning model — drop reasoning_effort entirely.
        kwargs.pop("reasoning_effort", None)
        # Drop kwargs that LLMClient/Azure don't accept directly
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        kwargs.pop("extra_body", None)

        client = LLMClient(system_prompt=sys, model="gpt-4o-mini")
        # Use AZURE_OPENAI_4o_MINI_DEPLOYMENT from .env if present, otherwise fallback to "gpt-4o-mini"
        client.deployment = os.environ.get("AZURE_OPENAI_4o_MINI_DEPLOYMENT", "gpt-4o-mini")

        text = client.call(
            messages=messages,
            system_prompt=sys,
            max_retries=max_retries,
            timeout=timeout,
            max_output_tokens=16384,
            **kwargs,
        )

        if thinking is not None:
            return {
                "reasoning": None,
                "message": text,
                "full_text": text,
            }
        return text
