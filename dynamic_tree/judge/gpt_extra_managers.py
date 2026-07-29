"""
gpt_extra_managers.py — Two additional Azure LLM-judge managers, mirroring the existing
GPT4oMiniManager / GPTManager QwenManager-compatible .call() interface:

  * GPT4oManager  -> full GPT-4o   (non-reasoning). Deployment: AZURE_OPENAI_4o_DEPLOYMENT
  * GPT54Manager  -> GPT-5.4       (reasoning; forwards reasoning_effort). Deployment: AZURE_OPENAI_5_DEPLOYMENT

Both reuse the shared Azure resource (AZURE_OPENAI_KEY_5_mini / AZURE_OPENAI_ENDPOINT /
AZURE_OPENAI_API_VERSION) — only the deployment name differs. LLMClient.call() tries the
responses API first and falls back to chat.completions, so it handles both a reasoning
model (gpt-5.4, reasoning_effort forwarded) and a non-reasoning one (gpt-4o) transparently.

Interface (QwenManager-compatible):
  - thinking is not None -> returns dict {reasoning, message, full_text}
  - thinking is None     -> returns str
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Union

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from llm_client import LLMClient, _load_env_file

# Ensure the .env (with the new AZURE_OPENAI_4o_DEPLOYMENT / AZURE_OPENAI_5_DEPLOYMENT
# vars) is loaded before any manager constructs a client.
_load_env_file()

DEFAULT_MAX_OUTPUT_TOKENS = int(os.environ.get("GPT_MAX_OUTPUT_TOKENS", "16384"))
DEFAULT_REASONING_EFFORT = os.environ.get("GPT_REASONING_EFFORT", "medium")


class GPT4oManager:
    """Azure GPT-4o judge (non-reasoning). Deployment: AZURE_OPENAI_4o_DEPLOYMENT."""

    def __init__(self, system_prompt: str = "You are a helpful assistant.", base_urls=None, **kwargs):
        self._system_prompt = system_prompt

    def call(self, messages: List[Dict[str, str]], model: Optional[str] = None,
             system_prompt: Optional[str] = None, thinking: Optional[bool] = None,
             max_retries: int = 2, **kwargs) -> Optional[Union[str, Dict[str, Optional[str]]]]:
        sys_p = system_prompt if system_prompt is not None else self._system_prompt
        timeout = kwargs.pop("timeout", 600) + 30
        kwargs.pop("reasoning_effort", None)  # GPT-4o is NOT a reasoning model
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        kwargs.pop("extra_body", None)

        # Pass deployment into the constructor so the init-time resolution (and its
        # log line) are correct — avoids the fragile post-construction override, which
        # otherwise leaves __init__ defaulting to AZURE_OPENAI_DEPLOYMENT_5_mini first.
        client = LLMClient(
            system_prompt=sys_p, model="gpt-4o",
            deployment=os.environ.get("AZURE_OPENAI_4o_DEPLOYMENT", "gpt-4o"),
        )

        text = client.call(
            messages=messages, system_prompt=sys_p, max_retries=max_retries,
            timeout=timeout, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, **kwargs,
        )
        if thinking is not None:
            return {"reasoning": None, "message": text, "full_text": text}
        return text


class GPT54Manager:
    """Azure GPT-5.4 judge (reasoning model). Deployment: AZURE_OPENAI_5_DEPLOYMENT."""

    def __init__(self, system_prompt: str = "You are a helpful assistant.", base_urls=None, **kwargs):
        self._system_prompt = system_prompt

    def call(self, messages: List[Dict[str, str]], model: Optional[str] = None,
             system_prompt: Optional[str] = None, thinking: Optional[bool] = None,
             max_retries: int = 2, **kwargs) -> Optional[Union[str, Dict[str, Optional[str]]]]:
        sys_p = system_prompt if system_prompt is not None else self._system_prompt
        timeout = kwargs.pop("timeout", 600) + 30
        reasoning_effort = kwargs.pop("reasoning_effort", DEFAULT_REASONING_EFFORT)
        max_out = (kwargs.pop("max_output_tokens", None)
                   or kwargs.pop("max_tokens", None)
                   or DEFAULT_MAX_OUTPUT_TOKENS)
        kwargs.pop("temperature", None)
        kwargs.pop("extra_body", None)

        client = LLMClient(
            system_prompt=sys_p, model="gpt-5.4",
            deployment=os.environ.get("AZURE_OPENAI_5_DEPLOYMENT", "gpt-5.4"),
        )

        text = client.call(
            messages=messages, system_prompt=sys_p, max_retries=max_retries,
            timeout=timeout, reasoning_effort=reasoning_effort,
            max_output_tokens=max_out, **kwargs,
        )
        if thinking is not None:
            return {"reasoning": None, "message": text, "full_text": text}
        return text
