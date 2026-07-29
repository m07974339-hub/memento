"""
qwen.py — Drop-in vLLM/OpenAI-compatible inference module with multi-instance
load balancing.

Usage:
    from qwen import QwenManager

    # Single instance (original behaviour)
    qwen = QwenManager()

    # Two instances on ports 8000 and 8001 (round-robin)
    qwen = QwenManager(base_urls=["http://localhost:8000/v1", "http://localhost:8001/v1"])

    result = qwen.call(
        messages=[{"role": "user", "content": "Hello!"}],
        system_prompt="You are a helpful assistant.",
        temperature=0.7,
        max_tokens=500,
    )

    # With logging — every call is saved to a JSON file:
    qwen = QwenManager(
        base_urls=["http://localhost:8000/v1", "http://localhost:8001/v1"],
        log_path="gepa_outputs_pitch/llm_calls.json",
    )
"""

import copy
import json
import os
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Union
from openai import OpenAI


def _default_base_urls() -> List[str]:
    base_urls = os.environ.get("LLM_BASE_URLS")
    if base_urls:
        return [url.strip() for url in base_urls.split(",") if url.strip()]

    base_url = os.environ.get("LLM_BASE_URL")
    if base_url:
        return [base_url.strip()]

    return ["http://localhost:8000/v1"]


DEFAULT_LLM_BASE_URLS = _default_base_urls()
DEFAULT_LLM_API_KEY = os.environ.get("LLM_API_KEY", "EMPTY")
DEFAULT_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen/Qwen3.5-35B-A3B")
DEFAULT_SYSTEM_PROMPT = os.environ.get("LLM_SYSTEM_PROMPT", "You are a helpful assistant.")
DEFAULT_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT")
DEFAULT_SELECTION_STRATEGY = os.environ.get("LLM_SELECTION_STRATEGY", "least_inflight")
DEFAULT_FAILURE_COOLDOWN_SEC = float(os.environ.get("LLM_FAILURE_COOLDOWN_SEC", "15"))
DEFAULT_BACKEND_WEIGHTS = os.environ.get("LLM_BACKEND_WEIGHTS")


def _parse_backend_weights(raw_weights: Optional[str]) -> Optional[List[float]]:
    if not raw_weights:
        return None

    weights = []
    for raw_weight in raw_weights.split(","):
        cleaned = raw_weight.strip()
        if not cleaned:
            continue

        weight = float(cleaned)
        if weight <= 0:
            raise ValueError("Backend weights must be positive numbers.")
        weights.append(weight)

    return weights or None


def _clean_reasoning_text(reasoning_text: Optional[str]) -> Optional[str]:
    if reasoning_text is None:
        return None

    cleaned = reasoning_text.strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned[len("<think>"):].lstrip()
    if cleaned.startswith("Thinking Process:"):
        cleaned = cleaned[len("Thinking Process:"):].lstrip()

    return cleaned or None


def _split_reasoning_and_message(content: Optional[str]) -> Dict[str, Optional[str]]:
    if content is None:
        return {"reasoning": None, "message": None, "full_text": None}

    if "<think>" in content and "</think>" in content:
        _, remainder = content.split("<think>", 1)
        reasoning_text, message_text = remainder.split("</think>", 1)
        return {
            "reasoning": _clean_reasoning_text(reasoning_text),
            "message": message_text.strip() or None,
            "full_text": content,
        }

    if "</think>" in content:
        reasoning_text, message_text = content.split("</think>", 1)
        return {
            "reasoning": _clean_reasoning_text(reasoning_text),
            "message": message_text.strip() or None,
            "full_text": content,
        }

    return {"reasoning": None, "message": content, "full_text": content}


class QwenManager:
    """
    Qwen inference manager with thread-safe load balancing across multiple
    OpenAI-compatible backends.

    Pass a list of base_urls to distribute load across multiple servers:
        QwenManager(base_urls=["http://localhost:8000/v1",
                               "http://localhost:8001/v1"])

    Or pass the original single base_url for backwards compatibility:
        QwenManager(base_url="http://localhost:8000/v1")
    """

    _shared_state_registry = {}
    _shared_state_registry_lock = threading.Lock()

    def __init__(
        self,
        base_urls: Optional[List[str]] = None,
        base_url: Optional[str] = None,          # backwards-compat alias
        api_key: str = DEFAULT_LLM_API_KEY,
        default_model: str = DEFAULT_MODEL_NAME,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        default_reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        log_path: Optional[str] = None,
        selection_strategy: str = DEFAULT_SELECTION_STRATEGY,
        failure_cooldown_sec: float = DEFAULT_FAILURE_COOLDOWN_SEC,
        backend_weights: Optional[List[float]] = None,
    ):
        # Accept either `base_url` (old) or `base_urls` (new)
        if base_urls is not None:
            self._base_urls = base_urls
        elif base_url is not None:
            self._base_urls = [base_url]
        else:
            self._base_urls = DEFAULT_LLM_BASE_URLS

        self.api_key = api_key
        self.default_model = default_model
        self.system_prompt = system_prompt
        self.default_reasoning_effort = default_reasoning_effort
        self.log_path = log_path
        self.selection_strategy = selection_strategy
        self.failure_cooldown_sec = failure_cooldown_sec

        # One OpenAI client per VLLM instance
        self._clients: List[OpenAI] = [
            OpenAI(base_url=url, api_key=api_key)
            for url in self._base_urls
        ]

        parsed_weights = (
            backend_weights
            if backend_weights is not None
            else _parse_backend_weights(DEFAULT_BACKEND_WEIGHTS)
        )
        if parsed_weights is None:
            parsed_weights = [1.0] * len(self._clients)
        if len(parsed_weights) != len(self._clients):
            raise ValueError(
                "backend_weights must have the same length as base_urls."
            )
        self._backend_weights = parsed_weights

        if self.selection_strategy not in {"round_robin", "least_inflight"}:
            raise ValueError(
                "selection_strategy must be 'round_robin' or 'least_inflight'."
            )

        # Thread-safe backend state shared process-wide across managers with
        # the same backend configuration. This lets least-inflight balancing
        # see requests coming from ReverseTree, TreeOptimizer, and trainer
        # reflection phases together instead of each instance balancing in
        # isolation.
        shared_key = (
            tuple(self._base_urls),
            self.api_key,
            self.selection_strategy,
            float(self.failure_cooldown_sec),
            tuple(self._backend_weights),
        )
        with self.__class__._shared_state_registry_lock:
            shared_state = self.__class__._shared_state_registry.get(shared_key)
            is_new_shared_state = shared_state is None
            if shared_state is None:
                shared_state = {
                    "backend_lock": threading.Lock(),
                    "rr_index": 0,
                    "inflight_requests": [0] * len(self._clients),
                    "cooldown_until": [0.0] * len(self._clients),
                }
                self.__class__._shared_state_registry[shared_key] = shared_state
        self._shared_state_key = shared_key
        self._shared_state = shared_state

        # Thread-safe call counter
        self._counter_lock = threading.Lock()
        self._call_counter = 0

        # Thread-safe log writer
        self._log_lock = threading.Lock()

        if is_new_shared_state:
            print(
                f"[QwenManager] Created shared backend pool with {len(self._clients)} instance(s): "
                + ", ".join(self._base_urls)
                + f" | strategy={self.selection_strategy}"
            )
        else:
            print(
                f"[QwenManager] Reusing shared backend pool with {len(self._clients)} instance(s): "
                + ", ".join(self._base_urls)
                + f" | strategy={self.selection_strategy}"
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_backend(self, idx: int) -> float:
        return self._shared_state["inflight_requests"][idx] / self._backend_weights[idx]

    def _reserve_backend(self) -> tuple[int, OpenAI, str]:
        """
        Pick a backend and increment its in-flight counter before returning it.
        """
        with self._shared_state["backend_lock"]:
            now = time.time()
            eligible = [
                idx
                for idx, cooldown_until in enumerate(self._shared_state["cooldown_until"])
                if cooldown_until <= now
            ]
            if not eligible:
                eligible = list(range(len(self._clients)))

            if self.selection_strategy == "round_robin":
                offset = self._shared_state["rr_index"] % len(self._clients)
                chosen_idx = min(
                    eligible,
                    key=lambda idx: (idx - offset) % len(self._clients),
                )
            else:
                offset = self._shared_state["rr_index"] % len(self._clients)
                chosen_idx = min(
                    eligible,
                    key=lambda idx: (
                        self._score_backend(idx),
                        (idx - offset) % len(self._clients),
                    ),
                )

            self._shared_state["rr_index"] = (chosen_idx + 1) % len(self._clients)
            self._shared_state["inflight_requests"][chosen_idx] += 1

            return (
                chosen_idx,
                self._clients[chosen_idx],
                self._base_urls[chosen_idx],
            )

    def _release_backend(self, idx: int, success: bool):
        with self._shared_state["backend_lock"]:
            self._shared_state["inflight_requests"][idx] = max(
                0,
                self._shared_state["inflight_requests"][idx] - 1,
            )
            if success:
                self._shared_state["cooldown_until"][idx] = 0.0
            elif self.failure_cooldown_sec > 0:
                self._shared_state["cooldown_until"][idx] = time.time() + self.failure_cooldown_sec

    def _next_call_id(self) -> int:
        with self._counter_lock:
            self._call_counter += 1
            return self._call_counter

    def _log(self, record: dict):
        """Append a JSON record to the log file (thread-safe)."""
        if not self.log_path:
            return
        with self._log_lock:
            try:
                existing = []
                if os.path.exists(self.log_path):
                    try:
                        with open(self.log_path, "r", encoding="utf-8") as f:
                            content = f.read().strip()
                            if content:
                                existing = json.loads(content)
                                if not isinstance(existing, list):
                                    existing = [existing]
                    except (json.JSONDecodeError, ValueError):
                        existing = []
                existing.append(record)
                with open(self.log_path, "w", encoding="utf-8") as f:
                    json.dump(existing, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[!] Logging error: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        thinking: Optional[bool] = None,
        max_retries: int = 2,
        **kwargs,
    ) -> Optional[Union[str, Dict[str, Optional[str]]]]:
        """
        Call a Qwen backend and return response text.

        Args:
            messages:      List of {"role": "user/assistant", "content": "..."}
            model:         Model name (optional, uses default)
            system_prompt: Override system prompt (optional)
            thinking:      When set, maps to Qwen/SGLang's
                           `chat_template_kwargs.enable_thinking`
            max_retries:   Number of retries on failure
            **kwargs:      Additional params (temperature, max_tokens, etc.)

        Returns:
            If `thinking` is omitted, returns response text or None.
            If `thinking` is set, returns a dict with:
            - `reasoning`
            - `message`
            - `full_text`
        """
        call_id = self._next_call_id()
        model = model or self.default_model

        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt
        full_messages = (
            [{"role": "system", "content": sys_prompt}] + messages
            if sys_prompt
            else messages
        )

        start_time = time.time()
        response_text = None
        error_msg = None
        used_url = None
        request_kwargs = dict(kwargs)
        timeout_seconds = request_kwargs.pop("timeout", 600)

        if (
            "reasoning_effort" not in request_kwargs
            and self.default_reasoning_effort is not None
        ):
            request_kwargs["reasoning_effort"] = self.default_reasoning_effort

        # QWEN_FORCE_THINKING_OFF lets a whole run disable reasoning mode
        # everywhere without touching the ~24 call sites across
        # run_training.py/reverse_tree.py that each pass their own
        # thinking=True/False — useful for fast smoke tests.
        if os.environ.get("QWEN_FORCE_THINKING_OFF", "").lower() in ("1", "true", "yes"):
            thinking = False

        if thinking is not None:
            extra_body = copy.deepcopy(request_kwargs.get("extra_body") or {})
            chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
            chat_template_kwargs["enable_thinking"] = thinking
            extra_body["chat_template_kwargs"] = chat_template_kwargs
            request_kwargs["extra_body"] = extra_body

        # On each retry we pick a backend again, so failures auto-failover.
        for attempt in range(max_retries):
            backend_idx, client, used_url = self._reserve_backend()
            success = False
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=full_messages,
                    timeout=timeout_seconds,
                    **request_kwargs,
                )
                # return response
                response_text = response.choices[0].message.content
                success = True
                break

            except Exception as e:
                error_msg = str(e)
                print(
                    f"[!] Qwen call error | call_id={call_id} "
                    f"attempt={attempt + 1}/{max_retries} "
                    f"url={used_url} | {error_msg[:150]}"
                )
                sleep_time = 5 if any(c in error_msg for c in ("500", "502", "503")) else 2
                time.sleep(sleep_time)
            finally:
                self._release_backend(backend_idx, success)

        if response_text is None:
            print(f"[X] All retries exhausted for call_id={call_id}")

        structured_response = (
            _split_reasoning_and_message(response_text)
            if thinking is not None
            else response_text
        )

        elapsed = round(time.time() - start_time, 2)
        self._log({
            "call_id": call_id,
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "server_url": used_url,
            "messages": full_messages,
            "kwargs": request_kwargs,
            "response": structured_response,
            "raw_response": response_text,
            "error": error_msg if response_text is None else None,
            "elapsed_seconds": elapsed,
        })

        return structured_response


# if __name__ == "__main__":
#     import sys

#     qwen = QwenManager(
#         base_urls=["http://localhost:8000/v1", "http://localhost:8001/v1"]
#     )
#     prompt = " ".join(sys.argv[1:]) or "Hello, who are you?"
#     result = qwen.call(messages=[{"role": "user", "content": prompt}])
#     print(result)
