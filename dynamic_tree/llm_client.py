import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from openai import AzureOpenAI


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def _load_env_file() -> Optional[Path]:
    current = Path(__file__).resolve()
    candidates = [
        Path.cwd() / ".env",
        Path.cwd() / "keystore.env",
        current.parent / ".env",
        current.parent / "keystore.env",
    ]
    for parent in current.parents:
        candidates.append(parent / ".env")
        candidates.append(parent / "keystore.env")

    parts = current.parts
    if ".claude" in parts:
        claude_index = parts.index(".claude")
        repo_root = Path(*parts[:claude_index])
        project_relative = Path(*parts[claude_index + 3 : -1])
        if project_relative.parts:
            candidates.append(repo_root / project_relative / ".env")
            candidates.append(repo_root / project_relative / "keystore.env")

    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except FileNotFoundError:
            resolved = candidate
        if resolved in seen or not candidate.is_file():
            continue
        seen.add(resolved)

        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
        return candidate
    return None


def _response_to_text(response) -> str:
    if getattr(response, "output_text", None):
        return response.output_text

    parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(text)
    return "".join(parts)


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        api_version: Optional[str] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        deployment: Optional[str] = None,
    ):
        self.env_file = _load_env_file()
        self.api_key = api_key or os.environ["AZURE_OPENAI_KEY_5_mini"]
        self.endpoint = endpoint or os.environ["AZURE_OPENAI_ENDPOINT"]
        self.model = model or os.environ.get("AZURE_OPENAI_MODEL_5_mini", "gpt-5-mini")
        self.deployment = (
            deployment
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT_5_mini")
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            or self.model
        )
        self.api_version = (
            api_version
            or os.environ.get("AZURE_OPENAI_API_VERSION_5_mini")
            or os.environ.get("AZURE_OPENAI_API_VERSION")
            or "2025-08-07"
        )
        self.system_prompt = system_prompt

        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
        )
        print(
            "[LLMClient] Azure OpenAI"
            f" | endpoint={self.endpoint}"
            f" | model={self.model}"
            f" | deployment={self.deployment}"
            f" | env_file={self.env_file or 'not found'}"
        )

    def _print_azure_hint(self, error: Exception) -> None:
        message = str(error)
        if "404" not in message and "Resource not found" not in message:
            return
        print(
            "[LLMClient] Hint: Azure returned 404 Resource not found. "
            "This usually means the endpoint is correct but the deployment name is wrong, "
            "or the endpoint points to a resource that does not have this deployment."
        )
        print(
            "[LLMClient] Check these values:"
            f" endpoint={self.endpoint}"
            f" deployment={self.deployment}"
            f" model={self.model}"
            f" api_version={self.api_version}"
        )
        print(
            "[LLMClient] If your Azure deployment name differs from the model name, "
            "set AZURE_OPENAI_DEPLOYMENT_5_mini in keystore.env."
        )

    def call(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        max_retries: int = 2,
        timeout: int = 120,
        **kwargs,
    ) -> Optional[str]:
        timeout = timeout + 30  # +30s buffer regardless of caller's value
        if prompt is not None:
            msgs = [{"role": "user", "content": prompt}]
        elif messages is not None:
            msgs = messages
        else:
            raise ValueError("Provide either `prompt` or `messages`.")

        sys = system_prompt if system_prompt is not None else self.system_prompt
        full_messages = [{"role": "system", "content": sys}] + msgs if sys else msgs

        # Pop reasoning_effort here so we can shape it differently for each API.
        reasoning_effort = kwargs.pop("reasoning_effort", None)

        for attempt in range(max_retries):
            try:
                response_kwargs = dict(kwargs)
                if "max_tokens" in response_kwargs and "max_output_tokens" not in response_kwargs:
                    response_kwargs["max_output_tokens"] = response_kwargs.pop("max_tokens")
                response_kwargs.pop("temperature", None)
                # Responses API: reasoning is a nested object {"effort": "low"|"medium"|"high"|"minimal"}
                if reasoning_effort is not None:
                    response_kwargs["reasoning"] = {"effort": reasoning_effort}

                response = self.client.responses.create(
                    model=self.deployment,
                    input=full_messages,
                    timeout=timeout,
                    **response_kwargs,
                )
                text = _response_to_text(response)
                if text:
                    return text
                raise ValueError("Empty response from responses API")
            except Exception as e:
                print(f"[LLMClient] Responses API attempt {attempt + 1}/{max_retries} failed: {e}")
                self._print_azure_hint(e)
                try:
                    chat_kwargs = dict(kwargs)
                    if "max_tokens" in chat_kwargs and "max_completion_tokens" not in chat_kwargs:
                        chat_kwargs["max_completion_tokens"] = chat_kwargs.pop("max_tokens")
                    # Responses-API param name — chat.completions rejects it. Map it over
                    # so the fallback path doesn't crash with an unexpected-kwarg error.
                    if "max_output_tokens" in chat_kwargs:
                        chat_kwargs.setdefault(
                            "max_completion_tokens", chat_kwargs.pop("max_output_tokens"))
                    chat_kwargs.pop("temperature", None)
                    # Chat completions API: top-level `reasoning_effort` parameter.
                    if reasoning_effort is not None:
                        chat_kwargs["reasoning_effort"] = reasoning_effort

                    response = self.client.chat.completions.create(
                        model=self.deployment,
                        messages=full_messages,
                        timeout=timeout,
                        **chat_kwargs,
                    )
                    return response.choices[0].message.content
                except Exception as chat_error:
                    print(
                        f"[LLMClient] Chat Completions fallback attempt "
                        f"{attempt + 1}/{max_retries} failed: {chat_error}"
                    )
                    self._print_azure_hint(chat_error)
                time.sleep(2)

        return None


if __name__ == "__main__":
    import sys

    llm = LLMClient()
    prompt = " ".join(sys.argv[1:]) or "Hello, who are you?"
    print(llm.call(prompt))
