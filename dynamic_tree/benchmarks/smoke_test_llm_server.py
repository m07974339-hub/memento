#!/home/colligo/miniconda3/bin/python
"""
Smoke-test an OpenAI-compatible local model server.

Usage:
    ./smoke_test_llm_server.py
    BASE_URL=http://localhost:8000/v1 ./smoke_test_llm_server.py
    MODEL_NAME=Qwen/Qwen3.5-35B-A3B ./smoke_test_llm_server.py
"""

from __future__ import annotations

import os
import sys
from openai import OpenAI


BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("API_KEY", "EMPTY")
MODEL_NAME = os.environ.get("MODEL_NAME")


def main() -> int:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print(f"[check] Listing models from {BASE_URL}")
    models = client.models.list()
    available = [model.id for model in models.data]
    print(f"[check] Models: {available}")
    if not available:
      print("[error] No models returned by the server.")
      return 1

    model_name = MODEL_NAME or available[0]
    print(f"[check] Sending chat completion to {model_name}")

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": "Reply with exactly: ready"}],
        max_tokens=16,
        temperature=0,
    )
    content = response.choices[0].message.content
    print(f"[check] Response: {content!r}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[error] Smoke test failed: {exc}", file=sys.stderr)
        raise
