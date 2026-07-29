#!/home/colligo/miniconda3/envs/qwen35-sglang-py310/bin/python
"""
Benchmark an OpenAI-compatible local LLM server.

Measures:
- warmup readiness
- single-request TTFT and decode throughput
- long-context latency impact for ~32k / ~64k / ~100k prompt tokens
- concurrent throughput for a moderate prompt size

Usage:
    ./benchmark_llm_server.py
    BASE_URL=http://localhost:8000/v1 ./benchmark_llm_server.py
    MODEL_NAME=Qwen/Qwen3.5-35B-A3B ./benchmark_llm_server.py
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI
from transformers import AutoTokenizer, Qwen2TokenizerFast


BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("API_KEY", "EMPTY")
MODEL_NAME = os.environ.get("MODEL_NAME")
HF_CACHE = os.environ.get("HUGGINGFACE_HUB_CACHE")

LONG_CONTEXT_TARGETS = (32_000, 64_000, 100_000)
LONG_CONTEXT_OUTPUT_TOKENS = 32
CONCURRENCY = 8
CONCURRENCY_TARGET_PROMPT_TOKENS = 4_096
CONCURRENCY_OUTPUT_TOKENS = 96
CONCURRENCY_REQUESTS = 8
TOKEN_TOLERANCE = 192


def make_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=1800)


def list_models(client: OpenAI) -> list[str]:
    return [model.id for model in client.models.list().data]


def load_tokenizer(model_name: str):
    kwargs: dict[str, Any] = {"trust_remote_code": True, "local_files_only": True}
    if HF_CACHE:
        kwargs["cache_dir"] = HF_CACHE
    try:
        return AutoTokenizer.from_pretrained(model_name, **kwargs)
    except Exception:
        snapshot_root = Path(HF_CACHE or "/code/hf-cache/qwen35/hub")
        snapshot_dirs = sorted(
            snapshot_root.glob("models--Qwen--Qwen3.5-35B-A3B/snapshots/*")
        )
        if not snapshot_dirs:
            raise
        return Qwen2TokenizerFast.from_pretrained(
            str(snapshot_dirs[-1]),
            local_files_only=True,
        )


def encode_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    return len(token_ids)


def build_document_line(label: str, idx: int, width: int = 18) -> str:
    words = []
    rng = random.Random(f"{label}-{idx}")
    vocab = (
        "atlas beacon cedar delta ember fjord glyph harbor ivory juniper "
        "kepler lattice meteor nova orbit prairie quasar ripple summit "
        "tidal umber vector willow xenon yonder zephyr"
    ).split()
    for pos in range(width):
        choice = vocab[(idx + pos + rng.randint(0, len(vocab) - 1)) % len(vocab)]
        words.append(f"{choice}_{idx:05d}_{pos:02d}")
    joined = " ".join(words)
    return f"Section {idx:05d} for {label}: {joined}."


def build_messages_for_target(
    tokenizer: Any,
    target_prompt_tokens: int,
    label: str,
) -> tuple[list[dict[str, str]], int]:
    system_prompt = (
        "You are a benchmark target. Do not expose reasoning. "
        "Reply with one short sentence."
    )
    header = (
        f"Benchmark label: {label}\n"
        "Read the synthetic document below and answer with exactly one short "
        "sentence about the overall topic.\n\n"
    )

    def messages_for_lines(line_count: int) -> list[dict[str, str]]:
        body = "\n".join(build_document_line(label, idx) for idx in range(line_count))
        user_prompt = f"{header}{body}\n\nRespond in one short sentence."
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    low = 1
    high = 32
    high_messages = messages_for_lines(high)
    high_tokens = encode_chat_prompt(tokenizer, high_messages)
    while high_tokens < target_prompt_tokens:
        low = high
        high *= 2
        high_messages = messages_for_lines(high)
        high_tokens = encode_chat_prompt(tokenizer, high_messages)

    best_messages = high_messages
    best_tokens = high_tokens

    while low <= high:
        mid = (low + high) // 2
        trial_messages = messages_for_lines(mid)
        trial_tokens = encode_chat_prompt(tokenizer, trial_messages)

        if abs(trial_tokens - target_prompt_tokens) < abs(best_tokens - target_prompt_tokens):
            best_messages = trial_messages
            best_tokens = trial_tokens

        if trial_tokens < target_prompt_tokens:
            low = mid + 1
        elif trial_tokens > target_prompt_tokens:
            high = mid - 1
        else:
            break

        if abs(best_tokens - target_prompt_tokens) <= TOKEN_TOLERANCE:
            break

    return best_messages, best_tokens


def text_from_delta(delta: Any) -> str:
    parts: list[str] = []

    for attr in ("content", "reasoning_content", "reasoning"):
        value = getattr(delta, attr, None)
        if not value:
            continue
        if isinstance(value, str):
            parts.append(value)
            continue
        if isinstance(value, list):
            for item in value:
                text = getattr(item, "text", None)
                if text:
                    parts.append(text)
                    continue
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                    continue
                if isinstance(item, str):
                    parts.append(item)

    return "".join(parts)


def tokenize_text(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def streaming_request_metrics(
    client: OpenAI,
    tokenizer: Any,
    model_name: str,
    messages: list[dict[str, str]],
    prompt_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    first_token_at: float | None = None
    chunks_seen = 0
    fragments: list[str] = []

    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        chunks_seen += 1
        for choice in getattr(chunk, "choices", []) or []:
            delta_text = text_from_delta(choice.delta)
            if delta_text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                fragments.append(delta_text)

    end = time.perf_counter()
    text = "".join(fragments)
    completion_tokens = tokenize_text(tokenizer, text)
    total_latency_s = end - start
    ttft_s = None if first_token_at is None else first_token_at - start
    decode_window_s = None
    decode_tokens_per_s = None

    if ttft_s is not None and completion_tokens > 0:
        decode_window_s = max(total_latency_s - ttft_s, 1e-9)
        decode_tokens_per_s = completion_tokens / decode_window_s

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "total_latency_s": total_latency_s,
        "end_to_end_tokens_per_s": completion_tokens / max(total_latency_s, 1e-9),
        "decode_tokens_per_s": decode_tokens_per_s,
        "chunks_seen": chunks_seen,
        "response_preview": text[:120],
    }


def non_stream_request_metrics(
    tokenizer: Any,
    model_name: str,
    messages: list[dict[str, str]],
    prompt_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    client = make_client()
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
    )
    end = time.perf_counter()

    text = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if completion_tokens is None:
        completion_tokens = tokenize_text(tokenizer, text)

    used_prompt_tokens = getattr(usage, "prompt_tokens", None) or prompt_tokens
    latency = end - start

    return {
        "prompt_tokens": used_prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": latency,
        "end_to_end_tokens_per_s": completion_tokens / max(latency, 1e-9),
        "response_preview": text[:120],
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def fmt_float(value: float | None, places: int = 2) -> str:
    if value is None:
        return "nan"
    return f"{value:.{places}f}"


def benchmark_concurrency(
    tokenizer: Any,
    model_name: str,
    concurrency: int,
    request_count: int,
    target_prompt_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    prepared: list[tuple[list[dict[str, str]], int]] = []
    for idx in range(request_count):
        label = f"concurrency-{idx}-{datetime.now().strftime('%H%M%S')}"
        prepared.append(build_messages_for_target(tokenizer, target_prompt_tokens, label))

    wall_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                non_stream_request_metrics,
                tokenizer,
                model_name,
                messages,
                prompt_tokens,
                max_tokens,
            )
            for messages, prompt_tokens in prepared
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    wall_end = time.perf_counter()
    wall_s = wall_end - wall_start

    latencies = [result["latency_s"] for result in results]
    total_prompt_tokens = sum(result["prompt_tokens"] for result in results)
    total_completion_tokens = sum(result["completion_tokens"] for result in results)

    return {
        "concurrency": concurrency,
        "request_count": request_count,
        "wall_time_s": wall_s,
        "request_throughput_rps": request_count / max(wall_s, 1e-9),
        "aggregate_prompt_tokens": total_prompt_tokens,
        "aggregate_completion_tokens": total_completion_tokens,
        "aggregate_completion_tokens_per_s": total_completion_tokens / max(wall_s, 1e-9),
        "aggregate_total_tokens_per_s": (total_prompt_tokens + total_completion_tokens) / max(wall_s, 1e-9),
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "latency_max_s": max(latencies),
        "sample_response_preview": results[0]["response_preview"] if results else "",
        "per_request_prompt_tokens": [result["prompt_tokens"] for result in results],
        "per_request_completion_tokens": [result["completion_tokens"] for result in results],
    }


def run_warmup(client: OpenAI, model_name: str) -> dict[str, Any]:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": "Reply with exactly the word ready."}],
        max_tokens=8,
        temperature=0,
    )
    end = time.perf_counter()
    return {
        "latency_s": end - start,
        "response_preview": (response.choices[0].message.content or "")[:80],
    }


def save_results(payload: dict[str, Any]) -> Path:
    output_dir = Path(__file__).resolve().parent / "benchmark_results"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"llm_server_benchmark_{timestamp}.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    client = make_client()
    models = list_models(client)
    if not models:
        print("[error] No models returned by the server.", file=sys.stderr)
        return 1

    model_name = MODEL_NAME or models[0]
    print(f"[info] Base URL: {BASE_URL}")
    print(f"[info] Model: {model_name}")
    print(f"[info] Available models: {models}")

    tokenizer = load_tokenizer(model_name)
    warmup = run_warmup(client, model_name)
    print(f"[warmup] latency_s={warmup['latency_s']:.2f} preview={warmup['response_preview']!r}")

    long_context_results: dict[str, dict[str, Any]] = {}
    for target in LONG_CONTEXT_TARGETS:
        label = f"ctx-{target}-{datetime.now().strftime('%H%M%S')}-{random.randint(1000, 9999)}"
        messages, actual_prompt_tokens = build_messages_for_target(tokenizer, target, label)
        print(f"[long] target={target} actual_prompt_tokens={actual_prompt_tokens}")
        metrics = streaming_request_metrics(
            client=client,
            tokenizer=tokenizer,
            model_name=model_name,
            messages=messages,
            prompt_tokens=actual_prompt_tokens,
            max_tokens=LONG_CONTEXT_OUTPUT_TOKENS,
        )
        long_context_results[str(target)] = metrics
        print(
            "[long] "
            f"target={target} prompt_tokens={metrics['prompt_tokens']} "
            f"ttft_s={fmt_float(metrics['ttft_s'])} "
            f"latency_s={metrics['total_latency_s']:.2f} "
            f"completion_tokens={metrics['completion_tokens']} "
            f"decode_tps={fmt_float(metrics['decode_tokens_per_s'])}"
        )

    print(
        "[concurrency] "
        f"concurrency={CONCURRENCY} request_count={CONCURRENCY_REQUESTS} "
        f"target_prompt_tokens={CONCURRENCY_TARGET_PROMPT_TOKENS}"
    )
    concurrency_metrics = benchmark_concurrency(
        tokenizer=tokenizer,
        model_name=model_name,
        concurrency=CONCURRENCY,
        request_count=CONCURRENCY_REQUESTS,
        target_prompt_tokens=CONCURRENCY_TARGET_PROMPT_TOKENS,
        max_tokens=CONCURRENCY_OUTPUT_TOKENS,
    )
    print(
        "[concurrency] "
        f"wall_time_s={concurrency_metrics['wall_time_s']:.2f} "
        f"rps={concurrency_metrics['request_throughput_rps']:.3f} "
        f"completion_tps={concurrency_metrics['aggregate_completion_tokens_per_s']:.2f} "
        f"latency_p50_s={concurrency_metrics['latency_p50_s']:.2f} "
        f"latency_p95_s={concurrency_metrics['latency_p95_s']:.2f}"
    )

    payload = {
        "timestamp": datetime.now().isoformat(),
        "base_url": BASE_URL,
        "model_name": model_name,
        "available_models": models,
        "warmup": warmup,
        "long_context": long_context_results,
        "concurrency": concurrency_metrics,
    }
    output_path = save_results(payload)
    print(f"[done] Saved results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
