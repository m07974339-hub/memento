"""
benchmark_vllm.py — Test parallel throughput across your VLLM instances.

Usage:
    python benchmark_vllm.py --n 50 --workers 32 --max-tokens 512
    python benchmark_vllm.py --n 100 --workers 64 --max-tokens 256 --ports 8000 8001
"""

import argparse
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from qwen import QwenManager


TEST_PROMPTS = [
    "Explain the theory of relativity in 3 sentences.",
    "What are the key differences between Python and Java?",
    "Summarize the history of the Roman Empire briefly.",
    "What is quantum entanglement and why does it matter?",
    "Describe how neural networks learn from data.",
    "What are the main causes of climate change?",
    "Explain how transformers work in machine learning.",
    "What is the difference between RAM and storage?",
    "How does the TCP/IP protocol work?",
    "What are the SOLID principles in software engineering?",
]


def single_call(qwen: QwenManager, prompt: str, call_idx: int, max_tokens: int):
    """Single timed inference call."""
    start = time.time()
    result = qwen.call(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.7,
    )
    elapsed = time.time() - start
    success = result is not None
    tokens_approx = len(result.split()) * 1.3 if success else 0  # rough token estimate
    return {
        "call_idx": call_idx,
        "success": success,
        "elapsed": elapsed,
        "tokens_approx": int(tokens_approx),
        "tps": round(tokens_approx / elapsed, 1) if elapsed > 0 else 0,
    }


def run_benchmark(n: int, workers: int, ports: list, max_tokens: int):
    base_urls = [f"http://localhost:{p}/v1" for p in ports]

    print("\n" + "=" * 60)
    print(f"  VLLM Parallel Benchmark")
    print("=" * 60)
    print(f"  Instances  : {', '.join(base_urls)}")
    print(f"  Requests   : {n}")
    print(f"  Workers    : {workers}")
    print(f"  Max tokens : {max_tokens}")
    print(f"  Started at : {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)

    qwen = QwenManager(base_urls=base_urls)

    # Build N prompts (cycle through test prompts)
    prompts = [TEST_PROMPTS[i % len(TEST_PROMPTS)] for i in range(n)]

    results = []
    errors = 0
    wall_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(single_call, qwen, prompt, i, max_tokens): i
            for i, prompt in enumerate(prompts)
        }

        completed = 0
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            completed += 1
            if not res["success"]:
                errors += 1

            # Live progress every 10 completions
            if completed % 10 == 0 or completed == n:
                elapsed_so_far = time.time() - wall_start
                rps = completed / elapsed_so_far
                print(
                    f"  [{completed:>4}/{n}] "
                    f"wall={elapsed_so_far:.1f}s  "
                    f"req/s={rps:.2f}  "
                    f"errors={errors}"
                )

    wall_elapsed = time.time() - wall_start

    # Stats
    latencies = [r["elapsed"] for r in results if r["success"]]
    tps_list = [r["tps"] for r in results if r["success"]]

    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Total requests     : {n}")
    print(f"  Successful         : {n - errors}")
    print(f"  Failed             : {errors}")
    print(f"  Total wall time    : {wall_elapsed:.2f}s")
    print(f"  Throughput         : {n / wall_elapsed:.2f} req/s")
    print(f"  Avg latency        : {statistics.mean(latencies):.2f}s")
    print(f"  Median latency     : {statistics.median(latencies):.2f}s")
    print(f"  p95 latency        : {sorted(latencies)[int(len(latencies)*0.95)]:.2f}s")
    print(f"  Min latency        : {min(latencies):.2f}s")
    print(f"  Max latency        : {max(latencies):.2f}s")
    if tps_list:
        print(f"  Avg tok/s per req  : {statistics.mean(tps_list):.1f}")
    print("=" * 60)
    print()
    print("  TIP: Run `nvidia-smi dmon -s u -d 1` in another terminal")
    print("       to watch GPU utilization live during the benchmark.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark parallel VLLM calls")
    parser.add_argument("--n",          type=int,   default=50,          help="Total number of requests")
    parser.add_argument("--workers",    type=int,   default=32,          help="ThreadPoolExecutor max_workers")
    parser.add_argument("--max-tokens", type=int,   default=512,         help="Max tokens per response")
    parser.add_argument("--ports",      type=int,   nargs="+",           default=[8000, 8001], help="VLLM ports")
    args = parser.parse_args()

    run_benchmark(
        n=args.n,
        workers=args.workers,
        ports=args.ports,
        max_tokens=args.max_tokens,
    )