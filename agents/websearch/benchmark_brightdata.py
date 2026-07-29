#!/usr/bin/env python3
"""
Websearch Service Benchmark Script - Brightdata Provider

A comprehensive stress testing tool to measure latency, throughput, and error rates
for the websearch service's Brightdata provider.

Industry SLA Reference (AI Agent Websearch APIs):
- Latency: <500ms target (p95), <1000ms (p99)
- Throughput: 100+ requests/second for scaled deployments
- You.com standard search: <445ms
- Leading AI agent APIs: <500ms time-to-first-token

Usage:
    python benchmark_brightdata.py --help
    python benchmark_brightdata.py --mode serp --concurrency 10 --requests 100
    python benchmark_brightdata.py --mode full --concurrency 5 --requests 50
"""

import asyncio
import aiohttp
import argparse
import json
import time
import statistics
import random
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
from pathlib import Path

# Diverse test queries for benchmarking
DEFAULT_QUERIES = [
    # Technology
    "artificial intelligence applications in healthcare",
    "machine learning model deployment best practices",
    "cloud computing cost optimization strategies",
    "cybersecurity threats and prevention 2024",
    "DevOps automation tools comparison",
    
    # Business
    "supply chain management software",
    "enterprise resource planning systems",
    "customer relationship management trends",
    "digital marketing analytics platforms",
    "remote work productivity tools",
    
    # Science
    "climate change mitigation technologies",
    "renewable energy storage solutions",
    "gene therapy research breakthroughs",
    "quantum computing applications",
    "space exploration missions 2025",
    
    # Finance
    "cryptocurrency regulation updates",
    "fintech payment processing solutions",
    "investment portfolio optimization",
    "banking digital transformation",
    "insurance technology innovations",
    
    # Industry-specific
    "manufacturing automation trends",
    "retail omnichannel strategies",
    "healthcare data interoperability",
    "education technology platforms",
    "logistics optimization software",
]


@dataclass
class RequestResult:
    """Result of a single request."""
    success: bool
    latency_ms: float
    search_time_ms: float = 0.0
    content_fetch_time_ms: float = 0.0
    total_time_ms: float = 0.0
    results_count: int = 0
    results_with_content: int = 0
    cached: bool = False
    error: Optional[str] = None
    error_type: Optional[str] = None
    query: str = ""


@dataclass
class BenchmarkSummary:
    """Summary statistics for the benchmark."""
    total_requests: int = 0
    successful: int = 0
    failed: int = 0
    cached: int = 0
    
    # Latency metrics (ms)
    latency_min: float = 0.0
    latency_max: float = 0.0
    latency_mean: float = 0.0
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    
    # Search time metrics (SERP API only)
    search_time_min: float = 0.0
    search_time_max: float = 0.0
    search_time_mean: float = 0.0
    search_time_p50: float = 0.0
    search_time_p95: float = 0.0
    search_time_p99: float = 0.0
    
    # Content fetch metrics
    content_fetch_mean: float = 0.0
    content_fetch_success_rate: float = 0.0
    
    # Throughput
    total_duration_s: float = 0.0
    throughput_rps: float = 0.0
    
    # Error breakdown
    errors_by_type: Dict[str, int] = field(default_factory=dict)
    
    # SLA compliance
    sla_p95_target_ms: float = 500.0
    sla_p99_target_ms: float = 1000.0
    sla_p95_passed: bool = False
    sla_p99_passed: bool = False


def calculate_percentile(data: List[float], percentile: float) -> float:
    """Calculate percentile value from sorted data."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (percentile / 100)
    f = int(k)
    c = f + 1 if f + 1 < len(sorted_data) else f
    return sorted_data[f] + (sorted_data[c] - sorted_data[f]) * (k - f)


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    query: str,
    max_results: int = 5,
    use_cache: bool = True,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> RequestResult:
    """Send a single search request and measure performance."""
    payload = {
        "queries": [query],
        "provider": "brightdata",
        "max_results": max_results,
        "use_cache": use_cache,
    }
    
    if start_date:
        payload["start_date"] = start_date
    if end_date:
        payload["end_date"] = end_date
    
    start_time = time.perf_counter()
    
    try:
        async with session.post(f"{url}/search", json=payload) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            if response.status == 200:
                data = await response.json()
                
                # Extract metrics from first search result
                search = data.get("searches", [{}])[0] if data.get("searches") else {}
                
                results = search.get("results", [])
                results_with_content = sum(
                    1 for r in results 
                    if r.get("content") and len(r.get("content", "")) > 100
                )
                
                return RequestResult(
                    success=True,
                    latency_ms=latency_ms,
                    search_time_ms=search.get("search_time_ms", 0),
                    content_fetch_time_ms=search.get("content_fetch_time_ms", 0),
                    total_time_ms=search.get("total_time_ms", latency_ms),
                    results_count=len(results),
                    results_with_content=results_with_content,
                    cached=search.get("cached", False),
                    query=query,
                )
            elif response.status == 503:
                return RequestResult(
                    success=False,
                    latency_ms=latency_ms,
                    error=f"Service overloaded (503)",
                    error_type="queue_full",
                    query=query,
                )
            else:
                error_text = await response.text()
                return RequestResult(
                    success=False,
                    latency_ms=latency_ms,
                    error=f"HTTP {response.status}: {error_text[:200]}",
                    error_type=f"http_{response.status}",
                    query=query,
                )
                
    except asyncio.TimeoutError:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return RequestResult(
            success=False,
            latency_ms=latency_ms,
            error="Request timeout",
            error_type="timeout",
            query=query,
        )
    except aiohttp.ClientError as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return RequestResult(
            success=False,
            latency_ms=latency_ms,
            error=str(e),
            error_type="connection_error",
            query=query,
        )
    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return RequestResult(
            success=False,
            latency_ms=latency_ms,
            error=str(e),
            error_type="unknown",
            query=query,
        )


async def run_benchmark(
    url: str,
    mode: str,
    concurrency: int,
    total_requests: int,
    queries: List[str],
    max_results: int = 5,
    timeout: float = 60.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    progress_callback=None,
) -> tuple[List[RequestResult], BenchmarkSummary]:
    """Run the benchmark with specified parameters."""
    
    results: List[RequestResult] = []
    semaphore = asyncio.Semaphore(concurrency)
    
    # For SERP-only mode, use cache to isolate SERP performance
    use_cache = (mode == "serp")
    
    async def bounded_request(query: str) -> RequestResult:
        async with semaphore:
            result = await send_request(
                session, url, query, max_results, use_cache, start_date, end_date
            )
            if progress_callback:
                progress_callback(len(results) + 1, total_requests)
            return result
    
    # Create session with timeout
    timeout_config = aiohttp.ClientTimeout(total=timeout)
    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    
    start_time = time.perf_counter()
    
    async with aiohttp.ClientSession(timeout=timeout_config, connector=connector) as session:
        # Generate tasks for all requests
        tasks = []
        for i in range(total_requests):
            query = queries[i % len(queries)]
            tasks.append(bounded_request(query))
        
        # Execute all requests
        results = await asyncio.gather(*tasks)
    
    total_duration = time.perf_counter() - start_time
    
    # Calculate summary statistics
    summary = calculate_summary(results, total_duration, mode)
    
    return results, summary


def calculate_summary(results: List[RequestResult], total_duration: float, mode: str) -> BenchmarkSummary:
    """Calculate summary statistics from results."""
    summary = BenchmarkSummary()
    
    summary.total_requests = len(results)
    summary.successful = sum(1 for r in results if r.success)
    summary.failed = sum(1 for r in results if not r.success)
    summary.cached = sum(1 for r in results if r.cached)
    
    # Latency metrics (all requests)
    latencies = [r.latency_ms for r in results]
    if latencies:
        summary.latency_min = min(latencies)
        summary.latency_max = max(latencies)
        summary.latency_mean = statistics.mean(latencies)
        summary.latency_p50 = calculate_percentile(latencies, 50)
        summary.latency_p95 = calculate_percentile(latencies, 95)
        summary.latency_p99 = calculate_percentile(latencies, 99)
    
    # Search time metrics (successful non-cached requests)
    search_times = [r.search_time_ms for r in results if r.success and not r.cached and r.search_time_ms > 0]
    if search_times:
        summary.search_time_min = min(search_times)
        summary.search_time_max = max(search_times)
        summary.search_time_mean = statistics.mean(search_times)
        summary.search_time_p50 = calculate_percentile(search_times, 50)
        summary.search_time_p95 = calculate_percentile(search_times, 95)
        summary.search_time_p99 = calculate_percentile(search_times, 99)
    
    # Content fetch metrics
    content_fetch_times = [r.content_fetch_time_ms for r in results if r.success and r.content_fetch_time_ms > 0]
    if content_fetch_times:
        summary.content_fetch_mean = statistics.mean(content_fetch_times)
    
    # Content success rate
    total_results = sum(r.results_count for r in results if r.success)
    total_with_content = sum(r.results_with_content for r in results if r.success)
    if total_results > 0:
        summary.content_fetch_success_rate = (total_with_content / total_results) * 100
    
    # Throughput
    summary.total_duration_s = total_duration
    summary.throughput_rps = summary.total_requests / total_duration if total_duration > 0 else 0
    
    # Error breakdown
    for result in results:
        if not result.success and result.error_type:
            summary.errors_by_type[result.error_type] = summary.errors_by_type.get(result.error_type, 0) + 1
    
    # SLA compliance check
    summary.sla_p95_passed = summary.latency_p95 <= summary.sla_p95_target_ms
    summary.sla_p99_passed = summary.latency_p99 <= summary.sla_p99_target_ms
    
    return summary


def print_progress(current: int, total: int):
    """Print progress bar."""
    percent = (current / total) * 100
    bar_length = 40
    filled = int(bar_length * current // total)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\r  Progress: [{bar}] {current}/{total} ({percent:.1f}%)", end="", flush=True)


def print_summary(summary: BenchmarkSummary, mode: str):
    """Print formatted summary to console."""
    print("\n" + "=" * 70)
    print("  BENCHMARK RESULTS")
    print("=" * 70)
    
    print(f"\n📊 Overview:")
    print(f"   Total Requests:    {summary.total_requests}")
    print(f"   Successful:        {summary.successful} ({(summary.successful/summary.total_requests*100):.1f}%)")
    print(f"   Failed:            {summary.failed} ({(summary.failed/summary.total_requests*100):.1f}%)")
    print(f"   Cached:            {summary.cached}")
    
    print(f"\n⏱️  Latency (end-to-end):")
    print(f"   Min:     {summary.latency_min:>8.1f} ms")
    print(f"   Max:     {summary.latency_max:>8.1f} ms")
    print(f"   Mean:    {summary.latency_mean:>8.1f} ms")
    print(f"   p50:     {summary.latency_p50:>8.1f} ms")
    print(f"   p95:     {summary.latency_p95:>8.1f} ms  {'✅' if summary.sla_p95_passed else '❌'} (target: <{summary.sla_p95_target_ms}ms)")
    print(f"   p99:     {summary.latency_p99:>8.1f} ms  {'✅' if summary.sla_p99_passed else '❌'} (target: <{summary.sla_p99_target_ms}ms)")
    
    if summary.search_time_mean > 0:
        print(f"\n🔍 SERP API Time (search only):")
        print(f"   Min:     {summary.search_time_min:>8.1f} ms")
        print(f"   Max:     {summary.search_time_max:>8.1f} ms")
        print(f"   Mean:    {summary.search_time_mean:>8.1f} ms")
        print(f"   p50:     {summary.search_time_p50:>8.1f} ms")
        print(f"   p95:     {summary.search_time_p95:>8.1f} ms")
        print(f"   p99:     {summary.search_time_p99:>8.1f} ms")
    
    if mode == "full" and summary.content_fetch_mean > 0:
        print(f"\n📄 Content Fetching:")
        print(f"   Mean Time:      {summary.content_fetch_mean:>8.1f} ms")
        print(f"   Success Rate:   {summary.content_fetch_success_rate:>8.1f}%")
    
    print(f"\n🚀 Throughput:")
    print(f"   Duration:      {summary.total_duration_s:>8.2f} s")
    print(f"   Requests/sec:  {summary.throughput_rps:>8.2f} rps")
    
    if summary.errors_by_type:
        print(f"\n❌ Errors:")
        for error_type, count in sorted(summary.errors_by_type.items(), key=lambda x: -x[1]):
            print(f"   {error_type}: {count}")
    
    print("\n" + "=" * 70)
    
    # SLA summary
    print("\n📋 SLA Compliance:")
    if summary.sla_p95_passed and summary.sla_p99_passed:
        print("   ✅ All SLA targets met!")
    else:
        if not summary.sla_p95_passed:
            print(f"   ❌ p95 latency ({summary.latency_p95:.1f}ms) exceeds target ({summary.sla_p95_target_ms}ms)")
        if not summary.sla_p99_passed:
            print(f"   ❌ p99 latency ({summary.latency_p99:.1f}ms) exceeds target ({summary.sla_p99_target_ms}ms)")


def save_results(
    results: List[RequestResult],
    summary: BenchmarkSummary,
    output_path: str,
    config: Dict[str, Any],
):
    """Save results to JSON file."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "summary": asdict(summary),
        "results": [asdict(r) for r in results],
    }
    
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")


async def check_service_health(url: str) -> bool:
    """Check if the websearch service is running."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("status") == "healthy"
    except Exception:
        pass
    return False


async def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the websearch service (Brightdata provider)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test (10 requests, 2 concurrent)
  python benchmark_brightdata.py --mode serp --concurrency 2 --requests 10

  # Stress test SERP-only mode (100 requests, 20 concurrent)
  python benchmark_brightdata.py --mode serp --concurrency 20 --requests 100

  # Full mode with content fetching (50 requests, 10 concurrent)
  python benchmark_brightdata.py --mode full --concurrency 10 --requests 50

  # Custom queries from file
  python benchmark_brightdata.py --mode serp --queries-file my_queries.txt --requests 50
        """
    )
    
    parser.add_argument(
        "--url",
        default="http://localhost:8002",
        help="Websearch service URL (default: http://localhost:8002)"
    )
    parser.add_argument(
        "--mode",
        choices=["serp", "full"],
        default="serp",
        help="Test mode: 'serp' (SERP API only, uses cache) or 'full' (SERP + content fetching)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Number of concurrent requests (default: 10)"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=100,
        help="Total number of requests to send (default: 100)"
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Max results per search query (default: 5)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Request timeout in seconds (default: 60)"
    )
    parser.add_argument(
        "--queries-file",
        type=str,
        help="Path to file with queries (one per line)"
    )
    parser.add_argument(
        "--start-date",
        type=str,
        help="Start date filter (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end-date",
        type=str,
        help="End date filter (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file path"
    )
    parser.add_argument(
        "--sla-p95",
        type=float,
        default=500.0,
        help="Target p95 latency in ms (default: 500)"
    )
    parser.add_argument(
        "--sla-p99",
        type=float,
        default=1000.0,
        help="Target p99 latency in ms (default: 1000)"
    )
    
    args = parser.parse_args()
    
    # Load queries
    if args.queries_file:
        with open(args.queries_file) as f:
            queries = [line.strip() for line in f if line.strip()]
        if not queries:
            print("❌ Error: queries file is empty")
            return
    else:
        queries = DEFAULT_QUERIES.copy()
        random.shuffle(queries)
    
    # Print configuration
    print("\n" + "=" * 70)
    print("  WEBSEARCH BENCHMARK - BRIGHTDATA PROVIDER")
    print("=" * 70)
    print(f"\n📌 Configuration:")
    print(f"   URL:          {args.url}")
    print(f"   Mode:         {args.mode} {'(uses cache to isolate SERP performance)' if args.mode == 'serp' else '(full pipeline with content fetching)'}")
    print(f"   Concurrency:  {args.concurrency}")
    print(f"   Requests:     {args.requests}")
    print(f"   Max Results:  {args.max_results}")
    print(f"   Queries:      {len(queries)} unique")
    print(f"   SLA Targets:  p95 < {args.sla_p95}ms, p99 < {args.sla_p99}ms")
    if args.start_date or args.end_date:
        print(f"   Date Filter:  {args.start_date or 'any'} → {args.end_date or 'any'}")
    
    # Check service health
    print(f"\n🔍 Checking service health...")
    if not await check_service_health(args.url):
        print(f"❌ Error: Websearch service not responding at {args.url}")
        print("   Make sure the service is running and accessible.")
        return
    print(f"   ✅ Service is healthy")
    
    # Run benchmark
    print(f"\n🚀 Starting benchmark...")
    
    results, summary = await run_benchmark(
        url=args.url,
        mode=args.mode,
        concurrency=args.concurrency,
        total_requests=args.requests,
        queries=queries,
        max_results=args.max_results,
        timeout=args.timeout,
        start_date=args.start_date,
        end_date=args.end_date,
        progress_callback=print_progress,
    )
    
    # Update SLA targets
    summary.sla_p95_target_ms = args.sla_p95
    summary.sla_p99_target_ms = args.sla_p99
    summary.sla_p95_passed = summary.latency_p95 <= args.sla_p95
    summary.sla_p99_passed = summary.latency_p99 <= args.sla_p99
    
    # Print summary
    print_summary(summary, args.mode)
    
    # Save results if output path specified
    if args.output:
        config = {
            "url": args.url,
            "mode": args.mode,
            "concurrency": args.concurrency,
            "requests": args.requests,
            "max_results": args.max_results,
            "timeout": args.timeout,
            "queries_count": len(queries),
            "start_date": args.start_date,
            "end_date": args.end_date,
            "sla_p95": args.sla_p95,
            "sla_p99": args.sla_p99,
        }
        save_results(results, summary, args.output, config)


if __name__ == "__main__":
    asyncio.run(main())
