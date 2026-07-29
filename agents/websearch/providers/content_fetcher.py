"""
Shared Async Content Fetcher

High-quality content extraction utility using trafilatura.
Supports parallel fetching with simple HTTP + crawl4ai, with proxy fallback for anti-bot bypass.

Pipeline:
1. Skip known problematic domains
2. Try simple HTTP + crawl4ai in parallel (use first success)
3. If both fail, fall back to Brightdata proxy (if configured)

Used by search providers to populate raw_content field (similar to Tavily's native support).
"""

import asyncio
import time
import sys
import os
from dataclasses import dataclass, field
from typing import Optional, List, Callable, Awaitable, Tuple
import httpx
from trafilatura import extract

# Add parent directory to path for tracing import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracing import log as trace_log

# Type for stats callback: async function that takes URL as argument
StatsCallback = Callable[[str], Awaitable[None]]
# Type for error callback: async function that takes (url, fetch_method, error_type, error_detail)
ErrorCallback = Callable[[str, str, str, str], Awaitable[None]]


# =============================================================================
# FetchResult - Detailed tracking per URL
# =============================================================================

@dataclass
class FetchResult:
    """
    Detailed result from a content fetch attempt.
    
    Tracks which method succeeded, timing, and error details.
    Used for both API responses and stats tracking.
    """
    url: str
    content: Optional[str]
    fetch_method: str  # "simple", "crawl4ai", "proxy", "skip", "none"
    fetch_time_ms: float
    success: bool
    error_type: Optional[str] = None  # "timeout", "forbidden", "connection", "bot_blocked", "extraction", etc.
    error_detail: Optional[str] = None  # "timeout after 15.2s", "HTTP 403 Forbidden", etc.
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "url": self.url,
            "content": self.content,
            "fetch_method": self.fetch_method,
            "fetch_time_ms": round(self.fetch_time_ms, 1),
            "success": self.success,
            "error_type": self.error_type,
            "error_detail": self.error_detail,
        }


# =============================================================================
# Global stats callbacks
# =============================================================================

_stats_callbacks: dict = {
    "simple_success": None,
    "simple_failure": None,
    "crawl4ai_success": None,
    "crawl4ai_failure": None,
    "proxy_success": None,
    "proxy_failure": None,
    "skip_domain": None,
    "record_error": None,  # Error recording callback
}


def set_stats_callbacks(
    simple_success: Optional[StatsCallback] = None,
    simple_failure: Optional[StatsCallback] = None,
    crawl4ai_success: Optional[StatsCallback] = None,
    crawl4ai_failure: Optional[StatsCallback] = None,
    proxy_success: Optional[StatsCallback] = None,
    proxy_failure: Optional[StatsCallback] = None,
    skip_domain: Optional[StatsCallback] = None,
    record_error: Optional[ErrorCallback] = None,
):
    """
    Set global callbacks for stats tracking.
    
    Called by the API module to enable stats recording.
    """
    global _stats_callbacks
    _stats_callbacks = {
        "simple_success": simple_success,
        "simple_failure": simple_failure,
        "crawl4ai_success": crawl4ai_success,
        "crawl4ai_failure": crawl4ai_failure,
        "proxy_success": proxy_success,
        "proxy_failure": proxy_failure,
        "skip_domain": skip_domain,
        "record_error": record_error,
    }


async def _record_stat(stat_type: str, url: str):
    """Record a stat if callback is set."""
    callback = _stats_callbacks.get(stat_type)
    if callback:
        try:
            await callback(url)
        except Exception as e:
            print(f"[ContentFetcher] Stats callback error: {e}", flush=True)


async def _record_error(url: str, fetch_method: str, error_type: str, error_detail: str = None):
    """Record a fetch error if callback is set."""
    callback = _stats_callbacks.get("record_error")
    if callback:
        try:
            await callback(url, fetch_method, error_type, error_detail)
        except Exception as e:
            print(f"[ContentFetcher] Error recording callback error: {e}", flush=True)


# =============================================================================
# AsyncContentFetcher - Main class with parallel fetch support
# =============================================================================

class AsyncContentFetcher:
    """
    Async content fetcher with parallel simple + crawl4ai and trafilatura extraction.
    
    Trafilatura is specifically designed for web content extraction and provides
    much better results than generic BeautifulSoup parsing:
    - Automatic boilerplate removal (ads, navs, footers)
    - Multiple fallback extractors
    - Better heuristics for finding main content
    
    Fetch Pipeline:
    1. Skip known problematic domains
    2. Try simple HTTP + crawl4ai in parallel (use first success)
    3. If both fail, fall back to proxy (if configured)
    """
    
    # Domains that typically block simple requests or provide no useful content
    # These are skipped entirely (not even attempted)
    SKIP_DOMAINS = [
        'youtube.com', 'youtu.be',      # Video platforms - no text content
        'linkedin.com',                  # Requires auth
        'twitter.com', 'x.com',          # Dynamic content / requires JS
        'facebook.com', 'instagram.com', # Social media / requires auth
        'reddit.com',                    # Rate limiting
    ]
    
    # Domains that consistently block the Brightdata proxy (100% block rate, 10+ attempts)
    # For these, we skip the proxy fallback entirely to save time and cost.
    # Simple fetch is still attempted (occasionally works).
    # Updated 2026-01-17 based on log analysis
    PROXY_BLOCKED_DOMAINS = [
        # High volume blockers (100+ proxy failures, 100% block rate)
        'en.wikipedia.org', 'wikipedia.org', 'simple.wikipedia.org',  # 4654+ failures
        'crunchbase.com',                      # 323 failures
        'pitchbook.com',                       # 220 failures
        'dnb.com',                             # 104 failures
        'zoominfo.com',                        # 240 failures - anti-scraping
        
        # Medium volume blockers (10-100 failures, 100% block rate)
        'investing.com', 'in.investing.com', 'ng.investing.com',
        'bbb.org',
        'abr.business.gov.au',
        'nestle.com', 'nestle.com.mx',
        'zaubacorp.com',
        'sec.gov', 'adviserinfo.sec.gov',
        'guidestar.org',
        'datanyze.com',
        'group.mercedes-benz.com',
        'indiafilings.com',
        
        # New additions from log analysis (2026-01-17)
        'bloomberg.com',                       # 16 failures - anti-bot
        'reuters.com',                         # HTTP 401 - paywall
        'yelp.com',                            # 5 failures
        'tiktok.com',                          # trafilatura extraction fails
        'trademo.com',                         # 403 errors
        'trademarkia.com',                     # 403 errors
        'rocketreach.co',                      # 403 errors
        'brandfetch.com',                      # 403 errors
        'eximpedia.app',                       # 403 errors
        'reachstream.com',                     # 403 errors
        'globalgiving.org',                    # 403 errors
        'cummins.com',                         # 403 errors
        'erc.europa.eu',                       # 403 errors
        'fitchratings.com',                    # trafilatura fails
        'healthscope.com.au',                  # 403 errors
        'therealreal.com',                     # 403 errors
        'dalecarnegie.com',                    # 403 errors
        'hollyhunt.com',                       # 403 errors
    ]
    
    # Anti-bot indicators that trigger proxy fallback
    ANTI_BOT_INDICATORS = [
        'captcha',
        'cf-browser-verification',
        'challenge-running',
        'please verify you are a human',
        'access denied',
        'blocked',
        'ray id',
        'cloudflare',
        'ddos-guard',
        'just a moment',
        'checking your browser',
        'enable javascript',
    ]
    
    # Common user agent for simple requests
    DEFAULT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    
    def __init__(
        self,
        proxy_url: Optional[str] = None,
        simple_timeout: float = 10.0,  # Reduced from 15s
        crawl4ai_timeout: float = 15.0,  # Reduced from 20s
        proxy_timeout: float = 10.0,  # Reduced from 30s - proxy should be fast or not at all
        parallel_timeout: float = 12.0,  # Reduced from 18s - faster parallel phase
        max_content_length: int = 30000,
        min_content_length: int = 100,
        enable_crawl4ai: bool = True,
        enable_proxy: bool = False,  # NEW: Disable proxy by default for speed
    ):
        """
        Initialize the content fetcher.
        
        Args:
            proxy_url: Optional proxy URL for anti-bot bypass (e.g., Brightdata Web Unlocker)
            simple_timeout: Timeout for simple HTTP requests
            crawl4ai_timeout: Timeout for crawl4ai requests
            proxy_timeout: Timeout for proxy requests (longer due to overhead)
            parallel_timeout: Timeout for the parallel simple+crawl4ai phase
            max_content_length: Maximum content length to return (~30K chars like Tavily)
            min_content_length: Minimum content length to be considered valid
            enable_crawl4ai: Whether to use crawl4ai in parallel with simple fetch
        """
        self.proxy_url = proxy_url if enable_proxy else None  # Only set if proxy enabled
        self.simple_timeout = simple_timeout
        self.crawl4ai_timeout = crawl4ai_timeout
        self.proxy_timeout = proxy_timeout
        self.parallel_timeout = parallel_timeout
        self.max_content_length = max_content_length
        self.min_content_length = min_content_length
        self.enable_crawl4ai = enable_crawl4ai
        self.enable_proxy = enable_proxy
        
        self._simple_client: Optional[httpx.AsyncClient] = None
        self._proxy_client: Optional[httpx.AsyncClient] = None
        self._crawl4ai_fetcher = None
        
        # Log proxy status
        if enable_proxy and proxy_url:
            print(f"[ContentFetcher] Proxy fallback ENABLED (timeout={proxy_timeout}s)", flush=True)
        else:
            print(f"[ContentFetcher] Proxy fallback DISABLED for speed", flush=True)
        
        # Lazy load crawl4ai fetcher
        if enable_crawl4ai:
            try:
                from .crawl4ai_fetcher import get_crawl4ai_fetcher, CRAWL4AI_AVAILABLE
                if CRAWL4AI_AVAILABLE:
                    self._crawl4ai_fetcher = get_crawl4ai_fetcher(timeout=crawl4ai_timeout)
                    print("[ContentFetcher] Crawl4AI enabled for parallel fetching", flush=True)
                else:
                    print("[ContentFetcher] Crawl4AI not available, using simple + proxy only", flush=True)
            except ImportError:
                print("[ContentFetcher] Could not import crawl4ai_fetcher module", flush=True)
    
    async def _get_simple_client(self) -> httpx.AsyncClient:
        """Get or create the simple HTTP client."""
        if self._simple_client is None:
            self._simple_client = httpx.AsyncClient(
                timeout=self.simple_timeout,
                follow_redirects=True,
                headers={
                    "User-Agent": self.DEFAULT_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                    "Accept-Encoding": "gzip, deflate",
                    "DNT": "1",
                    "Connection": "keep-alive",
                    "Upgrade-Insecure-Requests": "1",
                }
            )
        return self._simple_client
    
    async def _get_proxy_client(self) -> Optional[httpx.AsyncClient]:
        """Get or create the proxy client."""
        if self._proxy_client is None and self.proxy_url:
            self._proxy_client = httpx.AsyncClient(
                proxy=self.proxy_url,
                timeout=self.proxy_timeout,
                follow_redirects=True,
                headers={
                    "User-Agent": self.DEFAULT_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                }
            )
        return self._proxy_client
    
    def _extract_content(self, html: str) -> Optional[str]:
        """Extract main content using trafilatura."""
        try:
            content = extract(
                html,
                include_tables=False,
                include_comments=False,
                include_links=False,
                output_format="txt",
                favor_recall=True,
            )
            
            if content and len(content) >= self.min_content_length:
                if len(content) > self.max_content_length:
                    content = content[:self.max_content_length]
                return content
            
            return None
            
        except Exception as e:
            print(f"[ContentFetcher] Extraction error: {e}", flush=True)
            return None
    
    def _has_anti_bot_protection(self, html: str) -> bool:
        """Check if response indicates anti-bot protection."""
        html_lower = html[:3000].lower()
        return any(indicator in html_lower for indicator in self.ANTI_BOT_INDICATORS)
    
    def _should_skip_url(self, url: str) -> bool:
        """Check if URL should be skipped entirely (problematic domains)."""
        url_lower = url.lower()
        return any(domain in url_lower for domain in self.SKIP_DOMAINS)
    
    def _should_skip_proxy(self, url: str) -> bool:
        """Check if proxy should be skipped for this URL (known to always fail)."""
        url_lower = url.lower()
        return any(domain in url_lower for domain in self.PROXY_BLOCKED_DOMAINS)
    
    async def _fetch_simple_with_details(self, url: str) -> Tuple[Optional[str], str, str]:
        """
        Simple HTTP fetch with detailed error tracking.
        
        Returns:
            Tuple of (content, error_type, error_detail)
        """
        start_time = time.time()
        
        try:
            client = await self._get_simple_client()
            response = await client.get(url)
            response.raise_for_status()
            
            # Check for anti-bot protection
            if self._has_anti_bot_protection(response.text):
                return None, "bot_blocked", "anti-bot protection detected"

            # trafilatura extraction is CPU-bound — run it off the event loop.
            content = await asyncio.to_thread(self._extract_content, response.text)
            if content:
                return content, "", ""
            else:
                return None, "extraction", "trafilatura could not extract content"
                
        except httpx.TimeoutException:
            elapsed = (time.time() - start_time) * 1000
            return None, "timeout", f"timeout after {elapsed/1000:.1f}s"
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 403:
                return None, "forbidden", f"HTTP 403 Forbidden"
            elif status == 401:
                return None, "unauthorized", f"HTTP 401 Unauthorized"
            elif status == 429:
                return None, "rate_limited", f"HTTP 429 Too Many Requests"
            elif status >= 500:
                return None, "server_error", f"HTTP {status} Server Error"
            else:
                return None, "http_error", f"HTTP {status}"
        except httpx.ConnectError:
            return None, "connection", "connection failed"
        except httpx.ConnectTimeout:
            elapsed = (time.time() - start_time) * 1000
            return None, "timeout", f"connection timeout after {elapsed/1000:.1f}s"
        except Exception as e:
            return None, "error", str(e)[:100]
    
    async def _fetch_via_proxy_with_details(self, url: str) -> Tuple[Optional[str], str, str]:
        """
        Fetch via proxy with detailed error tracking.
        
        Returns:
            Tuple of (content, error_type, error_detail)
        """
        start_time = time.time()
        
        try:
            client = await self._get_proxy_client()
            if not client:
                return None, "no_proxy", "proxy not configured"
            
            response = await client.get(url)
            response.raise_for_status()

            # trafilatura extraction is CPU-bound — run it off the event loop.
            content = await asyncio.to_thread(self._extract_content, response.text)
            if content:
                return content, "", ""
            else:
                return None, "extraction", "trafilatura could not extract content"
                
        except httpx.TimeoutException:
            elapsed = (time.time() - start_time) * 1000
            return None, "timeout", f"proxy timeout after {elapsed/1000:.1f}s"
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 403:
                return None, "forbidden", f"HTTP 403 via proxy"
            elif status == 401:
                return None, "unauthorized", f"HTTP 401 via proxy"
            elif status == 429:
                return None, "rate_limited", f"HTTP 429 via proxy"
            elif status >= 500:
                return None, "server_error", f"HTTP {status} via proxy"
            else:
                return None, "http_error", f"HTTP {status} via proxy"
        except httpx.ConnectError:
            return None, "connection", "proxy connection failed"
        except Exception as e:
            return None, "error", f"proxy error: {str(e)[:80]}"
    
    async def fetch_content_detailed(self, url: str) -> FetchResult:
        """
        Fetch content with detailed tracking.
        
        Pipeline:
        1. Skip known problematic domains
        2. Try simple HTTP + crawl4ai in parallel (use first success)
        3. If both fail, fall back to proxy (if configured)
        
        Returns:
            FetchResult with content and detailed timing/error info
        """
        start_time = time.time()
        url_short = url[:50] + "..." if len(url) > 50 else url
        
        # Skip problematic domains
        if self._should_skip_url(url):
            trace_log(f"SKIP (domain): {url_short}", "ContentFetcher")
            await _record_stat("skip_domain", url)
            return FetchResult(
                url=url,
                content=None,
                fetch_method="skip",
                fetch_time_ms=(time.time() - start_time) * 1000,
                success=False,
                error_type="skip_domain",
                error_detail="domain in skip list (no useful content)"
            )
        
        # Phase 1: Try simple + crawl4ai in parallel
        simple_error_type = ""
        simple_error_detail = ""
        crawl4ai_error_type = ""
        crawl4ai_error_detail = ""
        
        async def try_simple():
            return await self._fetch_simple_with_details(url)
        
        async def try_crawl4ai():
            if self._crawl4ai_fetcher:
                result = await self._crawl4ai_fetcher.fetch(url)
                if result.success:
                    return result.content, "", ""
                else:
                    return None, result.error_type or "error", result.error_detail or "unknown"
            return None, "unavailable", "crawl4ai not available"
        
        # Run in parallel with first-success logic
        if self._crawl4ai_fetcher:
            # Both methods available - run in parallel
            try:
                tasks = [
                    asyncio.create_task(try_simple(), name="simple"),
                    asyncio.create_task(try_crawl4ai(), name="crawl4ai"),
                ]
                
                done, pending = await asyncio.wait(
                    tasks,
                    timeout=self.parallel_timeout,
                    return_when=asyncio.FIRST_COMPLETED
                )
                
                # Check completed tasks for success
                for task in done:
                    try:
                        content, error_type, error_detail = task.result()
                        task_name = task.get_name()
                        
                        if content:
                            # Cancel pending tasks
                            for p in pending:
                                p.cancel()
                            
                            elapsed = (time.time() - start_time) * 1000
                            trace_log(f"✅ {task_name.upper()}: {url_short} ({len(content)} chars, {elapsed:.0f}ms)", "ContentFetcher")
                            
                            if task_name == "simple":
                                await _record_stat("simple_success", url)
                            else:
                                await _record_stat("crawl4ai_success", url)
                            
                            return FetchResult(
                                url=url,
                                content=content,
                                fetch_method=task_name,
                                fetch_time_ms=elapsed,
                                success=True,
                            )
                        else:
                            # Track the error
                            if task_name == "simple":
                                simple_error_type = error_type
                                simple_error_detail = error_detail
                            else:
                                crawl4ai_error_type = error_type
                                crawl4ai_error_detail = error_detail
                                print(f"[Crawl4AI] ❌ Failed: {error_type} - {error_detail}", flush=True)
                    except Exception as e:
                        pass
                
                # Wait for remaining tasks if first didn't succeed
                if pending:
                    done2, _ = await asyncio.wait(pending, timeout=5.0)
                    for task in done2:
                        try:
                            content, error_type, error_detail = task.result()
                            task_name = task.get_name()
                            
                            if content:
                                elapsed = (time.time() - start_time) * 1000
                                trace_log(f"✅ {task_name.upper()}: {url_short} ({len(content)} chars, {elapsed:.0f}ms)", "ContentFetcher")
                                
                                if task_name == "simple":
                                    await _record_stat("simple_success", url)
                                else:
                                    await _record_stat("crawl4ai_success", url)
                                
                                return FetchResult(
                                    url=url,
                                    content=content,
                                    fetch_method=task_name,
                                    fetch_time_ms=elapsed,
                                    success=True,
                                )
                            else:
                                if task_name == "simple":
                                    simple_error_type = error_type
                                    simple_error_detail = error_detail
                                else:
                                    crawl4ai_error_type = error_type
                                    crawl4ai_error_detail = error_detail
                                    print(f"[Crawl4AI] ❌ Failed: {error_type} - {error_detail}", flush=True)
                        except Exception:
                            pass
                
            except asyncio.TimeoutError:
                elapsed = (time.time() - start_time) * 1000
                simple_error_type = "timeout"
                simple_error_detail = f"parallel timeout after {elapsed/1000:.1f}s"
        else:
            # Only simple fetch available
            content, simple_error_type, simple_error_detail = await try_simple()
            if content:
                elapsed = (time.time() - start_time) * 1000
                trace_log(f"✅ SIMPLE: {url_short} ({len(content)} chars, {elapsed:.0f}ms)", "ContentFetcher")
                await _record_stat("simple_success", url)
                return FetchResult(
                    url=url,
                    content=content,
                    fetch_method="simple",
                    fetch_time_ms=elapsed,
                    success=True,
                )
        
        # Record failures with error details
        if simple_error_type:
            await _record_stat("simple_failure", url)
            await _record_error(url, "simple", simple_error_type, simple_error_detail)
        if crawl4ai_error_type:
            await _record_stat("crawl4ai_failure", url)
            await _record_error(url, "crawl4ai", crawl4ai_error_type, crawl4ai_error_detail)
        
        # Phase 2: Fall back to proxy
        if self._should_skip_proxy(url):
            elapsed = (time.time() - start_time) * 1000
            trace_log(f"❌ FAILED (proxy blocked domain): {url_short}", "ContentFetcher")
            return FetchResult(
                url=url,
                content=None,
                fetch_method="none",
                fetch_time_ms=elapsed,
                success=False,
                error_type=simple_error_type or crawl4ai_error_type or "failed",
                error_detail=f"simple: {simple_error_detail or 'failed'}; crawl4ai: {crawl4ai_error_detail or 'failed'}; proxy: blocked domain"
            )
        
        if self.proxy_url:
            trace_log(f"⚠️  FALLBACK to proxy: {url_short}", "ContentFetcher")
            content, proxy_error_type, proxy_error_detail = await self._fetch_via_proxy_with_details(url)
            
            elapsed = (time.time() - start_time) * 1000
            
            if content:
                trace_log(f"✅ PROXY: {url_short} ({len(content)} chars, {elapsed:.0f}ms)", "ContentFetcher")
                await _record_stat("proxy_success", url)
                return FetchResult(
                    url=url,
                    content=content,
                    fetch_method="proxy",
                    fetch_time_ms=elapsed,
                    success=True,
                )
            else:
                trace_log(f"❌ PROXY FAILED: {url_short} - {proxy_error_detail}", "ContentFetcher")
                await _record_stat("proxy_failure", url)
                await _record_error(url, "proxy", proxy_error_type, proxy_error_detail)
                return FetchResult(
                    url=url,
                    content=None,
                    fetch_method="none",
                    fetch_time_ms=elapsed,
                    success=False,
                    error_type=proxy_error_type,
                    error_detail=f"all methods failed - proxy: {proxy_error_detail}"
                )
        
        # No proxy available
        elapsed = (time.time() - start_time) * 1000
        trace_log(f"❌ FAILED (no proxy): {url_short}", "ContentFetcher")
        return FetchResult(
            url=url,
            content=None,
            fetch_method="none",
            fetch_time_ms=elapsed,
            success=False,
            error_type=simple_error_type or crawl4ai_error_type or "failed",
            error_detail=f"simple: {simple_error_detail or 'failed'}; crawl4ai: {crawl4ai_error_detail or 'N/A'}"
        )
    
    async def fetch_content(self, url: str) -> Optional[str]:
        """
        Fetch content from a URL (backwards compatible interface).
        
        Returns only the content string, or None if failed.
        """
        result = await self.fetch_content_detailed(url)
        return result.content
    
    async def fetch_all_detailed(
        self,
        urls: List[str],
        timeout: float = 15.0,
    ) -> List[FetchResult]:
        """
        Fetch content for multiple URLs concurrently with detailed tracking.
        
        Args:
            urls: List of URLs to fetch
            timeout: Overall timeout for all fetches
            
        Returns:
            List of FetchResult objects with detailed info
        """
        if not urls:
            return []
        
        trace_log(f"Fetching content for {len(urls)} URLs...", "ContentFetcher")
        fetch_start = time.time()
        
        try:
            tasks = [self.fetch_content_detailed(url) for url in urls]
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout
            )
            
            # Process results
            processed_results = []
            success_count = 0
            
            for i, result in enumerate(results):
                if isinstance(result, FetchResult):
                    processed_results.append(result)
                    if result.success:
                        success_count += 1
                elif isinstance(result, Exception):
                    # Task raised an exception
                    processed_results.append(FetchResult(
                        url=urls[i],
                        content=None,
                        fetch_method="none",
                        fetch_time_ms=0,
                        success=False,
                        error_type="exception",
                        error_detail=str(result)[:100]
                    ))
                else:
                    processed_results.append(FetchResult(
                        url=urls[i],
                        content=None,
                        fetch_method="none",
                        fetch_time_ms=0,
                        success=False,
                        error_type="unknown",
                        error_detail="unexpected result type"
                    ))
            
            total_time = (time.time() - fetch_start) * 1000
            trace_log(f"Completed {success_count}/{len(urls)} URLs in {total_time:.0f}ms", "ContentFetcher")
            return processed_results
            
        except asyncio.TimeoutError:
            elapsed = (time.time() - fetch_start) * 1000
            trace_log(f"Timeout after {elapsed/1000:.1f}s - returning partial results", "ContentFetcher")
            return [
                FetchResult(
                    url=url,
                    content=None,
                    fetch_method="none",
                    fetch_time_ms=elapsed,
                    success=False,
                    error_type="timeout",
                    error_detail=f"batch timeout after {elapsed/1000:.1f}s"
                )
                for url in urls
            ]
        except Exception as e:
            print(f"[ContentFetcher] Batch fetch error: {e}", flush=True)
            return [
                FetchResult(
                    url=url,
                    content=None,
                    fetch_method="none",
                    fetch_time_ms=0,
                    success=False,
                    error_type="error",
                    error_detail=str(e)[:100]
                )
                for url in urls
            ]
    
    async def fetch_all(
        self,
        urls: List[str],
        timeout: float = 90.0,
    ) -> List[Optional[str]]:
        """
        Fetch content for multiple URLs concurrently (backwards compatible).
        
        Returns:
            List of extracted content (or None for failed URLs)
        """
        results = await self.fetch_all_detailed(urls, timeout)
        return [r.content for r in results]
    
    async def close(self):
        """Close HTTP clients and release resources."""
        if self._simple_client:
            await self._simple_client.aclose()
            self._simple_client = None
        if self._proxy_client:
            await self._proxy_client.aclose()
            self._proxy_client = None


# =============================================================================
# Singleton and helper functions
# =============================================================================

_default_fetcher: Optional[AsyncContentFetcher] = None


def get_content_fetcher(
    proxy_url: Optional[str] = None,
    enable_crawl4ai: bool = True,
    enable_proxy: bool = False,
    proxy_timeout: float = 10.0,
    parallel_timeout: float = 12.0,
) -> AsyncContentFetcher:
    """
    Get a shared content fetcher instance.
    
    For most use cases, providers can share a single fetcher.
    If you need custom settings, create your own instance.
    
    Args:
        proxy_url: URL for proxy fallback (only used if enable_proxy=True)
        enable_crawl4ai: Use crawl4ai for enhanced JS rendering
        enable_proxy: Enable slow proxy fallback (default: False for speed)
        proxy_timeout: Timeout for proxy requests (default: 10s)
        parallel_timeout: Timeout for parallel simple+crawl4ai phase (default: 12s)
    """
    global _default_fetcher
    if _default_fetcher is None:
        _default_fetcher = AsyncContentFetcher(
            proxy_url=proxy_url,
            enable_crawl4ai=enable_crawl4ai,
            enable_proxy=enable_proxy,
            proxy_timeout=proxy_timeout,
            parallel_timeout=parallel_timeout,
        )
    return _default_fetcher


async def close_default_fetcher():
    """Close the shared content fetcher."""
    global _default_fetcher
    if _default_fetcher:
        await _default_fetcher.close()
        _default_fetcher = None
