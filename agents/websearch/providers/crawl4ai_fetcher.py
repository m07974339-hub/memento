"""
Crawl4AI Content Fetcher

Web content extraction using crawl4ai's AsyncWebCrawler with browser automation.
Provides better JavaScript rendering and anti-bot bypass than simple HTTP requests.

Used as a parallel content fetching option alongside simple HTTP, before falling back
to Brightdata proxy.

ARCHITECTURE: Uses a PERSISTENT browser instance instead of creating new browsers
for each fetch. This eliminates TargetClosedError/InvalidStateError that occurred
when too many browsers were created/destroyed rapidly.
"""

import asyncio
import os
import time
from typing import Optional, Tuple
from dataclasses import dataclass
from contextlib import asynccontextmanager

try:
    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
    from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
    from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
    CRAWL4AI_AVAILABLE = True
except ImportError:
    CRAWL4AI_AVAILABLE = False
    AsyncWebCrawler = None
    CrawlerRunConfig = None

from trafilatura import extract


# =============================================================================
# CrawlerPool - Manages multiple browser instances
# =============================================================================

class CrawlerPool:
    """
    Manages a pool of independent AsyncWebCrawler instances (browsers).
    
    Why: High concurrency (50+) causes a single browser process to crash.
    Solution: Distribute load across multiple browser processes (Round Robin).
    Each browser is limited to a safe concurrency level (e.g. 10 tabs).
    """
    
    def __init__(self, size: int = 5, concurrency_per_browser: int = 10):
        self.size = size
        self.concurrency_per_browser = concurrency_per_browser
        self._crawlers = []  # List of dicts: {'crawler': crawler, 'semaphore': semaphore, 'id': int}
        self._index = 0  # Round robin index
        self._lock = asyncio.Lock()
        self._initialized = False
        
    async def initialize(self):
        """Start all browsers in the pool."""
        if self._initialized:
            return
            
        async with self._lock:
            if self._initialized:
                return
                
            print(f"[Crawl4AI] Initializing pool of {self.size} browsers...", flush=True)
            for i in range(self.size):
                try:
                    crawler = AsyncWebCrawler(verbose=False)
                    await crawler.start()
                    print(f"[Crawl4AI] ✅ Browser {i+1}/{self.size} ready", flush=True)
                    
                    self._crawlers.append({
                        'crawler': crawler,
                        'semaphore': asyncio.Semaphore(self.concurrency_per_browser),
                        'id': i
                    })
                except Exception as e:
                    print(f"[Crawl4AI] ❌ Failed to start browser {i+1}: {e}", flush=True)
            
            if not self._crawlers:
                self._initialized = False # Allow retry
                print(f"[Crawl4AI] ❌ CRITICAL: All {self.size} browsers failed to start!", flush=True)
            else:
                self._initialized = True
                print(f"[Crawl4AI] Pool initialized with {len(self._crawlers)}/{self.size} active browsers", flush=True)
            
    async def get_crawler(self):
        """
        Get a crawler instance and its semaphore using Round Robin.
        Returns a context manager yielding (crawler, id).
        """
        if not self._initialized:
            await self.initialize()
            
        if not self._crawlers:
            raise RuntimeError("Browser pool failed to initialize (no browsers available). Check logs for startup errors.")

        # Select next crawler (Round Robin)
        # No lock needed here for atomic int increment/modulo in Python (GIL)
        # But safest to keep it simple
        self._index = (self._index + 1) % len(self._crawlers)
        entry = self._crawlers[self._index]
        
        return entry

    @asynccontextmanager
    async def borrow(self):
        """Async context manager to borrow a crawler with semaphore protection."""
        entry = await self.get_crawler()
        
        # Acquire the per-browser semaphore
        async with entry['semaphore']:
            yield entry['crawler']
        
    async def close(self):
        """Close all browsers in the pool."""
        print("[Crawl4AI] Closing browser pool...", flush=True)
        for entry in self._crawlers:
            try:
                if entry['crawler']:
                    await entry['crawler'].close()
            except Exception as e:
                print(f"[Crawl4AI] Error closing browser {entry['id']}: {e}", flush=True)
        self._crawlers = []
        self._initialized = False

# Global pool instance
_crawler_pool: Optional[CrawlerPool] = None



@dataclass
class Crawl4AIResult:
    """Result from a crawl4ai fetch attempt."""
    success: bool
    content: Optional[str]
    fetch_time_ms: float
    error_type: Optional[str] = None  # "timeout", "crawl_failed", "extraction_failed", etc.
    error_detail: Optional[str] = None  # Human-readable error description


class Crawl4AIFetcher:
    """
    Content fetcher using crawl4ai's browser-based crawler.
    
    Crawl4ai provides:
    - Full browser rendering (JavaScript support)
    - Better handling of dynamic content
    - Built-in content extraction
    
    We still use trafilatura on top for consistent extraction quality.
    """
    
    def __init__(
        self,
        timeout: float = 20.0,
        max_content_length: int = 30000,
        min_content_length: int = 100,
        verbose: bool = False,
    ):
        """
        Initialize the crawl4ai fetcher.
        
        Args:
            timeout: Timeout for each crawl operation
            max_content_length: Maximum content length to return
            min_content_length: Minimum content length to be considered valid
            verbose: Enable verbose logging from crawl4ai
        """
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.min_content_length = min_content_length
        self.verbose = verbose
        
        if not CRAWL4AI_AVAILABLE:
            print("[Crawl4AI] Warning: crawl4ai not installed, fetcher will be disabled", flush=True)
    
    def is_available(self) -> bool:
        """Check if crawl4ai is available."""
        return CRAWL4AI_AVAILABLE
    
    def _build_config(self) -> "CrawlerRunConfig":
        """Build crawler configuration."""
        return CrawlerRunConfig(
            deep_crawl_strategy=BFSDeepCrawlStrategy(
                max_depth=0,  # No deep crawling, just the target page
                include_external=False
            ),
            scraping_strategy=LXMLWebScrapingStrategy(),
            verbose=self.verbose,
        )
    
    def _extract_content(self, html: str) -> Optional[str]:
        """
        Extract main content using trafilatura.
        
        We use trafilatura for consistency with our other fetchers,
        even though crawl4ai provides its own extraction.
        """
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
            print(f"[Crawl4AI] Extraction error: {e}", flush=True)
            return None
    
    async def fetch(self, url: str) -> Crawl4AIResult:
        """
        Fetch content from a URL using crawl4ai.
        
        Uses a PERSISTENT browser instance to avoid TargetClosedError from
        rapid browser creation/destruction. The browser is started once and
        reused for all concurrent fetches.
        
        Args:
            url: URL to fetch
            
        Returns:
            Crawl4AIResult with content and timing/error details
        """
        if not CRAWL4AI_AVAILABLE:
            return Crawl4AIResult(
                success=False,
                content=None,
                fetch_time_ms=0,
                error_type="unavailable",
                error_detail="crawl4ai library not installed"
            )
        
        start_time = time.time()
        url_short = url[:50] + "..." if len(url) > 50 else url
        
        try:
            # Get the pool (starts browsers if needed)
            global _crawler_pool
            if _crawler_pool is None:
                _crawler_pool = CrawlerPool(size=5, concurrency_per_browser=10)
                await _crawler_pool.initialize()
            
            config = self._build_config()
            
            # Borrow a crawler from the pool (includes semaphore acquisition)
            try:
                async with _crawler_pool.borrow() as crawler:
                    result = await asyncio.wait_for(
                        crawler.arun(url, config=config),
                        timeout=self.timeout
                    )
            except asyncio.TimeoutError:
                elapsed = (time.time() - start_time) * 1000
                return Crawl4AIResult(
                    success=False,
                    content=None,
                    fetch_time_ms=elapsed,
                    error_type="timeout",
                    error_detail=f"timeout after {elapsed/1000:.1f}s"
                )
            elapsed = (time.time() - start_time) * 1000
            
            # Handle list or single result
            if isinstance(result, list):
                selected = next((r for r in result if getattr(r, "success", False)), None)
            else:
                selected = result if getattr(result, "success", False) else None
            
            if not selected:
                return Crawl4AIResult(
                    success=False,
                    content=None,
                    fetch_time_ms=elapsed,
                    error_type="crawl_failed",
                    error_detail="crawler returned no successful result"
                )
            
            # Try to get HTML content from various attributes
            html_source = None
            for attr in ("cleaned_html", "html", "raw_html", "content_html"):
                if hasattr(selected, attr):
                    html_source = getattr(selected, attr)
                    if html_source:
                        break
            
            if not html_source:
                # Fall back to markdown if no HTML
                markdown = getattr(selected, "markdown", "") or ""
                if markdown:
                    # Simple markdown to text - just use it directly
                    content = markdown[:self.max_content_length] if len(markdown) > self.max_content_length else markdown
                    if len(content) >= self.min_content_length:
                        print(f"[Crawl4AI] ✅ {url_short} ({len(content)} chars via markdown)", flush=True)
                        return Crawl4AIResult(
                            success=True,
                            content=content,
                            fetch_time_ms=elapsed,
                        )
                
                return Crawl4AIResult(
                    success=False,
                    content=None,
                    fetch_time_ms=elapsed,
                    error_type="no_content",
                    error_detail="no HTML or markdown content in response"
                )
            
            # Extract content using trafilatura (CPU-bound — off the event loop)
            content = await asyncio.to_thread(self._extract_content, html_source)

            if content:
                print(f"[Crawl4AI] ✅ {url_short} ({len(content)} chars)", flush=True)
                return Crawl4AIResult(
                    success=True,
                    content=content,
                    fetch_time_ms=elapsed,
                )
            else:
                return Crawl4AIResult(
                    success=False,
                    content=None,
                    fetch_time_ms=elapsed,
                    error_type="extraction_failed",
                    error_detail="trafilatura could not extract meaningful content"
                )

        except RuntimeError as e:
            # Pool failed to initialize (e.g. missing system dependencies)
            elapsed = (time.time() - start_time) * 1000
            print(f"[Crawl4AI] ❌ Pool error: {e}", flush=True)
            return Crawl4AIResult(
                success=False,
                content=None,
                fetch_time_ms=elapsed,
                error_type="unavailable",
                error_detail=str(e)
            )
                
        except asyncio.CancelledError:
            elapsed = (time.time() - start_time) * 1000
            return Crawl4AIResult(
                success=False,
                content=None,
                fetch_time_ms=elapsed,
                error_type="cancelled",
                error_detail="fetch was cancelled"
            )
        except Exception as e:
            global _persistent_crawler
            elapsed = (time.time() - start_time) * 1000
            error_msg = str(e) or type(e).__name__
            error_type = "error"
            
            # Handle Playwright-specific errors (browser crash)
            is_browser_crash = (
                "TargetClosedError" in type(e).__name__ or 
                "Target page, context or browser has been closed" in str(e) or
                "InvalidStateError" in type(e).__name__ or 
                "invalid state" in str(e).lower()
            )
            
            if is_browser_crash:
                error_type = "browser_crash"
                error_msg = "Browser crashed, will restart on next request"
            if is_browser_crash:
                error_type = "browser_crash"
                error_msg = "Browser crashed on specific pool instance"
                print(f"[Crawl4AI] ⚠️ Browser crashed, will be retried by pool next time (no auto-restart implemented yet)", flush=True)
            else:
                print(f"[Crawl4AI] ❌ {url_short}: {error_msg}", flush=True)
            
            return Crawl4AIResult(
                success=False,
                content=None,
                fetch_time_ms=elapsed,
                error_type=error_type,
                error_detail=error_msg[:200]
            )


# Singleton instance
_default_fetcher: Optional[Crawl4AIFetcher] = None


def get_crawl4ai_fetcher(
    timeout: float = 20.0,
    verbose: bool = False,
) -> Crawl4AIFetcher:
    """Get a shared crawl4ai fetcher instance."""
    global _default_fetcher
    if _default_fetcher is None:
        _default_fetcher = Crawl4AIFetcher(timeout=timeout, verbose=verbose)
    return _default_fetcher


async def close_crawl4ai_fetcher():
    """Close the shared crawl4ai fetcher and browser pool."""
    global _default_fetcher, _crawler_pool
    if _default_fetcher:
        _default_fetcher = None
    
    # Close the pool
    if _crawler_pool:
        await _crawler_pool.close()
        _crawler_pool = None



