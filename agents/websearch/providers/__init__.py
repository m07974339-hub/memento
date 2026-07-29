"""
Web Search Providers

Provider implementations for different search APIs.
"""

from .base import SearchProvider, SearchResult
from .tavily import TavilyProvider
from .brave import BraveProvider
from .google import GoogleProvider
from .brightdata import BrightdataProvider
from .content_fetcher import (
    AsyncContentFetcher,
    FetchResult,
    get_content_fetcher,
    close_default_fetcher,
    set_stats_callbacks,
)
from .crawl4ai_fetcher import (
    Crawl4AIFetcher,
    Crawl4AIResult,
    get_crawl4ai_fetcher,
    CRAWL4AI_AVAILABLE,
)

__all__ = [
    "SearchProvider",
    "SearchResult",
    "TavilyProvider",
    "BraveProvider",
    "GoogleProvider",
    "BrightdataProvider",
    "AsyncContentFetcher",
    "FetchResult",
    "get_content_fetcher",
    "close_default_fetcher",
    "set_stats_callbacks",
    "Crawl4AIFetcher",
    "Crawl4AIResult",
    "get_crawl4ai_fetcher",
    "CRAWL4AI_AVAILABLE",
]

