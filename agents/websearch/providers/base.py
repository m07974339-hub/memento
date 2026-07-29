"""
Base Search Provider Interface

Abstract base class for all search providers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import asyncio


class QueueFullError(Exception):
    """Raised when the request queue is full and backpressure should be applied."""
    pass


class BoundedSemaphore:
    """
    A semaphore with a bounded waiting queue that rejects requests when full.
    
    This provides backpressure by immediately rejecting requests when too many
    are already waiting, rather than queuing them indefinitely.
    """
    
    def __init__(self, max_concurrent: int, max_queue_size: int = 20):
        """
        Args:
            max_concurrent: Maximum number of concurrent operations
            max_queue_size: Maximum number of requests allowed to wait in queue.
                          When exceeded, new requests are rejected immediately.
        """
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_queue_size = max_queue_size
        self._waiting_count = 0
        self._lock = asyncio.Lock()
    
    async def __aenter__(self):
        async with self._lock:
            if self._waiting_count >= self._max_queue_size:
                raise QueueFullError(
                    f"Queue full: {self._waiting_count} requests waiting "
                    f"(max: {self._max_queue_size}). Try again later."
                )
            self._waiting_count += 1
        
        try:
            await self._semaphore.acquire()
        finally:
            async with self._lock:
                self._waiting_count -= 1
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._semaphore.release()
        return False
    
    @property
    def waiting_count(self) -> int:
        """Number of requests currently waiting in queue."""
        return self._waiting_count
    
    @property
    def queue_capacity(self) -> int:
        """Remaining queue capacity before rejections start."""
        return max(0, self._max_queue_size - self._waiting_count)


@dataclass
class SearchResult:
    """Standardized search result across all providers."""
    url: str
    title: str
    content: str
    snippet: str
    raw_content: Optional[str] = None
    score: Optional[float] = None
    published_date: Optional[str] = None
    # Content fetch details (populated by providers that use content fetching)
    fetch_method: Optional[str] = None  # "simple", "crawl4ai", "proxy", "skip", "none"
    fetch_time_ms: Optional[float] = None
    fetch_error: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "snippet": self.snippet,
            "raw_content": self.raw_content,
            "score": self.score,
            "published_date": self.published_date,
            "fetch_method": self.fetch_method,
            "fetch_time_ms": self.fetch_time_ms,
            "fetch_error": self.fetch_error,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "SearchResult":
        """Create from dictionary."""
        return cls(
            url=data.get("url", ""),
            title=data.get("title", ""),
            content=data.get("content", ""),
            snippet=data.get("snippet", ""),
            raw_content=data.get("raw_content"),
            score=data.get("score"),
            published_date=data.get("published_date"),
            fetch_method=data.get("fetch_method"),
            fetch_time_ms=data.get("fetch_time_ms"),
            fetch_error=data.get("fetch_error"),
        )


class SearchProvider(ABC):
    """
    Abstract base class for search providers.
    
    All providers must implement the search method and provide
    metadata about their capabilities.
    """
    
    # Provider metadata
    name: str = "base"
    supports_date_filter: bool = False
    requires_api_key: bool = True
    
    def __init__(self, api_key: Optional[str] = None, max_concurrent: int = 10, max_queue_size: int = 20):
        """
        Initialize the provider.
        
        Args:
            api_key: API key for the provider
            max_concurrent: Maximum concurrent requests
            max_queue_size: Maximum requests to queue before rejecting (backpressure)
        """
        self.api_key = api_key
        self._semaphore = BoundedSemaphore(max_concurrent, max_queue_size)
        self._client = None
    
    @abstractmethod
    async def search(
        self,
        query: str,
        max_results: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        fetch_content: bool = True,
    ) -> List[SearchResult]:
        """
        Execute a search query.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            start_date: Start date filter (ISO format YYYY-MM-DD)
            end_date: End date filter (ISO format YYYY-MM-DD)
            fetch_content: Whether to fetch full-page content for results
            
        Returns:
            List of SearchResult objects
        """
        pass
    
    async def search_batch(
        self,
        queries: List[str],
        max_results: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        fetch_content: bool = True,
    ) -> List[List[SearchResult]]:
        """
        Execute multiple search queries concurrently.
        
        Args:
            queries: List of search query strings
            max_results: Maximum number of results per query
            start_date: Start date filter (ISO format YYYY-MM-DD)
            end_date: End date filter (ISO format YYYY-MM-DD)
            fetch_content: Whether to fetch full-page content for results
            
        Returns:
            List of search result lists, one per query
        """
        tasks = [
            self.search(query, max_results, start_date, end_date, fetch_content)
            for query in queries
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)
    
    def is_available(self) -> bool:
        """Check if the provider is properly configured."""
        if self.requires_api_key:
            return self.api_key is not None and len(self.api_key) > 0
        return True
    
    def get_info(self) -> dict:
        """Return provider information."""
        return {
            "name": self.name,
            "available": self.is_available(),
            "supports_date_filter": self.supports_date_filter,
            "requires_api_key": self.requires_api_key,
            "queue_waiting": self._semaphore.waiting_count,
            "queue_capacity": self._semaphore.queue_capacity,
        }
    
    async def close(self):
        """Clean up resources."""
        if self._client:
            await self._client.aclose()
            self._client = None
