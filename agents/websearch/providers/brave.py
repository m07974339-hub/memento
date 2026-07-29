"""
Brave Search Provider

Implementation of the Brave Search API with date filtering support.
Includes optional content fetching via shared AsyncContentFetcher.
"""

from typing import List, Optional
import httpx

from .base import SearchProvider, SearchResult
from .content_fetcher import AsyncContentFetcher


class BraveProvider(SearchProvider):
    """
    Brave Search provider.
    
    Brave provides date filtering via the 'freshness' parameter.
    For custom date ranges, we use the 'freshness' parameter with custom dates.
    
    Features:
    - Date filtering via freshness parameter
    - Optional content fetching (like Tavily's raw_content)
    - Proxy fallback for anti-bot protected sites
    
    Free tier: 2000 queries/month
    """
    
    name = "brave"
    supports_date_filter = True
    requires_api_key = True
    
    API_URL = "https://api.search.brave.com/res/v1/web/search"
    
    def __init__(
        self,
        api_key: str,
        max_concurrent: int = 10,
        max_queue_size: int = 20,
        fetch_content: bool = True,
        proxy_url: Optional[str] = None,
    ):
        """
        Initialize Brave provider.
        
        Args:
            api_key: Brave Search API key
            max_concurrent: Maximum concurrent requests
            max_queue_size: Maximum requests to queue before rejecting (backpressure)
            fetch_content: Whether to fetch full page content (raw_content)
            proxy_url: Optional proxy URL for anti-bot bypass
        """
        super().__init__(api_key, max_concurrent, max_queue_size)
        self._client = httpx.AsyncClient(timeout=30.0)
        self.fetch_content = fetch_content
        self._content_fetcher = AsyncContentFetcher(proxy_url=proxy_url) if fetch_content else None
    
    def _format_freshness(
        self,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> Optional[str]:
        """
        Convert date range to Brave's freshness parameter.
        
        Brave supports:
        - pd: past day
        - pw: past week
        - pm: past month
        - py: past year
        - YYYY-MM-DDtoYYYY-MM-DD: custom range
        """
        if start_date and end_date:
            # Custom date range format
            return f"{start_date}to{end_date}"
        elif start_date:
            # From start_date to now
            from datetime import date
            today = date.today().isoformat()
            return f"{start_date}to{today}"
        elif end_date:
            # From beginning to end_date (use a very old date as start)
            return f"2000-01-01to{end_date}"
        return None
    
    async def search(
        self,
        query: str,
        max_results: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        fetch_content: bool = True,
    ) -> List[SearchResult]:
        """
        Execute a search using Brave Search API.
        
        Args:
            query: Search query string
            max_results: Maximum number of results
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            List of SearchResult objects
        """
        async with self._semaphore:
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": self.api_key,
            }
            
            params = {
                "q": query,
                "count": max_results,
                "text_decorations": "false",
                "extra_snippets": "true",
            }
            
            # Add freshness filter if dates provided
            freshness = self._format_freshness(start_date, end_date)
            if freshness:
                params["freshness"] = freshness
            
            try:
                response = await self._client.get(
                    self.API_URL,
                    headers=headers,
                    params=params
                )
                response.raise_for_status()
                data = response.json()
                
                results = []
                web_results = data.get("web", {}).get("results", [])
                
                for item in web_results:
                    # Combine description and extra snippets
                    content = item.get("description", "")
                    extra_snippets = item.get("extra_snippets", [])
                    if extra_snippets:
                        content = content + "\n" + "\n".join(extra_snippets)
                    
                    results.append(SearchResult(
                        url=item.get("url", ""),
                        title=item.get("title", ""),
                        content=content,
                        snippet=item.get("description", ""),
                        raw_content=None,  # Will be populated below if fetch_content enabled
                        score=None,
                        published_date=item.get("page_age"),
                    ))
                
                # Fetch full page content if enabled
                if fetch_content and self._content_fetcher and results:
                    urls = [r.url for r in results]
                    contents = await self._content_fetcher.fetch_all(urls)
                    for result, raw_content in zip(results, contents):
                        if isinstance(raw_content, str) and raw_content:
                            result.raw_content = raw_content
                
                return results
                
            except httpx.HTTPStatusError as e:
                raise Exception(f"Brave API error: {e.response.status_code} - {e.response.text}")
            except Exception as e:
                raise Exception(f"Brave search failed: {str(e)}")
    
    async def close(self):
        """Close HTTP clients."""
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._content_fetcher:
            await self._content_fetcher.close()
            self._content_fetcher = None
