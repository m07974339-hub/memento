"""
Tavily Search Provider

Implementation of the Tavily search API with date filtering support.
"""

from typing import List, Optional
import httpx

from .base import SearchProvider, SearchResult


class TavilyProvider(SearchProvider):
    """
    Tavily search provider.
    
    Tavily provides native date filtering via start_date and end_date parameters.
    Note: Date filtering is based on page publication/index date, not content date.
    """
    
    name = "tavily"
    supports_date_filter = True
    requires_api_key = True
    
    API_URL = "https://api.tavily.com/search"
    
    def __init__(self, api_key: str, max_concurrent: int = 10, max_queue_size: int = 20):
        super().__init__(api_key, max_concurrent, max_queue_size)
        self._client = httpx.AsyncClient(timeout=30.0)
    
    async def search(
        self,
        query: str,
        max_results: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        fetch_content: bool = True,
    ) -> List[SearchResult]:
        """
        Execute a search using Tavily API.
        
        Args:
            query: Search query string
            max_results: Maximum number of results
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            List of SearchResult objects
        """
        async with self._semaphore:
            payload = {
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "include_raw_content": bool(fetch_content),
                "search_depth": "advanced",
            }
            
            # Add date filters if provided
            # IMPORTANT: Tavily requires topic="news" for date filtering to work!
            # Without it, start_date and end_date are silently ignored.
            if start_date or end_date:
                payload["topic"] = "news"  # Required for date filtering
                if start_date:
                    payload["start_date"] = start_date
                if end_date:
                    payload["end_date"] = end_date
            
            try:
                response = await self._client.post(self.API_URL, json=payload)
                response.raise_for_status()
                data = response.json()
                
                results = []
                for item in data.get("results", []):
                    results.append(SearchResult(
                        url=item.get("url", ""),
                        title=item.get("title", ""),
                        content=item.get("content", ""),
                        snippet=item.get("content", "")[:500] if item.get("content") else "",
                        raw_content=item.get("raw_content") if fetch_content else None,
                        score=item.get("score"),
                        published_date=item.get("published_date"),
                    ))
                
                return results
                
            except httpx.HTTPStatusError as e:
                raise Exception(f"Tavily API error: {e.response.status_code} - {e.response.text}")
            except Exception as e:
                raise Exception(f"Tavily search failed: {str(e)}")
    
    async def close(self):
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
