"""
Google Custom Search Provider

Implementation of the Google Custom Search API with date filtering support,
daily query limit tracking, and optional content fetching via trafilatura.
"""

import os
from typing import List, Optional
from datetime import datetime, date
import httpx
import aiosqlite

from .base import SearchProvider, SearchResult
from .content_fetcher import AsyncContentFetcher


class GoogleProvider(SearchProvider):
    """
    Google Custom Search provider.
    
    Requires:
    - API Key from Google Cloud Console
    - Custom Search Engine ID (CX) from Programmable Search Engine
    
    Features:
    - Date filtering via sort parameter
    - Daily query limit tracking (default: 90/day, leaves buffer from 100 free tier)
    - Optional content fetching to get full article text (like Tavily's raw_content)
    """
    
    name = "google"
    supports_date_filter = True
    requires_api_key = True
    
    API_URL = "https://www.googleapis.com/customsearch/v1"
    
    # Daily limit (Google free tier is 100/day, we use 90 for safety buffer)
    DEFAULT_DAILY_LIMIT = 90
    
    def __init__(
        self, 
        api_key: str, 
        cx: str, 
        max_concurrent: int = 10,
        max_queue_size: int = 20,
        daily_limit: int = None,
        fetch_content: bool = True,  # Whether to fetch full page content
        db_path: str = None,  # Path to SQLite DB for tracking usage
        proxy_url: Optional[str] = None,  # Optional proxy for content fetching
    ):
        """
        Initialize Google Custom Search provider.
        
        Args:
            api_key: Google API key
            cx: Custom Search Engine ID
            max_concurrent: Maximum concurrent requests
            max_queue_size: Maximum requests to queue before rejecting (backpressure)
            daily_limit: Daily query limit (default 90, free tier is 100)
            fetch_content: Whether to fetch full page content (raw_content)
            db_path: Path to SQLite DB for tracking usage
            proxy_url: Optional proxy URL for anti-bot bypass during content fetching
        """
        super().__init__(api_key, max_concurrent, max_queue_size)
        self.cx = cx
        self._client = httpx.AsyncClient(timeout=30.0)
        self.daily_limit = daily_limit or int(os.getenv("GOOGLE_DAILY_LIMIT", self.DEFAULT_DAILY_LIMIT))
        self.fetch_content = fetch_content
        self.db_path = db_path or os.getenv("WEBSEARCH_DB_PATH", "/home/colligo/DR-playground/data/websearch_cache.db")
        self._usage_initialized = False
        self._content_fetcher = AsyncContentFetcher(proxy_url=proxy_url) if fetch_content else None
    
    async def _init_usage_tracking(self):
        """Initialize the usage tracking table."""
        if self._usage_initialized:
            return
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS google_usage (
                    date TEXT PRIMARY KEY,
                    query_count INTEGER DEFAULT 0
                )
            """)
            await db.commit()
        
        self._usage_initialized = True
    
    async def _get_today_usage(self) -> int:
        """Get today's query count."""
        await self._init_usage_tracking()
        today = date.today().isoformat()
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT query_count FROM google_usage WHERE date = ?",
                (today,)
            )
            row = await cursor.fetchone()
            return row[0] if row else 0
    
    async def _increment_usage(self) -> int:
        """Increment today's usage count and return new total."""
        await self._init_usage_tracking()
        today = date.today().isoformat()
        
        async with aiosqlite.connect(self.db_path) as db:
            # Upsert the usage count
            await db.execute("""
                INSERT INTO google_usage (date, query_count) VALUES (?, 1)
                ON CONFLICT(date) DO UPDATE SET query_count = query_count + 1
            """, (today,))
            await db.commit()
            
            # Get new count
            cursor = await db.execute(
                "SELECT query_count FROM google_usage WHERE date = ?",
                (today,)
            )
            row = await cursor.fetchone()
            return row[0] if row else 1
    
    async def get_remaining_quota(self) -> int:
        """Get remaining queries for today."""
        used = await self._get_today_usage()
        return max(0, self.daily_limit - used)
    
    def _format_date_restrict(
        self,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> Optional[str]:
        """
        Convert date range to Google's dateRestrict parameter.
        """
        if not start_date and not end_date:
            return None
        
        if start_date:
            try:
                start = datetime.strptime(start_date, "%Y-%m-%d")
                today = datetime.now()
                days_ago = (today - start).days
                
                if days_ago <= 0:
                    return None
                elif days_ago <= 7:
                    return f"d{days_ago}"
                elif days_ago <= 30:
                    weeks = days_ago // 7
                    return f"w{weeks}"
                elif days_ago <= 365:
                    months = days_ago // 30
                    return f"m{months}"
                else:
                    years = days_ago // 365
                    return f"y{years}"
            except ValueError:
                return None
        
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
        Execute a search using Google Custom Search API.
        
        Args:
            query: Search query string
            max_results: Maximum number of results (max 10 per request)
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            List of SearchResult objects
            
        Raises:
            Exception: If daily limit exceeded or API error
        """
        # Check daily limit
        remaining = await self.get_remaining_quota()
        if remaining <= 0:
            raise Exception(
                f"Google Custom Search daily limit ({self.daily_limit}) exceeded. "
                f"Resets at midnight UTC. Use Tavily as fallback."
            )
        
        async with self._semaphore:
            # Google Custom Search has a max of 10 results per request
            num = min(max_results, 10)
            
            params = {
                "key": self.api_key,
                "cx": self.cx,
                "q": query,
                "num": num,
            }
            
            # Add date filter if provided
            date_restrict = self._format_date_restrict(start_date, end_date)
            if date_restrict:
                params["dateRestrict"] = date_restrict
            
            # For custom date ranges, use sort parameter (more accurate)
            if start_date and end_date:
                start_formatted = start_date.replace("-", "")
                end_formatted = end_date.replace("-", "")
                params["sort"] = f"date:r:{start_formatted}:{end_formatted}"
            
            try:
                response = await self._client.get(self.API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                
                # Increment usage counter after successful API call
                new_count = await self._increment_usage()
                print(f"Google API usage: {new_count}/{self.daily_limit} today")
                
                results = []
                items = data.get("items", [])
                
                for item in items:
                    # Extract snippet
                    snippet = item.get("snippet", "")
                    
                    # Try to get page content from pagemap if available
                    pagemap = item.get("pagemap", {})
                    metatags = pagemap.get("metatags", [{}])[0] if pagemap.get("metatags") else {}
                    
                    # Get description from metatags
                    meta_description = metatags.get("og:description") or metatags.get("description", "")
                    content = meta_description if meta_description else snippet
                    
                    results.append(SearchResult(
                        url=item.get("link", ""),
                        title=item.get("title", ""),
                        content=content,
                        snippet=snippet,
                        raw_content=None,  # Will be populated below if fetch_content enabled
                        score=None,
                        published_date=None,
                    ))
                
                # Fetch full page content using shared fetcher with detailed tracking
                if fetch_content and self._content_fetcher and results:
                    urls = [r.url for r in results]
                    fetch_results = await self._content_fetcher.fetch_all_detailed(urls)
                    for result, fetch_result in zip(results, fetch_results):
                        result.raw_content = fetch_result.content
                        result.fetch_method = fetch_result.fetch_method
                        result.fetch_time_ms = fetch_result.fetch_time_ms
                        if not fetch_result.success and fetch_result.error_detail:
                            result.fetch_error = fetch_result.error_detail
                        # Also update content field if raw_content is richer
                        if fetch_result.content and len(fetch_result.content) > len(result.content):
                                result.content = fetch_result.content[:2000]
                
                return results
                
            except httpx.HTTPStatusError as e:
                error_detail = ""
                try:
                    error_data = e.response.json()
                    error_detail = error_data.get("error", {}).get("message", "")
                except:
                    error_detail = e.response.text
                raise Exception(f"Google API error: {e.response.status_code} - {error_detail}")
            except Exception as e:
                if "daily limit" in str(e).lower():
                    raise
                raise Exception(f"Google search failed: {str(e)}")
    
    def is_available(self) -> bool:
        """Check if both API key and CX are configured."""
        return (
            self.api_key is not None and len(self.api_key) > 0 and
            self.cx is not None and len(self.cx) > 0
        )
    
    def get_info(self) -> dict:
        """Get provider info including quota."""
        info = super().get_info()
        info["daily_limit"] = self.daily_limit
        info["fetch_content"] = self.fetch_content
        return info
    
    async def close(self):
        """Close HTTP clients."""
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._content_fetcher:
            await self._content_fetcher.close()
            self._content_fetcher = None
