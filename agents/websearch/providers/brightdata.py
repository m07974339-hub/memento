"""
Brightdata SERP API Provider

Implementation of Brightdata's SERP API for web search with date filtering support.
Supports both raw HTML and parsed JSON output formats.

Brightdata SERP API provides access to search engine results from Google, Bing, etc.
with anti-bot protection built-in.

Content fetching uses the shared AsyncContentFetcher with trafilatura for better extraction.
"""

import asyncio
import os
import re
import urllib.parse
from typing import List, Optional, Dict, Any
from datetime import datetime
import httpx
from bs4 import BeautifulSoup

from .base import SearchProvider, SearchResult
from .content_fetcher import AsyncContentFetcher


class BrightdataProvider(SearchProvider):
    """
    Brightdata SERP API provider with Web Unlocker content fetching.
    
    Requires:
    - API Bearer Token (BRIGHTDATA_API_TOKEN)
    - Zone name for SERP API (BRIGHTDATA_SERP_ZONE)
    - Proxy credentials for Web Unlocker (BRIGHTDATA_USER, BRIGHTDATA_PASSWORD)
    
    Features:
    - Date filtering via Google's before:/after: operators
    - Parsed JSON output for structured results
    - Raw HTML fallback with BeautifulSoup parsing
    - Anti-bot protection built-in
    - Full content fetching via Web Unlocker proxy
    """
    
    name = "brightdata"
    supports_date_filter = True
    requires_api_key = True
    
    API_URL = "https://api.brightdata.com/request"
    PROXY_HOST = "brd.superproxy.io"
    PROXY_PORT = 33335
    
    def __init__(
        self, 
        api_token: str,
        zone: str = None,
        max_concurrent: int = 50,  # Increased from 10 - SERP API can handle 200+
        max_queue_size: int = 100,  # Increased from 20
        output_format: str = "json",  # "json" or "raw"
        search_engine: str = "google",  # "google", "bing", "yandex"
        proxy_user: str = None,
        proxy_password: str = None,
        fetch_content: bool = True,
        enable_proxy_fallback: bool = False,  # NEW: Disable proxy by default for speed
        proxy_timeout: float = 10.0,  # NEW: Reduced from 30s
        parallel_timeout: float = 12.0,  # NEW: Reduced from 18s
    ):
        """
        Initialize Brightdata provider.
        
        Args:
            api_token: Brightdata API bearer token
            zone: SERP API zone name (e.g., "serp_api_bdr")
            max_concurrent: Max concurrent requests (default: 50)
            max_queue_size: Maximum requests to queue before rejecting (backpressure)
            output_format: "parsed" for structured JSON, "raw" for HTML
            search_engine: Search engine to use (google, bing, yandex)
            proxy_user: Brightdata proxy username for Web Unlocker
            proxy_password: Brightdata proxy password for Web Unlocker
            fetch_content: Whether to fetch full page content (raw_content)
            enable_proxy_fallback: Enable slow proxy fallback (default: False for speed)
            proxy_timeout: Timeout for proxy requests (default: 10s)
            parallel_timeout: Timeout for parallel simple+crawl4ai phase (default: 12s)
        """
        super().__init__(api_token, max_concurrent, max_queue_size)
        self.zone = zone or os.getenv("BRIGHTDATA_SERP_ZONE", "serp_api_bdr")
        self.output_format = output_format
        self.search_engine = search_engine
        self.fetch_content = fetch_content
        self.enable_proxy_fallback = enable_proxy_fallback
        
        # Web Unlocker proxy credentials
        self.proxy_user = proxy_user or os.getenv("BRIGHTDATA_USER")
        self.proxy_password = proxy_password or os.getenv("BRIGHTDATA_PASSWORD")
        self.proxy_credentials_available = bool(self.proxy_user and self.proxy_password)
        
        # Build proxy URL for content fetcher (only if proxy fallback enabled)
        proxy_url = None
        if enable_proxy_fallback and self.proxy_credentials_available:
            proxy_url = f"http://{self.proxy_user}:{self.proxy_password}@{self.PROXY_HOST}:{self.PROXY_PORT}"
            print(f"[Brightdata] Web Unlocker proxy ENABLED (timeout={proxy_timeout}s)", flush=True)
        else:
            if not enable_proxy_fallback:
                print(f"[Brightdata] Web Unlocker proxy DISABLED for speed (set WEBSEARCH_PROXY_ENABLED=true to enable)", flush=True)
            else:
                print(f"[Brightdata] Web Unlocker proxy NOT configured (no BRIGHTDATA_USER/PASSWORD)", flush=True)
        
        self._client = httpx.AsyncClient(timeout=120.0)  # 2 minutes for SERP API
        
        # Use shared content fetcher with trafilatura (better extraction than BeautifulSoup)
        self._content_fetcher = AsyncContentFetcher(
            proxy_url=proxy_url,
            enable_proxy=enable_proxy_fallback and self.proxy_credentials_available,
            proxy_timeout=proxy_timeout,
            parallel_timeout=parallel_timeout,
        ) if fetch_content else None
    
    def _build_search_url(
        self,
        query: str,
        num_results: int = 10,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> str:
        """
        Build the Google search URL with query and date filters.
        
        Args:
            query: Search query
            num_results: Number of results to request
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            Full Google search URL
        """
        # Add date operators to query if date filters provided
        modified_query = query
        
        if start_date:
            # Google's after: operator
            modified_query += f" after:{start_date}"
        
        if end_date:
            # Google's before: operator
            modified_query += f" before:{end_date}"
        
        # URL encode the query
        encoded_query = urllib.parse.quote_plus(modified_query)
        
        # Build the Google search URL
        if self.search_engine == "google":
            url = f"https://www.google.com/search?q={encoded_query}&num={num_results}"
        elif self.search_engine == "bing":
            url = f"https://www.bing.com/search?q={encoded_query}&count={num_results}"
        elif self.search_engine == "yandex":
            url = f"https://yandex.com/search/?text={encoded_query}&numdoc={num_results}"
        else:
            url = f"https://www.google.com/search?q={encoded_query}&num={num_results}"
        
        return url
    
    async def search(
        self,
        query: str,
        max_results: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        fetch_content: bool = True,
    ) -> List[SearchResult]:
        """
        Execute a search using Brightdata SERP API.
        
        OPTIMIZED: Releases semaphore after SERP API call to allow content
        fetching to happen outside the semaphore (doesn't block other searches).
        
        Args:
            query: Search query string
            max_results: Maximum number of results
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            List of SearchResult objects
        """
        # Phase 1: SERP API call (holds semaphore)
        async with self._semaphore:
            # Build the search URL with date filters
            search_url = self._build_search_url(
                query=query,
                num_results=max_results + 5,  # Request extra in case some are filtered
                start_date=start_date,
                end_date=end_date,
            )
            
            # Build API request payload
            payload = {
                "zone": self.zone,
                "url": search_url,
                "format": self.output_format,
            }
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            
            try:
                response = await self._client.post(
                    self.API_URL,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                
                response_data = response.json()
                
                # Brightdata wraps response in {"status_code": ..., "headers": ..., "body": "..."}
                if isinstance(response_data, dict) and "body" in response_data:
                    # The body contains the actual HTML
                    html_content = response_data.get("body", "")
                    results = await self._parse_html_response(html_content, max_results)
                else:
                    # Try parsing as structured JSON
                    results = await self._parse_json_response(response_data, max_results)
                    
            except httpx.HTTPStatusError as e:
                error_text = e.response.text[:500] if e.response.text else "No details"
                print(f"[Brightdata] API error: {e.response.status_code} - {error_text}", flush=True)
                raise Exception(f"Brightdata API error: {e.response.status_code} - {error_text}")
            except httpx.TimeoutException as e:
                print(f"[Brightdata] Request timeout: {type(e).__name__}", flush=True)
                raise Exception(f"Brightdata request timeout - try again")
            except httpx.RequestError as e:
                print(f"[Brightdata] Request error: {type(e).__name__}: {e}", flush=True)
                raise Exception(f"Brightdata request error: {type(e).__name__}")
            except asyncio.CancelledError:
                print(f"[Brightdata] Request cancelled", flush=True)
                raise Exception("Brightdata request was cancelled")
            except Exception as e:
                error_msg = str(e) or type(e).__name__ or "Unknown error"
                print(f"[Brightdata] Search failed: {type(e).__name__}: {error_msg}", flush=True)
                raise Exception(f"Brightdata search failed: {error_msg}")
        
        # Phase 2: Content fetching (OUTSIDE semaphore - doesn't block other searches)
        if fetch_content and self._content_fetcher and results:
            try:
                urls = [r.url for r in results]
                fetch_results = await self._content_fetcher.fetch_all_detailed(urls)
                for result, fetch_result in zip(results, fetch_results):
                    result.raw_content = fetch_result.content
                    result.fetch_method = fetch_result.fetch_method
                    result.fetch_time_ms = fetch_result.fetch_time_ms
                    if not fetch_result.success and fetch_result.error_detail:
                        result.fetch_error = fetch_result.error_detail
            except Exception as fetch_error:
                # Don't fail the whole search if content fetching fails
                print(f"[Brightdata] Content fetch failed, returning results without raw_content: {fetch_error}", flush=True)
        
        return results
    
    async def _parse_json_response(
        self,
        data: Dict[str, Any],
        max_results: int,
    ) -> List[SearchResult]:
        """
        Parse Brightdata's JSON response.
        
        The response structure varies - we try multiple keys.
        """
        results = []
        
        # Debug: print the response structure
        print(f"[Brightdata] Raw response type: {type(data)}", flush=True)
        if isinstance(data, dict):
            print(f"[Brightdata] Response keys: {list(data.keys())}", flush=True)
            # Print first 500 chars of response for debugging
            import json
            print(f"[Brightdata] Response preview: {json.dumps(data)[:1000]}", flush=True)
        
        # Handle different response structures
        organic_results = []
        
        if isinstance(data, dict):
            # Try various keys that Brightdata might use
            organic_results = data.get("organic", [])
            if not organic_results:
                organic_results = data.get("results", [])
            if not organic_results:
                organic_results = data.get("items", [])
            if not organic_results:
                organic_results = data.get("web", {}).get("results", [])
            if not organic_results:
                organic_results = data.get("search_results", [])
        elif isinstance(data, list):
            organic_results = data
        
        for item in organic_results[:max_results]:
            # Extract fields (handle different field names)
            url = item.get("link") or item.get("url") or ""
            title = item.get("title") or ""
            snippet = item.get("snippet") or item.get("description") or ""
            
            # Try to get additional content
            content = item.get("content") or snippet
            
            # Extract date if available
            published_date = None
            date_str = item.get("date") or item.get("published_date")
            if date_str:
                try:
                    # Try various date formats
                    for fmt in ["%Y-%m-%d", "%b %d, %Y", "%d %b %Y", "%Y-%m-%dT%H:%M:%S"]:
                        try:
                            published_date = datetime.strptime(date_str, fmt).strftime("%Y-%m-%d")
                            break
                        except ValueError:
                            continue
                except Exception:
                    pass
            
            results.append(SearchResult(
                url=url,
                title=title,
                content=content,
                snippet=snippet[:500] if snippet else "",
                raw_content=None,  # Brightdata doesn't provide raw page content
                score=None,
                published_date=published_date,
            ))
        
        print(f"[Brightdata] Parsed {len(results)} results from JSON response", flush=True)
        return results
    
    async def _parse_html_response(
        self,
        html: str,
        max_results: int,
    ) -> List[SearchResult]:
        """Parse the SERP HTML off the event loop.

        BeautifulSoup parsing of the ~260KB Google SERP is CPU-bound and would
        otherwise block the single async event loop (stalling every other
        in-flight search). Running it in a worker thread keeps the loop free;
        the lxml backend also releases the GIL during the parse, so with
        multiple uvicorn workers this scales across cores.
        """
        return await asyncio.to_thread(self._parse_html_response_sync, html, max_results)

    def _parse_html_response_sync(
        self,
        html: str,
        max_results: int,
    ) -> List[SearchResult]:
        """
        Parse raw HTML response from Google search. (Synchronous — invoked via
        a thread by _parse_html_response.)

        Google's HTML structure changes frequently, we try multiple approaches.
        """
        results = []

        try:
            soup = BeautifulSoup(html, 'lxml')

            # Try multiple selectors for Google search results
            # Method 1: div.g (classic)
            result_divs = soup.select('div.g')

            # Method 2: divs with data-hveid (newer Google)
            if not result_divs:
                result_divs = soup.select('div[data-hveid]')

            # Method 3: Find all links and filter
            if not result_divs:
                # Find all <a> tags with href containing http and not google.com
                all_links = soup.find_all('a', href=True)
                external_links = [
                    a for a in all_links 
                    if a['href'].startswith('http') 
                    and 'google.com' not in a['href']
                    and a.get_text(strip=True)
                ]
                print(f"[Brightdata] Found {len(external_links)} external links", flush=True)
                
                # Convert links to pseudo result divs
                for link in external_links[:max_results]:
                    url = link['href']
                    title = link.get_text(strip=True)
                    # Try to find snippet near the link
                    parent = link.find_parent(['div', 'span'])
                    snippet = ""
                    if parent:
                        snippet = parent.get_text(strip=True)[:300]
                    
                    if url and title and len(title) > 5:
                        results.append(SearchResult(
                            url=url,
                            title=title[:200],
                            content=snippet,
                            snippet=snippet[:500],
                            raw_content=None,
                            score=None,
                            published_date=None,
                        ))
                
                if results:
                    print(f"[Brightdata] Extracted {len(results)} results via link method", flush=True)
                    return results
            
            # Process found divs
            seen_urls = set()
            for div in result_divs:
                if len(results) >= max_results:
                    break
                    
                try:
                    # Find all links in this div
                    links = div.find_all('a', href=True)
                    
                    for link in links:
                        url = link.get('href', '')
                        
                        # Skip non-http URLs and Google's own URLs
                        if not url.startswith('http') or 'google.com' in url:
                            continue
                        
                        # Skip if we've seen this URL
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)
                        
                        # Extract title - try h3 first, then link text
                        title_elem = div.select_one('h3')
                        title = title_elem.get_text(strip=True) if title_elem else link.get_text(strip=True)
                        
                        # Skip if no meaningful title
                        if not title or len(title) < 5:
                            continue
                        
                        # Extract snippet - try various selectors
                        snippet = ""
                        for selector in ['div[data-sncf]', 'div.VwiC3b', 'span.aCOpRe', 'div[data-content-feature]']:
                            snippet_elem = div.select_one(selector)
                            if snippet_elem:
                                snippet = snippet_elem.get_text(strip=True)
                                break
                        
                        # If no snippet found, get text from the div
                        if not snippet:
                            snippet = div.get_text(separator=' ', strip=True)[:500]
                        
                        # Extract date if present
                        published_date = None
                        date_elem = div.select_one('span.LEwnzc, span.MUxGbd')
                        if date_elem:
                            date_text = date_elem.get_text(strip=True)
                            date_match = re.search(r'(\w+ \d+, \d{4})', date_text)
                            if date_match:
                                try:
                                    published_date = datetime.strptime(
                                        date_match.group(1), "%b %d, %Y"
                                    ).strftime("%Y-%m-%d")
                                except ValueError:
                                    pass
                        
                        # Add result
                        results.append(SearchResult(
                            url=url,
                            title=title[:200],
                            content=snippet,
                            snippet=snippet[:500] if snippet else "",
                            raw_content=None,
                            score=None,
                            published_date=published_date,
                        ))
                        
                        # Only take first valid link per div
                        break
                        
                except Exception as e:
                    print(f"[Brightdata] Error parsing result div: {e}", flush=True)
                    continue
            
            print(f"[Brightdata] Parsed {len(results)} results from HTML response", flush=True)
            
        except Exception as e:
            print(f"[Brightdata] HTML parsing error: {e}", flush=True)
        
        return results
    
    async def get_quota_info(self) -> Dict[str, Any]:
        """
        Get quota information for Brightdata.
        
        Note: Brightdata doesn't have a simple daily limit like Google.
        Usage is typically billed per request.
        """
        return {
            "provider": self.name,
            "zone": self.zone,
            "output_format": self.output_format,
            "search_engine": self.search_engine,
            "billing_type": "per_request",
            "note": "Brightdata charges per request. Check dashboard for usage."
        }
    
    async def close(self):
        """Close HTTP clients."""
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._content_fetcher:
            await self._content_fetcher.close()
            self._content_fetcher = None
