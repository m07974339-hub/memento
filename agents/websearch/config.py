"""
Web Search Service Configuration

Handles configuration from environment variables and defaults.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
load_dotenv()  # Load .env file before reading os.getenv()


@dataclass
class WebSearchConfig:
    """Configuration for the Web Search Service."""
    
    # Provider API Keys
    tavily_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("TAVILY_API_KEY")
    )
    google_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY")
    )
    google_cx: Optional[str] = field(
        default_factory=lambda: os.getenv("GOOGLE_CX")
    )
    brave_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("BRAVE_API_KEY")
    )
    brightdata_api_token: Optional[str] = field(
        default_factory=lambda: os.getenv("BRIGHTDATA_API_TOKEN")
    )
    brightdata_serp_zone: Optional[str] = field(
        default_factory=lambda: os.getenv("BRIGHTDATA_SERP_ZONE", "serp_api_bdr")
    )
    brightdata_proxy_user: Optional[str] = field(
        default_factory=lambda: os.getenv("BRIGHTDATA_USER")
    )
    brightdata_proxy_password: Optional[str] = field(
        default_factory=lambda: os.getenv("BRIGHTDATA_PASSWORD")
    )
    
    # Service defaults
    default_provider: str = field(
        default_factory=lambda: os.getenv("WEBSEARCH_DEFAULT_PROVIDER", "tavily")
    )
    cache_enabled: bool = field(
        default_factory=lambda: os.getenv("WEBSEARCH_CACHE_ENABLED", "true").lower() == "true"
    )  # Set to false to disable caching (useful for high-concurrency benchmarks)
    cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("WEBSEARCH_CACHE_TTL_HOURS", "24"))
    )
    max_concurrent: int = field(
        default_factory=lambda: int(os.getenv("WEBSEARCH_MAX_CONCURRENT", "200"))
    )  # SERP API can handle 200+ concurrent; machine has 96 cores / 1.1TB RAM
    max_queue_size: int = field(
        default_factory=lambda: int(os.getenv("WEBSEARCH_MAX_QUEUE_SIZE", "2000"))
    )  # Max requests waiting in queue before rejecting with 503
    
    # Content fetching options
    content_proxy_enabled: bool = field(
        default_factory=lambda: os.getenv("WEBSEARCH_PROXY_ENABLED", "false").lower() == "true"
    )  # Set to false to disable slow proxy fallback (default: disabled for speed)
    content_proxy_timeout: float = field(
        default_factory=lambda: float(os.getenv("WEBSEARCH_PROXY_TIMEOUT", "10"))
    )  # Reduced from 30s - 10s max for proxy fallback
    content_parallel_timeout: float = field(
        default_factory=lambda: float(os.getenv("WEBSEARCH_PARALLEL_TIMEOUT", "12"))
    )  # simple + crawl4ai phase timeout
    
    # Crawl4AI browser pool
    crawl4ai_pool_size: int = field(
        default_factory=lambda: int(os.getenv("CRAWL4AI_POOL_SIZE", "5"))
    )  # Number of browser instances (~400MB each; 5 × 400MB = 2GB)
    crawl4ai_concurrency_per_browser: int = field(
        default_factory=lambda: int(os.getenv("CRAWL4AI_CONCURRENCY", "20"))
    )  # Tabs per browser; total concurrent fetches = pool_size × concurrency

    # Database
    database_path: str = field(
        default_factory=lambda: os.getenv(
            "WEBSEARCH_DB_PATH", 
            "/home/colligo/DR-playground/data/websearch_cache.db"
        )
    )
    
    # Service
    host: str = field(default_factory=lambda: os.getenv("WEBSEARCH_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("WEBSEARCH_PORT", "8002")))
    
    def get_available_providers(self) -> list[str]:
        """Return list of providers that have valid API keys configured."""
        providers = []
        if self.tavily_api_key:
            providers.append("tavily")
        if self.google_api_key and self.google_cx:
            providers.append("google")
        if self.brave_api_key:
            providers.append("brave")
        if self.brightdata_api_token:
            providers.append("brightdata")
        return providers
    
    def is_provider_available(self, provider: str) -> bool:
        """Check if a specific provider is available."""
        return provider in self.get_available_providers()


# Global config instance
config = WebSearchConfig()

