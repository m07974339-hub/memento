# Web Search Service - cURL Examples

This document provides comprehensive cURL examples for all endpoints in the Web Search Service.

**Base URL**: `http://localhost:8002` (default port, adjust if different)

---

## Health & Info Endpoints

### Health Check
```bash
curl -X GET "http://localhost:8002/health"
```

### List All Providers
```bash
curl -X GET "http://localhost:8002/providers"
```

### Google Provider Quota Status
```bash
curl -X GET "http://localhost:8002/providers/google/quota"
```

---

## Cache Management Endpoints

### Get Cache Statistics
```bash
curl -X GET "http://localhost:8002/cache/stats"
```

### List Cache Entries (All)
```bash
curl -X GET "http://localhost:8002/cache/entries?limit=10&offset=0"
```

### List Cache Entries (Filtered by Provider)
```bash
curl -X GET "http://localhost:8002/cache/entries?provider=tavily&limit=5"
```

### Cache Statistics by Provider
```bash
curl -X GET "http://localhost:8002/cache/providers"
```

### Get Specific Cache Entry Detail
```bash
# Replace CACHE_KEY with an actual key from /cache/entries
curl -X GET "http://localhost:8002/cache/entry/CACHE_KEY"
```

### Cleanup Expired Cache Entries
```bash
curl -X POST "http://localhost:8002/cache/cleanup"
```

---

## Search Endpoints

### Basic Search (Single Query, Default Provider)
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["Python async programming"],
    "max_results": 5
  }'
```

### Multiple Queries
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "FastAPI best practices",
      "Python type hints",
      "AsyncIO patterns"
    ],
    "max_results": 3
  }'
```

### Search with Specific Provider
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["machine learning"],
    "provider": "tavily",
    "max_results": 10
  }'
```

### Search with Date Range (Provider-Level Filtering Only)
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["AI developments"],
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "max_results": 5,
    "filter_mode": "none"
  }'
```

### Search with Heuristic Date Filtering
Fast URL-based filtering that removes results with years in URLs outside the date range.

```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["quantum computing"],
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "max_results": 10,
    "filter_mode": "heuristic"
  }'
```

### Search with LLM Date Filtering
AI-powered content analysis (more accurate but slower). Requires `VLLM_URL` or `OPENAI_API_BASE` environment variable.

```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["climate change research"],
    "start_date": "2022-01-01",
    "end_date": "2022-12-31",
    "max_results": 5,
    "filter_mode": "llm"
  }'
```

### Search with Cache Disabled
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["fresh search results"],
    "use_cache": false,
    "max_results": 5
  }'
```

### Search with Cache Enabled (Default)
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["cached search results"],
    "use_cache": true,
    "max_results": 5
  }'
```

---

## Provider-Specific Examples

### Tavily Provider
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["latest tech news"],
    "provider": "tavily",
    "max_results": 5
  }'
```

### Google Provider
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["web development"],
    "provider": "google",
    "max_results": 5
  }'
```

### Brave Provider
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["privacy-focused search"],
    "provider": "brave",
    "max_results": 5
  }'
```

### Brightdata Provider
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["enterprise search"],
    "provider": "brightdata",
    "max_results": 5
  }'
```

---

## Complex Examples

### Multiple Queries with Date Range and Heuristic Filtering
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "Python 3.11 features",
      "FastAPI async",
      "Pydantic v2"
    ],
    "provider": "tavily",
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "max_results": 5,
    "filter_mode": "heuristic",
    "use_cache": true
  }'
```

### Maximum Results with LLM Filtering
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["AI research papers"],
    "start_date": "2024-01-01",
    "end_date": "2024-06-30",
    "max_results": 20,
    "filter_mode": "llm",
    "use_cache": false
  }'
```

---

## Request Parameters Reference

### SearchRequest Model

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `queries` | `List[str]` | Yes | - | One or more search queries |
| `provider` | `str` | No | `config.default_provider` | Search provider: `tavily`, `google`, `brave`, `brightdata` |
| `max_results` | `int` | No | `5` | Max results per query (1-20) |
| `start_date` | `str` | No | `None` | Start date filter (YYYY-MM-DD) |
| `end_date` | `str` | No | `None` | End date filter (YYYY-MM-DD) |
| `use_cache` | `bool` | No | `true` | Enable/disable caching |
| `filter_mode` | `str` | No | `"none"` | Post-processing filter: `none`, `heuristic`, `llm` |

### Filter Modes

- **`none`**: No post-processing filtering (default)
- **`heuristic`**: Fast URL-based filtering (checks for year patterns in URLs)
- **`llm`**: AI-powered content analysis (requires `VLLM_URL` or `OPENAI_API_BASE` env var)

---

## Response Format

### BatchSearchResponse
```json
{
  "searches": [
    {
      "query": "search query",
      "provider": "tavily",
      "results": [
        {
          "url": "https://example.com",
          "title": "Example Title",
          "content": "Content snippet...",
          "snippet": "Short snippet...",
          "raw_content": null,
          "score": 0.95,
          "published_date": "2024-01-15",
          "filtered": false,
          "filter_reason": null
        }
      ],
      "cached": false,
      "search_time_ms": 1234.56
    }
  ],
  "total_time_ms": 1234.56,
  "cache_hits": 0,
  "cache_misses": 1,
  "filter_stats": {
    "mode": "heuristic",
    "total_before": 10,
    "total_after": 8,
    "filtered_count": 2,
    "filtered_urls": ["https://example.com/2025/article"]
  }
}
```

---

## Error Examples

### Invalid Filter Mode (400 Bad Request)
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["test"],
    "filter_mode": "invalid_mode"
  }'
```

### Invalid Max Results (422 Unprocessable Entity)
```bash
curl -X POST "http://localhost:8002/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["test"],
    "max_results": 100
  }'
```

---

## Tips

1. **Pretty Print JSON**: Pipe output through `jq` for better readability:
   ```bash
   curl ... | jq '.'
   ```

2. **Save Response**: Redirect output to a file:
   ```bash
   curl ... > response.json
   ```

3. **Verbose Output**: Use `-v` flag to see request/response headers:
   ```bash
   curl -v ...
   ```

4. **Cache Key**: To get a cache key for `/cache/entry/{cache_key}`, first call `/cache/entries` and extract a `cache_key` from the response.

5. **Date Format**: Always use `YYYY-MM-DD` format for dates (e.g., `2024-01-15`).

6. **Provider Availability**: Check `/providers` endpoint to see which providers are available before using them.















