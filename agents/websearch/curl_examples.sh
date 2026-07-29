#!/bin/bash
# Web Search Service - cURL Examples
# Default service URL (adjust if different)
BASE_URL="http://localhost:8002"

# =============================================================================
# Health & Info Endpoints
# =============================================================================

echo "=== Health Check ==="
curl -X GET "${BASE_URL}/health" | jq '.'

echo -e "\n=== List Providers ==="
curl -X GET "${BASE_URL}/providers" | jq '.'

echo -e "\n=== Google Quota Status ==="
curl -X GET "${BASE_URL}/providers/google/quota" | jq '.'

# =============================================================================
# Cache Endpoints
# =============================================================================

echo -e "\n=== Cache Statistics ==="
curl -X GET "${BASE_URL}/cache/stats" | jq '.'

echo -e "\n=== Cache Entries (all) ==="
curl -X GET "${BASE_URL}/cache/entries?limit=10&offset=0" | jq '.'

echo -e "\n=== Cache Entries (filtered by provider) ==="
curl -X GET "${BASE_URL}/cache/entries?provider=tavily&limit=5" | jq '.'

echo -e "\n=== Cache Statistics by Provider ==="
curl -X GET "${BASE_URL}/cache/providers" | jq '.'

echo -e "\n=== Cleanup Expired Cache ==="
curl -X POST "${BASE_URL}/cache/cleanup" | jq '.'

# =============================================================================
# Search Endpoints - Basic Examples
# =============================================================================

echo -e "\n=== Basic Search (single query, default provider) ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["Python async programming"],
    "max_results": 5
  }' | jq '.'

echo -e "\n=== Multiple Queries ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "FastAPI best practices",
      "Python type hints",
      "AsyncIO patterns"
    ],
    "max_results": 3
  }' | jq '.'

echo -e "\n=== Search with Specific Provider ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["machine learning"],
    "provider": "tavily",
    "max_results": 10
  }' | jq '.'

# =============================================================================
# Search with Date Filtering
# =============================================================================

echo -e "\n=== Search with Date Range (no post-filtering) ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["AI developments"],
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "max_results": 5,
    "filter_mode": "none"
  }' | jq '.'

echo -e "\n=== Search with Heuristic Date Filtering ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["quantum computing"],
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "max_results": 10,
    "filter_mode": "heuristic"
  }' | jq '.'

echo -e "\n=== Search with LLM Date Filtering ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["climate change research"],
    "start_date": "2022-01-01",
    "end_date": "2022-12-31",
    "max_results": 5,
    "filter_mode": "llm"
  }' | jq '.'

# =============================================================================
# Cache Control Examples
# =============================================================================

echo -e "\n=== Search with Cache Disabled ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["fresh search results"],
    "use_cache": false,
    "max_results": 5
  }' | jq '.'

echo -e "\n=== Search with Cache Enabled (default) ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["cached search results"],
    "use_cache": true,
    "max_results": 5
  }' | jq '.'

# =============================================================================
# Provider-Specific Examples
# =============================================================================

echo -e "\n=== Search with Tavily Provider ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["latest tech news"],
    "provider": "tavily",
    "max_results": 5
  }' | jq '.'

echo -e "\n=== Search with Google Provider ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["web development"],
    "provider": "google",
    "max_results": 5
  }' | jq '.'

echo -e "\n=== Search with Brave Provider ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["privacy-focused search"],
    "provider": "brave",
    "max_results": 5
  }' | jq '.'

echo -e "\n=== Search with Brightdata Provider ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["enterprise search"],
    "provider": "brightdata",
    "max_results": 5
  }' | jq '.'

# =============================================================================
# Complex Examples
# =============================================================================

echo -e "\n=== Complex: Multiple Queries with Date Range and Filtering ==="
curl -X POST "${BASE_URL}/search" \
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
  }' | jq '.'

echo -e "\n=== Complex: Maximum Results with LLM Filtering ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["AI research papers"],
    "start_date": "2024-01-01",
    "end_date": "2024-06-30",
    "max_results": 20,
    "filter_mode": "llm",
    "use_cache": false
  }' | jq '.'

# =============================================================================
# Error Examples (for testing)
# =============================================================================

echo -e "\n=== Invalid Filter Mode (should return 400) ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["test"],
    "filter_mode": "invalid_mode"
  }' | jq '.'

echo -e "\n=== Invalid Max Results (should return 422) ==="
curl -X POST "${BASE_URL}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["test"],
    "max_results": 100
  }' | jq '.'

# =============================================================================
# Cache Entry Details (requires a cache_key from previous requests)
# =============================================================================

echo -e "\n=== Get Cache Entry Detail ==="
echo "Note: Replace CACHE_KEY with an actual key from /cache/entries"
# curl -X GET "${BASE_URL}/cache/entry/CACHE_KEY" | jq '.'

echo -e "\n=== All examples completed ==="















