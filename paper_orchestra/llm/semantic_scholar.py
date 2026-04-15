"""Lightweight Semantic Scholar API client for citation validation."""
import logging
import os

import httpx

logger = logging.getLogger(__name__)

_BASE = "https://api.semanticscholar.org/graph/v1"
_FIELDS = "title,authors,year,venue,abstract,externalIds,citationCount"


async def search_paper(title: str, timeout: int = 30) -> dict | None:
    """Search Semantic Scholar by title. Returns top-1 hit or None."""
    headers = {}
    if key := os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = key
    async with httpx.AsyncClient(timeout=timeout) as cli:
        try:
            r = await cli.get(
                f"{_BASE}/paper/search",
                params={"query": title, "limit": 1, "fields": _FIELDS},
                headers=headers,
            )
            r.raise_for_status()
            data = r.json()
            if not data.get("data"):
                return None
            return data["data"][0]
        except Exception as e:
            logger.warning("[semantic_scholar] lookup failed for %r: %s", title, e)
            return None
