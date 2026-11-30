"""
Web fallback search provider -- triggered only when internal retrieval
grades as "incorrect" even after the rewrite-and-retry loop. This is the
last resort in the CRAG correction path, not a general-purpose search tool.

Two implementations:
  - TavilySearch: real web search via the Tavily API (free tier available),
    purpose-built for LLM agent use (returns clean, pre-summarized results
    rather than raw HTML).
  - MockWebSearch: offline stand-in that returns NO results. An earlier
    version returned a placeholder "result" whose text was then shown to
    users as if it were an answer; returning nothing instead makes the
    corrective path end in an honest "not found in your documents".
"""
from __future__ import annotations

from functools import lru_cache

import uuid
from abc import ABC, abstractmethod

from backend.config import get_settings
from backend.reranker.cross_encoder import RankedCandidate

settings = get_settings()


class BaseWebSearch(ABC):
    name = "base"

    @abstractmethod
    def search(self, query: str, max_results: int = 3) -> list[RankedCandidate]:
        """Run a web search and return results normalized into the same
        RankedCandidate shape used by internal retrieval, so downstream
        generation code doesn't need to special-case the source."""


class TavilySearch(BaseWebSearch):
    name = "tavily"

    def __init__(self, api_key: str | None = None):
        from tavily import TavilyClient  # local import: optional dep

        self._client = TavilyClient(api_key=api_key or settings.tavily_api_key)

    def search(self, query: str, max_results: int = 3) -> list[RankedCandidate]:
        response = self._client.search(query=query, max_results=max_results)
        results = []
        for item in response.get("results", []):
            results.append(
                RankedCandidate(
                    chunk_id=f"web-{uuid.uuid4()}",
                    document_id="web-search",
                    document_name=item.get("title") or item.get("url", "web search result"),
                    page_number=0,
                    text=item.get("content", ""),
                    score=float(item.get("score", 0.5)),
                )
            )
        return results


class MockWebSearch(BaseWebSearch):
    """Offline stand-in: web search is disabled, so it finds nothing. Set
    WEB_SEARCH_PROVIDER=tavily and TAVILY_API_KEY to enable real search."""

    name = "disabled"

    def search(self, query: str, max_results: int = 3) -> list[RankedCandidate]:
        return []


# Cached per process: real providers load model weights / open clients
# on construction, which must not happen on every request.
@lru_cache(maxsize=1)
def get_web_search() -> BaseWebSearch:
    provider = settings.web_search_provider.lower()

    if provider == "tavily":
        try:
            return TavilySearch()
        except Exception as exc:  # noqa: BLE001
            print(f"[web_search] Falling back to MockWebSearch: could not initialize TavilySearch ({exc}).")
            return MockWebSearch()

    return MockWebSearch()
