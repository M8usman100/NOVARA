"""Live Brave Web Search adapter; API results remain untrusted evidence."""
from __future__ import annotations
from datetime import datetime, timezone
import json, math, os, re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request as UrlRequest, build_opener
from .ingestor import SearchHit, SearchRequest, SearchResponse

_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
_API_VERSION = "2023-10-11"
_MAX_RESULTS = 20

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class BraveSearchProvider:
    """Brave Web Search API adapter using a server-side API key."""
    provider_id = f"brave-web-search:{_API_VERSION}"

    def __init__(self, api_key: str | None = None, *, country: str = "PK",
                 search_lang: str = "en", timeout: float = 15.0,
                 max_response_bytes: int = 2_000_000):
        key = api_key if api_key is not None else os.environ.get("BRAVE_SEARCH_API_KEY")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Provide api_key or set BRAVE_SEARCH_API_KEY.")
        if not isinstance(country, str) or not re.fullmatch(r"[A-Za-z]{2}|ALL", country):
            raise ValueError("country must be a two-letter code or ALL.")
        if not isinstance(search_lang, str) or not re.fullmatch(r"[A-Za-z]{2,3}", search_lang):
            raise ValueError("search_lang must be a two- or three-letter language code.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or not 1024 <= max_response_bytes <= 10_000_000:
            raise ValueError("max_response_bytes must be between 1024 and 10000000.")
        self._api_key = key.strip()
        self.country = country.upper()
        self.search_lang = search_lang.lower()
        self.timeout = float(timeout)
        self.max_response_bytes = max_response_bytes

    def search(self, request: SearchRequest) -> SearchResponse:
        if not isinstance(request, SearchRequest):
            raise TypeError("request must be a SearchRequest.")
        if len(request.query) > 600 or len(request.query.split()) > 75:
            raise ValueError("Brave Search queries are limited to 600 characters and 75 words.")
        count = min(request.limit, _MAX_RESULTS)
        url = _ENDPOINT + "?" + urlencode({
            "q": request.query, "count": count,
            "country": self.country, "search_lang": self.search_lang,
        })
        outbound = UrlRequest(url, headers={
            "Accept": "application/json",
            "X-Subscription-Token": self._api_key,
            "Api-Version": _API_VERSION,
        }, method="GET")
        try:
            opener = build_opener(_NoRedirect())
            with opener.open(outbound, timeout=self.timeout) as response:
                status = getattr(response, "status", 200)
                if status == 429:
                    raise RuntimeError("Brave Search rate or quota limit reached (HTTP 429).")
                if status in (401, 403):
                    raise PermissionError(f"Brave Search authentication/authorization failed (HTTP {status}).")
                if status != 200:
                    raise RuntimeError(f"Brave Search returned HTTP {status}.")
                payload_bytes = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            if exc.code == 429:
                raise RuntimeError("Brave Search rate or quota limit reached (HTTP 429).") from None
            if exc.code in (401, 403):
                raise PermissionError(f"Brave Search authentication/authorization failed (HTTP {exc.code}).") from None
            raise RuntimeError(f"Brave Search request failed (HTTP {exc.code}).") from None
        except URLError as exc:
            raise ConnectionError("Could not reach the Brave Search API.") from exc
        if len(payload_bytes) > self.max_response_bytes:
            raise ValueError("Brave Search response exceeded max_response_bytes.")
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Brave Search returned invalid JSON.") from exc
        web = payload.get("web") if isinstance(payload, dict) else None
        results = web.get("results") if isinstance(web, dict) else None
        if not isinstance(results, list):
            raise ValueError("Brave Search response is missing web.results.")
        if len(results) > count:
            raise ValueError("Brave Search returned more results than requested.")
        hits = []
        for item in results:
            if not isinstance(item, dict):
                raise ValueError("Brave Search result must be an object.")
            title, uri, snippet = item.get("title") or "", item.get("url"), item.get("description") or ""
            if not isinstance(title, str) or not isinstance(uri, str) or not isinstance(snippet, str):
                raise ValueError("Brave Search result title, URL and description must be strings.")
            if not title.strip() and not snippet.strip():
                raise ValueError("Brave Search result must contain a title or description.")
            hits.append(SearchHit(uri=uri, title=title, text=snippet, language=self.search_lang,
                                  usage_policy="review-provider-terms-before-retention"))
        return SearchResponse(
            query_id=request.query_id, provider_id=self.provider_id,
            retrieved_at=datetime.now(timezone.utc).isoformat(), hits=tuple(hits),
        )
