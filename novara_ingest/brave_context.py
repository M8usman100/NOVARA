"""Live Brave LLM Context adapter for provider-independent NOVARA ingestion.

The adapter calls only Brave's fixed API endpoint. Returned snippets remain
untrusted evidence; it never fetches arbitrary result URLs.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request as URLRequest, build_opener

from .ingestor import SearchHit, SearchRequest, SearchResponse


_ENDPOINT = "https://api.search.brave.com/res/v1/llm/context"
Transport = Callable[[str, Mapping[str, str], float], bytes]


class BraveLLMContextError(RuntimeError):
    """Safe, credential-free error from the Brave API adapter."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BraveLLMContextProvider:
    """Brave LLM Context provider with server-side API-key handling."""

    provider_id = "brave-llm-context"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        country: str = "ALL",
        search_lang: str = "en",
        safesearch: str = "moderate",
        context_threshold_mode: str = "balanced",
        max_tokens: int = 8192,
        timeout: float = 15.0,
        max_response_bytes: int = 5_000_000,
        transport: Transport | None = None,
    ) -> None:
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ValueError("api_key must be a non-empty string when supplied.")
        if not isinstance(country, str) or not (
            country.upper() == "ALL" or (len(country) == 2 and country.isascii() and country.isalpha())
        ):
            raise ValueError("country must be ALL or a two-letter country code.")
        if not isinstance(search_lang, str) or not 2 <= len(search_lang) <= 8 or not search_lang.isascii() or not search_lang.replace("-", "").isalpha():
            raise ValueError("search_lang must be a language code of 2–8 characters.")
        if not isinstance(safesearch, str) or safesearch not in {"off", "moderate", "strict"}:
            raise ValueError("safesearch must be off, moderate, or strict.")
        if not isinstance(context_threshold_mode, str) or context_threshold_mode not in {
            "disabled", "strict", "balanced", "lenient"
        }:
            raise ValueError("context_threshold_mode must be disabled, strict, balanced, or lenient.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1024 <= max_tokens <= 32768:
            raise ValueError("max_tokens must be between 1024 and 32768.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or not 1024 <= max_response_bytes <= 10_000_000:
            raise ValueError("max_response_bytes must be between 1024 and 10000000.")
        self._api_key = api_key
        self.country = country.upper()
        self.search_lang = search_lang.lower()
        self.safesearch = safesearch
        self.context_threshold_mode = context_threshold_mode
        self.max_tokens = max_tokens
        self.timeout = float(timeout)
        self.max_response_bytes = max_response_bytes
        self._transport = transport or self._http_get

    def _http_get(self, url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        request = URLRequest(url, headers=dict(headers), method="GET")
        opener = build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise BraveLLMContextError(f"Brave LLM Context returned HTTP {status}.")
                body = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            if exc.code == 429:
                raise BraveLLMContextError("Brave LLM Context rate or quota limit reached (HTTP 429).") from None
            if exc.code in (401, 403):
                raise BraveLLMContextError(
                    f"Brave LLM Context authentication or authorization failed (HTTP {exc.code})."
                ) from None
            raise BraveLLMContextError(f"Brave LLM Context request failed (HTTP {exc.code}).") from None
        except TimeoutError:
            raise BraveLLMContextError("Brave LLM Context request timed out.") from None
        except URLError:
            raise BraveLLMContextError("Could not reach the Brave LLM Context API.") from None
        if len(body) > self.max_response_bytes:
            raise BraveLLMContextError("Brave LLM Context response exceeded max_response_bytes.")
        return body

    def search(self, request: SearchRequest) -> SearchResponse:
        if not isinstance(request, SearchRequest):
            raise TypeError("request must be a SearchRequest.")
        if request.limit > 50:
            raise ValueError("Brave LLM Context supports at most 50 results per request.")
        if len(request.query) > 600 or len(request.query.split()) > 75:
            raise ValueError("Brave queries are limited to 600 characters and 75 words.")
        api_key = self._api_key or os.environ.get("BRAVE_API_KEY") or os.environ.get("BRAVE_SEARCH_API_KEY")
        if not isinstance(api_key, str) or not api_key.strip():
            raise BraveLLMContextError("Set BRAVE_API_KEY or BRAVE_SEARCH_API_KEY, or pass api_key to use live Brave search.")

        params = {
            "q": request.query,
            "count": request.limit,
            "maximum_number_of_urls": request.limit,
            "maximum_number_of_tokens": self.max_tokens,
            "country": self.country,
            "search_lang": self.search_lang,
            "safesearch": self.safesearch,
            "context_threshold_mode": self.context_threshold_mode,
        }
        url = _ENDPOINT + "?" + urlencode(params)
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": api_key.strip(),
        }
        body = self._transport(url, headers, self.timeout)
        if not isinstance(body, bytes):
            raise TypeError("Brave transport must return response bytes.")
        if len(body) > self.max_response_bytes:
            raise BraveLLMContextError("Brave LLM Context response exceeded max_response_bytes.")
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BraveLLMContextError("Brave LLM Context returned invalid JSON.") from None
        if not isinstance(payload, dict):
            raise BraveLLMContextError("Brave LLM Context returned an invalid response object.")
        error = payload.get("error")
        if isinstance(error, dict):
            status = error.get("status")
            code = error.get("code")
            raise BraveLLMContextError(
                f"Brave LLM Context API error (HTTP {status or 'unknown'}, {code or 'unspecified'})."
            )
        grounding = payload.get("grounding")
        generic = grounding.get("generic", []) if isinstance(grounding, dict) else None
        if not isinstance(generic, list):
            raise BraveLLMContextError("Brave LLM Context response is missing grounding.generic.")
        if len(generic) > request.limit:
            raise BraveLLMContextError("Brave LLM Context returned more URLs than requested.")

        hits: list[SearchHit] = []
        for index, item in enumerate(generic):
            if not isinstance(item, dict):
                raise BraveLLMContextError("Brave LLM Context item must be an object.")
            uri = item.get("url")
            title = item.get("title") or ""
            snippets = item.get("snippets", [])
            if not isinstance(uri, str) or not isinstance(title, str) or not isinstance(snippets, list):
                raise BraveLLMContextError("Brave LLM Context item has invalid URL, title, or snippets.")
            parsed = urlsplit(uri)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
                raise BraveLLMContextError("Brave LLM Context returned a non-HTTP(S) source URL.")
            if any(not isinstance(snippet, str) for snippet in snippets):
                raise BraveLLMContextError("Brave LLM Context snippets must be strings.")
            text = "\n\n".join(snippet.strip() for snippet in snippets if snippet.strip())
            if not title.strip() and not text:
                raise BraveLLMContextError("Brave LLM Context item has no title or extracted text.")
            hits.append(SearchHit(
                uri=uri,
                title=title,
                text=text,
                raw_reference=f"brave-llm-context:{index}",
                usage_policy=(
                    "Brave LLM Context API result; provider terms and source-site rights apply; "
                    "no content license is implied."
                ),
            ))

        return SearchResponse(
            query_id=request.query_id,
            provider_id=self.provider_id,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            hits=tuple(hits),
        )
