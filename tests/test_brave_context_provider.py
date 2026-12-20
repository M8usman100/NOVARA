import json
import os
import unittest
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from novara_ingest import BraveLLMContextError, BraveLLMContextProvider, SearchRequest


class FakeTransport:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []
    def __call__(self, url, headers, timeout):
        self.calls.append((url, dict(headers), timeout))
        return self.payload if isinstance(self.payload, bytes) else json.dumps(self.payload).encode("utf-8")


def _payload():
    return {
        "grounding": {"generic": [
            {"url": "https://example.org/paper", "title": "Paper A", "snippets": ["First snippet.", "Second snippet."]},
            {"url": "https://example.net/report", "title": "Report B", "snippets": ["Another source."]},
        ]},
        "sources": {},
    }


class BraveLLMContextProviderTests(unittest.TestCase):
    def test_maps_context_results_and_request_provenance(self):
        transport = FakeTransport(_payload())
        provider = BraveLLMContextProvider("test-secret", country="ALL", transport=transport)
        response = provider.search(SearchRequest("query-1", "causal discovery", limit=7))
        self.assertEqual(response.query_id, "query-1")
        self.assertEqual(response.provider_id, "brave-llm-context")
        self.assertEqual(len(response.hits), 2)
        self.assertEqual(response.hits[0].text, "First snippet.\n\nSecond snippet.")
        self.assertEqual(response.hits[0].raw_reference, "brave-llm-context:0")
        self.assertIn("no content license", response.hits[0].usage_policy)
        self.assertIsNone(response.hits[0].language)
        self.assertIsNone(response.hits[0].license)
        self.assertTrue(response.retrieved_at.endswith("+00:00"))
        url, headers, timeout = transport.calls[0]
        params = parse_qs(urlsplit(url).query)
        self.assertEqual(urlsplit(url).path, "/res/v1/llm/context")
        self.assertEqual(params["q"], ["causal discovery"])
        self.assertEqual(params["count"], ["7"])
        self.assertEqual(params["maximum_number_of_urls"], ["7"])
        self.assertEqual(params["country"], ["ALL"])
        self.assertEqual(params["search_lang"], ["en"])
        self.assertEqual(params["safesearch"], ["moderate"])
        self.assertEqual(params["context_threshold_mode"], ["balanced"])
        self.assertEqual(headers["X-Subscription-Token"], "test-secret")
        self.assertNotIn("test-secret", url)
        self.assertEqual(timeout, 15.0)

    def test_reads_api_key_from_environment(self):
        transport = FakeTransport(_payload())
        provider = BraveLLMContextProvider(transport=transport)
        with patch.dict(os.environ, {"BRAVE_API_KEY": "env-secret"}):
            provider.search(SearchRequest("q", "test"))
        self.assertEqual(transport.calls[0][1]["X-Subscription-Token"], "env-secret")


    def test_reads_shared_search_api_key_environment_variable(self):
        transport = FakeTransport(_payload())
        provider = BraveLLMContextProvider(transport=transport)
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "shared-secret"}, clear=True):
            provider.search(SearchRequest("q", "test"))
        self.assertEqual(transport.calls[0][1]["X-Subscription-Token"], "shared-secret")

    def test_missing_api_key_is_rejected_before_transport(self):
        transport = FakeTransport(_payload())
        provider = BraveLLMContextProvider(transport=transport)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(BraveLLMContextError, "BRAVE_API_KEY"):
            provider.search(SearchRequest("q", "test"))
        self.assertEqual(transport.calls, [])

    def test_result_limit_and_query_limits_are_enforced(self):
        provider = BraveLLMContextProvider("key", transport=FakeTransport(_payload()))
        with self.assertRaisesRegex(ValueError, "at most 50"):
            provider.search(SearchRequest("q", "test", limit=51))
        with self.assertRaisesRegex(ValueError, "600 characters"):
            provider.search(SearchRequest("q", "x" * 601))
        with self.assertRaisesRegex(ValueError, "75 words"):
            provider.search(SearchRequest("q", " ".join(["term"] * 76)))

    def test_rejects_invalid_country_and_modes(self):
        with self.assertRaises(ValueError): BraveLLMContextProvider("key", country="XYZ")
        with self.assertRaises(ValueError): BraveLLMContextProvider("key", safesearch="unsafe")
        with self.assertRaises(ValueError): BraveLLMContextProvider("key", context_threshold_mode="unknown")

    def test_rejects_oversized_response(self):
        provider = BraveLLMContextProvider("key", max_response_bytes=1024, transport=FakeTransport(b"x" * 1025))
        with self.assertRaisesRegex(BraveLLMContextError, "exceeded max_response_bytes"):
            provider.search(SearchRequest("q", "test"))

    def test_rejects_invalid_json_and_error_payloads_without_leaking_key(self):
        provider = BraveLLMContextProvider("super-secret", transport=FakeTransport(b"not-json"))
        with self.assertRaisesRegex(BraveLLMContextError, "invalid JSON") as caught:
            provider.search(SearchRequest("q", "test"))
        self.assertNotIn("super-secret", str(caught.exception))
        provider = BraveLLMContextProvider("super-secret", transport=FakeTransport({"error": {"status": 429, "code": "RATE_LIMITED"}}))
        with self.assertRaisesRegex(BraveLLMContextError, "429.*RATE_LIMITED") as caught:
            provider.search(SearchRequest("q", "test"))
        self.assertNotIn("super-secret", str(caught.exception))

    def test_rejects_malformed_context_items_and_unsafe_urls(self):
        provider = BraveLLMContextProvider("key", transport=FakeTransport({"grounding": {"generic": [{"url": "file:///etc/passwd", "title": "bad", "snippets": ["text"]}]}}))
        with self.assertRaisesRegex(BraveLLMContextError, "non-HTTP"):
            provider.search(SearchRequest("q", "test"))
        provider = BraveLLMContextProvider("key", transport=FakeTransport({"grounding": {"generic": [{"url": "https://user:pass@example.org/item", "title": "bad", "snippets": ["text"]}]}}))
        with self.assertRaisesRegex(BraveLLMContextError, "non-HTTP"):
            provider.search(SearchRequest("q", "test"))
        provider = BraveLLMContextProvider("key", transport=FakeTransport({"grounding": {"generic": [{"url": "https://example.org", "title": "bad", "snippets": [1]}]}}))
        with self.assertRaisesRegex(BraveLLMContextError, "snippets must be strings"):
            provider.search(SearchRequest("q", "test"))


    def test_http_rate_limit_is_reported_without_leaking_api_key(self):
        class RaisingOpener:
            def open(self, request, timeout):
                raise HTTPError(request.full_url, 429, "Too Many Requests", {}, None)
        provider = BraveLLMContextProvider("private-key")
        with patch("novara_ingest.brave_context.build_opener", return_value=RaisingOpener()):
            with self.assertRaisesRegex(BraveLLMContextError, "HTTP 429") as caught:
                provider.search(SearchRequest("q", "test"))
        self.assertNotIn("private-key", str(caught.exception))


    def test_http_timeout_is_reported_without_credentials(self):
        class TimeoutOpener:
            def open(self, request, timeout):
                raise TimeoutError("socket timed out")
        provider = BraveLLMContextProvider("private-key")
        with patch("novara_ingest.brave_context.build_opener", return_value=TimeoutOpener()):
            with self.assertRaisesRegex(BraveLLMContextError, "timed out") as caught:
                provider.search(SearchRequest("q", "test"))
        self.assertNotIn("private-key", str(caught.exception))

    def test_empty_grounding_is_a_valid_empty_search(self):
        provider = BraveLLMContextProvider("key", transport=FakeTransport({"grounding": {"generic": []}}))
        response = provider.search(SearchRequest("q", "test"))
        self.assertEqual(response.hits, ())


if __name__ == "__main__":
    unittest.main()
