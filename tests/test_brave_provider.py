import json, unittest
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch
from novara_ingest import BraveSearchProvider, SearchRequest

class FakeResponse:
    status = 200
    def __init__(self, payload): self.payload = payload
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, size=-1): return self.payload[:size]

class FakeOpener:
    def __init__(self, response): self.response, self.request = response, None
    def open(self, request, timeout): self.request = request; return self.response

class BraveProviderTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.dumps({"web":{"results":[
            {"title":"Paper A","url":"https://example.org/a","description":"A causal discovery paper."},
            {"title":"Paper B","url":"https://example.org/b","description":"A conflicting report."},
        ]}}).encode()
        self.provider = BraveSearchProvider("test-secret", country="PK", search_lang="en")
    def test_maps_results_and_preserves_query_lineage(self):
        opener=FakeOpener(FakeResponse(self.payload))
        with patch("novara_ingest.brave.build_opener",return_value=opener):
            response=self.provider.search(SearchRequest("q-1","causal discovery",limit=100))
        self.assertEqual(response.query_id,"q-1")
        self.assertEqual(response.provider_id,self.provider.provider_id)
        self.assertEqual(len(response.hits),2)
        self.assertEqual(response.hits[0].text,"A causal discovery paper.")
        self.assertEqual(response.hits[0].usage_policy,"review-provider-terms-before-retention")
        params=parse_qs(urlsplit(opener.request.full_url).query)
        self.assertEqual(params["count"],["20"])
        self.assertEqual(params["country"],["PK"])
        self.assertEqual(opener.request.get_header("X-subscription-token"),"test-secret")
        self.assertEqual(opener.request.get_header("Api-version"),"2023-10-11")
    def test_respects_smaller_result_limit(self):
        opener=FakeOpener(FakeResponse(self.payload))
        with patch("novara_ingest.brave.build_opener",return_value=opener):
            self.provider.search(SearchRequest("q","test",limit=3))
        self.assertEqual(parse_qs(urlsplit(opener.request.full_url).query)["count"],["3"])
    def test_missing_api_key_is_rejected(self):
        with patch.dict("os.environ",{},clear=True), self.assertRaises(ValueError): BraveSearchProvider()
    def test_long_query_is_rejected_before_network(self):
        with patch("novara_ingest.brave.build_opener") as call, self.assertRaises(ValueError):
            self.provider.search(SearchRequest("q","x"*601))
        call.assert_not_called()
    def test_oversized_response_is_rejected(self):
        provider=BraveSearchProvider("key",max_response_bytes=1024)
        with patch("novara_ingest.brave.build_opener",return_value=FakeOpener(FakeResponse(b"x"*1025))), self.assertRaises(ValueError):
            provider.search(SearchRequest("q","test"))
    def test_invalid_json_is_rejected(self):
        with patch("novara_ingest.brave.build_opener",return_value=FakeOpener(FakeResponse(b"not-json"))), self.assertRaises(ValueError):
            self.provider.search(SearchRequest("q","test"))
    def test_rate_limit_is_reported_without_leaking_key(self):
        error=HTTPError("https://api.search.brave.com",429,"Too Many Requests",{},None)
        opener=FakeOpener(error)
        with patch("novara_ingest.brave.build_opener",return_value=opener), self.assertRaisesRegex(RuntimeError,"quota limit"):
            self.provider.search(SearchRequest("q","test"))
    def test_malformed_result_is_rejected(self):
        payload=json.dumps({"web":{"results":[{"url":"https://example.org"}]}}).encode()
        with patch("novara_ingest.brave.build_opener",return_value=FakeOpener(FakeResponse(payload))), self.assertRaises(ValueError):
            self.provider.search(SearchRequest("q","test"))

if __name__ == "__main__": unittest.main()
