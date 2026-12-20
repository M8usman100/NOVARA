# Brave Web Search provider

NOVARA includes an optional live adapter for the Brave Web Search API. It uses the documented GET endpoint, X-Subscription-Token authentication and a pinned API version. The default country is PK and the default search language is English. The API returns up to 20 web results per request; larger SearchRequest limits are capped at 20 by the adapter.

Set BRAVE_SEARCH_API_KEY in the server environment, then instantiate BraveSearchProvider. Do not place the key in source control, browser code, logs or evidence records. The adapter stores result title, URL and description snippet only; it does not fetch result pages. Snippets remain untrusted evidence. The usage-policy field requires provider terms to be reviewed before retention; it is not a grant of a content license.

The adapter enforces a response-size limit, a request timeout, query length/word limits, result-count validation and strict JSON shape checks. It rejects redirects so the API key cannot be forwarded to another host. HTTP 401/403 and 429 errors are surfaced without including the API key. Network access is isolated to the fixed Brave endpoint. Tests mock HTTP responses and do not require a live API key.

Official API documentation:
- https://api-dashboard.search.brave.com/documentation/services/web-search
- https://api-dashboard.search.brave.com/documentation/guides/authentication
- https://api-dashboard.search.brave.com/documentation/guides/versioning

A real provider smoke test still requires a valid API key and a deliberate, rate-limited live run.
