import threading
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import web_search

WIRE_ENGINE = b64decode("eWFuZGV4").decode("utf-8")
WIRE_RLI_TOOL = b64decode("dW5pZmllZF93ZWJzZWFyY2hfeWFuZGV4").decode("utf-8")


DOCUMENT = {
    "engine": WIRE_ENGINE,
    "title": "Example",
    "url": "https://example.invalid",
    "snippet": "Page text",
}
SUCCESS = {
    "diagnostics": {"status": "success", "sources": [{"status": "success"}]},
    "results": [DOCUMENT],
}
EMPTY = {
    "diagnostics": {"status": "success", "sources": [{"status": "empty"}]},
    "results": [],
}
EXPECTED = [{"title": "Example", "href": "https://example.invalid", "body": "Page text"}]


def _rli_envelope(text_obj, metadata):
    return {"status": "ok", "result": {"output": {"text": repr(text_obj), "metadata": metadata}}}


def rli_success(count=20):
    docs = [
        {
            "cite_index": i,
            "title": "Example" if i == 0 else f"Doc {i}",
            "url": "https://example.invalid" if i == 0 else f"https://example.invalid/{i}",
            "text": "Page text" if i == 0 else f"Snippet {i}",
        }
        for i in range(count)
    ]
    return _rli_envelope(
        {"status": "success", "search_results": docs},
        {"status": "success", "run_success": True, "document_count": len(docs), "error_type": "none", "http_status": 200},
    )


def rli_empty(error_msg="provider reported search failure"):
    return _rli_envelope(
        {"status": "fail", "error": error_msg, "search_results": []},
        {"status": "fail", "run_success": False, "error": error_msg, "error_type": "none", "http_status": 200},
    )


def rli_fetch_failed(url, error, http_statuses):
    return _rli_envelope(
        {"status": "failed", "content": [{"content": error, "url": url}], "error": error},
        {
            "status": "failed",
            "run_success": False,
            "document_count": 1,
            "urls": [url],
            "http_statuses": http_statuses,
            "error": error,
        },
    )


def response(body=SUCCESS, status=200, headers=None):
    return SimpleNamespace(status_code=status, headers=headers or {}, json=lambda: body)


@pytest.fixture
def client(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(web_search.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(web_search.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(web_search, "_GATEWAY_LAST_REQUEST", 0.0)
    monkeypatch.setattr(web_search, "_ensure_project_dotenv_loaded", lambda: None)
    monkeypatch.setattr(
        web_search,
        "_rli_gateway_available",
        Mock(side_effect=AssertionError("GigaGatewayWebSearch must not probe RLI with HEAD")),
    )
    monkeypatch.setenv("WEBSEARCH_API_KEY", "gateway-fixture")
    monkeypatch.setenv("SBER_SEARCH_API_KEY", "different-page-fetch-fixture")
    for var in (
        "BFCL_GATEWAY_URL",
        "BFCL_GATEWAY_RPS",
        "BFCL_SEARCH_TYPE",
        "REQUESTS_CA_BUNDLE",
        "SBER_RLI_GATEWAY_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    post = Mock(return_value=response())
    monkeypatch.setattr(web_search.requests, "post", post)
    return web_search.GigaGatewayWebSearch(), post


def test_direct_gateway_requests_xandex_and_normalizes_results(client):
    api, post = client
    assert api.search_engine_query("site:wfafreestyle.com Erlend Fagerli", 7) == EXPECTED
    post.assert_called_once_with(
        "https://gigagateway.eye.salute.ru/unified/v1/search",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Api-Key": "gateway-fixture",
            "X-Use-Cache": "false",
        },
        json={
            "query": "site:wfafreestyle.com Erlend Fagerli",
            "engines": [WIRE_ENGINE],
            "max_results": 7,
            "timeout_ms": 30000,
            "country": "US",
        },
        timeout=35.0,
        allow_redirects=False,
    )


def test_explicit_gateway_url_overrides_rli_env_without_probe(client, monkeypatch):
    _, post = client
    monkeypatch.setenv("BFCL_GATEWAY_URL", "http://127.0.0.5:29999/unified/v1/search")
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")

    api = web_search.GigaGatewayWebSearch()
    assert api.search_engine_query("Han Kang Nobel Prize", 3) == EXPECTED
    assert post.call_args.args[0] == "http://127.0.0.5:29999/unified/v1/search"


def test_rli_search_uses_xandex_tool_clamps_doc_count_and_slices(client, monkeypatch):
    _, post = client
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    post.return_value = response(rli_success(count=20))

    results = web_search.GigaGatewayWebSearch().search_engine_query("2024 Nobel Prize in Literature", 15)
    assert len(results) == 15
    assert results[0] == EXPECTED[0]
    post.assert_called_once_with(
        "http://127.0.0.4:29999",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        json={
            "tool": {"name": WIRE_RLI_TOOL, "version": "1.0.4"},
            "input": {
                "query": "2024 Nobel Prize in Literature",
                "doc_count": 10,
                "search_type": "en",
                "timeout": 30,
                "api_key": "gateway-fixture",
            },
        },
        timeout=45.0,
        verify=False,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    ("mode", "query", "expected_type", "expected_country"),
    [
        (None, "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440", "en", "US"),
        ("auto", "Super Bowl halftime show", "en", "US"),
        ("auto", "Python 3.13 \u0447\u0442\u043e \u043d\u043e\u0432\u043e\u0433\u043e", "ru", None),
        ("en", "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440", "en", "US"),
        ("ru", "Nobel Prize 2024", "ru", None),
    ],
)
def test_search_type_selection_on_direct_and_rli(client, monkeypatch, mode, query, expected_type, expected_country):
    _, post = client
    web_search.GigaGatewayWebSearch(search_type=mode).search_engine_query(query, 3)
    assert post.call_args.kwargs["json"].get("country") == expected_country

    post.reset_mock()
    post.return_value = response(rli_success(count=5))
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    assert len(web_search.GigaGatewayWebSearch(search_type=mode).search_engine_query(query, 3)) == 3
    assert post.call_args.kwargs["json"]["input"]["search_type"] == expected_type


def test_configure_backend_selects_xandex_and_search_type(client, monkeypatch):
    _, post = client
    monkeypatch.setattr(web_search, "WebSearchAPI", web_search.WebSearchAPI)
    web_search.configure_web_search_backend("xandex", search_type="ru")
    assert web_search.WebSearchAPI is web_search.GigaGatewayWebSearch
    web_search.WebSearchAPI().search_engine_query("Nobel Prize 2024", 3)
    assert "country" not in post.call_args.kwargs["json"]


@pytest.mark.parametrize(
    ("env_var", "value"),
    [("BFCL_SEARCH_TYPE", "both"), ("BFCL_GATEWAY_RPS", "0"), ("BFCL_GATEWAY_RPS", "fast")],
)
def test_invalid_env_config_fails_loudly(client, monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(web_search.SearchInfrastructureError, match=env_var):
        web_search.GigaGatewayWebSearch()


def test_confirmed_empty_is_not_retried_direct_or_rli(client, monkeypatch):
    api, post = client
    post.return_value = response(EMPTY)
    assert api.search_engine_query("fixture") == []
    assert post.call_count == 1

    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    for msg in ("provider returned no results", "provider reported search failure"):
        post.reset_mock()
        post.return_value = response(rli_empty(msg))
        assert web_search.GigaGatewayWebSearch().search_engine_query("fixture", 5) == []
        assert post.call_count == 1


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"diagnostics": {"status": "failed"}, "results": []},
        {"diagnostics": {"status": "partial"}, "results": [DOCUMENT]},
        {"diagnostics": {"status": "success", "sources": [{"status": "error"}]}, "results": [DOCUMENT]},
        {"diagnostics": {"status": "success"}, "results": [{**DOCUMENT, "engine": "gigasearch"}]},
        {"diagnostics": {"status": "success"}, "results": [{}]},
    ],
)
def test_direct_malformed_or_partial_body_retries_then_raises(client, body):
    api, post = client
    post.return_value = response(body)
    with pytest.raises(web_search.SearchInfrastructureError):
        api.search_engine_query("fixture")
    assert post.call_count == web_search.MAX_REQUEST_ATTEMPTS


@pytest.mark.parametrize(
    "bad_rli_body",
    [
        {},
        {"status": "error", "error": {"code": "POD_NEVER_REACHED", "retryable": True}},
        {"status": "ok", "result": {}},
        {"status": "ok", "result": {"output": {"text": "bad literal (((", "metadata": {"status": "success", "run_success": True}}}},
        _rli_envelope(
            {"status": "fail", "search_results": []},
            {"status": "fail", "run_success": False, "error": "transport timeout", "error_type": "timeout", "http_status": 504},
        ),
    ],
)
def test_rli_transient_or_malformed_body_retries_then_raises(client, monkeypatch, bad_rli_body):
    _, post = client
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    post.return_value = response(bad_rli_body)
    with pytest.raises(web_search.SearchInfrastructureError):
        web_search.GigaGatewayWebSearch().search_engine_query("fixture")
    assert post.call_count == web_search.MAX_REQUEST_ATTEMPTS


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_direct_permanent_http_failure_is_not_retried(client, status):
    api, post = client
    post.return_value = response(status=status)
    with pytest.raises(web_search.SearchInfrastructureError, match=f"HTTP {status}"):
        api.search_engine_query("fixture")
    assert post.call_count == 1


@pytest.mark.parametrize(("status", "code"), [(400, "INVALID_ARGUMENT"), (503, "CONFIG_MISSING"), (403, None)])
def test_rli_permanent_error_fails_without_retry(client, monkeypatch, status, code):
    _, post = client
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    post.return_value = response({"status": "error", "error": {"code": code}} if code else {}, status=status)
    with pytest.raises(web_search.SearchInfrastructureError):
        web_search.GigaGatewayWebSearch().search_engine_query("fixture")
    assert post.call_count == 1


@pytest.mark.parametrize(
    "failure",
    [response(status=429, headers={"Retry-After": "7"}), response(status=503), web_search.requests.Timeout("timeout")],
)
def test_transient_failure_recovers_and_honors_retry_after(client, monkeypatch, failure):
    api, post = client
    sleeps = []
    monkeypatch.setattr(web_search.time, "sleep", sleeps.append)
    post.side_effect = [failure, response()]
    assert api.search_engine_query("fixture") == EXPECTED
    assert post.call_count == 2
    if getattr(failure, "status_code", None) == 429:
        assert 7.0 in sleeps


def test_502_log_redacts_secrets_and_logs_once(client, caplog):
    api, post = client
    first_502 = response(
        {"detail": "gateway request failed: ConnectError('[Errno -3] Temporary failure in name resolution; X-Api-Key: gateway-fixture')"},
        status=502,
    )
    post.side_effect = [first_502, response({"detail": "raw secret"}, status=502), response()]
    assert api.search_engine_query("private query") == EXPECTED
    assert len(caplog.messages) == 1
    assert "gateway-fixture" not in caplog.messages[0]
    assert "private query" not in caplog.messages[0]


@pytest.mark.parametrize("query", ["", "   ", "\t\n", "x" * 401, None])
def test_invalid_model_query_returns_tool_error_without_http_call(client, query):
    api, post = client
    result = api.search_engine_query(query)
    assert isinstance(result, dict) and "400" in result["error"]
    post.assert_not_called()


def test_400_char_query_and_no_snippet_contract(client):
    api, post = client
    q400 = ("nobel prize " * 33) + "2024"
    assert len(q400) == 400
    assert api.search_engine_query(q400) == EXPECTED

    api.show_snippet = False
    post.return_value = response({**SUCCESS, "results": [{**DOCUMENT, "url": None}]})
    assert api.search_engine_query("fixture") == [{"title": "Example", "href": ""}]


def test_missing_key_does_not_fallback_to_searchplugin_key(client, monkeypatch):
    _, post = client
    monkeypatch.delenv("WEBSEARCH_API_KEY")
    with pytest.raises(web_search.SearchInfrastructureError, match="WEBSEARCH_API_KEY"):
        web_search.GigaGatewayWebSearch().search_engine_query("fixture")
    post.assert_not_called()


def test_default_pacing_and_concurrent_overlap(client):
    api, post = client
    starts = []

    def send(*a, **kw):
        starts.append(web_search.time.monotonic())
        return response(status=503) if len(starts) == 2 else response()

    post.side_effect = send
    assert api.search_engine_query("first") == EXPECTED
    assert api.search_engine_query("second") == EXPECTED
    assert len(starts) == 3
    assert all(b - a >= 0.5 for a, b in zip(starts, starts[1:]))

    first_in_flight, second_started = threading.Event(), threading.Event()

    def overlapping(*a, **kw):
        if not first_in_flight.is_set():
            first_in_flight.set()
            assert second_started.wait(5), "pacing lock held during HTTP request"
        else:
            second_started.set()
        return response()

    post.side_effect = overlapping
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(api.search_engine_query, "first")
        assert first_in_flight.wait(5)
        f2 = pool.submit(api.search_engine_query, "second")
        assert f1.result(10) == f2.result(10) == EXPECTED


@pytest.mark.parametrize(
    ("error", "http_statuses", "expected_calls"),
    [("HTTP 403", [403], 1), ("timeout 15s", [], 2)],
)
def test_rli_fetch_site_error_returns_tool_error(client, monkeypatch, error, http_statuses, expected_calls):
    _, post = client
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    url = "https://example.invalid/story"
    post.return_value = response(rli_fetch_failed(url, error, http_statuses))

    result = web_search.GigaGatewayWebSearch().fetch_url_content(url)
    assert "error" in result and error in result["error"]
    assert post.call_count == expected_calls


@pytest.mark.parametrize(
    "rli_infra_failure",
    [
        response(status=502),
        response({"status": "error", "error": {"code": "POD_NEVER_REACHED"}}),
        response({"status": "ok", "result": {}}),
        web_search.requests.ConnectionError("rli gateway unreachable"),
    ],
)
def test_rli_fetch_gateway_infra_failure_retries_and_raises(client, monkeypatch, rli_infra_failure):
    _, post = client
    monkeypatch.setenv("SBER_RLI_GATEWAY_URL", "http://127.0.0.4:29999")
    if isinstance(rli_infra_failure, Exception):
        post.side_effect = rli_infra_failure
    else:
        post.return_value = rli_infra_failure

    with pytest.raises(web_search.SearchInfrastructureError):
        web_search.GigaGatewayWebSearch().fetch_url_content("https://en.wikipedia.org/wiki/Fixture")
    assert post.call_count == web_search.MAX_REQUEST_ATTEMPTS


def test_direct_fetch_site_403_returns_tool_error_with_ua_fallback(client, monkeypatch):
    api, _ = client
    forbidden = response(status=403)
    forbidden.raise_for_status = Mock(side_effect=web_search.requests.HTTPError("403"))
    get = Mock(return_value=forbidden)
    monkeypatch.setattr(web_search.requests, "get", get)

    result = api.fetch_url_content("https://news.sky.com/story/fixture")
    assert "error" in result and "403" in result["error"]
    assert get.call_count == 2
