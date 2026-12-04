import asyncio
import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.requests import ClientDisconnect

from node_runner.src.obm_proxy.proxy.config import EgressTarget
from node_runner.src.obm_proxy.proxy.presentation.egress import (
    EgressRouter,
)
from node_runner.src.trace.metrics.parser import MetricsParser

pytestmark = pytest.mark.unit

RLI = EgressTarget("https://rli.test", verify=False, proxy_host="127.0.0.2")
TARGETS = {
    "terminal_bench": {"rli": RLI},
    "harbor_rli": {"rli": EgressTarget(RLI.url, False, "127.0.0.3")},
    "swe_bench": {
        "rli": EgressTarget("https://rli.test", verify=True, proxy_host="127.0.0.4")
    },
    "bfcl": {
        "search": EgressTarget(
            "https://search.test/retrieval", verify=False, proxy_host="127.0.0.5"
        )
    },
}
NODE_RUNNER_SRC = Path(__file__).resolve().parents[5] / "node_runner" / "src"

Handler = Callable[[bool, httpx.Request], httpx.Response]


def _client(handler: Handler) -> TestClient:
    app = FastAPI()
    router = EgressRouter(TARGETS)
    app.include_router(router)
    app.router.routes[:0] = router.host_routes()
    app.state.egress_clients = {
        verify: httpx.AsyncClient(
            transport=httpx.MockTransport(partial(handler, verify))
        )
        for verify in (True, False)
    }
    return TestClient(app)


def _observed(shooter: str, target: str, status_class: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "pam_egress_request_duration_seconds_count",
            {"shooter": shooter, "target": target, "status_class": status_class},
        )
        or 0.0
    )


class TestEgressForwarding:
    @pytest.mark.parametrize(
        ("path", "upstream_url"),
        [
            ("/", "https://rli.test"),
            ("/v1/chat/completions", "https://rli.test/v1/chat/completions"),
            (
                "/v1/sessions/a%2Fb?wait=1%2B2",
                "https://rli.test/v1/sessions/a%2Fb?wait=1%2B2",
            ),
        ],
        ids=["root", "model_route_name", "encoded_path_and_query"],
    )
    def test_root_host_forwards_opaque_requests(self, path: str, upstream_url: str):
        seen: list[httpx.Request] = []

        def handler(_: bool, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, content=b"\x00response\xff")

        client = _client(handler)
        client.app.router.routes.insert(
            0,
            EgressRouter.build_host(
                "harbor_rli", "rli", EgressTarget(RLI.url, False, "127.0.0.2")
            ),
        )

        response = client.post(f"http://127.0.0.2{path}", content=b"\x00request\xff")

        (upstream,) = seen
        assert (upstream.method, str(upstream.url), upstream.content) == (
            "POST",
            upstream_url,
            b"\x00request\xff",
        )
        assert response.status_code == 200
        assert response.content == b"\x00response\xff"

    def test_asgi_request_without_raw_path_uses_decoded_path(self):
        seen: list[httpx.Request] = []

        def handler(_: bool, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200)

        app = _client(handler).app

        async def without_raw_path(scope, receive, send):
            scope.pop("raw_path", None)
            await app(scope, receive, send)

        response = TestClient(without_raw_path).post(
            "http://127.0.0.2/v1/sessions?wait=1"
        )

        (upstream,) = seen
        assert str(upstream.url) == "https://rli.test/v1/sessions?wait=1"
        assert response.status_code == 200

    @pytest.mark.parametrize(
        ("path", "upstream_url"),
        [
            (
                "http://127.0.0.2/v1/sessions?wait=1",
                "https://rli.test/v1/sessions?wait=1",
            ),
            ("http://127.0.0.5/", "https://search.test/retrieval"),
        ],
        ids=["rli_api_path", "full_url_target"],
    )
    def test_forwards_the_request_as_is_and_returns_the_upstream_answer(
        self, path: str, upstream_url: str
    ):
        seen: list[httpx.Request] = []

        def handler(_: bool, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(201, json={"status": "ok"}, headers={"x-rli": "1"})

        response = _client(handler).post(
            path,
            content=b'{"command": "ls"}',
            headers={
                "Idempotency-Key": "key-1",
                "Cookie": "own=1",
                "Accept-Encoding": "br",
            },
        )

        (upstream,) = seen
        assert (upstream.method, str(upstream.url), upstream.content) == (
            "POST",
            upstream_url,
            b'{"command": "ls"}',
        )
        assert upstream.headers["idempotency-key"] == "key-1"
        assert upstream.headers["cookie"] == "own=1"
        assert "accept-encoding" not in upstream.headers
        assert response.status_code == 201
        assert response.json() == {"status": "ok"}
        assert response.headers["x-rli"] == "1"

    def test_repeated_response_headers_reach_the_client_unmerged(self):
        response = _client(
            lambda _, __: httpx.Response(
                200, headers=[("set-cookie", "a=1"), ("set-cookie", "b=2")]
            )
        ).get("http://127.0.0.2/v1/sessions")

        assert response.headers.get_list("set-cookie") == ["a=1", "b=2"]

    def test_cookies_one_shooter_received_do_not_reach_another(self):
        cookies: list[str | None] = []

        def handler(_: bool, request: httpx.Request) -> httpx.Response:
            cookies.append(request.headers.get("cookie"))
            return httpx.Response(200, headers={"set-cookie": "session=tb"})

        client = _client(handler)
        client.get("http://127.0.0.2/v1/sessions")
        client.cookies.clear()
        client.get("http://127.0.0.3/v1/sessions")

        assert cookies == [None, None]

    def test_each_shooter_reaches_its_service_with_the_tls_check_it_configured(self):
        checked: list[bool] = []

        def handler(verify: bool, _: httpx.Request) -> httpx.Response:
            checked.append(verify)
            return httpx.Response(200)

        client = _client(handler)
        client.get("http://127.0.0.2/v1/sessions")
        client.get("http://127.0.0.4/v1/sessions")

        assert checked == [False, True]

    @pytest.mark.parametrize(
        "path",
        ["/egress/terminal_bench/yt/v1/tables", "/egress/unknown/rli/v1/sessions"],
        ids=["unknown_target", "unknown_shooter"],
    )
    def test_unknown_route_is_refused_without_reaching_any_service(self, path: str):
        seen: list[httpx.Request] = []

        def handler(_: bool, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200)

        response = _client(handler).get(path)

        assert response.status_code == 404
        assert seen == []


@pytest.mark.parametrize(
    "outcome", ["complete", "upstream_error", "disconnect", "cancel"]
)
def test_response_streams_before_completion_and_closes_upstream(outcome):
    success_before = _observed("terminal_bench", "rli", "2xx")
    errors_before = _observed("terminal_bench", "rli", "transport_error")

    async def run():
        first_sent = asyncio.Event()
        tail_ready = asyncio.Event()
        closed = asyncio.Event()
        messages = []
        request_received = False

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"first"
                await tail_ready.wait()
                if outcome == "upstream_error":
                    raise httpx.ReadError("upstream disconnected")
                yield b"last"

            async def aclose(self):
                await asyncio.sleep(0)
                closed.set()

        async def receive():
            nonlocal request_received
            if not request_received:
                request_received = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await asyncio.Event().wait()

        async def send(message):
            messages.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first_sent.set()
                if outcome == "disconnect":
                    raise OSError("client disconnected")

        app = _client(lambda _, __: httpx.Response(200, stream=Stream())).app
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/file",
            "raw_path": b"/file",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.2")],
            "server": ("127.0.0.2", 80),
            "client": ("127.0.0.1", 12345),
        }
        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(first_sent.wait(), 5)
        assert b"".join(message.get("body", b"") for message in messages) == b"first"
        assert not tail_ready.is_set()
        if outcome != "disconnect":
            assert not closed.is_set()
            assert _observed("terminal_bench", "rli", "2xx") == success_before
            assert (
                _observed("terminal_bench", "rli", "transport_error") == errors_before
            )
        if outcome == "cancel":
            task.cancel()
        else:
            tail_ready.set()
        if outcome == "complete":
            await asyncio.wait_for(task, 5)
            assert (
                b"".join(message.get("body", b"") for message in messages)
                == b"firstlast"
            )
            assert messages[-1]["more_body"] is False
        else:
            error = {
                "upstream_error": httpx.ReadError,
                "disconnect": ClientDisconnect,
                "cancel": asyncio.CancelledError,
            }[outcome]
            with pytest.raises(error):
                await asyncio.wait_for(task, 5)
        assert closed.is_set()
        for client in app.state.egress_clients.values():
            await client.aclose()

    asyncio.run(run())

    assert _observed("terminal_bench", "rli", "transport_error") == (
        errors_before + (outcome == "upstream_error")
    )
    assert _observed("terminal_bench", "rli", "2xx") == (
        success_before + (outcome != "upstream_error")
    )


class TestEgressStats:
    @pytest.mark.parametrize(
        ("upstream_status", "status_class"),
        [(200, "2xx"), (404, "4xx"), (503, "5xx")],
    )
    def test_counts_each_answer_by_its_status_class(
        self, upstream_status: int, status_class: str
    ):
        before = _observed("swe_bench", "rli", status_class)

        response = _client(lambda _, __: httpx.Response(upstream_status)).get(
            "http://127.0.0.4/v1/sessions/s1"
        )

        assert response.status_code == upstream_status
        assert _observed("swe_bench", "rli", status_class) == before + 1

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (httpx.ConnectError("refused"), 502),
            (httpx.ReadTimeout("slow"), 504),
        ],
        ids=["unreachable", "timeout"],
    )
    def test_an_unanswered_request_counts_as_transport_error(
        self, error: httpx.RequestError, status_code: int
    ):
        before = _observed("bfcl", "search", "transport_error")

        def handler(_: bool, __: httpx.Request) -> httpx.Response:
            raise error

        response = _client(handler).post("http://127.0.0.5/", json={})

        assert response.status_code == status_code
        assert _observed("bfcl", "search", "transport_error") == before + 1

    def test_metrics_page_sums_the_observations_of_every_worker(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        worker = (
            "from obm_proxy.proxy.presentation.egress import REQUEST_DURATION\n"
            "REQUEST_DURATION.labels('terminal_bench', 'rli', '2xx').observe(0.2)\n"
        )
        for _ in range(2):
            subprocess.run(
                [sys.executable, "-c", worker],
                check=True,
                cwd=NODE_RUNNER_SRC,
                env={**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)},
            )
        monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))

        page = _client(lambda _, __: httpx.Response(200)).get("/metrics/egress").text

        samples = MetricsParser(page).values_of(
            "pam_egress_request_duration_seconds", "histogram"
        )
        labels = {"shooter": "terminal_bench", "status_class": "2xx", "target": "rli"}
        assert ("pam_egress_request_duration_seconds_count", labels, 2.0) in samples
        assert ("pam_egress_request_duration_seconds_sum", labels, 0.4) in samples
