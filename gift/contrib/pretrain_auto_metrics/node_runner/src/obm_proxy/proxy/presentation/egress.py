import time
from functools import partial

import anyio
import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Histogram,
    generate_latest,
    multiprocess,
)
from starlette.routing import Host, Route, Router
from starlette.types import Receive, Scope, Send

from ..config import EgressTarget

METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
TIMEOUT = httpx.Timeout(21600.0)
REQUEST_HEADERS_TO_DROP = frozenset(
    (
        b"host",
        b"content-length",
        b"transfer-encoding",
        b"connection",
        b"accept-encoding",
    )
)
RESPONSE_HEADERS_TO_DROP = frozenset(
    (b"content-encoding", b"content-length", b"transfer-encoding", b"connection")
)

REQUEST_DURATION = Histogram(
    "pam_egress_request_duration_seconds",
    "Time from forwarding a request to an external service to its full response",
    ["shooter", "target", "status_class"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)


class EgressResponse(StreamingResponse):
    def __init__(
        self, upstream: httpx.Response, shooter: str, target: str, started: float
    ) -> None:
        super().__init__(upstream.aiter_bytes(), status_code=upstream.status_code)
        self.upstream = upstream
        self.shooter = shooter
        self.target = target
        self.started = started
        self.raw_headers.extend(
            (name, value)
            for name, value in upstream.headers.raw
            if name.lower() not in RESPONSE_HEADERS_TO_DROP
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        status_class = f"{self.status_code // 100}xx"
        try:
            await super().__call__(scope, receive, send)
        except httpx.RequestError:
            status_class = "transport_error"
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await self.upstream.aclose()
            REQUEST_DURATION.labels(self.shooter, self.target, status_class).observe(
                time.perf_counter() - self.started
            )


class EgressRouter(APIRouter):
    def __init__(self, targets: dict[str, dict[str, EgressTarget]]) -> None:
        super().__init__()
        self.targets = targets
        self.add_api_route("/metrics/egress", self.metrics, methods=["GET"])

    def host_routes(self) -> list[Host]:
        return [
            self.build_host(shooter, target, spec)
            for shooter, targets in self.targets.items()
            for target, spec in targets.items()
        ]

    @staticmethod
    def build_host(shooter: str, target: str, spec: EgressTarget) -> Host:
        return Host(
            spec.proxy_host,
            app=Router(
                [
                    Route(
                        "/{path:path}",
                        partial(
                            EgressRouter._forward_request,
                            shooter=shooter,
                            target=target,
                            spec=spec,
                        ),
                        methods=METHODS,
                    )
                ]
            ),
        )

    @staticmethod
    async def _forward_request(
        request: Request,
        shooter: str,
        target: str,
        spec: EgressTarget,
    ) -> Response:
        raw_path = request.scope.get("raw_path")
        path = raw_path.decode("ascii") if raw_path is not None else request.url.path
        if path == "/":
            path = ""
        url = spec.url + path
        if request.url.query:
            url += f"?{request.url.query}"

        upstream_request = httpx.Request(
            request.method,
            url,
            headers=[
                (name, value)
                for name, value in request.headers.raw
                if name not in REQUEST_HEADERS_TO_DROP
            ],
            content=await request.body(),
            extensions={"timeout": TIMEOUT.as_dict()},
        )
        client: httpx.AsyncClient = request.app.state.egress_clients[spec.verify]
        started = time.perf_counter()
        response: Response
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.RequestError as exc:
            status_class = "transport_error"
            response = JSONResponse(
                status_code=504 if isinstance(exc, httpx.TimeoutException) else 502,
                content={"detail": f"{target} request failed: {exc!r}"},
            )
        else:
            return EgressResponse(upstream, shooter, target, started)
        REQUEST_DURATION.labels(shooter, target, status_class).observe(
            time.perf_counter() - started
        )
        return response

    @staticmethod
    async def metrics() -> Response:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
