from __future__ import annotations

from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from pam_proxies.models import SGLangChatCompletionRequest


class SGLangGateway:
    async def generate(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.proxy_to_sglang(
            client=client,
            url=url,
            body=payload,
            headers=headers,
        )

    @retry(
        retry=retry_if_exception_type(httpx.TimeoutException),
        stop=stop_after_attempt(11),
        wait=wait_fixed(1),
        reraise=True,
    )
    async def proxy_to_sglang(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        body: dict[str, Any] | SGLangChatCompletionRequest,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        payload = self._serialize_body(body, headers)
        responce = await client.post(
            url,
            json=payload,
            headers=headers,
        )
        return responce

    @staticmethod
    def _serialize_body(
        body: dict[str, Any] | SGLangChatCompletionRequest,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload = body if isinstance(body, dict) else body.model_dump(exclude_none=True)
        if headers and "x-smg-routing-key" in headers and "routing_key" in payload:
            # The router reads the header; SGLang gives the body key precedence.
            return {**payload, "routing_key": headers["x-smg-routing-key"]}
        return payload
