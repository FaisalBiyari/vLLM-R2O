# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in all-route bearer authentication for the R2O Python HTTP frontend."""

import hashlib
import ipaddress
import os
import re
import secrets

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{32,256}")


def validate_token(token: str | None) -> str:
    if not isinstance(token, str) or TOKEN_PATTERN.fullmatch(token) is None:
        raise ValueError(
            "VLLM_API_KEY must contain 32-256 ASCII letters, digits, underscores "
            "or hyphens for R2O strict authentication"
        )
    return token


def validate_strict_frontend(args, *, rust_frontend: bool = False) -> None:
    """Reject alternate frontends that cannot enforce this authentication."""
    if not getattr(args, "r2o_strict_auth", False):
        return
    validate_token(os.environ.get("VLLM_API_KEY"))
    if args.api_key is not None:
        raise ValueError("R2O strict auth requires VLLM_API_KEY, not --api-key")
    if (rust_frontend or getattr(args, "grpc", False)
            or getattr(args, "grpc_port", None) is not None
            or getattr(args, "headless", False) or getattr(args, "uds", None)
            or getattr(args, "data_parallel_multi_port_external_lb", False)):
        raise ValueError("R2O strict auth supports only the Python TCP HTTP frontend")
    try:
        host = ipaddress.ip_address(args.host)
    except ValueError:
        raise ValueError("R2O strict auth requires an explicit IP bind address") from None
    if not host.is_loopback and not (args.ssl_certfile and args.ssl_keyfile):
        raise ValueError("R2O strict auth on a non-loopback address requires TLS")


class R2OAuthenticationMiddleware:
    """Authenticate every HTTP method/path and WebSocket handshake.

    Only ASGI non-request scopes (lifespan) bypass the guard. Use an
    environment credential, never a CLI argument or URL parameter.
    """

    def __init__(self, app):
        self.app = app
        token = validate_token(os.environ.get("VLLM_API_KEY"))
        self.token_hash = hashlib.sha256(token.encode("ascii")).digest()

    def authorized(self, scope) -> bool:
        headers = [value for name, value in scope.get("headers", ())
                   if name.lower() == b"authorization"]
        if len(headers) != 1:
            return False
        scheme, separator, value = headers[0].partition(b" ")
        if scheme.lower() != b"bearer" or not separator or not value:
            return False
        return secrets.compare_digest(hashlib.sha256(value).digest(), self.token_hash)

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket") or self.authorized(scope):
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"),
            (b"www-authenticate", b"Bearer"),
            (b"cache-control", b"no-store"),
        ]})
        await send({"type": "http.response.body", "body": b'{"error":"Unauthorized"}'})
