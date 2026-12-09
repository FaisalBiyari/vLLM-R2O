# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real CLI parsing, application construction and ASGI middleware."""

import pytest
from fastapi import WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.launchers import app as app_module
from vllm.utils.argparse_utils import FlexibleArgumentParser

TOKEN = "r2o_integration_" + "a" * 40


@pytest.fixture
def app_factory(monkeypatch):
    def register(args, app, supported_tasks, model_config):
        async def handler():
            return {"ok": True}

        for path in ("/v1/models", "/invocations", "/health", "/metrics"):
            app.add_api_route(path, handler, methods=["GET", "POST", "OPTIONS"])

        @app.websocket("/socket")
        async def websocket(ws: WebSocket):
            await ws.accept()
            await ws.send_json({"ok": True})
            await ws.close()

    # No model/engine or hosting plugin is needed to test the actual parser
    # and build_app middleware ordering. Middleware is not mocked.
    monkeypatch.setattr(app_module, "register_api_routers", register)
    monkeypatch.setattr(app_module, "attach_endpoint_plugins", lambda *_: None)
    monkeypatch.setattr(app_module, "sagemaker_standards_bootstrap", lambda app: app)
    monkeypatch.setenv("VLLM_API_KEY", TOKEN)

    def build(*extra):
        parser = FrontendArgs.add_cli_args(FlexibleArgumentParser())
        args = parser.parse_args(["--host", "127.0.0.1", *extra])
        return app_module.build_app(args, supported_tasks=())

    return build


def test_r2o_strict_auth_registered_outside_prefix_auth(app_factory):
    client = TestClient(app_factory("--r2o-strict-auth", "--disable-fastapi-docs"))
    for path in ("/v1/models", "/invocations", "/health", "/metrics", "/unknown"):
        for method in ("GET", "POST", "OPTIONS"):
            assert client.request(method, path).status_code == 401
            assert client.request(method, path, headers={"Authorization": "Bearer wrong"}).status_code == 401
            response = client.request(method, path, headers={"Authorization": "Bearer " + TOKEN})
            assert response.status_code == (404 if path == "/unknown" else 200)
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect("/socket"):
            pytest.fail("unauthorized WebSocket accepted")
    assert error.value.code == 1008
    with client.websocket_connect("/socket", headers={"Authorization": "Bearer " + TOKEN}) as ws:
        assert ws.receive_json() == {"ok": True}


def test_normal_upstream_prefix_contract_is_unchanged(app_factory):
    client = TestClient(app_factory())
    assert client.get("/v1/models").status_code == 401
    assert client.get("/invocations").status_code == 200
    assert client.get("/health").status_code == 200


def test_cli_strict_auth_requires_environment_secret(app_factory, monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY")
    with pytest.raises(ValueError, match="VLLM_API_KEY"):
        app_factory("--r2o-strict-auth")
