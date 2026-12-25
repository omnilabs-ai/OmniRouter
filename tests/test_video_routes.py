"""Integration test for the gateway video route ``POST /v1/videos/generate``.

The route normally talks to Firebase for API keys. We stub
``serverRouter.core.config`` before importing the route module so the
test runs offline. Run:  python -m pytest tests/test_video_routes.py -q
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

sd = pytest.importorskip("sse_starlette", reason="gateway datamodels require sse_starlette")


def _install_fake_config(monkeypatch):
    """Replace serverRouter.core.config with an in-memory stub."""
    fake = types.ModuleType("serverRouter.core.config")
    fake.VALID_API_KEYS = {"test-key"}
    fake.MAX_TOKENS = 1_000_000

    class _Doc:
        def to_dict(self):
            return {
                "userid": "user-1",
                "usage": {"total_tokens": 0, "total_messages": 0},
            }

        def get(self):
            return self

        def update(self, _data):
            return None

    class _Collection:
        def document(self, _id):
            return _Doc()

    class _DB:
        def collection(self, _name):
            return _Collection()

    fake.db = _DB()
    fake.PROVIDERS = {}
    monkeypatch.setitem(sys.modules, "serverRouter.core.config", fake)
    return fake


def _load_route_module(monkeypatch):
    _install_fake_config(monkeypatch)
    # utils imports `config` at module import time; force a fresh import.
    for name in list(sys.modules):
        if name.startswith("serverRouter.routes.utils"):
            del sys.modules[name]
    return importlib.import_module("serverRouter.routes.utils")


def test_video_route_generates_demo_video(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from serverRouter.core.datamodels import ModelProvider
    from serverRouter.providers.videogen.provider import VideoAgentProvider

    utils = _load_route_module(monkeypatch)
    video_routes = importlib.import_module("serverRouter.routes.video_routes")

    utils.config.PROVIDERS = {ModelProvider.VIDEO_DEMO: VideoAgentProvider("demo")}

    app = FastAPI()
    app.include_router(video_routes.router)

    # Bypass API-key verification for the test.
    app.dependency_overrides[utils.verify_api_key] = lambda: "test-key"
    client = TestClient(app)

    resp = client.post(
        "/v1/videos/generate",
        json={
            "prompt": "gateway route test",
            "model": "demo",
            "duration_seconds": 1,
            "aspect_ratio": "16:9",
            "output_dir": str(tmp_path),
        },
        headers={"Authorization": "Bearer test-key"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["provider"] == "demo"
    assert body["status"] == "completed"
    assert body["local_path"] and __import__("pathlib").Path(body["local_path"]).exists()


def test_video_route_unknown_model_returns_400(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from serverRouter.core.datamodels import ModelProvider
    from serverRouter.providers.videogen.provider import VideoAgentProvider

    utils = _load_route_module(monkeypatch)
    video_routes = importlib.import_module("serverRouter.routes.video_routes")
    utils.config.PROVIDERS = {ModelProvider.VIDEO_DEMO: VideoAgentProvider("demo")}

    app = FastAPI()
    app.include_router(video_routes.router)
    app.dependency_overrides[utils.verify_api_key] = lambda: "test-key"
    client = TestClient(app)

    resp = client.post(
        "/v1/videos/generate",
        json={"prompt": "x", "model": "nope"},
        headers={"Authorization": "Bearer test-key"},
    )
    assert resp.status_code == 400
    assert "Unknown model" in resp.json()["detail"]


def test_video_route_requires_auth(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    utils = _load_route_module(monkeypatch)
    video_routes = importlib.import_module("serverRouter.routes.video_routes")
    app = FastAPI()
    app.include_router(video_routes.router)
    client = TestClient(app)

    resp = client.post("/v1/videos/generate", json={"prompt": "x", "model": "demo"})
    assert resp.status_code == 401  # HTTPBearer rejects missing credentials
