"""Tests for video generation wired into the OmniRouter v1 gateway.

Run:  python -m pytest tests/test_video_gateway.py -q
These import serverRouter core modules (not the full app, which needs
Firebase credentials).
"""

from __future__ import annotations

import asyncio
import importlib

import pytest

sd = pytest.importorskip("sse_starlette", reason="gateway datamodels require sse_starlette")

datamodels = importlib.import_module("serverRouter.core.datamodels")
models = importlib.import_module("serverRouter.core.models")
provider_mod = importlib.import_module("serverRouter.providers.videogen.provider")


def test_video_datamodels_exist():
    assert hasattr(datamodels, "VideoGenerationRequest")
    assert hasattr(datamodels, "VideoGenerationResponse")
    assert hasattr(datamodels, "VideoJobStatus")


def test_video_models_registry():
    assert set(models.VIDEO_MODELS) >= {"demo", "fal", "veo", "kling", "replicate"}
    for model_id, info in models.VIDEO_MODELS.items():
        assert info.name == model_id
        assert info.provider.value.startswith("video-")


def test_video_models_in_combined_registry():
    for model_id in models.VIDEO_MODELS:
        assert model_id in models.MODELS


def test_gateway_adapter_maps_all_video_models():
    for model_id in models.VIDEO_MODELS:
        provider = provider_mod.VideoAgentProvider(model_id)
        assert provider.agent_name in provider_mod._AGENT_FOR_MODEL.values()


def test_gateway_adapter_generates_demo_video(tmp_path):
    from serverRouter.core.datamodels import VideoGenerationRequest

    provider = provider_mod.VideoAgentProvider("demo")
    request = VideoGenerationRequest(
        prompt="gateway test", model="demo", duration_seconds=1, output_dir=str(tmp_path)
    )
    result = asyncio.run(provider.generate_video(request))
    assert result.provider == "demo"
    assert result.status.value == "completed"
    assert result.local_path and __import__("pathlib").Path(result.local_path).exists()


def test_gateway_adapter_unknown_model():
    from serverRouter.core.exceptions import ProviderError

    with pytest.raises(ProviderError):
        provider_mod.VideoAgentProvider("not-a-video-agent")
