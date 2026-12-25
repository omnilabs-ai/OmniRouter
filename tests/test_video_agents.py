"""Tests for the AI video generation agents.

Run:  python -m pytest tests/test_video_agents.py -q
The demo agent needs no API key and no network, so these tests run anywhere.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from video_agents import VideoClient
from video_agents.models import VideoAspectRatio, VideoGenerationRequest
from video_agents.providers.base import VideoProviderError
from video_agents.registry import AGENTS, AGENT_INFO, get_provider, list_agents
from video_agents.providers.demo import DemoVideoProvider, _size_for


def test_registry_lists_all_agents():
    names = {a.name for a in list_agents()}
    assert {"demo", "fal", "veo", "kling", "replicate", "runway", "pika", "sora", "local"} <= names


def test_registry_and_info_are_consistent():
    assert set(AGENTS) == set(AGENT_INFO)
    for name, cls in AGENTS.items():
        assert cls.name == name


def test_demo_needs_no_key():
    provider = get_provider("demo")
    assert provider.api_key is None
    assert AGENT_INFO["demo"].needs_key is False


def test_cloud_agent_requires_key():
    # Make sure no stray env key makes this test pass/fail unexpectedly.
    old = os.environ.pop("FAL_KEY", None)
    try:
        with pytest.raises(VideoProviderError):
            get_provider("fal").require_key()
    finally:
        if old is not None:
            os.environ["FAL_KEY"] = old


def test_unknown_agent_raises():
    with pytest.raises(VideoProviderError):
        get_provider("does-not-exist")


def test_aspect_ratio_sizes():
    assert _size_for(VideoAspectRatio.LANDSCAPE) == (640, 360)
    assert _size_for(VideoAspectRatio.PORTRAIT) == (360, 640)
    assert _size_for(VideoAspectRatio.SQUARE) == (480, 480)


def test_demo_generates_playable_gif(tmp_path):
    provider = DemoVideoProvider()
    request = VideoGenerationRequest(
        prompt="a bouncing ball",
        agent="demo",
        duration_seconds=2,
        aspect_ratio=VideoAspectRatio.LANDSCAPE,
        output_dir=str(tmp_path),
    )
    result = asyncio.run(provider.generate(request))
    assert result.status.value == "completed"
    path = Path(result.local_path)
    assert path.exists() and path.stat().st_size > 0

    from PIL import Image

    with Image.open(path) as im:
        assert im.format in ("GIF", "MP4", "PNG")
        assert im.size == (640, 360)
        assert getattr(im, "n_frames", 1) >= 2


def test_client_generate_sync(tmp_path):
    client = VideoClient()
    result = client.generate(
        "a cat surfing", agent="demo", duration_seconds=1, output_dir=str(tmp_path)
    )
    assert result.agent == "demo"
    assert Path(result.local_path).exists()


def test_demo_long_duration_is_preserved(tmp_path):
    provider = DemoVideoProvider()
    request = VideoGenerationRequest(
        prompt="x", agent="demo", duration_seconds=20, output_dir=str(tmp_path)
    )
    result = asyncio.run(provider.generate(request))
    # Frame count is bounded, so the frame rate drops to keep wall-clock time.
    assert 18 <= result.duration_seconds <= 20


def test_filename_respected(tmp_path):
    provider = DemoVideoProvider()
    request = VideoGenerationRequest(
        prompt="x",
        agent="demo",
        duration_seconds=1,
        output_dir=str(tmp_path),
        filename="my_video",
    )
    result = asyncio.run(provider.generate(request))
    assert Path(result.local_path).name == "my_video.gif"
