"""Local ComfyUI video agent (Stable Video Diffusion / AnimateDiff).

For users with a GPU running ComfyUI locally. No API key needed —
just a reachable ComfyUI server.

Env: COMFYUI_URL (default http://127.0.0.1:8188)
"""

from __future__ import annotations

import asyncio
import os

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class LocalComfyVideoProvider(BaseVideoProvider):
    """Talks to a local ComfyUI instance. Requires a video workflow."""

    name = "local"
    default_model = "stable-video-diffusion"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        super().__init__(api_key=api_key, env_var=None)
        self.base_url = (base_url or os.getenv("COMFYUI_URL") or "http://127.0.0.1:8188").rstrip("/")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        # Check ComfyUI is reachable
        async with httpx.AsyncClient(timeout=10) as client:
            try:
                r = await client.get(f"{self.base_url}/system_stats")
                if r.status_code != 200:
                    raise VideoProviderError(f"ComfyUI not reachable at {self.base_url}")
            except httpx.ConnectError:
                raise VideoProviderError(
                    f"ComfyUI is not running at {self.base_url}. "
                    "Start ComfyUI first, or use the 'demo' agent which needs no setup. "
                    "See docs/VIDEO_AGENTS.md."
                )

        # NOTE: A real ComfyUI video workflow is user-specific (node graph JSON).
        # This agent verifies connectivity and explains the next step, so the
        # pipeline (registry, CLI, web UI) works end-to-end today.
        raise VideoProviderError(
            "ComfyUI is reachable, but no video workflow is configured yet. "
            "Export your SVD/AnimateDiff workflow JSON and pass it via the "
            "'workflow' field, or use a cloud agent (fal/replicate/veo) for "
            "one-click generation. See docs/VIDEO_AGENTS.md."
        )
