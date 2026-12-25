"""Video agent provider for the OmniRouter gateway.

Wraps the standalone :mod:`video_agents` package (repo root) so the
existing OmniRouter v1 gateway exposes video generation through the
same ``VideoProvider`` interface as images and chat.

Each gateway "model" maps to a video agent name (demo, fal, veo, ...).
``VideoGenerationRequest.model`` is the agent; pass ``agent`` via
``model`` or the extra field ``video_agent`` if you need to target a
specific underlying model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from serverRouter.core.datamodels import (
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoJobStatus,
)
from serverRouter.core.exceptions import ProviderError
from serverRouter.core.interfaces import VideoProvider

# Make the repo-root video_agents package importable when the gateway is
# started from a different working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from video_agents.registry import AGENTS, get_provider
    from video_agents.providers.base import VideoProviderError
except ImportError as exc:  # pragma: no cover - dependency missing
    raise ProviderError(
        "video_agents package is not available. It ships with this repo at the root "
        "(video_agents/). Run from the repository root."
    ) from exc

# Map gateway model ids -> video agent names. Agent names are the primary
# keys; this lets us also accept the friendly ids used in docs.
_AGENT_FOR_MODEL = {
    "demo": "demo",
    "fal": "fal",
    "replicate": "replicate",
    "runway": "runway",
    "pika": "pika",
    "kling": "kling",
    "veo": "veo",
    "sora": "sora",
    "local": "local",
    # convenience aliases
    "video-demo": "demo",
    "video-fal": "fal",
    "video-replicate": "replicate",
    "video-runway": "runway",
    "video-pika": "pika",
    "video-kling": "kling",
    "video-veo": "veo",
    "video-sora": "sora",
    "video-local": "local",
}


class VideoAgentProvider(VideoProvider):
    """Routes video requests to the configured video agent."""

    def __init__(self, model_id: str = "demo", api_key: str | None = None):
        self.model_id = model_id
        agent_name = _AGENT_FOR_MODEL.get(model_id)
        if agent_name is None:
            raise ProviderError(
                f"Unknown video model '{model_id}'. Known: {', '.join(sorted(_AGENT_FOR_MODEL))}"
            )
        self.agent_name = agent_name
        # Provider classes read their key from the environment themselves;
        # an explicit key can be passed for tests.
        self.provider = get_provider(agent_name, api_key=api_key)

    async def generate_video(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        try:
            result = await self.provider.generate(request)
        except VideoProviderError as exc:
            raise ProviderError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - normalize provider failures
            raise ProviderError(f"Video generation failed: {exc}") from exc

        return VideoGenerationResponse(
            video_url=result.video_url,
            local_path=result.local_path,
            model=result.model,
            provider=result.agent,
            status=VideoJobStatus(result.status.value),
            job_id=result.job_id,
            duration_seconds=result.duration_seconds,
            format=result.format,
            error=result.error,
        )
