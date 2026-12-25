"""AI video generation agents for OmniRouter.

Quick start (no API key needed):

    from video_agents import VideoClient
    result = VideoClient().generate("cinematic drone shot over Basra", agent="demo")
    print(result.local_path)

CLI:
    python -m video_agents.cli list
    python -m video_agents.cli generate "a cat surfing" --agent demo
    python -m video_agents.cli serve --port 8000   # web UI

See docs/VIDEO_AGENTS.md for the full guide (Arabic + English).
"""

from video_agents.client import VideoClient
from video_agents.models import (
    AgentInfo,
    VideoAspectRatio,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoJobStatus,
)
from video_agents.providers.base import VideoProviderError
from video_agents.registry import get_provider, list_agents

__all__ = [
    "VideoClient",
    "VideoGenerationRequest",
    "VideoGenerationResponse",
    "VideoAspectRatio",
    "VideoJobStatus",
    "AgentInfo",
    "VideoProviderError",
    "list_agents",
    "get_provider",
]

__version__ = "1.0.0"
