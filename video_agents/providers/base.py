"""Base class for video generation providers (agents).

Every agent implements ``generate()``. The base class provides shared
helpers: API-key loading, HTTP download, filename generation, and a
sync wrapper so the CLI works without an event loop.
"""

from __future__ import annotations

import asyncio
import os
import time
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse


class VideoProviderError(Exception):
    """Raised when a video provider fails."""


class BaseVideoProvider(ABC):
    """Abstract base class for video generation agents."""

    name: str = "base"
    default_model: str = ""

    def __init__(self, api_key: str | None = None, env_var: str | None = None):
        self.api_key = api_key or (os.getenv(env_var) if env_var else None)
        self.env_var = env_var

    def require_key(self) -> str:
        if not self.api_key:
            raise VideoProviderError(
                f"Missing API key for agent '{self.name}'. "
                f"Set the {self.env_var} environment variable "
                f"(see docs/VIDEO_AGENTS.md)."
            )
        return self.api_key

    @abstractmethod
    async def generate(
        self, request: VideoGenerationRequest
    ) -> VideoGenerationResponse:
        """Generate a video. Implementations submit a job, poll it, download the result."""
        raise NotImplementedError

    def generate_sync(
        self, request: VideoGenerationRequest
    ) -> VideoGenerationResponse:
        """Synchronous wrapper around :meth:`generate`."""
        return asyncio.run(self.generate(request))

    # -- shared helpers -----------------------------------------------------

    def output_path(self, request: VideoGenerationRequest, ext: str = "mp4") -> Path:
        # ``getattr`` keeps this working with both the standalone
        # video_agents request model and the gateway's VideoGenerationRequest.
        out_dir = Path(getattr(request, "output_dir", "outputs") or "outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = getattr(request, "filename", None)
        if filename:
            name = filename
            if not name.endswith(f".{ext}"):
                name = f"{name}.{ext}"
        else:
            stamp = int(time.time())
            name = f"{self.name}_{stamp}.{ext}"
        return out_dir / name

    @staticmethod
    def download(url: str, dest: Path) -> Path:
        """Download a file from a URL to ``dest`` using only the stdlib."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "video-agents/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
            while chunk := resp.read(1024 * 256):
                f.write(chunk)
        return dest

    @staticmethod
    async def poll_until_done(
        check,
        timeout: int = 600,
        interval: int = 5,
    ) -> str:
        """Poll ``check()`` (sync callable returning a status string) until done."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = await asyncio.to_thread(check)
            if status in ("completed", "succeeded", "success", "done"):
                return status
            if status in ("failed", "error", "canceled", "cancelled"):
                raise VideoProviderError(f"Video job {status}")
            await asyncio.sleep(interval)
        raise VideoProviderError(f"Video job timed out after {timeout}s")
