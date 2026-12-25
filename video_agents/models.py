"""Data models for AI video generation agents.

Shared by the standalone ``video_agents`` package and the OmniRouter v1
gateway (``serverRouter``). Kept dependency-light: only pydantic.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class VideoAspectRatio(str, Enum):
    """Supported output aspect ratios."""

    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"
    SQUARE = "1:1"
    CLASSIC = "4:3"


class VideoJobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoGenerationRequest(BaseModel):
    """Input parameters for a video generation request."""

    prompt: str = Field(..., description="Text description of the desired video")
    agent: str = Field(
        default="demo",
        description="Video agent / provider to use (demo, replicate, fal, runway, pika, kling, veo, sora, local)",
    )
    model: Optional[str] = Field(
        default=None, description="Model override (provider-specific). Defaults per agent."
    )
    duration_seconds: int = Field(
        default=5, ge=1, le=30, description="Video duration in seconds"
    )
    aspect_ratio: VideoAspectRatio = Field(
        default=VideoAspectRatio.LANDSCAPE, description="Output aspect ratio"
    )
    negative_prompt: Optional[str] = Field(
        default=None, description="What to avoid in the video"
    )
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    image_url: Optional[str] = Field(
        default=None,
        description="Input image URL for image-to-video models",
    )
    output_dir: str = Field(
        default="outputs", description="Directory where the video file is saved"
    )
    filename: Optional[str] = Field(
        default=None, description="Output filename (auto-generated if omitted)"
    )


class VideoGenerationResponse(BaseModel):
    """Result of a video generation request."""

    video_url: str = Field(..., description="URL of the generated video (or local path for demo)")
    local_path: Optional[str] = Field(
        default=None, description="Local path where the video was downloaded/saved"
    )
    model: str = Field(..., description="Model that generated the video")
    agent: str = Field(..., description="Agent/provider that generated the video")
    status: VideoJobStatus = Field(
        default=VideoJobStatus.COMPLETED, description="Job status"
    )
    job_id: Optional[str] = Field(default=None, description="Provider job ID, if any")
    duration_seconds: Optional[int] = Field(
        default=None, description="Actual duration of the generated video"
    )
    format: str = Field(default="mp4", description="File format (mp4, gif, webm, ...)")
    prompt: str = Field(default="", description="Prompt that was used")
    error: Optional[str] = Field(default=None, description="Error message if failed")


class AgentInfo(BaseModel):
    """Information about a video agent."""

    name: str
    description: str
    default_model: str
    models: List[str] = Field(default_factory=list)
    env_var: Optional[str] = Field(
        default=None, description="Environment variable holding the API key"
    )
    needs_key: bool = True
    free_tier: str = Field(default="", description="Free-tier / pricing note")
