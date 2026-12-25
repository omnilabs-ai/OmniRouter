from typing import List, Optional, Dict, Literal, Union, Any, AsyncGenerator
from pydantic import BaseModel, Field
from enum import Enum
from collections.abc import Mapping
from sse_starlette.sse import EventSourceResponse

# Type alias for streaming responses
ChatCompletionGenerator = EventSourceResponse
ChatReasoningGenerator = EventSourceResponse

class ModelProvider(str, Enum):
    """Supported model providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"
    TOGETHER = "together"
    STABLEDIFFUSION = "stablediffusion"
    # Video generation agents (see video_agents/ and docs/VIDEO_AGENTS.md)
    VIDEO_DEMO = "video-demo"
    VIDEO_FAL = "video-fal"
    VIDEO_REPLICATE = "video-replicate"
    VIDEO_RUNWAY = "video-runway"
    VIDEO_PIKA = "video-pika"
    VIDEO_KLING = "video-kling"
    VIDEO_VEO = "video-veo"
    VIDEO_SORA = "video-sora"
    VIDEO_LOCAL = "video-local"

## Chat Completion Models
class ChatMessage(BaseModel):
    """Represents a single message in a chat conversation"""
    role: str = Field(..., description="Role of the message sender (e.g. 'user', 'assistant', 'system')")
    content: str = Field(..., description="Content of the message")

class ChatCompletionRequest(BaseModel):
    """Input parameters for a chat completion request"""
    model: str = Field(..., description="Name of the model to use")
    messages: List[ChatMessage] = Field(..., description="List of messages in the conversation")
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, description="Sampling temperature (0-2)")
    max_tokens: Optional[int] = Field(default=None, ge=1, description="Maximum number of tokens to generate")
    stream: bool = Field(default=False, description="Whether to stream the response")

class ChatCompletionResponse(BaseModel):
    """Response from a chat completion request"""
    model: str = Field(..., description="Name of the model used")
    content: str = Field(..., description="Generated content")
    provider: str = Field(..., description="Provider that generated the response")
    usage: Dict[str, int] = Field(
        default_factory=lambda: {"total_tokens": 0},
        description="Token usage statistics"
    )

## Reasoning Models
class ReasoningEffort(str, Enum):
    """Level of reasoning effort for reasoning models"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class ReasoningTokenUsage(BaseModel):
    """Detailed token usage for reasoning models"""
    input_tokens: int = Field(default=0, description="Number of input tokens used")
    output_tokens: int = Field(default=0, description="Number of visible output tokens used")
    reasoning_tokens: int = Field(default=0, description="Number of reasoning tokens used")
    total_tokens: int = Field(default=0, description="Total number of tokens used")

class ChatReasoningRequest(BaseModel):
    """Input parameters for a reasoning chat completion request"""
    model: str = Field(..., description="Name of the model to use")
    messages: List[ChatMessage] = Field(..., description="List of messages in the conversation")
    reasoning_effort: ReasoningEffort = Field(default=ReasoningEffort.MEDIUM, description="Level of reasoning effort (low, medium, high)")
    max_tokens: Optional[int] = Field(default=None, ge=1, description="Maximum number of tokens to generate")
    stream: bool = Field(default=False, description="Whether to stream the response")
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, description="Sampling temperature (0-2)")

class ChatReasoningResponse(BaseModel):
    """Response from a reasoning chat completion request"""
    model: str = Field(..., description="Name of the model used")
    content: str = Field(..., description="Generated content")
    provider: str = Field(..., description="Provider that generated the response")
    usage: ReasoningTokenUsage = Field(
        default_factory=lambda: ReasoningTokenUsage(),
        description="Detailed token usage statistics including reasoning tokens"
    )

## Image Generation Models
class ImageSize(str, Enum):
    """Supported image sizes"""
    SMALL = "256x256"
    MEDIUM = "512x512"
    LARGE = "1024x1024"

class ImageGenerationRequest(BaseModel):
    """Input parameters for an image generation request"""
    prompt: str = Field(..., description="Text description of the desired image")
    model: str = Field(default="dall-e-3", description="Name of the model to use")
    size: ImageSize = Field(default=ImageSize.LARGE, description="Size of the generated image")
    quality: Literal["standard", "hd"] = Field(default="standard", description="Quality of the generated image")
    n: int = Field(default=1, ge=1, le=10, description="Number of images to generate")

class ImageGenerationResponse(BaseModel):
    """Response from an image generation request"""
    urls: List[str] = Field(..., description="URLs of the generated images")
    model: str = Field(..., description="Name of the model used")
    provider: str = Field(..., description="Provider that generated the images")

## Video Generation Models
class VideoAspectRatio(str, Enum):
    """Supported video aspect ratios"""
    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"
    SQUARE = "1:1"
    CLASSIC = "4:3"

class VideoJobStatus(str, Enum):
    """Status of a video generation job"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class VideoGenerationRequest(BaseModel):
    """Input parameters for a video generation request"""
    prompt: str = Field(..., description="Text description of the desired video")
    model: str = Field(default="demo", description="Video agent/model to use (see /v1/models/video)")
    duration_seconds: int = Field(default=5, ge=1, le=30, description="Duration in seconds")
    aspect_ratio: VideoAspectRatio = Field(default=VideoAspectRatio.LANDSCAPE, description="Output aspect ratio")
    negative_prompt: Optional[str] = Field(default=None, description="What to avoid in the video")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    image_url: Optional[str] = Field(default=None, description="Input image URL for image-to-video")
    output_dir: str = Field(default="outputs", description="Directory to save the video")

class VideoGenerationResponse(BaseModel):
    """Response from a video generation request"""
    video_url: str = Field(..., description="URL of the generated video (or local path for demo)")
    local_path: Optional[str] = Field(default=None, description="Local path where the video was saved")
    model: str = Field(..., description="Video model/agent used")
    provider: str = Field(..., description="Agent that generated the video")
    status: VideoJobStatus = Field(default=VideoJobStatus.COMPLETED, description="Job status")
    job_id: Optional[str] = Field(default=None, description="Provider job ID, if any")
    duration_seconds: Optional[int] = Field(default=None, description="Video duration")
    format: str = Field(default="mp4", description="File format (mp4, gif, ...)")
    error: Optional[str] = Field(default=None, description="Error message if failed")


class BenchmarkScores(BaseModel, Mapping):
    MMLU: Optional[float] = Field(None, ge=0.0, le=1.0)
    GPQA: Optional[float] = Field(None, ge=0.0, le=1.0)
    HumanEval: Optional[float] = Field(None, ge=0.0, le=1.0)
    MATH: Optional[float] = Field(None, ge=0.0, le=1.0)
    BFCL: Optional[float] = Field(None, ge=0.0, le=1.0)
    MGSM: Optional[float] = Field(None, ge=0.0, le=1.0)

    class Config:
        validate_assignment = True

    def __getitem__(self, key: str) -> Optional[float]:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Optional[float]) -> None:
        setattr(self, key, value)

    def __iter__(self):
        return iter(self.__fields__)

    def __len__(self) -> int:
        return len(self.__fields__)

    def update(self, other: Dict[str, Optional[float]]) -> None:
        for key, value in other.items():
            self[key] = value

class ModelInfo(BaseModel):
    """Information about a model"""
    name: str = Field(..., description="Full name/version of the model")
    provider: ModelProvider = Field(..., description="Provider of the model")
    description: str = Field(..., description="Description of the model")
    max_tokens: Optional[int] = Field(None, description="Maximum context length")
    benchmarks: Optional[BenchmarkScores] = Field(
        default=None,
        description="Model benchmark scores"
    )
    tokenCost: Optional[float] = Field(
        default=None,
        description="Cost per 1000 tokens in USD"
    )
    latency: Optional[float] = Field(
        default=None,
        description="Average latency in seconds per request"
    )
    # Extended thinking parameters for Claude models
    extended_thinking: Optional[bool] = Field(
        default=False,
        description="Whether this model supports extended thinking mode"
    )
    thinking_threshold: Optional[float] = Field(
        default=0.5,
        description="Threshold to control when the model uses extended thinking"
    )
    thinking_budget: Optional[int] = Field(
        default=20000,
        description="Token budget for extended thinking process"
    )

class SmartRouterRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., description="List of chat messages")
    max_latency: str = Field(..., description="Maximum latency preference (LIGHTNING, FAST, BALANCED, PERFORMANCE)")
    max_cost: str = Field(..., description="Maximum cost preference (CHEAP, BALANCED, PREMIUM, PERFORMANCE)")
    model_list: list = Field(..., description="List of models to consider (optional)")