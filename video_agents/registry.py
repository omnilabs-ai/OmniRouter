"""Agent registry — the single place that knows every video agent.

Add a new agent here and it automatically appears in the CLI, the web
UI, and the OmniRouter gateway.
"""

from __future__ import annotations

from video_agents.models import AgentInfo
from video_agents.providers import (
    DemoVideoProvider,
    FalVideoProvider,
    KlingVideoProvider,
    LocalComfyVideoProvider,
    PikaVideoProvider,
    ReplicateVideoProvider,
    RunwayVideoProvider,
    SoraVideoProvider,
    VeoVideoProvider,
)
from video_agents.providers.base import BaseVideoProvider, VideoProviderError

AGENTS: dict[str, type[BaseVideoProvider]] = {
    "demo": DemoVideoProvider,
    "replicate": ReplicateVideoProvider,
    "fal": FalVideoProvider,
    "runway": RunwayVideoProvider,
    "pika": PikaVideoProvider,
    "kling": KlingVideoProvider,
    "veo": VeoVideoProvider,
    "sora": SoraVideoProvider,
    "local": LocalComfyVideoProvider,
}

AGENT_INFO: dict[str, AgentInfo] = {
    "demo": AgentInfo(
        name="demo",
        description="Offline demo — animated video from your prompt, no key needed",
        default_model="demo-animated-v1",
        models=["demo-animated-v1"],
        needs_key=False,
        free_tier="Free forever (runs locally)",
    ),
    "replicate": AgentInfo(
        name="replicate",
        description="Replicate — hundreds of video models (SVD, AnimateDiff, ...)",
        default_model="stability-ai/stable-video-diffusion",
        models=["stability-ai/stable-video-diffusion", "lucataco/animate-diff", "minimax/video-01"],
        env_var="REPLICATE_API_TOKEN",
        free_tier="Pay-per-second; small free credit on signup",
    ),
    "fal": AgentInfo(
        name="fal",
        description="Fal.ai — one key for Kling, Veo 3, Runway, Pika, Wan",
        default_model="fal-ai/kling/v2.1/master/text-to-video",
        models=[
            "fal-ai/kling/v2.1/master/text-to-video",
            "fal-ai/veo3",
            "fal-ai/runway/gen4/turbo/image-to-video",
            "fal-ai/pika/v2.1/text-to-video",
            "fal-ai/wan/v2.2-a14b/text-to-video",
        ],
        env_var="FAL_KEY",
        free_tier="Free credits on signup; pay-per-video after",
    ),
    "runway": AgentInfo(
        name="runway",
        description="Runway Gen-4 — cinematic text/image-to-video",
        default_model="gen4_turbo",
        models=["gen4_turbo", "gen4"],
        env_var="RUNWAYML_API_SECRET",
        free_tier="Free trial credits; then subscription",
    ),
    "pika": AgentInfo(
        name="pika",
        description="Pika — fast, fun text-to-video with effects",
        default_model="pika-2.2",
        models=["pika-2.2", "pika-2.1"],
        env_var="PIKA_API_KEY",
        free_tier="Free tier with daily credits",
    ),
    "kling": AgentInfo(
        name="kling",
        description="Kling AI — high-quality text/image-to-video",
        default_model="kling-v1-6",
        models=["kling-v1-6", "kling-v2-master"],
        env_var="KLING_API_KEY (+ KLING_SECRET_KEY)",
        free_tier="Free daily credits; then pay-per-video",
    ),
    "veo": AgentInfo(
        name="veo",
        description="Google Veo 3 — best quality + audio, via Gemini API",
        default_model="veo-3.0-generate-001",
        models=["veo-3.0-generate-001", "veo-2.0-generate-001"],
        env_var="GEMINI_API_KEY",
        free_tier="Free tier in Google AI Studio (limited)",
    ),
    "sora": AgentInfo(
        name="sora",
        description="OpenAI Sora — limited/invite-only access",
        default_model="sora-2",
        models=["sora-2"],
        env_var="OPENAI_API_KEY",
        free_tier="Invite-only",
    ),
    "local": AgentInfo(
        name="local",
        description="Local ComfyUI (SVD/AnimateDiff) — needs GPU + ComfyUI running",
        default_model="stable-video-diffusion",
        models=["stable-video-diffusion"],
        needs_key=False,
        free_tier="Free (your GPU)",
    ),
}


def list_agents() -> list[AgentInfo]:
    return list(AGENT_INFO.values())


def get_provider(name: str, api_key: str | None = None) -> BaseVideoProvider:
    cls = AGENTS.get(name)
    if cls is None:
        known = ", ".join(sorted(AGENTS))
        raise VideoProviderError(f"Unknown video agent '{name}'. Known agents: {known}")
    return cls(api_key=api_key)
