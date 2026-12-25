"""Unified video generation client.

One call works for every agent:

    from video_agents import VideoClient
    client = VideoClient()
    result = client.generate("a drone shot over Basra at sunset", agent="demo")
    print(result.local_path)
"""

from __future__ import annotations

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse
from video_agents.registry import get_provider


class VideoClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    async def generate_async(
        self,
        prompt: str,
        agent: str = "demo",
        model: str | None = None,
        duration_seconds: int = 5,
        aspect_ratio: str = "16:9",
        negative_prompt: str | None = None,
        seed: int | None = None,
        image_url: str | None = None,
        output_dir: str = "outputs",
        filename: str | None = None,
    ) -> VideoGenerationResponse:
        provider = get_provider(agent, api_key=self.api_key)
        request = VideoGenerationRequest(
            prompt=prompt,
            agent=agent,
            model=model,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
            negative_prompt=negative_prompt,
            seed=seed,
            image_url=image_url,
            output_dir=output_dir,
            filename=filename,
        )
        return await provider.generate(request)

    def generate(self, prompt: str, **kwargs) -> VideoGenerationResponse:
        """Synchronous convenience wrapper."""
        import asyncio

        return asyncio.run(self.generate_async(prompt, **kwargs))
