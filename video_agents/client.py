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


    async def batch_async(
        self,
        prompt: str,
        agents: list[str] | None = None,
        free_only: bool = False,
        model: str | None = None,
        duration_seconds: int = 5,
        aspect_ratio: str = "16:9",
        negative_prompt: str | None = None,
        seed: int | None = None,
        image_url: str | None = None,
        output_dir: str = "outputs",
    ) -> list[dict]:
        """Generate the same prompt with several agents — "كلهن معاً".

        Runs each agent in turn and never raises for a failed agent:
        every agent comes back as a dict with an ``ok`` flag, status,
        error message and (when successful) the file path.
        """
        from video_agents.registry import AGENT_INFO, list_agents

        if agents is None or len(agents) == 0:
            agents = [a.name for a in list_agents()]
        if free_only:
            agents = [a for a in agents if not AGENT_INFO.get(a) or not AGENT_INFO[a].needs_key]

        results: list[dict] = []
        for name in agents:
            try:
                r = await self.generate_async(
                    prompt,
                    agent=name,
                    model=model,
                    duration_seconds=duration_seconds,
                    aspect_ratio=aspect_ratio,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    image_url=image_url,
                    output_dir=output_dir,
                )
                results.append({
                    "agent": name,
                    "ok": True,
                    "status": r.status.value,
                    "model": r.model,
                    "format": r.format,
                    "local_path": r.local_path,
                    "video_url": r.video_url,
                    "error": None,
                })
            except Exception as e:  # noqa: BLE001 - collect, don't crash the batch
                results.append({
                    "agent": name,
                    "ok": False,
                    "status": "failed",
                    "model": None,
                    "format": None,
                    "local_path": None,
                    "video_url": None,
                    "error": str(e),
                })
        return results

    def batch(self, prompt: str, **kwargs) -> list[dict]:
        """Synchronous convenience wrapper around :meth:`batch_async`."""
        import asyncio

        return asyncio.run(self.batch_async(prompt, **kwargs))
