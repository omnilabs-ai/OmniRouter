"""Replicate video agent.

Docs: https://replicate.com/docs
Key: REPLICATE_API_TOKEN (https://replicate.com/account/api-tokens)

Supports text-to-video and image-to-video models on Replicate, e.g.:
  - stability-ai/stable-video-diffusion (image-to-video)
  - lucataco/animate-diff (image-to-video)
  - minimax/video-01 (text-to-video)
Set ``model`` in the request to override the default.
"""

from __future__ import annotations

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class ReplicateVideoProvider(BaseVideoProvider):
    name = "replicate"
    default_model = "stability-ai/stable-video-diffusion"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="REPLICATE_API_TOKEN")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        token = self.require_key()
        model = request.model or self.default_model
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Prefer": "wait",
        }
        payload: dict = {"input": {"prompt": request.prompt}}
        if request.image_url:
            payload["input"]["image"] = request.image_url
        if request.negative_prompt:
            payload["input"]["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            payload["input"]["seed"] = request.seed

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"https://api.replicate.com/v1/models/{model}/predictions",
                headers=headers, json=payload,
            )
            if resp.status_code not in (200, 201):
                raise VideoProviderError(f"Replicate error {resp.status_code}: {resp.text[:500]}")
            data = resp.json()

            # Poll until complete (Prefer: wait usually returns final, but be safe)
            job_id = data.get("id", "")
            urls = data.get("urls", {})
            status_url = urls.get("get")
            while data.get("status") not in ("succeeded", "failed", "canceled") and status_url:
                import asyncio
                await asyncio.sleep(5)
                r = await client.get(status_url, headers=headers)
                data = r.json()

        if data.get("status") != "succeeded":
            raise VideoProviderError(f"Replicate job failed: {data.get('error') or data}")
        output = data.get("output") or []
        video_url = output[0] if isinstance(output, list) and output else str(output)
        dest = self.output_path(request, ext="mp4")
        self.download(video_url, dest)
        return VideoGenerationResponse(
            video_url=video_url, local_path=str(dest),
            model=model, agent=self.name, status=VideoJobStatus.COMPLETED,
            job_id=job_id, duration_seconds=request.duration_seconds,
            format="mp4", prompt=request.prompt,
        )
