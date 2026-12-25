"""Fal.ai video agent — one key for Kling, Veo, Runway, Pika, Wan, and more.

Docs: https://docs.fal.ai
Key: FAL_KEY (https://fal.ai/dashboard/keys)

Default model: fal-ai/kling/v2.1/master/text-to-video
Other popular models (set ``model`` to override):
  - fal-ai/veo3 (Google Veo 3)
  - fal-ai/runway/gen4/turbo/image-to-video
  - fal-ai/pika/v2.1/text-to-video
  - fal-ai/wan/v2.2-a14b/text-to-video
"""

from __future__ import annotations

import asyncio

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class FalVideoProvider(BaseVideoProvider):
    name = "fal"
    default_model = "fal-ai/kling/v2.1/master/text-to-video"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="FAL_KEY")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        key = self.require_key()
        model = request.model or self.default_model
        headers = {"Authorization": f"Key {key}", "Content-Type": "application/json"}
        payload: dict = {
            "prompt": request.prompt,
            "duration": str(request.duration_seconds),
            "aspect_ratio": request.aspect_ratio.value,
        }
        if request.image_url:
            payload["image_url"] = request.image_url
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            payload["seed"] = request.seed

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(f"https://queue.fal.run/{model}", headers=headers, json=payload)
            if resp.status_code not in (200, 201, 202):
                raise VideoProviderError(f"Fal error {resp.status_code}: {resp.text[:500]}")
            queued = resp.json()
            status_url = queued.get("status_url")
            response_url = queued.get("response_url")
            job_id = queued.get("request_id", "")

            # Poll status
            while True:
                await asyncio.sleep(5)
                s = await client.get(status_url, headers=headers)
                status = s.json().get("status", "")
                if status == "COMPLETED":
                    break
                if status in ("FAILED", "ERROR"):
                    raise VideoProviderError(f"Fal job failed: {s.text[:500]}")

            r = await client.get(response_url, headers=headers)
            if r.status_code != 200:
                raise VideoProviderError(f"Fal result error {r.status_code}: {r.text[:500]}")
            data = r.json()

        video = data.get("video") or {}
        video_url = video.get("url") if isinstance(video, dict) else None
        if not video_url:
            # Some models return a direct URL or a list
            video_url = data.get("url") or (data.get("videos") or [{}])[0].get("url")
        if not video_url:
            raise VideoProviderError(f"Fal returned no video URL: {str(data)[:500]}")
        dest = self.output_path(request, ext="mp4")
        self.download(video_url, dest)
        return VideoGenerationResponse(
            video_url=video_url, local_path=str(dest),
            model=model, agent=self.name, status=VideoJobStatus.COMPLETED,
            job_id=job_id, duration_seconds=request.duration_seconds,
            format="mp4", prompt=request.prompt,
        )
