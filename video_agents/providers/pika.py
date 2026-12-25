"""Pika video agent.

Docs: https://docs.pika.art
Key: PIKA_API_KEY (https://pika.art — API access via dashboard)
"""

from __future__ import annotations

import asyncio

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class PikaVideoProvider(BaseVideoProvider):
    name = "pika"
    default_model = "pika-2.2"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="PIKA_API_KEY")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        key = self.require_key()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload: dict = {
            "prompt": request.prompt,
            "model": request.model or self.default_model,
            "aspect_ratio": request.aspect_ratio.value,
            "duration": request.duration_seconds,
        }
        if request.image_url:
            payload["image"] = request.image_url
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            payload["seed"] = request.seed

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post("https://api.pika.art/v1/generate", headers=headers, json=payload)
            if resp.status_code not in (200, 201, 202):
                raise VideoProviderError(f"Pika error {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            job_id = data.get("id") or data.get("job_id", "")

            # Poll
            while True:
                await asyncio.sleep(6)
                s = await client.get(f"https://api.pika.art/v1/jobs/{job_id}", headers=headers)
                job = s.json()
                status = (job.get("status") or "").lower()
                if status in ("completed", "succeeded", "done"):
                    data = job
                    break
                if status in ("failed", "error", "canceled"):
                    raise VideoProviderError(f"Pika job failed: {job}")

        video_url = (
            data.get("video_url")
            or data.get("url")
            or ((data.get("result") or {}).get("video_url"))
            or ""
        )
        if not video_url:
            raise VideoProviderError(f"Pika returned no video URL: {str(data)[:500]}")
        dest = self.output_path(request, ext="mp4")
        self.download(video_url, dest)
        return VideoGenerationResponse(
            video_url=video_url, local_path=str(dest),
            model=request.model or self.default_model, agent=self.name,
            status=VideoJobStatus.COMPLETED, job_id=job_id,
            duration_seconds=request.duration_seconds, format="mp4",
            prompt=request.prompt,
        )
