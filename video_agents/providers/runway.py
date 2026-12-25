"""Runway ML video agent.

Docs: https://docs.runwayml.com
Key: RUNWAYML_API_SECRET (https://dev.runwayml.com)

Text-to-video (Gen-4) and image-to-video. Image-to-video needs
``image_url``; text-to-video does not.
"""

from __future__ import annotations

import asyncio

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class RunwayVideoProvider(BaseVideoProvider):
    name = "runway"
    default_model = "gen4_turbo"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="RUNWAYML_API_SECRET")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        key = self.require_key()
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Runway-Version": "2024-11-06",
        }
        ratio_map = {"16:9": "1280:720", "9:16": "720:1280", "1:1": "960:960", "4:3": "1024:768"}
        ratio = ratio_map.get(request.aspect_ratio.value, "1280:720")
        duration = min(max(request.duration_seconds, 5), 10)

        if request.image_url:
            endpoint = "https://api.runwayml.com/v1/image_to_video"
            payload = {
                "model": request.model or self.default_model,
                "promptImage": request.image_url,
                "promptText": request.prompt,
                "ratio": ratio,
                "duration": duration,
            }
        else:
            endpoint = "https://api.runwayml.com/v1/text_to_video"
            payload = {
                "model": request.model or self.default_model,
                "promptText": request.prompt,
                "ratio": ratio,
                "duration": duration,
            }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code not in (200, 201, 202):
                raise VideoProviderError(f"Runway error {resp.status_code}: {resp.text[:500]}")
            task_id = resp.json().get("id", "")

            # Poll task
            while True:
                await asyncio.sleep(8)
                t = await client.get(f"https://api.runwayml.com/v1/tasks/{task_id}", headers=headers)
                data = t.json()
                status = data.get("status", "")
                if status == "SUCCEEDED":
                    break
                if status in ("FAILED", "CANCELED"):
                    raise VideoProviderError(f"Runway task failed: {data}")

        output = data.get("output") or []
        video_url = output[0] if output else ""
        if not video_url:
            raise VideoProviderError(f"Runway returned no video: {str(data)[:500]}")
        dest = self.output_path(request, ext="mp4")
        self.download(video_url, dest)
        return VideoGenerationResponse(
            video_url=video_url, local_path=str(dest),
            model=request.model or self.default_model, agent=self.name,
            status=VideoJobStatus.COMPLETED, job_id=task_id,
            duration_seconds=duration, format="mp4", prompt=request.prompt,
        )
