"""OpenAI Sora video agent.

Sora API access is currently limited / invite-only. This agent is
implemented so it works the moment access is enabled, and otherwise
fails with a clear, actionable message (and suggests the demo agent).

Key: OPENAI_API_KEY
"""

from __future__ import annotations

import asyncio

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class SoraVideoProvider(BaseVideoProvider):
    name = "sora"
    default_model = "sora-2"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="OPENAI_API_KEY")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        key = self.require_key()
        model = request.model or self.default_model
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "prompt": request.prompt,
            "seconds": str(min(max(request.duration_seconds, 4), 20)),
            "size": {"16:9": "1280x720", "9:16": "720x1280", "1:1": "960x960"}.get(
                request.aspect_ratio.value, "1280x720"
            ),
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/videos", headers=headers, json=payload
            )
            if resp.status_code == 404:
                raise VideoProviderError(
                    "Sora API is not available for this key (limited access). "
                    "Try the 'demo' agent now, or use fal/veo/kling/replicate "
                    "which are available today. See docs/VIDEO_AGENTS.md."
                )
            if resp.status_code not in (200, 201, 202):
                raise VideoProviderError(f"Sora error {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            job_id = data.get("id", "")

            while True:
                await asyncio.sleep(10)
                s = await client.get(f"https://api.openai.com/v1/videos/{job_id}", headers=headers)
                job = s.json()
                status = (job.get("status") or "").lower()
                if status in ("completed", "succeeded"):
                    break
                if status in ("failed", "error", "canceled"):
                    raise VideoProviderError(f"Sora job failed: {job}")

            # Download content
            dest = self.output_path(request, ext="mp4")
            dl = await client.get(
                f"https://api.openai.com/v1/videos/{job_id}/content",
                headers={"Authorization": f"Bearer {key}"},
            )
            if dl.status_code != 200:
                raise VideoProviderError(f"Sora download error {dl.status_code}: {dl.text[:300]}")
            dest.write_bytes(dl.content)

        return VideoGenerationResponse(
            video_url=f"https://api.openai.com/v1/videos/{job_id}/content",
            local_path=str(dest), model=model, agent=self.name,
            status=VideoJobStatus.COMPLETED, job_id=job_id,
            duration_seconds=request.duration_seconds, format="mp4",
            prompt=request.prompt,
        )
