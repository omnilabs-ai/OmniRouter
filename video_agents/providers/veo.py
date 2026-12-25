"""Google Veo video agent (via Gemini API).

Docs: https://ai.google.dev/gemini-api/docs/video-generation
Key: GEMINI_API_KEY or GOOGLE_API_KEY (https://aistudio.google.com/apikey)

Model: veo-3.0-generate-001 (override with ``model``).
"""

from __future__ import annotations

import asyncio

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


class VeoVideoProvider(BaseVideoProvider):
    name = "veo"
    default_model = "veo-3.0-generate-001"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var="GEMINI_API_KEY")
        if not self.api_key:
            import os
            self.api_key = os.getenv("GOOGLE_API_KEY")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        key = self.require_key()
        model = request.model or self.default_model
        duration = min(max(request.duration_seconds, 4), 8)
        payload = {
            "instances": [{"prompt": request.prompt}],
            "parameters": {
                "aspectRatio": request.aspect_ratio.value,
                "sampleCount": 1,
                "durationSeconds": duration,
            },
        }
        if request.negative_prompt:
            payload["parameters"]["negativePrompt"] = request.negative_prompt
        if request.seed is not None:
            payload["parameters"]["seed"] = request.seed

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:predictLongRunning",
                params={"key": key}, json=payload,
            )
            if resp.status_code not in (200, 201):
                raise VideoProviderError(f"Veo error {resp.status_code}: {resp.text[:500]}")
            op = resp.json()
            op_name = op.get("name", "")

            # Poll operation
            while not op.get("done"):
                await asyncio.sleep(10)
                r = await client.get(
                    f"https://generativelanguage.googleapis.com/v1beta/{op_name}",
                    params={"key": key},
                )
                op = r.json()
                if op.get("error"):
                    raise VideoProviderError(f"Veo operation failed: {op['error']}")

        generations = (
            op.get("response", {}).get("generateVideoResponse", {}).get("generatedSamples") or []
        )
        if not generations:
            raise VideoProviderError(f"Veo returned no video: {str(op)[:500]}")
        file_uri = generations[0].get("video", {}).get("uri", "")
        if not file_uri:
            raise VideoProviderError(f"Veo returned no file URI: {str(op)[:500]}")

        # Download the video file (needs the API key header)
        dest = self.output_path(request, ext="mp4")
        async with httpx.AsyncClient(timeout=300) as client:
            dl = await client.get(file_uri, headers={"x-goog-api-key": key})
            if dl.status_code != 200:
                raise VideoProviderError(f"Veo download error {dl.status_code}: {dl.text[:300]}")
            dest.write_bytes(dl.content)

        return VideoGenerationResponse(
            video_url=file_uri, local_path=str(dest),
            model=model, agent=self.name, status=VideoJobStatus.COMPLETED,
            job_id=op_name, duration_seconds=duration, format="mp4",
            prompt=request.prompt,
        )
