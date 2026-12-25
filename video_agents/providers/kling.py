"""Kling AI video agent.

Docs: https://app.klingai.com (API docs in developer console)
Keys: KLING_API_KEY + KLING_SECRET_KEY (used to sign a JWT, stdlib only)

Text-to-video (kling-v1-6) and image-to-video.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import time

import httpx

from video_agents.models import VideoGenerationRequest, VideoGenerationResponse, VideoJobStatus
from video_agents.providers.base import BaseVideoProvider, VideoProviderError


def _make_jwt(api_key: str, secret: str, ttl: int = 1800) -> str:
    """Create a Kling JWT using only the standard library."""
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    now = int(time.time())
    payload_obj = f'{{"iss":"{api_key}","exp":{now + ttl},"nbf":{now}}}'
    payload = base64.urlsafe_b64encode(payload_obj.encode()).rstrip(b"=").decode()
    sig = hmac.new(secret.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    signature = base64.urlsafe_b64encode(sig).rstrip(b"=").decode()
    return f"{header}.{payload}.{signature}"


class KlingVideoProvider(BaseVideoProvider):
    name = "kling"
    default_model = "kling-v1-6"

    def __init__(self, api_key: str | None = None, secret_key: str | None = None):
        super().__init__(api_key=api_key, env_var="KLING_API_KEY")
        self.secret_key = secret_key or os.getenv("KLING_SECRET_KEY")

    async def generate(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        api_key = self.require_key()
        if not self.secret_key:
            raise VideoProviderError(
                "Missing KLING_SECRET_KEY (needed together with KLING_API_KEY)."
            )
        token = _make_jwt(api_key, self.secret_key)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        model = request.model or self.default_model

        if request.image_url:
            endpoint = "https://api.klingai.com/v1/videos/image2video"
            payload = {
                "model_name": model,
                "image": request.image_url,
                "prompt": request.prompt,
                "duration": str(min(max(request.duration_seconds, 5), 10)),
                "aspect_ratio": request.aspect_ratio.value,
            }
        else:
            endpoint = "https://api.klingai.com/v1/videos/text2video"
            payload = {
                "model_name": model,
                "prompt": request.prompt,
                "duration": str(min(max(request.duration_seconds, 5), 10)),
                "aspect_ratio": request.aspect_ratio.value,
            }
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            payload["seed"] = request.seed

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code not in (200, 201):
                raise VideoProviderError(f"Kling error {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            task_id = ((data.get("data") or {}).get("task_id")) or data.get("task_id", "")

            while True:
                await asyncio.sleep(8)
                s = await client.get(
                    f"https://api.klingai.com/v1/videos/text2video/{task_id}", headers=headers
                )
                job = s.json()
                inner = job.get("data") or job
                status = (inner.get("task_status") or "").lower()
                if status == "succeed":
                    data = job
                    break
                if status in ("failed", "error"):
                    raise VideoProviderError(f"Kling job failed: {job}")

        inner = data.get("data") or data
        videos = inner.get("task_result", {}).get("videos") or []
        video_url = videos[0].get("url", "") if videos else ""
        if not video_url:
            raise VideoProviderError(f"Kling returned no video: {str(data)[:500]}")
        dest = self.output_path(request, ext="mp4")
        self.download(video_url, dest)
        return VideoGenerationResponse(
            video_url=video_url, local_path=str(dest),
            model=model, agent=self.name, status=VideoJobStatus.COMPLETED,
            job_id=task_id, duration_seconds=request.duration_seconds,
            format="mp4", prompt=request.prompt,
        )
