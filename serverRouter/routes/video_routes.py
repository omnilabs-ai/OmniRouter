"""Video generation routes: POST /v1/videos/generate.

Mirrors the image-generation route. The ``model`` field selects a video
agent (demo, fal, veo, ...) registered in VIDEO_MODELS.
"""

from fastapi import APIRouter, Depends
from serverRouter.routes.utils import get_model_and_provider, verify_api_key
from serverRouter.core.datamodels import VideoGenerationRequest, VideoGenerationResponse
from serverRouter.core.models import VIDEO_MODELS

router = APIRouter(prefix="/v1", tags=["videos"])


@router.post("/videos/generate")
async def create_video(
    request: VideoGenerationRequest,
    api_key: str = Depends(verify_api_key),
) -> VideoGenerationResponse:
    """Generate a video using the specified video agent."""
    agent_name, provider = get_model_and_provider(request.model, VIDEO_MODELS)
    request.model = agent_name
    return await provider.generate_video(request)


@router.get("/videos/generate")
async def video_endpoint_info(api_key: str = Depends(verify_api_key)):
    """Describe the video endpoint."""
    return {
        "message": "POST to this endpoint with {prompt, model, ...}",
        "agents": list(VIDEO_MODELS.keys()),
    }
