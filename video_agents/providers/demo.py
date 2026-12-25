"""Demo video agent — works instantly, no API key needed.

Generates a real, playable animated video (GIF) from your prompt using
Pillow: a shifting gradient scene with moving shapes and your prompt
text rendered on it. Use it to test the whole pipeline (CLI, web UI,
download, preview) before wiring up a paid provider.

If ``ffmpeg`` (or ``imageio-ffmpeg``) is available, the demo also
produces an MP4 alongside the GIF.
"""

from __future__ import annotations

import math
import shutil
import textwrap

from video_agents.models import (
    VideoAspectRatio,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoJobStatus,
)
from video_agents.providers.base import BaseVideoProvider


def _size_for(ratio: VideoAspectRatio) -> tuple[int, int]:
    return {
        VideoAspectRatio.LANDSCAPE: (640, 360),
        VideoAspectRatio.PORTRAIT: (360, 640),
        VideoAspectRatio.SQUARE: (480, 480),
        VideoAspectRatio.CLASSIC: (640, 480),
    }[ratio]


def _hue_shift_frame(w: int, h: int, t: float, prompt: str):
    """Render one frame: animated gradient + moving orbs + prompt text."""
    from PIL import Image, ImageDraw, ImageFont

    # Animated gradient background (hue rotates with time).
    # Rendered at 1/8 resolution and upscaled — ~64x faster than per-pixel
    # at full size and the result is smooth.
    scale = 8
    sw, sh = max(1, w // scale), max(1, h // scale)
    small = Image.new("RGB", (sw, sh))
    px = small.load()
    base_hue = (t * 40) % 360
    for y in range(sh):
        for x in range(sw):
            wave = math.sin((x / sw) * math.pi * 2 + t * 2) * 0.5 + 0.5
            hue = (base_hue + (x / sw) * 120 + (y / sh) * 60) % 360
            # HSV -> RGB (fast inline conversion)
            s, v = 0.75, 0.35 + 0.45 * wave
            c = v * s
            x_ = c * (1 - abs((hue / 60) % 2 - 1))
            m = v - c
            if hue < 60:
                r, g, b = c, x_, 0
            elif hue < 120:
                r, g, b = x_, c, 0
            elif hue < 180:
                r, g, b = 0, c, x_
            elif hue < 240:
                r, g, b = 0, x_, c
            elif hue < 300:
                r, g, b = x_, 0, c
            else:
                r, g, b = c, 0, x_
            px[x, y] = (int((r + m) * 255), int((g + m) * 255), int((b + m) * 255))
    img = small.resize((w, h), Image.BILINEAR)

    draw = ImageDraw.Draw(img, "RGBA")

    # Moving orbs (bouncing balls)
    for i in range(5):
        cx = (w * (0.5 + 0.4 * math.sin(t * 1.3 + i * 1.7)))
        cy = (h * (0.35 + 0.25 * math.cos(t * 1.9 + i * 2.3)))
        r = 22 + i * 6
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 90), outline=(255, 255, 255, 180), width=2)

    # Prompt text (wrapped, centered, semi-transparent banner)
    try:
        font = ImageFont.load_default(size=max(14, w // 28))
    except Exception:
        font = ImageFont.load_default()
    lines = textwrap.wrap(prompt, width=42)[:4] or ["AI Video"]
    line_h = 22
    banner_h = len(lines) * line_h + 20
    banner_y = h - banner_h - 12
    draw.rounded_rectangle([12, banner_y, w - 12, banner_y + banner_h], radius=12, fill=(0, 0, 0, 110))
    y = banner_y + 10
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((w - tw) / 2, y), line, fill=(255, 255, 255), font=font)
        y += line_h

    # "DEMO" watermark
    draw.text((w - 70, 10), "DEMO", fill=(255, 255, 255), font=font)
    return img


class DemoVideoProvider(BaseVideoProvider):
    """Offline demo agent. No key, no network — always works."""

    name = "demo"
    default_model = "demo-animated-v1"

    def __init__(self, api_key: str | None = None):
        super().__init__(api_key=api_key, env_var=None)

    async def generate(
        self, request: VideoGenerationRequest
    ) -> VideoGenerationResponse:
        from PIL import Image

        w, h = _size_for(request.aspect_ratio)
        # Keep the frame count bounded (~2s of render) while preserving the
        # requested wall-clock duration by lowering the frame rate for long clips.
        duration = max(1, min(30, request.duration_seconds))
        fps = 12 if duration <= 10 else max(4, 120 // duration)
        n_frames = max(12, min(144, int(duration * fps)))
        frames = [
            _hue_shift_frame(w, h, t=i / fps, prompt=request.prompt)
            for i in range(n_frames)
        ]
        actual_seconds = n_frames / fps

        gif_path = self.output_path(request, ext="gif")
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )

        # Try to also produce a real MP4 if ffmpeg is available.
        mp4_path = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            mp4_path = self.output_path(request, ext="mp4")
            tmp = gif_path.with_suffix(".tmp.mp4")
            import subprocess

            subprocess.run(
                [ffmpeg, "-y", "-i", str(gif_path), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                check=True, capture_output=True, timeout=120,
            )
            tmp.replace(mp4_path)

        final = mp4_path or gif_path
        return VideoGenerationResponse(
            video_url=str(final),
            local_path=str(final),
            model=request.model or self.default_model,
            agent=self.name,
            status=VideoJobStatus.COMPLETED,
            duration_seconds=round(actual_seconds, 2),
            format="mp4" if mp4_path else "gif",
            prompt=request.prompt,
        )
