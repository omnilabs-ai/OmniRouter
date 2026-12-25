# Video Studio — AI video generation agents (FastAPI + static web UI)
# Build:  docker build -t video-studio .
# Run:    docker run -p 8000:8000 video-studio
# Cloud (Fly.io/Render/Railway/HF Spaces): set PORT env var; the app reads it automatically.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements-video.txt .
RUN pip install --no-cache-dir -r requirements-video.txt

# Copy the app (see .dockerignore for what is excluded)
COPY video_agents ./video_agents

EXPOSE 8000

# Run as non-root
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

# PORT env var is honored by the CLI; default is 8000
ENV PORT=8000
CMD ["python", "-m", "video_agents.cli", "serve"]
