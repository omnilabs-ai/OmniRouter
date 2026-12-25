"""Command-line interface for video agents.

Usage:
    python -m video_agents.cli list
    python -m video_agents.cli generate "a drone shot over Basra" --agent demo
    python -m video_agents.cli generate "a cat surfing" --agent fal --duration 5 --ratio 9:16
    python -m video_agents.cli batch "a drone shot over Basra" --free-only
    python -m video_agents.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import sys


def cmd_list(_args) -> int:
    from video_agents.registry import list_agents

    print(f"{'AGENT':<12} {'MODEL':<45} {'KEY':<28} FREE TIER")
    print("-" * 120)
    for a in list_agents():
        key = a.env_var or ("— (none)" if not a.needs_key else "—")
        print(f"{a.name:<12} {a.default_model:<45} {key:<28} {a.free_tier}")
        print(f"             {a.description}")
    print()
    print("Tip: 'demo' works right now with no key. For real AI video, set the key")
    print("     (e.g. FAL_KEY, REPLICATE_API_TOKEN, GEMINI_API_KEY) in your .env file.")
    return 0


def cmd_generate(args) -> int:
    from video_agents import VideoClient
    from video_agents.providers.base import VideoProviderError

    client = VideoClient()
    try:
        result = client.generate(
            args.prompt,
            agent=args.agent,
            model=args.model,
            duration_seconds=args.duration,
            aspect_ratio=args.ratio,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            image_url=args.image_url,
            output_dir=args.output_dir,
            filename=args.filename,
        )
    except VideoProviderError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - surface any provider failure cleanly
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Agent:    {result.agent}")
    print(f"Model:    {result.model}")
    print(f"Status:   {result.status.value}")
    print(f"Format:   {result.format}")
    print(f"Saved to: {result.local_path}")
    if result.video_url and result.video_url != result.local_path:
        print(f"URL:      {result.video_url}")
    return 0


def cmd_batch(args) -> int:
    """Generate the same prompt with several agents (كلهن معاً)."""
    from video_agents import VideoClient

    agents = None
    if args.agents:
        agents = [a.strip() for a in args.agents.split(",") if a.strip()]

    client = VideoClient()
    results = client.batch(
        args.prompt,
        agents=agents,
        free_only=args.free_only,
        duration_seconds=args.duration,
        aspect_ratio=args.ratio,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        image_url=args.image_url,
        output_dir=args.output_dir,
    )

    ok = sum(1 for r in results if r["ok"])
    print(f"\n=== Batch: {args.prompt!r} — {ok}/{len(results)} agents succeeded ===")
    for r in results:
        mark = "✅" if r["ok"] else "❌"
        path = r["local_path"] or r.get("error") or ""
        print(f"{mark} {r['agent']:<12} {r['status']:<10} {path}")

    print()
    if ok:
        print("Tip: free agents (demo, local) work without any key.")
    else:
        print("All agents failed. 'demo' (offline) and 'local' (ComfyUI) are keyless;")
        print("the cloud agents need a key in .env (see docs/VIDEO_AGENTS.md).")
    return 0 if ok else 1


def cmd_serve(args) -> int:
    import os

    import uvicorn

    from video_agents.server import app

    port = args.port or int(os.environ.get("PORT", "8000"))
    print(f"Video Studio UI: http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="video-agents", description="AI video generation agents")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available video agents")

    g = sub.add_parser("generate", help="Generate a video from a prompt")
    g.add_argument("prompt", help="Text description of the video")
    g.add_argument("--agent", default="demo", help="Agent: demo, fal, replicate, veo, kling, runway, pika, sora, local")
    g.add_argument("--model", default=None, help="Model override (provider-specific)")
    g.add_argument("--duration", type=int, default=5, help="Duration in seconds (1-30)")
    g.add_argument("--ratio", default="16:9", choices=["16:9", "9:16", "1:1", "4:3"], help="Aspect ratio")
    g.add_argument("--negative-prompt", default=None, help="What to avoid")
    g.add_argument("--seed", type=int, default=None, help="Random seed")
    g.add_argument("--image-url", default=None, help="Input image URL (image-to-video)")
    g.add_argument("--output-dir", default="outputs", help="Output directory")
    g.add_argument("--filename", default=None, help="Output filename")
    g.set_defaults(func=cmd_generate)

    b = sub.add_parser("batch", help="Generate the same prompt with several agents (كلهن معاً)")
    b.add_argument("prompt", help="Text description of the video")
    b.add_argument("--agents", default=None, help="Comma-separated agents (default: all)")
    b.add_argument("--free-only", action="store_true", help="Run only agents that need no API key")
    b.add_argument("--duration", type=int, default=5, help="Duration in seconds (1-30)")
    b.add_argument("--ratio", default="16:9", choices=["16:9", "9:16", "1:1", "4:3"], help="Aspect ratio")
    b.add_argument("--negative-prompt", default=None)
    b.add_argument("--seed", type=int, default=None)
    b.add_argument("--image-url", default=None, help="Input image URL (image-to-video)")
    b.add_argument("--output-dir", default="outputs", help="Output directory")
    b.set_defaults(func=cmd_batch)

    s = sub.add_parser("serve", help="Start the web UI (PORT env var or --port)")
    s.add_argument("--port", type=int, default=None, help="Port (default: PORT env var, else 8000)")
    s.set_defaults(func=cmd_serve)

    sub.choices["list"].set_defaults(func=cmd_list)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
