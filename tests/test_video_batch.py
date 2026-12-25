"""Tests for batch mode — "كلهن معاً" (generate the same prompt with all agents)."""

from __future__ import annotations

import asyncio

from video_agents import VideoClient
from video_agents.registry import list_agents


def test_free_only_includes_keyless_agents_only():
    free = [a.name for a in list_agents() if not a.needs_key]
    assert "demo" in free
    assert "local" in free
    assert "fal" not in free


def test_batch_free_only_reports_each_agent_without_raising(tmp_path):
    client = VideoClient()
    results = asyncio.run(
        client.batch_async(
            "batch test",
            free_only=True,
            duration_seconds=1,
            aspect_ratio="16:9",
            output_dir=str(tmp_path),
        )
    )
    names = [r["agent"] for r in results]
    assert "demo" in names
    assert "fal" not in names
    demo = next(r for r in results if r["agent"] == "demo")
    assert demo["ok"] is True
    assert demo["format"] == "gif"
    assert demo["local_path"]


def test_batch_collects_failures_without_crashing(tmp_path):
    client = VideoClient()
    results = asyncio.run(
        client.batch_async(
            "batch mixed test",
            agents=["demo", "fal"],  # fal has no key -> must fail, not raise
            duration_seconds=1,
            aspect_ratio="16:9",
            output_dir=str(tmp_path),
        )
    )
    assert len(results) == 2
    by_name = {r["agent"]: r for r in results}
    assert by_name["demo"]["ok"] is True
    assert by_name["fal"]["ok"] is False
    assert "key" in by_name["fal"]["error"].lower()


def test_batch_unknown_agent_is_reported_not_raised(tmp_path):
    client = VideoClient()
    results = asyncio.run(
        client.batch_async(
            "batch unknown",
            agents=["does-not-exist"],
            duration_seconds=1,
            output_dir=str(tmp_path),
        )
    )
    assert len(results) == 1
    assert results[0]["ok"] is False
    assert "Unknown video agent" in results[0]["error"]


def test_batch_all_agents_returns_nine_results(tmp_path):
    client = VideoClient()
    results = asyncio.run(
        client.batch_async(
            "all agents",
            duration_seconds=1,
            aspect_ratio="16:9",
            output_dir=str(tmp_path),
        )
    )
    assert len(results) == len(list_agents())
    assert sum(1 for r in results if r["ok"]) == 1  # only demo has no key
