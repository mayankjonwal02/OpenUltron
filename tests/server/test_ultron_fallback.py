"""The brain must always answer: local fallback that really replies, and never silence."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from ultron.server import ultron_brain  # noqa: E402


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_local_fallback_disables_thinking(monkeypatch):
    """qwen3.5 spends the whole budget "thinking" and returns empty content
    unless reasoning is turned off (measured: 24.7 s empty vs 1.7 s answer)."""
    sent: dict = {}

    def fake_post(url, *, json, timeout, **_kw):
        sent["json"], sent["timeout"] = json, timeout
        return _FakeResponse(
            {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        )

    monkeypatch.setattr(ultron_brain.httpx, "post", fake_post)
    msg = ultron_brain._local([{"role": "user", "content": "x"}])
    assert sent["json"]["reasoning_effort"] == "none"
    assert sent["timeout"] <= 45
    assert msg["content"] == "hi"
