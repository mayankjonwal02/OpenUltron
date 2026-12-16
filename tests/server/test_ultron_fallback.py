"""The brain must always answer: local fallback that really replies, and never silence."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server import assistant_tools, ultron_brain  # noqa: E402

MSGS = [{"role": "user", "content": "open the calculator"}]
SILENCE_LINE = (
    "Sorry, I didn't get an answer just then. Give me a few seconds and ask again."
)


@pytest.fixture
def brain(monkeypatch):
    monkeypatch.setattr(ultron_brain, "_instant", lambda conv, said: None)
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda conv, said: None)
    monkeypatch.setattr(
        ultron_brain, "_run_tool", lambda conv, name, args, said="": "ok"
    )
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    ultron_brain._DRAFTS.clear()
    ultron_brain._FINAL.clear()
    return ultron_brain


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


def test_empty_model_reply_is_spoken(brain, monkeypatch):
    """Cloud rate-limited and local model empty: say so instead of going silent."""

    def silent(_convo, tools=None):
        return {"content": ""}
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(brain, "_chat_stream", silent)
    items = list(brain.reply_events("t", MSGS))
    text = "".join(i for i in items if isinstance(i, str)).strip()
    assert text == SILENCE_LINE
    assert {"type": "error"} in [i for i in items if isinstance(i, dict)]


def test_midstream_failure_is_not_spliced(brain, monkeypatch):
    """Once text has streamed, a failure ends the reply; no second model, no silence line."""

    def broken(_convo, tools=None):
        yield "Hel"
        raise RuntimeError("cloud dropped mid-reply")

    monkeypatch.setattr(brain, "_chat_stream", broken)
    app = FastAPI()
    app.include_router(brain.ultron_router)
    client = TestClient(app, base_url="http://127.0.0.1")
    r = client.post("/v1/ultron/reply/stream", json={"messages": MSGS})
    assert r.status_code == 200
    assert r.text == "Hel Sorry, something went wrong there."
    assert SILENCE_LINE not in r.text
