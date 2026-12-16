"""The brain must always answer: a local fallback that replies, never silence."""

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
    """After text has streamed, a failure ends the reply: no second model,
    no silence line."""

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


# -- fast failover: one short retry on a rate limit, otherwise local -------------

URL = "http://127.0.0.1:20128/v1/chat/completions"
OK_STREAM = 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n'


def _resp(status: int, text: str = "", headers: dict | None = None):
    import httpx

    return httpx.Response(
        status, text=text, headers=headers or {}, request=httpx.Request("POST", URL)
    )


def _fake_stream(monkeypatch, responses: list):
    """Patch httpx.stream to hand out `responses` in order; returns call kwargs."""
    from contextlib import contextmanager

    calls: list[dict] = []

    @contextmanager
    def stream(method, url, **kw):
        calls.append(kw)
        yield responses.pop(0)

    monkeypatch.setattr(ultron_brain.httpx, "stream", stream)
    return calls


def _drain(gen):
    out = []
    while True:
        try:
            out.append(next(gen))
        except StopIteration as stop:
            return out, stop.value


@pytest.fixture
def slept(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(ultron_brain.time, "sleep", waits.append)
    return waits


@pytest.fixture
def local_calls(monkeypatch):
    seen: list = []

    def local(messages, tools=None):
        seen.append(messages)
        return {"role": "assistant", "content": "local answer"}

    monkeypatch.setattr(ultron_brain, "_local", local)
    return seen


def test_short_rate_limit_waits_and_retries_cloud_once(monkeypatch, slept, local_calls):
    import httpx

    calls = _fake_stream(
        monkeypatch,
        [_resp(429, "rate limited", {"Retry-After": "2"}), _resp(200, OK_STREAM)],
    )
    out, msg = _drain(ultron_brain._chat_stream(MSGS, []))
    assert slept == [2.0]
    assert out == ["Hi"] and msg["content"] == "Hi"
    assert len(calls) == 2 and not local_calls
    assert calls[0]["timeout"] == httpx.Timeout(20.0, connect=3.0)


def test_long_rate_limit_goes_local(monkeypatch, slept, local_calls):
    _fake_stream(
        monkeypatch, [_resp(429, "Please try again in 12.5s. Need more tokens?")]
    )
    out, msg = _drain(ultron_brain._chat_stream(MSGS, []))
    assert slept == []
    assert out == ["local answer"] and len(local_calls) == 1


def test_unavailable_goes_local_at_once(monkeypatch, slept, local_calls):
    calls = _fake_stream(
        monkeypatch, [_resp(503, "all targets were skipped by pre-dispatch filters")]
    )
    out, _ = _drain(ultron_brain._chat_stream(MSGS, []))
    assert slept == [] and len(calls) == 1
    assert out == ["local answer"] and len(local_calls) == 1


def test_retry_after_reads_groq_minutes_and_seconds():
    import httpx

    exc = httpx.HTTPStatusError(
        "429",
        request=httpx.Request("POST", URL),
        response=_resp(429, "Please try again in 1m2.5s."),
    )
    assert ultron_brain._retry_after(exc) == 62.5


def test_plain_chat_retries_once_on_short_rate_limit(monkeypatch, slept, local_calls):
    answers = [
        _resp(429, "Please try again in 1.5s."),
        _resp(200, '{"choices":[{"message":{"role":"assistant","content":"Hi"}}]}'),
    ]
    monkeypatch.setattr(ultron_brain.httpx, "post", lambda *a, **kw: answers.pop(0))
    assert ultron_brain._chat(MSGS, None)["content"] == "Hi"
    assert slept == [1.5] and not local_calls


# -- the local fallback keeps a small set of tools ------------------------------


def test_local_sends_only_the_small_tool_set(monkeypatch):
    sent: dict = {}

    def fake_post(url, *, json, timeout, **_kw):
        sent.update(json)
        return _FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(ultron_brain.httpx, "post", fake_post)
    every_tool = ultron_brain._tools_for(
        [{"role": "user", "content": "open youtube in the browser and click play"}]
    )
    convo = [
        *MSGS,
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "c1", "content": "opened"},
    ]
    ultron_brain._local(convo, every_tool)
    names = {t["function"]["name"] for t in sent["tools"]}
    assert names and names <= ultron_brain.LOCAL_TOOLS
    assert {"role": "tool", "tool_call_id": "c1", "content": "opened"} in sent[
        "messages"
    ]


def test_local_text_tool_call_runs_the_tool(brain, monkeypatch):
    """qwen writes <tool_call>{json}</tool_call> as text; it must still run."""
    import httpx

    def cloud_down(*_a, **_kw):
        raise httpx.ConnectError("OmniRoute is down")

    replies = [
        '<tool_call>{"name":"open_app","arguments":{"name":"calc"}}</tool_call>',
        "Opened the calculator.",
    ]
    ran: list = []
    monkeypatch.setattr(brain, "_cloud_deltas", cloud_down)
    monkeypatch.setattr(
        brain.httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            {"choices": [{"message": {"content": replies.pop(0)}}]}
        ),
    )
    monkeypatch.setattr(
        brain,
        "_run_tool",
        lambda conv, name, args, said="": ran.append((name, args)) or "ok",
    )
    items = list(brain.reply_events("t", MSGS))
    assert ran == [("open_app", {"name": "calc"})]
    assert "".join(i for i in items if isinstance(i, str)).strip() == (
        "Opened the calculator."
    )


def test_rejected_tool_call_retries_with_every_tool(monkeypatch, slept, local_calls):
    """The model called a tool that routing left out (e.g. browser_read for "read
    the article I have open"); Groq rejects that with a 400. Retry once with all
    tools instead of dropping to the local model."""
    calls = _fake_stream(
        monkeypatch,
        [
            _resp(
                400,
                "tool call validation failed: attempted to call tool "
                "'browser_read' which was not in request.tools",
            ),
            _resp(200, OK_STREAM),
        ],
    )
    routed = ultron_brain._tools_for(MSGS)
    out, msg = _drain(ultron_brain._chat_stream(MSGS, routed))
    every = {t["function"]["name"] for t in ultron_brain._all_tools()}
    assert {t["function"]["name"] for t in calls[1]["json"]["tools"]} == every
    assert out == ["Hi"] and not local_calls and slept == []


def test_rejected_call_with_every_tool_goes_local(monkeypatch, slept, local_calls):
    calls = _fake_stream(monkeypatch, [_resp(400, "tool call validation failed")])
    out, _ = _drain(ultron_brain._chat_stream(MSGS, ultron_brain._all_tools()))
    assert len(calls) == 1 and out == ["local answer"]
