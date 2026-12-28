"""The brain always answers: one short rate-limit retry, and never silence."""

from __future__ import annotations

import importlib
from contextlib import contextmanager

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402

from ultron.server import assistant_tools, ultron_brain  # noqa: E402

MSGS = [{"role": "user", "content": "open the calculator"}]
OK = 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n'


def _resp(status: int, text: str = "", headers: dict | None = None):
    req = httpx.Request("POST", "http://127.0.0.1:20128/v1/chat/completions")
    return httpx.Response(status, text=text, headers=headers or {}, request=req)


def _drain(gen):
    out = []
    while True:
        try:
            out.append(next(gen))
        except StopIteration as stop:
            return out, stop.value


@pytest.fixture(autouse=True)
def slept(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(ultron_brain.time, "sleep", waits.append)
    monkeypatch.setattr(ultron_brain, "_OMNIROUTE_DOWN_UNTIL", 0.0)

    def local(_messages):
        yield "local answer"
        return {"role": "assistant", "content": "local answer"}

    monkeypatch.setattr(ultron_brain, "_local_stream", local)
    return waits


def _cloud(monkeypatch, responses: list):
    @contextmanager
    def stream(*_a, **_k):
        yield responses.pop(0)

    monkeypatch.setattr(ultron_brain.httpx, "stream", stream)


@pytest.mark.parametrize(
    ("limit", "wait"),
    [
        (_resp(429, "limited", {"Retry-After": "2"}), 2.0),
        (_resp(429, "Please try again in 1.5s."), 1.5),
        (_resp(429, "Please try again in 850ms."), 0.85),
    ],
)
def test_short_rate_limit_is_waited_out(monkeypatch, slept, limit, wait):
    _cloud(monkeypatch, [limit, _resp(200, OK)])
    out, msg = _drain(ultron_brain._chat_stream(MSGS))
    assert out == ["Hi"] and msg["content"] == "Hi" and slept == [wait]


@pytest.mark.parametrize("text", ["try again in 1m2.5s", "limited"])
def test_long_or_unknown_rate_limit_goes_local(monkeypatch, slept, text):
    _cloud(monkeypatch, [_resp(429, text)])
    out, _ = _drain(ultron_brain._chat_stream(MSGS))
    assert out == ["local answer"] and slept == []


def test_only_one_rate_limit_retry(monkeypatch, slept):
    _cloud(monkeypatch, [_resp(429, "try again in 1s")] * 2)
    out, _ = _drain(ultron_brain._chat_stream(MSGS))
    assert out == ["local answer"] and slept == [1.0]


def test_plain_chat_retries_too(monkeypatch, slept):
    answers = [
        _resp(429, "try again in 1.5s"),
        _resp(200, '{"choices":[{"message":{"content":"Hi"}}]}'),
    ]
    monkeypatch.setattr(ultron_brain.httpx, "post", lambda *a, **k: answers.pop(0))
    assert ultron_brain._chat(MSGS, False)["content"] == "Hi" and slept == [1.5]


def test_empty_model_reply_is_spoken(monkeypatch):
    def silent(*_a, **_k):
        return {"content": ""}
        yield

    monkeypatch.setattr(ultron_brain, "_instant", lambda *a: None)
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a: None)
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(assistant_tools, "is_own_echo", lambda said: False)
    monkeypatch.setattr(ultron_brain, "_chat_stream", silent)
    text = "".join(ultron_brain.reply_stream("t", MSGS)).strip()
    assert text == ultron_brain.NO_ANSWER


def test_cloud_model_follows_omniroute_models(monkeypatch):
    for name in ("ULTRON_CLOUD_MODEL", "OMNIROUTE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMNIROUTE_MODELS", " my-combo , backup")
    spec = importlib.util.find_spec("ultron.server.ultron_brain")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.CLOUD_MODEL == "my-combo"


def test_tool_call_written_as_json_text_is_understood():
    """qwen writes <tool_call>{json}</tool_call> as text; it must still run."""
    text = '<tool_call>{"name":"open_app","arguments":{"name":"calc"}}</tool_call>'
    (call,) = ultron_brain._text_tool_calls(text)
    assert call["function"]["name"] == "open_app"
    assert "calc" in call["function"]["arguments"]
