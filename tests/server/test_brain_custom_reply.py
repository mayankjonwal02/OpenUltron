"""Replies through the user's own endpoint, and the announced switch to Ollama."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server import assistant_tools, brain_endpoint, ultron_brain  # noqa: E402

BASE = "http://localhost:1234/v1"
MSGS = [{"role": "user", "content": "tell me a story"}]
OK = 'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n'
CALL = (
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":'
    '{"name":"open_app","arguments":"{}"}}]}}]}\n\ndata: [DONE]\n'
)


@pytest.fixture(autouse=True)
def brain(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    brain_endpoint.reset()
    ultron_brain._REFUSED.clear()
    brain_endpoint.save(enabled=True, base_url=BASE, model="mine", api_key="k-12345678")
    monkeypatch.setattr(ultron_brain, "_instant", lambda conv, said: None)
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a: None)
    monkeypatch.setattr(ultron_brain, "_run_tool", lambda *a, **k: "ok")
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(assistant_tools, "is_own_echo", lambda said: False)
    monkeypatch.setattr(ultron_brain, "hud_listening", lambda: False)
    monkeypatch.setattr(ultron_brain, "_OMNIROUTE_DOWN_UNTIL", 0.0)
    yield ultron_brain
    brain_endpoint.reset()


@pytest.fixture
def web(monkeypatch):
    """Scripted endpoint: `web.answers` in order, requests kept in `web.sent`."""

    class Web:
        answers: list = []
        sent: list = []

    w = Web()
    w.answers, w.sent = [], []

    def answer(url, kw):
        w.sent.append((url, {**kw, "json": dict(kw["json"])}))
        a = w.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        status, text = a
        return httpx.Response(status, text=text, request=httpx.Request("POST", url))

    @contextmanager
    def stream(_method, url, **kw):
        yield answer(url, kw)

    monkeypatch.setattr(ultron_brain.httpx, "stream", stream)
    monkeypatch.setattr(ultron_brain.httpx, "post", lambda url, **kw: answer(url, kw))
    return w


@pytest.fixture
def ollama(monkeypatch):
    seen: list = []

    def local(messages):
        seen.append(messages)
        return {"role": "assistant", "content": "local answer"}

    def local_stream(messages):
        msg = local(messages)
        yield msg["content"]
        return msg

    monkeypatch.setattr(ultron_brain, "_local", local)
    monkeypatch.setattr(ultron_brain, "_local_stream", local_stream)
    return seen


def _run(conv="t"):
    items = list(ultron_brain.reply_events(conv, MSGS))
    text = "".join(i for i in items if isinstance(i, str)).strip()
    return text, [i for i in items if isinstance(i, dict) and i["type"] == "notice"]


def test_uses_the_configured_url_model_and_key(web, ollama):
    web.answers = [(200, OK)]
    assert _run() == ("Hello", [])
    url, kw = web.sent[0]
    assert url == f"{BASE}/chat/completions"
    assert kw["json"]["model"] == "mine"
    assert kw["headers"] == {"Authorization": "Bearer k-12345678"}
    assert not ollama


def test_disabled_endpoint_goes_to_omniroute_without_the_key(web, ollama):
    brain_endpoint.save(enabled=False)
    web.answers = [(200, OK)]
    _run()
    url, kw = web.sent[0]
    assert url == f"{ultron_brain.OMNIROUTE}/v1/chat/completions"
    assert kw["json"]["model"] == ultron_brain.BRAIN_MODEL
    assert "k-12345678" not in str(kw)


@pytest.mark.parametrize(
    ("failure", "words"),
    [
        (httpx.ConnectError("x"), "unreachable"),
        (httpx.ReadTimeout("x"), "timed out"),
        ((401, "no"), "key"),
        ((500, "no"), "500"),
        ((200, "<html>not an api</html>"), "empty"),
    ],
)
def test_failure_says_so_and_uses_only_ollama(web, ollama, failure, words):
    web.answers = [failure]
    text, notices = _run()
    assert text == "local answer" and len(ollama) == 1
    assert len(notices) == 1
    assert words in notices[0]["text"] and "Ollama" in notices[0]["text"]
    assert [u for u, _ in web.sent] == [f"{BASE}/chat/completions"]  # never OmniRoute
    assert brain_endpoint.public()["problem"] == notices[0]["text"]


def test_recovery_clears_the_problem(web, ollama):
    web.answers = [httpx.ConnectError("x"), (200, OK)]
    _run()
    assert _run() == ("Hello", [])
    assert brain_endpoint.public()["problem"] is None


def test_text_clients_hear_it_once_per_outage(web, ollama):
    down = httpx.ConnectError("x")
    web.answers = [down, down, down, (200, OK), down]
    _run("voice")  # the HUD showed a banner; Telegram has still not been told
    first, _ = ultron_brain.reply("telegram", MSGS)
    assert "unreachable" in first and first.endswith("local answer")
    assert ultron_brain.reply("telegram", MSGS)[0] == "local answer"
    assert ultron_brain.reply("telegram", MSGS)[0] == "Hello"
    assert "unreachable" in ultron_brain.reply("telegram", MSGS)[0]


def test_http_stream_sends_a_frame_or_a_sentence(web, ollama):
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    client = TestClient(app, base_url="http://127.0.0.1")
    web.answers = [httpx.ConnectError("x"), httpx.ConnectError("x")]
    body = {"conversation_id": "desktop", "messages": MSGS}
    url = "/v1/ultron/reply/stream"
    rich = client.post(url, json={**body, "events": True}).text
    assert '"type": "notice"' in rich or '"type":"notice"' in rich
    plain = client.post(url, json=body).text
    assert ultron_brain.EVENT_MARK not in plain
    assert "unreachable" in plain and plain.endswith("local answer")


def test_one_reply_tries_a_dead_endpoint_only_once(web, monkeypatch):
    web.answers = [httpx.ReadTimeout("x")]
    answers = ['<tool_call>{"name":"open_app","arguments":{}}</tool_call>', "Opened."]

    def local_stream(_messages):
        text = answers.pop(0)
        yield text
        return {"content": text}

    monkeypatch.setattr(ultron_brain, "_local_stream", local_stream)
    text, notices = _run()
    assert text == "Opened." and len(notices) == 1 and len(web.sent) == 1


def test_both_down_is_said_plainly(web, monkeypatch):
    def dead(_messages):
        raise ultron_brain._local_off()
        yield

    monkeypatch.setattr(ultron_brain, "_local_stream", dead)
    web.answers = [httpx.ConnectError("x")]
    with pytest.raises(ultron_brain._NoBrain) as failed:
        _run()
    said = str(failed.value)
    assert "configured endpoint" in said and "Ollama isn't running" in said


def test_unsupported_parameters_are_dropped_and_remembered(web, ollama):
    web.answers = [
        (400, "Unrecognized request argument supplied: reasoning_effort"),
        (400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'"),
        (200, OK),
        (200, OK),
    ]
    assert _run() == ("Hello", [])
    assert _run() == ("Hello", [])
    for _, kw in web.sent[2:]:
        assert "reasoning_effort" not in kw["json"] and "max_tokens" not in kw["json"]
        assert kw["json"]["max_completion_tokens"] > 0
    assert len(web.sent) == 4 and not ollama


def test_model_without_tool_support_still_answers(web, ollama):
    web.answers = [(400, "mine does not support tools"), (200, OK)]
    assert _run() == ("Hello", [])
    assert "tools" in web.sent[0][1]["json"] and "tools" not in web.sent[1][1]["json"]


def test_parameter_fix_keeps_the_rate_limit_retry(web, ollama, monkeypatch):
    waits: list = []
    monkeypatch.setattr(ultron_brain.time, "sleep", waits.append)
    web.answers = [
        (400, "unknown field reasoning_effort"),
        (429, "try again in 1.5s"),
        (200, OK),
    ]
    assert _run() == ("Hello", []) and waits == [1.5]


def test_midstream_failure_is_not_spliced(web, ollama, monkeypatch):
    class Dropped:
        status_code = 200

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield OK.splitlines()[0]
            raise httpx.ReadError("dropped")

    @contextmanager
    def stream(*_a, **_k):
        yield Dropped()

    monkeypatch.setattr(ultron_brain.httpx, "stream", stream)
    with pytest.raises(httpx.ReadError):
        _run()
    assert not ollama


def test_out_of_rounds_answer_uses_the_endpoint(web, ollama):
    web.answers = [(200, CALL)] * 12 + [
        (200, '{"choices":[{"message":{"content":"Summary."}}]}')
    ]
    assert _run() == ("Summary.", [])
    assert web.sent[-1][0] == f"{BASE}/chat/completions"


def test_out_of_rounds_failure_is_announced(web, ollama):
    web.answers = [(200, CALL)] * 12 + [httpx.ConnectError("x")]
    text, notices = _run()
    assert text == "local answer" and len(notices) == 1


def test_every_part_of_the_brain_reports_the_endpoint(web):
    assert ultron_brain._endpoint("anything") == (
        f"{BASE}/chat/completions",
        {"Authorization": "Bearer k-12345678"},
        "mine",
    )
    state = {"direct": ultron_brain._uses_direct_cloud_router_for_brain(), "local": []}
    assert ultron_brain.brain_mode(state)["provider"] == "Custom endpoint"


def test_pilot_uses_the_endpoint_and_falls_back_to_ollama(monkeypatch, web, ollama):
    from ultron.server import pilot_mode

    asked: list = []

    def post(_httpx, url, body, headers, first):
        asked.append((url, body["model"], headers))
        raise httpx.ConnectError("x")
        yield

    monkeypatch.setattr(pilot_mode, "_post", post)
    shown: list = []
    monkeypatch.setattr(pilot_mode, "_status", shown.append)
    assert "".join(pilot_mode._stream(MSGS)) == "local answer"
    assert asked == [
        (f"{BASE}/chat/completions", "mine", {"Authorization": "Bearer k-12345678"})
    ]
    assert "unreachable" in shown[0]


def test_paired_phone_never_gets_the_endpoint_key(monkeypatch):
    from ultron import phone_link

    monkeypatch.setattr(phone_link, "verify", lambda key: True)
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    client = TestClient(app, base_url="http://127.0.0.1")
    paths = [r.path for r in ultron_brain.ultron_router.routes if "phone" in r.path]
    keys = next(p for p in paths if p.endswith("keys"))
    r = client.get(f"{keys}?paid=1")
    assert r.status_code == 200 and "k-12345678" not in r.text


def test_phone_cannot_change_the_endpoint(monkeypatch):
    from ultron import phone_link

    monkeypatch.setattr(phone_link, "verify", lambda key: True)
    monkeypatch.setattr(phone_link, "is_local", lambda headers: False)
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    client = TestClient(app, base_url="https://pc.tail.ts.net")
    url = "/v1/ultron/endpoint"
    assert client.get(url).status_code == 200
    assert client.put(url, json={"enabled": False}).status_code == 403
    assert client.post(f"{url}/models", json={"base_url": BASE}).status_code == 403
