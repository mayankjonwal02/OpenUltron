"""Only the tools a request needs go to the cloud model.

Every tool definition counts against the free tier's tokens-per-minute limit;
all 45 cost ~3K tokens per call, which let two commands exhaust Groq's 8K/min.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from ultron.server import ultron_brain  # noqa: E402


def _names(tools: list[dict]) -> set[str]:
    return {t["function"]["name"] for t in tools}


def test_plain_command_skips_optional_groups():
    tools = ultron_brain._tools_for([{"role": "user", "content": "open calculator"}])
    names = _names(tools)
    assert "open_app" in names
    assert not any(n.startswith(("browser_", "desktop_", "bugbounty_")) for n in names)
    assert len(json.dumps(tools)) < 9000


def test_browser_request_gets_browser_tools():
    tools = ultron_brain._tools_for(
        [{"role": "user", "content": "open youtube in the browser"}]
    )
    assert "browser_read" in _names(tools)


def test_follow_up_keeps_tools_already_in_use():
    """ "click the second one" names no site, but the last step used the browser."""
    messages = [
        {"role": "user", "content": "search for lo-fi music"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "browser_click", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "assistant", "content": "Here are the results."},
        {"role": "user", "content": "click the second one"},
    ]
    assert "browser_click" in _names(ultron_brain._tools_for(messages))


def test_stream_sends_the_routed_tools(monkeypatch):
    """reply_events passes _tools_for(convo) to the model, not the full list."""
    seen: list = []

    def chat_stream(convo, tools=None):
        seen.append(_names(tools or []))
        return {"content": "Done."}
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(ultron_brain, "_instant", lambda conv, said: None)
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda conv, said: None)
    monkeypatch.setattr(ultron_brain, "_chat_stream", chat_stream)
    from ultron.server import assistant_tools

    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    list(
        ultron_brain.reply_events("t", [{"role": "user", "content": "open calculator"}])
    )
    assert seen and "open_app" in seen[0]
    assert not any(n.startswith("bugbounty_") for n in seen[0])


def test_cloud_model_follows_omniroute_models(monkeypatch):
    """Same combo name as OmniRouteEngine.list_models: first OMNIROUTE_MODELS entry."""
    monkeypatch.setenv("OMNIROUTE_MODELS", " my-combo , backup")
    assert ultron_brain._cloud_model() == "my-combo"
    monkeypatch.delenv("OMNIROUTE_MODELS")
    assert ultron_brain._cloud_model() == "ultron-free"
