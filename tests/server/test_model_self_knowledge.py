"""Ultron can say which model it runs on, and blames the right thing for a failure."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402

from ultron.server import assistant_tools, brain_endpoint, ultron_brain  # noqa: E402

ASK = "Which model you are currently using?"


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.delenv("ULTRON_PROVIDER", raising=False)
    monkeypatch.setattr(ultron_brain, "BRAIN_MODEL", "some-combo")
    monkeypatch.setattr(
        ultron_brain, "_BRAIN", {**ultron_brain._BRAIN, "model": "", "ms": 0}
    )
    brain_endpoint.reset()
    yield
    brain_endpoint.reset()


def _custom(url="http://127.0.0.1:1234/v1"):
    brain_endpoint.save(
        enabled=True, base_url=url, model="qwen3.5-4b-mtp", api_key="k-12345678"
    )


@pytest.mark.parametrize(
    "said",
    [
        ASK,
        "which model are you using",
        "Hey Ultron, what model are you using right now?",
        "What AI model are you running on?",
        "which LLM is this",
        "what's your model",
        "What is your current model?",
        "which language model do you use",
        "can you tell me which model you are using",
        "Which exact model is active right now?",
    ],
)
def test_the_question_is_answered_from_the_configuration(said):
    _custom()
    assert ultron_brain._instant("t", said) == (
        "I'm using qwen3.5-4b-mtp through your custom endpoint, on this PC."
    )


@pytest.mark.parametrize(
    "said",
    [
        "which model of iPhone should I buy",
        "which model should I use for coding",
        "what model is this?",  # may be about what the camera sees
        "what model is this car",
        "what model is this phone",
        "which model is best",
        "who are you",
        "what model are you using for the budget spreadsheet",
    ],
)
def test_other_questions_about_models_still_go_to_the_brain(said):
    _custom()
    assert ultron_brain._instant("t", said) is None


def test_a_remote_endpoint_is_not_called_this_pc_and_nothing_private_is_said():
    _custom("https://llm.example.com/v1")
    said = ultron_brain._instant("t", ASK)
    assert said == "I'm using qwen3.5-4b-mtp through your custom endpoint."


def test_an_outage_names_the_model_that_stands_in():
    _custom()
    brain_endpoint.failed(httpx.ConnectError("no"), ultron_brain.LOCAL_MODEL)
    said = ultron_brain._instant("t", ASK)
    assert "qwen3.5-4b-mtp" in said and "failing" in said
    assert f"local Ollama ({ultron_brain.LOCAL_MODEL})" in said


def test_omniroute_names_the_setting_and_who_last_answered(monkeypatch):
    assert ultron_brain._instant("t", ASK) == "I'm using some-combo through OmniRoute."
    monkeypatch.setitem(ultron_brain._BRAIN, "model", "vendor/real-model")
    assert ultron_brain._instant("t", ASK) == (
        "I'm using some-combo through OmniRoute. "
        "My last answer came from vendor/real-model."
    )


def test_a_named_provider(monkeypatch):
    monkeypatch.setenv("ULTRON_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    said = ultron_brain._instant("t", ASK)
    assert said == "I'm using some-combo through Openai."


def test_the_brain_is_told_its_setup_for_follow_up_questions(monkeypatch):
    _custom()
    sent = []

    def chat(messages, *a, **k):
        sent.extend(messages)
        raise httpx.ConnectError("stop here")

    monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a: None)
    monkeypatch.setattr(ultron_brain, "hud_listening", lambda: False)
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(assistant_tools, "is_own_echo", lambda said: False)
    monkeypatch.setattr(ultron_brain, "_local_stream", chat)
    monkeypatch.setattr(ultron_brain, "_local", chat)

    def refuse(*a, **k):
        raise httpx.ConnectError("no")

    monkeypatch.setattr(ultron_brain.httpx, "stream", refuse)
    monkeypatch.setattr(ultron_brain.httpx, "post", refuse)
    ask = [{"role": "user", "content": "is the model you run on any good at maths?"}]
    with pytest.raises(httpx.ConnectError):
        list(ultron_brain.reply_events("t", ask))
    guard = sent[0]["content"]
    assert "I'm using qwen3.5-4b-mtp through your custom endpoint" in guard
    assert "k-12345678" not in guard and "127.0.0.1" not in guard


def _screen(monkeypatch, answer):
    image_grab = pytest.importorskip("PIL.ImageGrab")
    from PIL import Image

    monkeypatch.setattr(image_grab, "grab", lambda *a, **k: Image.new("RGB", (8, 8)))
    monkeypatch.setattr(assistant_tools.httpx, "post", answer)
    return assistant_tools.read_screen("what is this")


def test_screen_reading_says_ollama_is_not_running(monkeypatch):
    def refuse(url, **kw):
        raise httpx.ConnectError("refused")

    assert _screen(monkeypatch, refuse) == (
        "I can't read your screen: that uses Ollama on this PC, and it isn't running."
    )


def test_screen_reading_says_which_model_is_missing(monkeypatch):
    def missing(url, **kw):
        return httpx.Response(404, request=httpx.Request("POST", url))

    said = _screen(monkeypatch, missing)
    assert f"ollama pull {assistant_tools.VISION_MODEL}" in said
