"""The user's own OpenAI-compatible endpoint: storage, key safety, model list."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ultron.security.file_policy import is_sensitive_file  # noqa: E402
from ultron.server import brain_endpoint, ultron_brain  # noqa: E402
from ultron.server.assistant_tools import _SECRET_FILE  # noqa: E402
from ultron.server.ultron_safety import redact  # noqa: E402

BASE = "http://localhost:1234/v1"
KEY = "my-private-endpoint-key"


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    brain_endpoint.reset()
    yield tmp_path
    brain_endpoint.reset()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def gets(monkeypatch):
    """Record every model-list request; answer with two models."""
    seen: list = []

    def fake_get(url, *, headers, timeout, follow_redirects):
        assert follow_redirects is False
        seen.append((url, headers))
        return httpx.Response(
            200,
            json={"data": [{"id": "b"}, {"id": "a"}, {"id": "b"}, {}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(brain_endpoint.httpx, "get", fake_get)
    return seen


@pytest.mark.parametrize(
    ("typed", "saved"),
    [
        ("http://localhost:1234", BASE),
        (" http://localhost:1234/v1/ ", BASE),
        ("http://localhost:1234/v1/chat/completions", BASE),
        ("http://localhost:1234/v1/models", BASE),
        ("https://openrouter.ai/api", "https://openrouter.ai/api/v1"),
        ("https://api.z.ai/api/paas/v4", "https://api.z.ai/api/paas/v4"),
        ("https://g.example/v1beta/openai/", "https://g.example/v1beta/openai"),
    ],
)
def test_url_is_cleaned(typed, saved):
    assert brain_endpoint.clean_url(typed) == saved


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "localhost:1234",
        "ftp://x/v1",
        "http://",
        "http://u:p@x/v1",
        "http://x/v1?k=1",
        "http://x:99999",
    ],
)
def test_bad_url_is_refused(bad):
    with pytest.raises(ValueError):
        brain_endpoint.clean_url(bad)


def test_save_survives_reload_and_never_returns_the_key(client, home):
    r = client.put(
        "/v1/ultron/endpoint",
        json={"enabled": True, "base_url": BASE, "model": "a", "api_key": KEY},
    )
    assert r.status_code == 200, r.text
    assert json.loads((home / "credentials.brain.json").read_text())["api_key"] == KEY
    got = client.get("/v1/ultron/endpoint")
    assert KEY not in r.text + got.text
    assert got.json() == {
        "enabled": True,
        "base_url": BASE,
        "model": "a",
        "has_key": True,
        "problem": None,
    }


@pytest.mark.parametrize("content", ["{oops", "[]", '{"enabled": true}', "\xff"])
def test_broken_file_means_not_configured(home, content):
    (home / "credentials.brain.json").write_bytes(content.encode("latin-1"))
    assert brain_endpoint.load()["enabled"] is False


def test_enabling_needs_a_url_and_model(client):
    r = client.put("/v1/ultron/endpoint", json={"enabled": True, "base_url": BASE})
    assert r.status_code == 400
    assert client.get("/v1/ultron/endpoint").json()["enabled"] is False


def test_disabling_keeps_the_endpoint(client):
    brain_endpoint.save(enabled=True, base_url=BASE, model="a", api_key=KEY)
    r = client.put("/v1/ultron/endpoint", json={"enabled": False}).json()
    assert (r["enabled"], r["base_url"], r["has_key"]) == (False, BASE, True)


def test_changing_the_url_drops_the_key_and_empty_removes_it():
    brain_endpoint.save(enabled=True, base_url=BASE, model="a", api_key=KEY)
    brain_endpoint.save(model="b")
    assert brain_endpoint.load()["api_key"] == KEY
    brain_endpoint.save(base_url="http://other.example/v1")
    assert brain_endpoint.load()["api_key"] == ""
    brain_endpoint.save(api_key=KEY)
    brain_endpoint.save(api_key="")
    assert brain_endpoint.load()["api_key"] == ""


def test_saved_key_only_goes_to_its_own_url(client, gets):
    brain_endpoint.save(enabled=True, base_url=BASE, model="a", api_key=KEY)
    url = "/v1/ultron/endpoint/models"
    r = client.post(url, json={"base_url": "http://localhost:1234"})
    assert r.json() == {"base_url": BASE, "models": ["a", "b"]}
    client.post(url, json={"base_url": "http://evil.example/v1"})
    client.post(url, json={"base_url": "http://new.example/v1", "api_key": "typed"})
    assert gets == [
        (f"{BASE}/models", {"Authorization": f"Bearer {KEY}"}),
        ("http://evil.example/v1/models", {}),
        ("http://new.example/v1/models", {"Authorization": "Bearer typed"}),
    ]


@pytest.mark.parametrize(
    ("answer", "words"),
    [
        (httpx.ConnectError("x"), "connect"),
        (httpx.ReadTimeout("x"), "timed out"),
        (httpx.Response(401), "key"),
        (httpx.Response(404), "type the model name"),
        (httpx.Response(302, headers={"location": "http://evil"}), "302"),
        (httpx.Response(200, text="<html>"), "model list"),
        (httpx.Response(200, json={"data": []}), "no models"),
    ],
)
def test_model_list_errors_are_plain(client, monkeypatch, answer, words):
    def fake_get(url, **_kw):
        if isinstance(answer, Exception):
            raise answer
        answer.request = httpx.Request("GET", url)
        return answer

    monkeypatch.setattr(brain_endpoint.httpx, "get", fake_get)
    r = client.post(
        "/v1/ultron/endpoint/models", json={"base_url": BASE, "api_key": KEY}
    )
    assert r.status_code == 502
    assert words in r.json()["detail"].lower()
    assert KEY not in r.text


def test_unusable_key_is_refused(client):
    r = client.put("/v1/ultron/endpoint", json={"base_url": BASE, "api_key": "a\nb"})
    assert r.status_code == 400


def test_foreign_pages_are_refused(client):
    bad = {"origin": "http://evil.example"}
    assert client.get("/v1/ultron/endpoint", headers=bad).status_code == 403
    assert client.put("/v1/ultron/endpoint", json={}, headers=bad).status_code == 403
    r = client.post("/v1/ultron/endpoint/models", json={"base_url": BASE}, headers=bad)
    assert r.status_code == 403


def test_key_is_hidden_from_tools():
    brain_endpoint.save(base_url=BASE, api_key=KEY)
    assert KEY not in redact(f"found {KEY} here")
    assert _SECRET_FILE.search("credentials.brain.json")
    assert is_sensitive_file(brain_endpoint._path())
