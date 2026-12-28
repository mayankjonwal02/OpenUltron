"""The user's own OpenAI-compatible endpoint for the Ultron brain.

One small JSON file in the Ultron home directory holds the URL, model and
optional API key, so the choice survives restarts. The key is write-only: it is
never returned, logged, or sent to any URL other than the one it was saved for.
Localhost and LAN addresses are allowed on purpose (LM Studio, vLLM, ...).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ultron.core.paths import get_config_dir
from ultron.security.file_utils import secure_write_json

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_EMPTY: dict[str, Any] = {"enabled": False, "base_url": "", "api_key": "", "model": ""}
# Paths that already name an API version: ".../v1", ".../v4", ".../v1beta/openai".
_VERSIONED = re.compile(r"/v\d+\w*(/openai)?$")

# In memory only: the current outage, and which conversations were told of it.
_problem: str | None = None
_told: set[str] = set()


def _path() -> Path:
    # "credentials.*" is what the file policy already keeps every tool away from.
    return get_config_dir() / "credentials.brain.json"


def clean_url(url: str) -> str:
    """The API base ("http://host:1234/v1") for whatever form the user pasted."""
    url = url.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 -- raises ValueError when out of range
    except ValueError:
        raise ValueError("That URL isn't valid.") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter a full URL starting with http:// or https://.")
    if "@" in parts.netloc:
        raise ValueError("Put the key in the API key field, not in the URL.")
    if parts.query or parts.fragment or re.search(r"\s", url):
        raise ValueError(
            "Enter the base URL only, for example http://localhost:1234/v1."
        )
    url = re.sub(r"/(chat/completions|models)$", "", url)
    return url if _VERSIONED.search(url) else f"{url}/v1"


def _clean_key(key: str) -> str:
    key = key.strip()
    if not re.fullmatch(r"[\x21-\x7e]*", key):
        raise ValueError("That API key contains spaces or characters a key can't have.")
    return key


def load() -> dict[str, Any]:
    """The saved endpoint. A missing or broken file means "not configured"."""
    try:
        raw = json.loads(_path().read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        cfg = {
            "enabled": raw.get("enabled") is True,
            **{k: str(raw.get(k) or "") for k in ("base_url", "api_key", "model")},
        }
        if cfg["base_url"]:
            cfg["base_url"] = clean_url(cfg["base_url"])
        cfg["api_key"] = _clean_key(cfg["api_key"])
    except FileNotFoundError:
        return dict(_EMPTY)
    except (OSError, ValueError) as exc:
        logger.warning(
            "Ignoring unreadable brain endpoint file: %s", type(exc).__name__
        )
        return dict(_EMPTY)
    cfg["enabled"] = bool(cfg["enabled"] and cfg["base_url"] and cfg["model"])
    return cfg


def save(
    *,
    enabled: bool | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> None:
    """Update the given fields. A new URL drops the old key; "" removes it."""
    with _LOCK:
        cfg = load()
        if base_url is not None:
            url = clean_url(base_url)
            if url != cfg["base_url"]:
                cfg["api_key"] = ""
            cfg["base_url"] = url
        if model is not None:
            cfg["model"] = model.strip()
        if api_key is not None:
            cfg["api_key"] = _clean_key(api_key)
        if enabled is not None:
            cfg["enabled"] = enabled
        if cfg["enabled"] and not (cfg["base_url"] and cfg["model"]):
            raise ValueError("Set the endpoint URL and choose a model first.")
        secure_write_json(_path(), cfg)
        reset()


def public() -> dict[str, Any]:
    """What the UI may see: everything except the key itself."""
    cfg = load()
    return {
        "enabled": cfg["enabled"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "has_key": bool(cfg["api_key"]),
        "problem": _problem if cfg["enabled"] else None,
    }


def auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def reason(exc: Exception) -> str:
    """A failure in plain words; never includes the URL, key or response body."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return f"it refused the API key (HTTP {code})"
        if code == 404:
            return "the URL or model wasn't found (HTTP 404)"
        if code == 429:
            return "it is rate-limited (HTTP 429)"
        return f"it returned HTTP {code}"
    if isinstance(exc, httpx.TimeoutException):
        return "it is unreachable, the connection timed out"
    if isinstance(exc, httpx.TransportError):
        return "it is unreachable, Ultron could not connect"
    if isinstance(exc, EmptyReply):
        return "it returned an empty or unreadable answer"
    return "it returned an unreadable answer"


class EmptyReply(RuntimeError):
    """The endpoint answered, but with no text and no tool call."""


def list_models(base_url: str, api_key: str | None = None) -> tuple[str, list[str]]:
    """(cleaned URL, sorted model ids). Raises ValueError with a message to show.

    With no key given, the saved key is used, but only for the URL it belongs to.
    """
    base = clean_url(base_url)
    cfg = load()
    if api_key is None:
        key = cfg["api_key"] if base == cfg["base_url"] else ""
    else:
        key = _clean_key(api_key)
    try:
        r = httpx.get(
            f"{base}/models",
            headers=auth_headers(key),
            timeout=httpx.Timeout(15.0, connect=5.0),
            follow_redirects=False,  # never carry the key to another address
        )
        if r.status_code == 404:
            raise LookupError(
                "This endpoint has no model list. You can type the model name instead."
            )
        r.raise_for_status()
        data = r.json()
    except LookupError:
        raise
    except httpx.HTTPError as exc:
        raise LookupError(f"Couldn't fetch models: {reason(exc)}.") from None
    except ValueError:
        raise LookupError("That URL answered, but not with a model list.") from None
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise LookupError("That URL answered, but not with a model list.")
    ids = {
        r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)
    }
    if not ids - {""}:
        raise LookupError("The endpoint answered, but it has no models.")
    return base, sorted(ids - {""}, key=str.lower)


# -- health --------------------------------------------------------------------


def failed(exc: Exception, local_model: str) -> str:
    """Record an outage and return the sentence that explains it."""
    global _problem
    _problem = (
        f"Your configured endpoint is failing: {reason(exc)}. "
        f"Switched to local Ollama ({local_model})."
    )
    return _problem


def recovered() -> None:
    global _problem
    _problem = None
    _told.clear()


reset = recovered


def tell_once(conv: str) -> bool:
    """True the first time a conversation hears about the current outage."""
    if conv in _told:
        return False
    _told.add(conv)
    return True
