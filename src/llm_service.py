"""Local-only Ollama chat with one structured JSON response per request."""

import json
import math
import re
from contextlib import closing
from http.client import HTTPConnection, HTTPException

from config import settings


class LLMError(RuntimeError):
    """A configuration, transport or response failure safe to display."""


def _connection() -> HTTPConnection:
    url = settings.OLLAMA_API_URL
    match = re.fullmatch(r"http://(localhost|127\.0\.0\.1)(?::([0-9]{1,5}))?/?", url)
    if not match or not 1 <= int(match[2] or 80) <= 65535:
        raise LLMError("Ollama requires a local HTTP loopback URL.")
    timeout = settings.OLLAMA_TIMEOUT_SECONDS
    if not math.isfinite(timeout) or timeout <= 0:
        raise LLMError("Ollama timeout must be a positive number.")
    # Connect directly to loopback. No DNS, environment proxies or redirect handling.
    return HTTPConnection("127.0.0.1", int(match[2] or 80), timeout=timeout)


def _reject_constant(value: str) -> None:
    raise ValueError("Non-standard JSON number")


def _json_object(data: bytes | str) -> dict:
    try:
        value = json.loads(data, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise LLMError("Invalid JSON response from Ollama.") from None
    if not isinstance(value, dict) or not value:
        raise LLMError("Expected a non-empty JSON object from Ollama.")
    return value


def _request(connection: HTTPConnection, path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if body is not None else "GET"
    connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status == 404:
        raise LLMError("Ollama model or API endpoint unavailable.")
    if response.status != 200:
        raise LLMError(f"Ollama request failed (HTTP {response.status}).")
    result = _json_object(response.read())
    if "error" in result:
        raise LLMError("Ollama reported an error.")
    return result


def _require_local_model(connection: HTTPConnection, model: str) -> None:
    # Inspect raw tags before sending content, including Ollama's remote markers.
    models = _request(connection, "/api/tags").get("models")
    if not isinstance(models, list):
        raise LLMError("Invalid Ollama model list.")
    installed = next(
        (m for m in models if isinstance(m, dict) and m.get("name") == model), None
    )
    if not installed or installed.get("remote_host") or installed.get("remote_model"):
        raise LLMError("Configured model unavailable locally.")


def embed_texts(texts: list[str], *, model: str) -> list:
    """Embed a batch locally. Reject oversized inputs instead of clipping evidence."""
    if not model or model.lower().endswith(("-cloud", ":cloud")):
        raise LLMError("Select an installed local embedding model.")
    try:
        with closing(_connection()) as connection:
            _require_local_model(connection, model)
            result = _request(connection, "/api/embed", {
                "model": model, "input": texts, "truncate": False,
            })
    except TimeoutError:
        raise LLMError("Local embedding request timed out.") from None
    except (OSError, HTTPException):
        raise LLMError("Cannot communicate with the local embedding model.") from None
    vectors = result.get("embeddings")
    if result.get("model") != model or not isinstance(vectors, list) or len(vectors) != len(texts):
        raise LLMError("Unexpected model or embedding count.")
    return vectors


def generate_json(prompt: str, *, system_prompt: str = "", response_schema: dict | None = None) -> dict:
    """Send a single independent chat to an installed local model."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMError("A non-empty prompt is required.")
    model = settings.OLLAMA_MODEL
    if not model or model.lower().endswith(("-cloud", ":cloud")):
        raise LLMError("Select an installed local model.")
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        with closing(_connection()) as connection:
            _require_local_model(connection, model)
            result = _request(connection, "/api/chat", {
                "model": model,
                "messages": messages,
                "format": response_schema or "json",
                "stream": False,
                "options": {"temperature": settings.OLLAMA_TEMPERATURE},
            })
    except TimeoutError:
        raise LLMError("Local Ollama request timed out.") from None
    except (OSError, HTTPException):
        raise LLMError("Cannot communicate with Ollama. Check the local runtime.") from None

    if result.get("done") is not True or result.get("done_reason") not in (None, "stop"):
        raise LLMError("Ollama returned an incomplete response.")
    message = result.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise LLMError("Invalid Ollama assistant message.")
    content = message.get("content")
    if not isinstance(content, str):
        raise LLMError("Missing Ollama response content.")
    return _json_object(content)
