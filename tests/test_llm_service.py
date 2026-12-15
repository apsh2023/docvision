"""Mock the HTTP boundary so tests need neither Ollama nor network access."""

import json
from unittest.mock import Mock, patch

import pytest

from config import settings
from src.llm_service import LLMError, generate_json


def response(payload, status=200):
    result = Mock(status=status)
    result.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return result


def tags(**extra):
    return response({"models": [{"name": settings.OLLAMA_MODEL, **extra}]})


def chat(content='{"answer":42}', **extra):
    return response({
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        **extra,
    })


@pytest.fixture
def connection():
    with patch("src.llm_service.HTTPConnection") as factory:
        yield factory


def test_config_and_structured_response(connection, monkeypatch):
    monkeypatch.setattr(settings, "OLLAMA_API_URL", "http://localhost:12345")
    monkeypatch.setattr(settings, "OLLAMA_MODEL", "test:local")
    monkeypatch.setattr(settings, "OLLAMA_TIMEOUT_SECONDS", 15)
    client = connection.return_value
    client.getresponse.side_effect = [tags(), chat('{"claims":[{"page":2}],"verified":false}')]
    assert generate_json("Evidence", system_prompt="Review") == {
        "claims": [{"page": 2}], "verified": False
    }
    connection.assert_called_once_with("127.0.0.1", 12345, timeout=15)
    check, request = client.request.call_args_list
    assert check.args == ("GET", "/api/tags") and check.kwargs["body"] is None
    assert request.args == ("POST", "/api/chat")
    body = json.loads(request.kwargs["body"])
    assert body["model"] == "test:local"
    assert body["format"] == "json" and body["stream"] is False
    assert body["options"]["temperature"] == settings.OLLAMA_TEMPERATURE
    assert body["messages"] == [
        {"role": "system", "content": "Review"},
        {"role": "user", "content": "Evidence"},
    ]
    client.close.assert_called_once()


@pytest.mark.parametrize("url", [
    "https://example.org", "http://localhost.example.org", "http://localhost@example.org",
    "http://0.0.0.0:11434", "http://127.0.0.1:99999", "http://localhost:11434/path",
])
def test_nonlocal_or_invalid_endpoint(connection, monkeypatch, url):
    monkeypatch.setattr(settings, "OLLAMA_API_URL", url)
    with pytest.raises(LLMError, match="loopback"):
        generate_json("test")
    connection.assert_not_called()


@pytest.mark.parametrize("model", ["sample:cloud", "sample:8b-cloud"])
def test_cloud_model(connection, monkeypatch, model):
    monkeypatch.setattr(settings, "OLLAMA_MODEL", model)
    with pytest.raises(LLMError, match="local model"):
        generate_json("test")
    connection.assert_not_called()


@pytest.mark.parametrize("reply", [
    response({"models": []}), tags(remote_host="https://example.org"),
    tags(remote_model="other"), response({"models": None}), response({}, 307),
])
def test_no_prompt_sent_when_local_check_fails(connection, reply):
    client = connection.return_value
    client.getresponse.return_value = reply
    with pytest.raises(LLMError):
        generate_json("private input")
    client.request.assert_called_once()
    assert client.request.call_args.kwargs["body"] is None
    client.close.assert_called_once()


@pytest.mark.parametrize("failure,expected", [
    (ConnectionRefusedError(), "communicate"),
    (TimeoutError(), "timed out"),
    (response({}, 404), "unavailable"),
    (response({"error": "private input"}, 500), "HTTP 500"),
    (response({}, 307), "HTTP 307"),
    (response({"error": "private input"}), "reported an error"),
])
def test_transport_errors(connection, failure, expected):
    client = connection.return_value
    client.getresponse.side_effect = [tags(), failure]
    with pytest.raises(LLMError, match=expected) as error:
        generate_json("private input")
    assert "private input" not in str(error.value)
    assert client.request.call_count == 2
    client.close.assert_called_once()


@pytest.mark.parametrize("reply", [
    response(b"not JSON"), response({"done": True}), chat(None), chat(""),
    chat("not JSON"), chat("[]"), chat("{}"), chat('{"answer":NaN}'),
    chat(done=False), chat(done_reason="length"),
    chat(message={"role": "user", "content": "{}"}),
])
def test_invalid_response(connection, reply):
    connection.return_value.getresponse.side_effect = [tags(), reply]
    with pytest.raises(LLMError):
        generate_json("test")


def test_blank_prompt(connection):
    with pytest.raises(LLMError, match="prompt"):
        generate_json("  ")
    connection.assert_not_called()
