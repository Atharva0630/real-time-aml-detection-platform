import pytest
import requests

from src.agent import llm as llm_mod
from src.agent.llm import OllamaClient


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = str(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.text)


def test_chat_sends_tools_and_strips_think(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return FakeResponse(200, {"message": {
            "content": "<think>hmm</think>Final answer",
            "tool_calls": [{"function": {"name": "get_alert_details", "arguments": {}}}]}})
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)

    reply = OllamaClient("qwen3:4b").chat([{"role": "user", "content": "hi"}], tools=[{"x": 1}])
    assert sent["model"] == "qwen3:4b" and sent["stream"] is False
    assert sent["tools"] == [{"x": 1}] and sent["think"] is False
    assert sent["options"]["num_ctx"] == 4096 and sent["keep_alive"] == "30m"
    assert reply["content"] == "Final answer"
    assert reply["tool_calls"][0]["function"]["name"] == "get_alert_details"


def test_retries_without_think_when_unsupported(monkeypatch):
    payloads = []

    def fake_post(url, json, timeout):
        payloads.append(dict(json))
        if "think" in json:
            return FakeResponse(400, {"error": "model does not support think"})
        return FakeResponse(200, {"message": {"content": "ok"}})
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)

    assert OllamaClient().chat([{"role": "user", "content": "hi"}])["content"] == "ok"
    assert "think" in payloads[0] and "think" not in payloads[1]


def test_is_available_messages(monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "get",
                        lambda url, timeout: FakeResponse(200, {"models": [{"name": "qwen3:4b"}]}))
    assert OllamaClient("qwen3:4b").is_available()[0] is True
    ok, msg = OllamaClient("qwen3:8b").is_available()
    assert not ok and "ollama pull qwen3:8b" in msg

    def down(url, timeout):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(llm_mod.requests, "get", down)
    ok, msg = OllamaClient().is_available()
    assert not ok and "not running" in msg