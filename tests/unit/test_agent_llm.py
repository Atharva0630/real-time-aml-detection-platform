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
    monkeypatch.delenv("AGENT_NUM_CTX", raising=False)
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
    assert sent["options"]["num_ctx"] == 8192 and sent["keep_alive"] == "30m"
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

def test_num_gpu_only_sent_when_set(monkeypatch):
    monkeypatch.delenv("AGENT_NUM_GPU", raising=False)
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json["options"])
        return FakeResponse(200, {"message": {"content": "ok"}})
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)

    OllamaClient().chat([{"role": "user", "content": "hi"}])
    OllamaClient(num_gpu=99).chat([{"role": "user", "content": "hi"}])
    assert "num_gpu" not in sent[0]                            # default: Ollama decides
    assert sent[1]["num_gpu"] == 99


def test_call_stats_record_tokens_and_speed(monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda url, json, timeout: FakeResponse(200, {
        "message": {"content": "ok"}, "prompt_eval_count": 2000, "prompt_eval_duration": 2_000_000_000,
        "eval_count": 100, "eval_duration": 4_000_000_000, "load_duration": 500_000_000}))
    client = OllamaClient()
    client.chat([{"role": "user", "content": "hi"}])
    st = client.call_stats[0]
    assert st["prompt_tokens"] == 2000 and st["prompt_tokens_per_s"] == 1000.0
    assert st["output_tokens"] == 100 and st["output_tokens_per_s"] == 25.0 and st["load_seconds"] == 0.5


def test_num_gpu_from_environment(monkeypatch):
    monkeypatch.setenv("AGENT_NUM_GPU", "99")
    assert OllamaClient().options["num_gpu"] == 99            # dashboard picks it up too
    assert OllamaClient(num_gpu=20).options["num_gpu"] == 20   # an explicit value wins


def test_output_caps_per_kind_of_call(monkeypatch):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json["options"])
        return FakeResponse(200, {"message": {"content": "ok"}, "done_reason": "length"})
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)

    client = OllamaClient()
    client.chat([{"role": "user", "content": "hi"}], tools=[{"x": 1}])
    client.chat([{"role": "user", "content": "hi"}], format={"type": "object"})
    client.chat([{"role": "user", "content": "hi"}])
    assert sent[0]["num_predict"] == llm_mod.TOOL_ROUND_MAX_TOKENS
    assert sent[1]["num_predict"] == llm_mod.REPORT_MAX_TOKENS
    assert "num_predict" not in sent[2]
    assert "num_predict" not in client.options                 # the shared options are not changed
    assert client.call_stats[0]["hit_token_limit"] is True


def test_num_ctx_default_and_environment(monkeypatch):
    monkeypatch.delenv("AGENT_NUM_CTX", raising=False)
    assert OllamaClient().options["num_ctx"] == 8192
    assert OllamaClient().model == "qwen3:4b-instruct-2507-q4_K_M"
    monkeypatch.setenv("AGENT_NUM_CTX", "4096")
    assert OllamaClient().options["num_ctx"] == 4096
    assert OllamaClient(num_ctx=2048).options["num_ctx"] == 2048


def test_tool_calls_written_as_text_are_recovered(monkeypatch):
    text = ('I will check the loop first.\n<tool_call>\n{"name": "check_money_loop", "arguments": '
            '{"account_a": "1_A", "account_b": "2_B"}}\n</tool_call>')
    monkeypatch.setattr(llm_mod.requests, "post",
                        lambda url, json, timeout: FakeResponse(200, {"message": {"content": text}}))
    client = OllamaClient()
    tools = [{"type": "function", "function": {"name": "check_money_loop"}}]
    reply = client.chat([{"role": "user", "content": "hi"}], tools=tools)
    assert reply["tool_calls"] == [{"function": {"name": "check_money_loop",
                                                 "arguments": {"account_a": "1_A", "account_b": "2_B"}}}]
    assert client.call_stats[0]["tool_calls_from_text"] == 1

    bare = 'Calling {"name": "check_money_loop", "arguments": {"account_a": "1_A"}} now'
    assert llm_mod._tool_calls_from_text(bare, {"check_money_loop"})[0]["function"]["arguments"] == {"account_a": "1_A"}
    assert llm_mod._tool_calls_from_text('{"name": "delete_all"}', {"check_money_loop"}) == []
    assert client.chat([{"role": "user", "content": "hi"}])["tool_calls"] == []    # no tools offered
