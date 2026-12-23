"""
Minimal client for a local Ollama server (no extra packages: uses `requests`).

Ollama runs on http://localhost:11434 once installed. The model must be pulled
first, e.g. `ollama pull qwen3:4b-instruct-2507-q4_K_M`.

The default is the non-thinking "Instruct" build of Qwen3 4B. The original hybrid
`qwen3:4b` reasons in plain text before every tool call even with thinking switched off,
which made each investigation several minutes long.
"""

import json
import os
import re
import time

import requests

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_HOST = os.environ.get("OLLAMA_URL") or "http://localhost:11434"
THINK_TAGS = re.compile(r"<think>.*?</think>", re.DOTALL)
TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
JSON_CALL = re.compile(r'\{[^{}]*"name"\s*:\s*"\w+"[^{}]*(?:\{[^{}]*\}[^{}]*)?\}')
# Output caps. A tool call needs ~50 tokens and the JSON report a few hundred. Without caps
# the model can write a 3,000-token essay mid-investigation (2+ minutes at ~20 tokens/s).
TOOL_ROUND_MAX_TOKENS = 600
REPORT_MAX_TOKENS = 1500


class OllamaClient:
    def __init__(self, model=DEFAULT_MODEL, host=DEFAULT_HOST, timeout=300,
                 temperature=0.1, num_ctx=None, keep_alive="30m", num_gpu=None,
                 tool_round_max_tokens=TOOL_ROUND_MAX_TOKENS, report_max_tokens=REPORT_MAX_TOKENS):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        # num_ctx = context size in tokens. An investigation needs about 5,000, so 4096 overflows.
        # 8192 fits on a 4 GB GPU (3.2 GB used) when all layers are there (num_gpu 99).
        # AGENT_NUM_CTX sets it everywhere.
        num_ctx = int(num_ctx or os.environ.get("AGENT_NUM_CTX") or 8192)
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        # num_gpu = how many model layers Ollama puts on the GPU. None lets Ollama decide
        # (it can be too cautious and leave part on the CPU); 99 means "all layers".
        # Set the AGENT_NUM_GPU environment variable to apply it everywhere, dashboard included.
        if num_gpu is None:
            num_gpu = os.environ.get("AGENT_NUM_GPU") or None
        if num_gpu is not None:
            self.options["num_gpu"] = int(num_gpu)
        self.tool_round_max_tokens, self.report_max_tokens = tool_round_max_tokens, report_max_tokens
        self.keep_alive = keep_alive          # keep the model loaded between calls
        self._think_supported = True
        self.call_seconds = []                # time per model call, for diagnosis
        self.call_stats = []                  # tokens and speed per call (from Ollama's timings)

    def is_available(self):
        """(ok, message): is the server running and the model pulled?"""
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=5).json()
        except requests.RequestException:
            return False, ("Ollama is not running. Start the Ollama app "
                           "(llama icon in the system tray) and try again.")
        names = {m.get("name", "") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"Model '{self.model}' not found. Run: ollama pull {self.model}"
        return True, f"Ollama ready with {self.model}"

    def chat(self, messages, tools=None, format=None):
        """One chat turn. Returns the assistant message: {'content', 'tool_calls'}."""
        max_tokens = (self.tool_round_max_tokens if tools
                      else self.report_max_tokens if format is not None else None)
        options = dict(self.options, num_predict=max_tokens) if max_tokens else self.options
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": options, "keep_alive": self.keep_alive}
        if tools:
            payload["tools"] = tools
        if format is not None:
            payload["format"] = format
        if self._think_supported:
            payload["think"] = False          # faster, and keeps output clean
        started = time.time()
        resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        self.call_seconds.append(round(time.time() - started, 1))
        if resp.status_code == 400 and "think" in resp.text.lower() and self._think_supported:
            self._think_supported = False     # older model/server: retry without it
            return self.chat(messages, tools, format)
        resp.raise_for_status()
        body = resp.json()
        message = body.get("message", {})
        content = THINK_TAGS.sub("", message.get("content") or "").strip()
        tool_calls = message.get("tool_calls") or []
        recovered = 0
        if tools and not tool_calls and content:      # the model wrote its call as text instead
            names = {t.get("function", {}).get("name") for t in tools}
            tool_calls = _tool_calls_from_text(content, names)
            recovered = len(tool_calls)
        stats = _call_stats(body, self.call_seconds[-1], message)
        stats["tool_calls_from_text"] = recovered
        self.call_stats.append(stats)
        return {"role": "assistant", "content": content, "tool_calls": tool_calls}


def _call_stats(body, seconds, message=None):
    """Ollama reports token counts and durations (in nanoseconds) with every reply."""
    message = message or {}
    def rate(count, ns):
        return round(count / (ns / 1e9), 1) if count and ns else None
    return {"seconds": seconds,
            "prompt_tokens": body.get("prompt_eval_count"),
            "output_tokens": body.get("eval_count"),
            "prompt_tokens_per_s": rate(body.get("prompt_eval_count"), body.get("prompt_eval_duration")),
            "output_tokens_per_s": rate(body.get("eval_count"), body.get("eval_duration")),
            "load_seconds": round(body.get("load_duration", 0) / 1e9, 1),
            "hit_token_limit": body.get("done_reason") == "length",
            "text_chars": len(message.get("content") or ""),
            "text_preview": (message.get("content") or "")[:300],
            "thinking_chars": len(message.get("thinking") or ""),
            "tool_calls": len(message.get("tool_calls") or [])}


def _tool_calls_from_text(text, names):
    """Tool calls the model wrote as text: <tool_call>{...}</tool_call> or a bare JSON object."""
    calls = []
    for chunk in TOOL_CALL_TAG.findall(text) or JSON_CALL.findall(text):
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or obj.get("function")
        if isinstance(name, str) and name in names:
            calls.append({"function": {"name": name,
                                       "arguments": obj.get("arguments", obj.get("parameters", {}))}})
    return calls
