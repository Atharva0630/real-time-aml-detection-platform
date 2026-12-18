"""
Minimal client for a local Ollama server (no extra packages: uses `requests`).

Ollama runs on http://localhost:11434 once installed. The model must be pulled
first, e.g. `ollama pull qwen3:4b`.
"""

import re
import time

import requests

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_HOST = "http://localhost:11434"
THINK_TAGS = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaClient:
    def __init__(self, model=DEFAULT_MODEL, host=DEFAULT_HOST, timeout=300,
                 temperature=0.1, num_ctx=4096, keep_alive="30m"):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        # num_ctx 4096 keeps a 4B model fully on a 4 GB GPU (bigger contexts spill to the CPU)
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.keep_alive = keep_alive          # keep the model loaded between calls
        self._think_supported = True
        self.call_seconds = []                # time per model call, for diagnosis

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
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": self.options, "keep_alive": self.keep_alive}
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
        message = resp.json().get("message", {})
        content = THINK_TAGS.sub("", message.get("content") or "").strip()
        return {"role": "assistant", "content": content,
                "tool_calls": message.get("tool_calls") or []}