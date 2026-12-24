"""OpenAI-compatible chat client and model profiles.

A profile says how a model should be prompted: where the system prompt goes, whether tool signatures are sent, which stop tokens to
use, and how long its context is. The harness then works the same way for every model; only the profile changes.
"""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import requests


class ContextOverflow(Exception):
    """The request did not fit the model's context window."""


class ModelError(Exception):
    """The server refused the request for a reason that retrying will not fix."""


@dataclass
class Profile:
    name: str
    system_role: str = "system"       # "system": a system message; "user": put it in front of the first user message; "none": drop it
    send_schemas: bool = True         # send the tool signatures (native tool calling)
    code_blocks: bool = True          # run ```python blocks of replies that make no call
    stop_token_ids: List[int] = field(default_factory=list)
    context_tokens: int = 32768       # context window of the served model
    max_tokens: int = 2048            # reply budget per step
    task_hint: str = ""               # appended to the task (for models that need the code-block convention spelled out)
    extra: dict = field(default_factory=dict)   # merged into every request (e.g. chat_template_kwargs)
    toolset: Optional[tuple] = None   # only these tools are offered (None = all enabled tools)
    compact_schemas: bool = False     # short tool descriptions (small context windows)


CORE_TOOLS = ("read_file", "list_files", "grep", "write_file", "edit_file", "run_command", "python")


PROFILES = {
    # Any model with native tool calling behind vLLM / SGLang / a hosted API (Qwen, Llama, Mistral, GPT, ...).
    "native": Profile("native"),
    # Qwen3.x served by vLLM with --tool-call-parser hermes (or qwen3 parsers); thinking off for fast agent steps.
    "qwen": Profile("qwen", context_tokens=65536, extra={"chat_template_kwargs": {"enable_thinking": False}}),
    "qwen-think": Profile("qwen-think", context_tokens=65536, max_tokens=8192),
    # Epode chat models after agent post-training: native calls through the Epode chat template (Hermes format), end tokens 9 0 4.
    "epode": Profile("epode", stop_token_ids=[9, 0, 4], context_tokens=4096, max_tokens=1024, toolset=CORE_TOOLS, compact_schemas=True),
    "epode-16k": Profile("epode-16k", stop_token_ids=[9, 0, 4], context_tokens=16384, max_tokens=2048),
    # Odyssey r003 (no agent training): a system prompt or a tool list makes it answer tersely, so neither is sent; it may run Python
    # through ```python blocks, which the task hint announces.
    "odyssey-r003": Profile("odyssey-r003", system_role="none", send_schemas=False, stop_token_ids=[9, 0, 4], context_tokens=4096,
                            max_tokens=768, task_hint=("You may write a short Python program in a ```python block that prints the "
                                                       "result; it will be run and you will see its output before you answer.")),
}


class DeadlineExceeded(TimeoutError):
    """The run's deadline passed while a model request was waiting or due."""


class ChatClient:
    """POST /chat/completions with retries. Thread-safe; `usage` sums the token counts the server reports."""

    def __init__(self, url="http://127.0.0.1:8000/v1", model="odyssey-chat", profile="native", temperature=0.0, max_tokens=None,
                 timeout=600, api_key=None, retries=4, seed=None, **extra):
        self.url, self.model = url.rstrip("/"), model
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.temperature, self.timeout, self.api_key, self.retries, self.seed = temperature, timeout, api_key, retries, seed
        self.max_tokens = max_tokens or self.profile.max_tokens
        self.extra = {**self.profile.extra, **extra}
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
        self._lock = threading.Lock()
        self.session = requests.Session()

    def __call__(self, messages, tools=None, max_tokens=None, temperature=None, deadline=None):
        """One chat completion. deadline: a time.time() value after which no request is started or waited for: each attempt's
        timeout is cut to the time left, and no retry starts once it has passed (the last error is raised)."""
        body = dict(model=self.model, messages=messages, temperature=self.temperature if temperature is None else temperature,
                    max_tokens=max_tokens or self.max_tokens, **self.extra)
        if tools:
            body["tools"] = tools
        if self.profile.stop_token_ids:
            body["stop_token_ids"] = self.profile.stop_token_ids
        if self.seed is not None:
            body["seed"] = self.seed
        h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last = None
        for attempt in range(self.retries + 1):
            timeout = self.timeout
            if deadline is not None:
                left = deadline - time.time()
                if left <= 0:
                    raise last or DeadlineExceeded("the deadline passed before the request was sent")
                timeout = min(timeout, left)
            try:
                r = self.session.post(self.url + "/chat/completions", json=body, headers=h, timeout=timeout)
            except requests.RequestException as e:          # connection refused, reset, time-out: retry
                last = e
            else:
                if r.status_code == 200:
                    d = r.json()
                    u = d.get("usage") or {}
                    with self._lock:
                        self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                        self.usage["completion_tokens"] += u.get("completion_tokens", 0)
                        self.usage["requests"] += 1
                    ch = d["choices"][0]
                    msg = dict(ch.get("message") or {})
                    msg["finish_reason"] = ch.get("finish_reason")
                    return msg
                text = r.text[:500]
                if r.status_code == 400 and any(k in text.lower() for k in ("context length", "maximum context", "too long", "max_tokens")):
                    raise ContextOverflow(text)
                if r.status_code in (400, 401, 403, 404, 422):
                    raise ModelError(f"HTTP {r.status_code}: {text}")
                last = ModelError(f"HTTP {r.status_code}: {text}")      # 429 / 5xx: retry
            if attempt < self.retries:
                pause = min(30, 1.5 * 2 ** attempt) * (0.75 + 0.5 * random.random())
                if deadline is not None and time.time() + pause >= deadline:
                    break                                   # no time left for another attempt
                time.sleep(pause)
        raise last

    def stats(self):
        return dict(self.usage)


class ScriptedModel:
    """A model that replays given replies (for tests and examples). Each reply is a dict message or a plain string."""

    def __init__(self, replies, profile="native"):
        self.replies = list(replies)
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.seen = []
        self._lock = threading.Lock()

    def __call__(self, messages, tools=None, max_tokens=None, temperature=None):
        with self._lock:
            self.seen.append((json.loads(json.dumps(messages)), tools))
            if not self.replies:
                return {"role": "assistant", "content": "(script ended)"}
            r = self.replies.pop(0)
        return {"role": "assistant", "content": r} if isinstance(r, str) else dict(r)
