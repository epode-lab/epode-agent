"""The agent loop: the model sees the task and the tool signatures, may answer or call tools, sees the results, and repeats until it
answers without a call or the step limit is reached.

Works with any OpenAI-compatible server that serves an Epode chat model with the Epode chat template and a Hermes tool parser
(vLLM: `--chat-template chat_template.jinja --enable-auto-tool-choice --tool-call-parser hermes`). If the server returns the calls as
text instead (no parser), the `<tool_call>{...}</tool_call>` blocks are read from the reply here.
"""
import json
import re
import time
import uuid

import requests

CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
CODE = re.compile(r"```(?:python|py)\n(.*?)```", re.S)
SYSTEM = ("You are a careful assistant that can use tools. Think about what you need, call a tool when it helps (for example run Python "
          "to compute or check something), read its result, and then give the final answer. When you are done, answer without a tool call.")


class ChatClient:
    """Minimal OpenAI-compatible chat client (stdlib + requests). stop_token_ids defaults to the Epode end tokens."""

    def __init__(self, url="http://127.0.0.1:8401/v1", model="odyssey-chat", temperature=0.0, max_tokens=1024, stop_token_ids=(9, 0, 4),
                 timeout=600, api_key=None):
        self.url, self.model, self.temperature, self.max_tokens = url.rstrip("/"), model, temperature, max_tokens
        self.stop_token_ids, self.timeout, self.api_key = list(stop_token_ids or []), timeout, api_key

    def __call__(self, messages, tools=None):
        body = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens)
        if tools:
            body["tools"] = tools
        if self.stop_token_ids:
            body["stop_token_ids"] = self.stop_token_ids
        h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        for attempt in range(3):
            try:
                r = requests.post(self.url + "/chat/completions", json=body, headers=h, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))


def parse_calls(message):
    """Tool calls of a reply as [(id, name, arguments_dict_or_str)], from the server's tool_calls or from <tool_call> blocks in the text."""
    calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", tc)
        calls.append((tc.get("id") or uuid.uuid4().hex[:12], fn.get("name"), fn.get("arguments", {})))
    if not calls and message.get("content"):
        for blk in CALL.findall(message["content"]):
            try:
                d = json.loads(blk)
            except json.JSONDecodeError:
                continue
            calls.append((uuid.uuid4().hex[:12], d.get("name"), d.get("arguments", {})))
    return calls


def strip_calls(text):
    return CALL.sub("", text or "").strip()


class Agent:
    def __init__(self, model, toolbox, system=SYSTEM, max_steps=8, max_calls_per_step=4, run_code_blocks=True, send_schemas=True):
        """run_code_blocks: when a reply has no tool call but contains a ```python block and the toolbox has the python tool, run the
        block as if the model had called python, and give the output back (models not yet trained on the call format still get to
        use the interpreter). Each distinct block runs once.
        send_schemas: put the tool signatures in the request. False = code-block mode only (the model is told in the system prompt
        that ```python blocks are run); small chat models that answer tersely when a tool list is present do better this way."""
        self.model, self.toolbox, self.system = model, toolbox, system
        self.max_steps, self.max_calls_per_step, self.run_code_blocks = max_steps, max_calls_per_step, run_code_blocks
        self.send_schemas = send_schemas

    def run(self, task, history=None):
        """Returns dict(answer, steps, calls, messages, stopped) where stopped is 'answer' or 'step_limit'."""
        messages = ([{"role": "system", "content": self.system}] if self.system else []) + list(history or []) + [{"role": "user", "content": task}]
        n_calls, ran = 0, set()
        for step in range(1, self.max_steps + 1):
            msg = self.model(messages, tools=self.toolbox.schemas() if self.send_schemas else None)
            calls = parse_calls(msg)[:self.max_calls_per_step]
            if not calls and self.run_code_blocks and "python" in self.toolbox.tools and step < self.max_steps:
                blocks = [b for b in CODE.findall(msg.get("content") or "") if b.strip() and b not in ran]
                if blocks:
                    ran.add(blocks[-1])
                    calls = [(uuid.uuid4().hex[:12], "python", {"code": blocks[-1]})]
            if not calls:
                answer = strip_calls(msg.get("content"))
                messages.append({"role": "assistant", "content": answer})
                return dict(answer=answer, steps=step, calls=n_calls, messages=messages, stopped="answer")
            messages.append({"role": "assistant", "content": strip_calls(msg.get("content")),
                             "tool_calls": [{"id": i, "type": "function", "function": {"name": n,
                                             "arguments": a if isinstance(a, str) else json.dumps(a)}} for i, n, a in calls]})
            for i, n, a in calls:
                n_calls += 1
                messages.append({"role": "tool", "tool_call_id": i, "name": n, "content": self.toolbox.call(n, a)})
        final = self.model(messages)  # out of steps: one last answer without tools
        answer = strip_calls(final.get("content"))
        messages.append({"role": "assistant", "content": answer})
        return dict(answer=answer, steps=self.max_steps, calls=n_calls, messages=messages, stopped="step_limit")
