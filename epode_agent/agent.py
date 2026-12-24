"""The agent loop.

Each step the model sees the conversation (fitted to its context window) and either answers or calls tools. Calls of one step run in
parallel (writes one at a time), every result goes back as a `tool` message, and the loop ends when the model answers without a call,
when the step limit or the deadline is reached (one last request without tools asks for the answer), or on an unrecoverable error.
The deadline bounds the model requests (each one's timeout and retries are cut to the time left, if the client takes a deadline)
and no tool is started after it; a tool that is already running ends by its own timeout. The last request gets final_answer_s.

What keeps runs from going wrong:
  * calls are read from the server's `tool_calls`, from `<tool_call>{...}</tool_call>` text, or (profile permitting) from ```python
    blocks; an unreadable call is answered with the exact format to use instead of being dropped silently;
  * the same call (same tool, same arguments) repeated `max_repeat` times gets a note that its result will not change;
  * tool errors never stop the run; they are text the model reads and acts on;
  * a reply that invents a <tool_response> instead of calling a tool is not taken as the answer; the model is told to call the tool;
  * long histories are fitted to the context: old tool outputs are shortened first, then the oldest steps are dropped, and a
    context-overflow answer from the server triggers a harder fit and a retry;
  * every event (model reply, call, result, fit, answer) goes to `on_event` and to an optional JSONL trace.
"""
from __future__ import annotations

import concurrent.futures as cf
import inspect
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .client import PROFILES, ContextOverflow, Profile
from .tools.base import Toolbox, ToolResult

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
OPEN_CALL = re.compile(r"<tool_call>\s*(\{.*)$", re.S)
CODE = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.S)
THINK = re.compile(r"<think>.*?</think>\s*", re.S)

SYSTEM = """You are an expert assistant that completes tasks by using tools. Work like a careful engineer:
- Understand the task first. Look before you change anything: list and read the relevant files.
- Make small, exact changes. Prefer edit_file over rewriting whole files; copy old_text exactly from what you read.
- Check your work: re-read changed files, run the tests or the program when there is one.
- If a tool returns an error, read it, fix the call and try again; do not repeat a failing call unchanged.
- Calls that do not depend on each other can be made together in one step.
- When the task is done, reply with a short summary of what you did and the final answer, without a tool call."""


@dataclass
class Event:
    type: str           # reply | call | result | fit | answer | error
    step: int
    data: dict
    time: float = field(default_factory=time.time)


@dataclass
class RunResult:
    answer: str
    stopped: str        # answer | truncated (the last reply was cut by the token limit) | step_limit | deadline | error
    steps: int
    calls: int
    tool_errors: int
    format_errors: int
    messages: list      # the full conversation (never shortened)
    usage: dict
    seconds: float
    changed_files: List[str] = field(default_factory=list)
    error: str = ""

    def ok(self):
        return self.stopped == "answer"


def _strip_fence(b):
    b = b.strip()
    if b.startswith("```"):
        b = b.strip("`").strip()
        if b.startswith("json"):
            b = b[4:]
    return b.strip()


def _lenient_json(s):
    """Repair the two most common slips: a trailing comma, and one closing brace too few or too many."""
    t = re.sub(r",\s*([}\]])", r"\1", s.strip())
    for cand in (t, t + "}", t[:-1] if t.endswith("}}") else None):
        if cand is None:
            continue
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def parse_calls(message, code_blocks=False):
    """(calls, problem): calls as [(id, name, arguments)], from tool_calls, <tool_call> text blocks, or ```python blocks (when
    code_blocks); problem is a message for the model when a call was written but could not be read."""
    calls, problem = [], None
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", tc)
        calls.append((tc.get("id") or "call_" + uuid.uuid4().hex[:10], fn.get("name"), fn.get("arguments", {})))
    text = message.get("content") or ""
    if not calls and "<tool_call>" in text:
        blocks = CALL.findall(text)
        m = OPEN_CALL.search(CALL.sub("", text))
        if m:
            blocks.append(m.group(1))   # a last call whose closing tag is missing (stop string or length limit)
        for b in blocks:
            b = _strip_fence(b)
            try:
                d = json.loads(b)
            except json.JSONDecodeError:
                d = _lenient_json(b)
            if not isinstance(d, dict) or not d.get("name"):
                problem = ("Your tool call could not be read. Write each call as\n<tool_call>\n{\"name\": \"TOOL\", \"arguments\": "
                           "{...}}\n</tool_call>\nwith valid JSON (escape quotes and line breaks inside strings).")
                continue
            args = d.get("arguments", d.get("parameters", {}))
            calls.append(("call_" + uuid.uuid4().hex[:10], d["name"], args))
    if not calls and code_blocks:
        blocks = [b for b in CODE.findall(text) if b.strip()]
        if blocks:
            calls.append(("call_" + uuid.uuid4().hex[:10], "python", {"code": blocks[-1]}))
    return calls, problem


def strip_calls(text):
    t = THINK.sub("", text or "")
    t = CALL.sub("", t)
    return OPEN_CALL.sub("", t).strip()


def estimate_tokens(messages) -> int:
    """Conservative token estimate (about 3 characters per token for code and English, 1 per CJK character)."""
    n = 0
    for m in messages:
        c = m.get("content") or ""
        cjk = sum(1 for ch in c if "\u4e00" <= ch <= "\u9fff")
        n += (len(c) - cjk) / 3.0 + cjk + 8
        for tc in m.get("tool_calls") or []:
            n += len(json.dumps(tc.get("function", {}))) / 3.0 + 8
    return int(n)


class Agent:
    def __init__(self, model, toolbox: Toolbox, system: Optional[str] = SYSTEM, profile=None, max_steps: int = 30,
                 max_parallel: int = 8, max_repeat: int = 3, deadline_s: Optional[float] = None, on_event: Optional[Callable] = None,
                 trace: Optional[str] = None, name: str = "agent", run_code_blocks: Optional[bool] = None,
                 send_schemas: Optional[bool] = None):
        self.model, self.system, self.name = model, system, name
        p = profile if profile is not None else getattr(model, "profile", None) or PROFILES["native"]
        self.profile: Profile = PROFILES[p] if isinstance(p, str) else p
        ts = self.profile.toolset
        self.toolbox = toolbox.subset(names=[n for n in toolbox.names() if n in ts or toolbox.tools[n].kind == "agent"]) if ts else toolbox
        self.max_steps, self.max_parallel, self.max_repeat, self.deadline_s = max_steps, max_parallel, max_repeat, deadline_s
        self.final_answer_s = 60.0          # after the deadline: the time the last request (asking for the answer) may take
        try:
            params = inspect.signature(model).parameters
            self._takes_deadline = "deadline" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            self._takes_deadline = False
        self.on_event, self.trace_path = on_event, trace
        self.code_blocks = self.profile.code_blocks if run_code_blocks is None else run_code_blocks
        self.send_schemas = self.profile.send_schemas if send_schemas is None else send_schemas
        self._trace_lock = threading.Lock()
        self._schema_tokens = 0

    # ------------------------------------------------------------ events
    def _emit(self, type_, step, **data):
        ev = Event(type_, step, data)
        if self.on_event:
            try:
                self.on_event(self, ev)
            except Exception:       # a broken display must not stop the run
                pass
        if self.trace_path:
            with self._trace_lock, open(self.trace_path, "a") as f:
                f.write(json.dumps({"agent": self.name, "type": type_, "step": step, "time": ev.time, **data}, ensure_ascii=False,
                                   default=str) + "\n")

    # ------------------------------------------------------------ context
    def _budget(self):
        return max(1024, self.profile.context_tokens - self.profile.max_tokens - 256 - self._schema_tokens)

    def _fit(self, messages, budget):
        """A copy of messages that fits `budget` tokens: old tool outputs shortened first, then the oldest steps dropped."""
        if estimate_tokens(messages) <= budget:
            return messages, None
        msgs = [dict(m) for m in messages]
        head = 0
        while head < len(msgs) and head < 2 and msgs[head]["role"] in ("system", "user"):
            head += 1                                   # the system prompt and the task stay
        tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
        for i in tool_idx[:-2]:
            c = msgs[i].get("content") or ""
            if len(c) > 400:
                msgs[i]["content"] = c[:300] + "\n... [output shortened to save context; call the tool again if you need it]"
        if estimate_tokens(msgs) <= budget:
            return msgs, "shortened old tool outputs"
        groups, i = [], head                            # whole steps: an assistant message and the tool results that answer it
        while i < len(msgs):
            j = i + 1
            while j < len(msgs) and msgs[j]["role"] == "tool":
                j += 1
            groups.append((i, j))
            i = j
        dropped = 0
        while len(groups) > 2 and estimate_tokens(msgs[:head] + [m for a, b in groups for m in msgs[a:b]]) > budget:
            groups.pop(0)
            dropped += 1
        kept = [m for a, b in groups for m in msgs[a:b]]
        note = {"role": "user", "content": f"[{dropped} earlier step(s) were removed to fit the context. Files you changed keep their "
                                           "changes; re-read anything you need.]"}
        out = msgs[:head] + [note] + kept
        if estimate_tokens(out) > budget:              # last resort: shorten what is left
            for m in out[head + 1:]:
                if m["role"] in ("tool", "assistant") and len(m.get("content") or "") > 600:
                    m["content"] = m["content"][:500] + "\n... [shortened]"
        return out, f"removed {dropped} old step(s)"

    def _request(self, messages, step, tools, deadline=None):
        budget = self._budget()
        for _ in range(3):
            fitted, how = self._fit(messages, budget)
            if how:
                self._emit("fit", step, how=how, tokens=estimate_tokens(fitted), budget=budget)
            try:
                if deadline is not None and self._takes_deadline:
                    return self.model(fitted, tools=tools, deadline=deadline)
                return self.model(fitted, tools=tools)
            except ContextOverflow:
                budget = int(budget * 0.6)
                self._emit("fit", step, how="the server reported a context overflow; fitting harder", budget=budget)
        raise ContextOverflow("the conversation does not fit the context window")

    # ------------------------------------------------------------ run
    def _messages(self, task, history):
        hint = ("\n\n" + self.profile.task_hint) if self.profile.task_hint else ""
        msgs = []
        if self.system and self.profile.system_role == "system":
            msgs.append({"role": "system", "content": self.system})
            msgs += list(history or [])
            msgs.append({"role": "user", "content": task + hint})
        elif self.system and self.profile.system_role == "user":
            msgs += list(history or [])
            msgs.append({"role": "user", "content": self.system + "\n\n" + task + hint})
        else:
            msgs += list(history or [])
            msgs.append({"role": "user", "content": task + hint})
        return msgs

    def _run_calls(self, calls, step, counts, deadline=None):
        """Run the calls of one reply (in parallel up to max_parallel). Each call checks the deadline when it is about to start: one
        that would start after it is not run and returns an error result instead."""
        lock = threading.Lock()

        def one(c):
            cid, name, args = c
            if deadline is not None and time.time() >= deadline:
                self._emit("call", step, id=cid, name=name, arguments=args, skipped="deadline")
                return ToolResult(name, args, "error: not run, the run's deadline had passed", False)
            key = name + (args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str))
            with lock:
                counts[key] = counts.get(key, 0) + 1
                n = counts[key]
            self._emit("call", step, id=cid, name=name, arguments=args)
            if n > self.max_repeat:
                r = ToolResult(name, args, f"error: you already made this exact call {n - 1} times and the result will not change; "
                                           "try a different approach or give your answer", False)
            else:
                r = self.toolbox.call(name, args)
            self._emit("result", step, id=cid, name=name, ok=r.ok, text=r.text, seconds=round(r.seconds, 3))
            return r
        if len(calls) == 1 or self.max_parallel <= 1:
            return [one(c) for c in calls]
        with cf.ThreadPoolExecutor(min(self.max_parallel, len(calls))) as ex:
            return list(ex.map(one, calls))

    def run(self, task: str, history: Optional[list] = None) -> RunResult:
        t0 = time.time()
        ws = getattr(self.toolbox, "workspace", None)
        j0 = len(ws.journal) if ws else 0
        tools = self.toolbox.schemas(compact=self.profile.compact_schemas) if self.send_schemas else None
        self._schema_tokens = int(len(json.dumps(tools)) / 3.0) if tools else 0
        messages = self._messages(task, history)
        n_calls = tool_err = fmt_err = 0
        counts = {}
        stopped, answer, error = "step_limit", "", ""
        u0 = dict(getattr(self.model, "usage", {}) or {})
        step = 0
        try:
            dl = t0 + self.deadline_s if self.deadline_s else None
            for step in range(1, self.max_steps + 1):
                if dl is not None and time.time() >= dl:
                    stopped = "deadline"
                    break
                try:
                    msg = self._request(messages, step, tools, dl)
                except Exception:
                    if dl is not None and time.time() >= dl:          # the request ran into the deadline: stop, then ask for the answer
                        stopped = "deadline"
                        break
                    raise
                text = msg.get("content") or ""
                calls, problem = parse_calls(msg, self.code_blocks and "python" in self.toolbox)
                self._emit("reply", step, text=text, calls=len(calls), finish=msg.get("finish_reason"))
                if not calls and problem:
                    fmt_err += 1
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "user", "content": problem})
                    continue
                if not calls and "<tool_response>" in text and step < self.max_steps and fmt_err < 3:
                    fmt_err += 1          # the model wrote a tool result itself instead of calling the tool
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "user", "content": "Do not write <tool_response> yourself: tool results come only from real "
                                                                "tool calls. Call the tool you need and wait for its result, or give your "
                                                                "final answer based on results you have actually seen."})
                    continue
                if not calls:
                    if msg.get("finish_reason") == "length" and step < self.max_steps:
                        fmt_err += 1
                        messages.append({"role": "assistant", "content": text})
                        messages.append({"role": "user", "content": "Your reply was cut off by the length limit. Continue from where it "
                                                                    "stopped; if you were writing a large file, write it in parts."})
                        continue
                    # a reply cut by the token limit at the last step is not a finished answer
                    answer, stopped = strip_calls(text), ("truncated" if msg.get("finish_reason") == "length" else "answer")
                    messages.append({"role": "assistant", "content": answer})
                    break
                messages.append({"role": "assistant", "content": strip_calls(text),
                                 "tool_calls": [{"id": i, "type": "function",
                                                 "function": {"name": n, "arguments": a if isinstance(a, str) else
                                                              json.dumps(a, ensure_ascii=False)}} for i, n, a in calls]})
                if dl is not None and time.time() >= dl:          # no tool is started after the deadline
                    messages.pop()
                    stopped = "deadline"
                    break
                for (cid, name, _), r in zip(calls, self._run_calls(calls, step, counts, dl)):
                    n_calls += 1
                    tool_err += not r.ok
                    messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": r.text})
            if stopped not in ("answer", "truncated"):
                messages.append({"role": "user", "content": "Stop using tools now and give your final answer: what you did, what is left, "
                                                            "and the result."})
                msg = self._request(messages, step, None, None if dl is None else max(time.time(), dl) + self.final_answer_s)
                answer = strip_calls(msg.get("content"))
                messages.append({"role": "assistant", "content": answer})
        except Exception as e:      # the run ends; its record is kept
            stopped, error = "error", f"{type(e).__name__}: {e}"
            self._emit("error", step, error=error)
        u1 = getattr(self.model, "usage", {}) or {}
        usage = {k: u1.get(k, 0) - u0.get(k, 0) for k in u1}
        changed = sorted({c.path for c in ws.journal[j0:]}) if ws else []
        self._emit("answer", step, answer=answer, stopped=stopped)
        return RunResult(answer, stopped, step, n_calls, tool_err, fmt_err, messages, usage, round(time.time() - t0, 2), changed, error)
