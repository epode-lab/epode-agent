"""Tools, the toolbox that runs them, and the permission policy.

A tool is a Python function plus a JSON-schema description. Every tool has a *kind*, which the policy checks before it runs:

  read   reads the workspace or computes something (never changes state)
  write  changes files in the workspace (every change is journaled and can be undone)
  exec   runs code or shell commands (a subprocess with the user's own rights: not confined to the workspace, not a sandbox)
  net    reaches the network
  agent  starts another agent (multi-agent delegation)

Only `read` is allowed by default. A policy that allows `exec` gives the model everything the user account can do.

`Toolbox.call` never raises: unknown tools, bad JSON, missing or mistyped arguments, refused permissions, time-outs and exceptions all
come back as an error text the model can read and recover from. Long outputs are cut in the middle (head and tail kept) so one
result cannot fill the model's context.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

KINDS = ("read", "write", "exec", "net", "agent")
_MISSING = object()
_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


@dataclass
class Param:
    type: str
    description: str
    default: Any = _MISSING
    enum: Optional[list] = None
    items: Optional[dict] = None

    @property
    def required(self):
        return self.default is _MISSING

    def schema(self):
        s = {"type": self.type, "description": self.description}
        if self.enum:
            s["enum"] = list(self.enum)
        if self.type == "array":
            s["items"] = self.items or {"type": "string"}
        if not self.required and self.default is not None:
            s["default"] = self.default
        return s


@dataclass
class Tool:
    fn: Callable
    name: str
    description: str
    params: Dict[str, Param]
    kind: str = "read"

    def schema(self, compact=False):
        """compact: first sentence of each description, short parameter descriptions, no defaults (for small context windows)."""
        if compact:
            props = {}
            for k, p in self.params.items():
                d = p.schema()
                d.pop("default", None)
                d["description"] = _first(d["description"], 60)
                props[k] = d
            desc = _first(self.description, 120)
        else:
            props, desc = {k: p.schema() for k, p in self.params.items()}, self.description
        return {"type": "function", "function": {"name": self.name, "description": desc,
                                                 "parameters": {"type": "object", "properties": props,
                                                                "required": [k for k, p in self.params.items() if p.required]}}}


def _first(text, n):
    t = text.split(". ")[0].strip()
    t = t if t.endswith(".") else t + "."
    return t if len(t) <= n else t[:n - 3].rstrip() + "..."


def tool(description, kind="read", name=None, **params):
    """Decorator. Each argument is (type, description) for a required one or (type, description, default) for an optional one, or a
    Param. Example: @tool("Read a file.", path=("string", "file path"), offset=("integer", "first line", 1))"""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")

    def wrap(fn):
        ps = {}
        for k, v in params.items():
            if isinstance(v, Param):
                ps[k] = v
            elif len(v) == 2:
                ps[k] = Param(v[0], v[1])
            else:
                ps[k] = Param(v[0], v[1], v[2])
        return Tool(fn, name or fn.__name__, description, ps, kind)
    return wrap


@dataclass
class Policy:
    """Which tool kinds may run. The default allows reading only: writing, running code, the network and delegation have to be named.
    `ask(tool_name, kind, arguments) -> bool` is consulted for the kinds in `confirm` (for example an interactive prompt); without it
    those calls are refused."""
    allow: Iterable[str] = ("read",)
    confirm: Iterable[str] = ()
    ask: Optional[Callable[[str, str, dict], bool]] = None

    def __post_init__(self):
        self.allow, self.confirm = tuple(self.allow), tuple(self.confirm)
        unknown = [k for k in self.allow + self.confirm if k not in KINDS]
        if unknown:
            raise ValueError(f"unknown tool kind(s) {', '.join(map(repr, unknown))}; the kinds are {', '.join(KINDS)}")

    def check(self, t: Tool, args: dict) -> Optional[str]:
        if t.kind not in set(self.allow):
            return f"error: permission denied: '{t.name}' is a {t.kind} tool and {t.kind} tools are not enabled in this session"
        if t.kind in set(self.confirm):
            if self.ask is None or not self.ask(t.name, t.kind, args):
                return f"error: the user declined the call to '{t.name}'"
        return None


READ_ONLY = Policy(allow=("read",))


@dataclass
class ToolResult:
    name: str
    arguments: Any
    text: str
    ok: bool
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)


def clip(text: str, max_chars: int) -> str:
    """Keep the head and the tail of a long text, with a note of how much was cut."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return text[:head] + f"\n... [{len(text) - max_chars} characters cut] ...\n" + text[-tail:]


def _coerce(p: Param, v):
    """Accept what models commonly send: numbers as strings, booleans as strings, a single string for an array."""
    if p.type == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v)
    if p.type == "number" and isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    if p.type == "integer" and isinstance(v, float) and v.is_integer():
        return int(v)
    if p.type == "boolean" and isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    if p.type == "array" and isinstance(v, str):
        try:
            j = json.loads(v)
            if isinstance(j, list):
                return j
        except json.JSONDecodeError:
            pass
        return [v]
    return v


class Toolbox:
    def __init__(self, tools: Iterable[Tool] = (), policy: Optional[Policy] = None, max_output_chars: int = 8000):
        self.tools: Dict[str, Tool] = {}
        for t in tools:
            self.add(t)
        self.policy = policy or Policy()
        self.max_output_chars = max_output_chars
        self.lock = threading.RLock()       # write tools of parallel calls run one at a time
        self.workspace = None               # set by default_toolbox when there is a workspace

    def add(self, t: Tool):
        if t.name in self.tools:
            raise ValueError(f"duplicate tool name {t.name!r}")
        self.tools[t.name] = t
        return self

    def __contains__(self, name):
        return name in self.tools

    def names(self) -> List[str]:
        return list(self.tools)

    def schemas(self, kinds: Optional[Iterable[str]] = None, compact: bool = False, names: Optional[Iterable[str]] = None):
        allowed = set(self.policy.allow) if kinds is None else set(kinds)
        keep = None if names is None else set(names)
        return [t.schema(compact) for t in self.tools.values() if t.kind in allowed and (keep is None or t.name in keep)]

    def subset(self, names=None, kinds=None) -> "Toolbox":
        ts = [t for t in self.tools.values() if (names is None or t.name in names) and (kinds is None or t.kind in kinds)]
        tb = Toolbox(ts, self.policy, self.max_output_chars)
        tb.workspace, tb.lock = self.workspace, self.lock
        return tb

    def _args(self, t: Tool, arguments) -> "tuple[Optional[dict], Optional[str]]":
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            s = arguments.strip()
            if not s:
                arguments = {}
            else:
                try:
                    arguments = json.loads(s)
                except json.JSONDecodeError as e:
                    return None, f"error: the arguments are not valid JSON ({e.msg} at position {e.pos}); send one JSON object"
        if not isinstance(arguments, dict):
            return None, "error: the arguments must be a JSON object"
        unknown = [k for k in arguments if k not in t.params]
        if unknown:
            return None, (f"error: unknown argument(s) {', '.join(map(repr, unknown))} for '{t.name}'; "
                          f"its arguments are {', '.join(t.params) or 'none'}")
        missing = [k for k, p in t.params.items() if p.required and k not in arguments]
        if missing:
            return None, f"error: missing argument(s) {', '.join(missing)} for '{t.name}'"
        out = {}
        for k, p in t.params.items():
            if k in arguments:
                v = _coerce(p, arguments[k])
                want = _JSON_TYPES.get(p.type)
                bad_type = want is not None and v is not None and not isinstance(v, want)
                if bad_type or (p.type in ("integer", "number") and isinstance(v, bool)):
                    return None, f"error: argument '{k}' of '{t.name}' must be a {p.type}, got {type(v).__name__}"
                if p.enum and v not in p.enum:
                    return None, f"error: argument '{k}' of '{t.name}' must be one of {p.enum}"
                out[k] = v
            elif not p.required:
                out[k] = p.default
        return out, None

    def call(self, name: str, arguments=None) -> ToolResult:
        t0 = time.time()
        t = self.tools.get(name)
        if t is None:
            close = [n for n in self.tools if name and (name.lower() in n.lower() or n.lower() in name.lower())]
            hint = f" Did you mean {close[0]!r}?" if close else ""
            return ToolResult(name, arguments, f"error: unknown tool {name!r}.{hint} Available: {', '.join(self.tools)}", False)
        args, err = self._args(t, arguments)
        if err is None:
            err = self.policy.check(t, args)
        if err is not None:
            return ToolResult(name, arguments, err, False, time.time() - t0)
        try:
            if t.kind == "write":
                with self.lock:
                    out = t.fn(**args)
            else:
                out = t.fn(**args)
            ok = True
        except Exception as e:      # a failing tool is reported to the model, never raised
            out, ok = f"error: {type(e).__name__}: {e}", False
        if not isinstance(out, str):
            out = json.dumps(out, ensure_ascii=False, default=str)
        if ok and out.startswith("error:"):
            ok = False
        return ToolResult(name, args, clip(out, self.max_output_chars), ok, time.time() - t0)
