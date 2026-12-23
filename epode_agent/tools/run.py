"""Tools that run things: Python, shell commands, a calculator, a web fetcher, and a scratch plan.

`python` and `run_command` start in the workspace folder (so they see the files the agent edits) in a fresh process with a time limit
and an environment cut down to PATH, HOME, the locale, TMPDIR and VIRTUAL_ENV (API keys and other variables are not passed on).

That is all the isolation there is. The process has the user's own rights: it can read and write any file the user can, outside the
workspace too, start other programs and use the network. The path checks and the undo journal of the file tools do not apply to what
a command does. These tools are therefore off unless the policy allows the kind "exec", and an agent that works on untrusted input,
or runs a model you do not trust, belongs in a container or VM with nothing of value mounted.

`fetch_url` (kind "net", off unless enabled) fetches any http(s) address the machine can reach, local and private ones included,
unless allow_hosts lists the hosts it may use.
"""
from __future__ import annotations

import ast
import html
import math
import operator
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

from .._version import __version__
from .base import tool

SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV")


def _env():
    e = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e["PYTHONUNBUFFERED"] = "1"
    return e


def _report(r, max_chars=6000):
    out = (r.stdout or "")[-max_chars:]
    err = (r.stderr or "").strip()
    if r.returncode != 0:
        out += f"\n[exit code {r.returncode}]"
        if err:
            out += "\n" + "\n".join(err.splitlines()[-15:])
    elif err and not out.strip():
        out = "\n".join(err.splitlines()[-15:])
    return out.strip() or "(no output)"


def make_python(cwd=None, timeout=20):
    @tool("Run a Python 3 program and return what it prints (use print). It runs in the workspace folder, so it can read and write "
          "the workspace files.", kind="exec", code=("string", "complete Python 3 source code"))
    def python(code):
        # `-c` keeps the working folder (the workspace) on sys.path, so the program can import the workspace modules; -s -B: no user
        # site-packages and no bytecode files left in the workspace
        try:
            r = subprocess.run([sys.executable, "-s", "-B", "-c", code], capture_output=True, text=True, timeout=timeout,
                               cwd=cwd or tempfile.gettempdir(), env=_env())
        except subprocess.TimeoutExpired:
            return f"error: timed out after {timeout} s"
        return _report(r)
    return python


def make_shell(cwd, timeout=60):
    @tool("Run a shell command (bash) in the workspace folder and return its output and exit code. Use it for tests, builds, git and "
          "file utilities.", kind="exec", command=("string", "the command line"),
          timeout=("integer", "seconds before the command is stopped", timeout))
    def run_command(command, timeout=timeout):
        try:
            r = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=max(1, min(int(timeout), 600)),
                               cwd=cwd, env=_env())
        except subprocess.TimeoutExpired:
            return f"error: timed out after {timeout} s"
        return _report(r)
    return run_command


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
          "sin": math.sin, "cos": math.cos, "tan": math.tan, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
          "gcd": math.gcd, "comb": math.comb}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 1000 or abs(a) > 1e6 and b > 10):
            raise ValueError("number too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 1000:
            raise ValueError("number too large")
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression (numbers, + - * / // % **, parentheses and math functions only)")


@tool("Evaluate an arithmetic expression exactly, e.g. '(17 * 23) / 4', '2^10' or 'sqrt(2) * pi'.",
      expression=("string", "the arithmetic expression"))
def calculator(expression):
    v = _eval(ast.parse(expression.replace("^", "**").replace("×", "*").replace("÷", "/"), mode="eval"))
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return repr(round(v, 12))
    return str(v)


def make_fetch(max_chars=12000, timeout=20, allow_hosts=None):
    @tool("Fetch a web page or text file over http(s) and return its text (HTML tags removed).", kind="net",
          url=("string", "full http(s) URL"))
    def fetch_url(url):
        if not re.match(r"https?://", url):
            return "error: only http(s) URLs are supported"
        host = re.sub(r"^https?://([^/:]+).*$", r"\1", url).lower()
        if allow_hosts is not None and not any(host == h or host.endswith("." + h) for h in allow_hosts):
            return f"error: {host} is not in the allowed hosts"
        rq = urllib.request.Request(url, headers={"User-Agent": f"epode-agent/{__version__}"})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            raw = r.read(2_000_000)
            ctype = r.headers.get("Content-Type", "")
        t = raw.decode("utf-8", errors="replace")
        if "html" in ctype or "<html" in t[:2000].lower():
            t = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", t)
            t = re.sub(r"(?s)<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", t)
            t = html.unescape(re.sub(r"(?s)<[^>]+>", " ", t))
            t = re.sub(r"[ \t]+", " ", t)
            t = re.sub(r"\n\s*\n+", "\n\n", t)
        return t.strip()[:max_chars]
    return fetch_url


def make_notes():
    """A scratch plan the agent keeps for long tasks; the current plan is returned on every update."""
    state = {"plan": ""}

    @tool("Write or update your plan for this task (a short numbered list of steps with [done] marks). Use it for tasks with "
          "several steps; it is not shown to the user.", plan=("string", "the full current plan"))
    def update_plan(plan):
        state["plan"] = plan.strip()
        return "plan saved:\n" + state["plan"]
    update_plan.state = state
    return update_plan
