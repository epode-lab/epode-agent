"""Tools an Epode model can call. Each tool is a Python function with a JSON-schema description; `Toolbox` turns them into the
OpenAI `tools` list and runs a call. Built in:

  python      run a Python 3 snippet in a fresh `python -I` process in a temporary directory, with a time limit; returns stdout and
              the last lines of stderr. Not a security sandbox: run untrusted agents inside a container.
  calculator  evaluate an arithmetic expression (numbers, + - * / // % **, parentheses, abs/round/min/max/sqrt/log/exp/sin/cos/pi/e)
              with an AST whitelist, no names or calls outside the whitelist
  list_files / read_file / search_files
              read-only access to one workspace folder (paths outside it are refused); search ranks files by matching words
"""
import ast
import json
import math
import operator
import os
import re
import subprocess
import sys
import tempfile


class Tool:
    def __init__(self, fn, name, description, parameters):
        self.fn, self.name, self.description, self.parameters = fn, name, description, parameters

    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def tool(description, **props):
    """Decorator: @tool("what it does", arg=("string", "meaning"), ...). Every listed argument is required."""
    def wrap(fn):
        params = {"type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                  "required": list(props)}
        return Tool(fn, fn.__name__, description, params)
    return wrap


class Toolbox:
    def __init__(self, tools):
        self.tools = {t.name: t for t in tools}

    def schemas(self):
        return [t.schema() for t in self.tools.values()]

    def call(self, name, arguments):
        """Run one call; never raises. arguments: dict or JSON string. Returns the text given back to the model."""
        t = self.tools.get(name)
        if t is None:
            return f"error: unknown tool {name!r}; available: {', '.join(self.tools)}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return f"error: arguments are not valid JSON ({e.msg})"
        if not isinstance(arguments, dict):
            return "error: arguments must be a JSON object"
        missing = [k for k in t.parameters.get("required", []) if k not in arguments]
        if missing:
            return f"error: missing argument(s) {', '.join(missing)}"
        try:
            out = t.fn(**{k: v for k, v in arguments.items() if k in t.parameters["properties"]})
        except Exception as e:  # a tool error goes back to the model as text
            return f"error: {type(e).__name__}: {e}"
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


# ---------------------------------------------------------------- python
def make_python(timeout=10, max_chars=4000):
    @tool("Run Python 3 code in a fresh process and return what it prints. Use print() to show results.",
          code=("string", "complete Python 3 source code"))
    def python(code):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "main.py")
            with open(p, "w") as f:
                f.write(code)
            try:
                r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=d)
            except subprocess.TimeoutExpired:
                return f"error: timed out after {timeout} s"
            out = r.stdout[-max_chars:]
            if r.returncode != 0:
                out += "\n[exit code %d]\n%s" % (r.returncode, "\n".join(r.stderr.strip().splitlines()[-6:]))
            return out.strip() or "(no output)"
    return python


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt, "log": math.log, "exp": math.exp, "sin": math.sin,
          "cos": math.cos, "tan": math.tan, "floor": math.floor, "ceil": math.ceil}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


@tool("Evaluate an arithmetic expression exactly, e.g. '(17 * 23) / 4' or 'sqrt(2) * pi'.",
      expression=("string", "the arithmetic expression"))
def calculator(expression):
    v = _eval(ast.parse(expression.replace("^", "**"), mode="eval"))
    return str(int(v)) if isinstance(v, float) and v.is_integer() and abs(v) < 1e15 else str(v)


# ---------------------------------------------------------------- workspace files
def make_files(root, max_chars=6000):
    root = os.path.realpath(root)

    def inside(path):
        p = os.path.realpath(os.path.join(root, path))
        if p != root and not p.startswith(root + os.sep):
            raise PermissionError("path is outside the workspace")
        return p

    @tool("List the files of the workspace (or of one folder in it).", folder=("string", "folder relative to the workspace, '.' for all"))
    def list_files(folder):
        base = inside(folder)
        out = []
        for d, _, fs in os.walk(base):
            for f in sorted(fs):
                out.append(os.path.relpath(os.path.join(d, f), root))
                if len(out) >= 500:
                    return "\n".join(out) + "\n(first 500 files)"
        return "\n".join(out) or "(empty)"

    @tool("Read a text file of the workspace.", path=("string", "file path relative to the workspace"))
    def read_file(path):
        with open(inside(path), errors="replace") as f:
            t = f.read()
        return t[:max_chars] + (f"\n... ({len(t) - max_chars} more characters)" if len(t) > max_chars else "")

    @tool("Find the workspace files that best match a query (word overlap); returns paths with matching lines.",
          query=("string", "words to look for"))
    def search_files(query):
        words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
        scored = []
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                try:
                    lines = open(p, errors="replace").read(200000).splitlines()
                except OSError:
                    continue
                hits = [(i, ln) for i, ln in enumerate(lines) if words & set(re.findall(r"\w+", ln.lower()))]
                if hits:
                    scored.append((len(hits), os.path.relpath(p, root), hits[:3]))
        scored.sort(reverse=True)
        return "\n".join(f"{p}: " + " | ".join(f"{i + 1}: {ln.strip()[:120]}" for i, ln in h) for _, p, h in scored[:8]) or "(no match)"

    return [list_files, read_file, search_files]


def default_toolbox(workspace=None, python_timeout=10):
    tools = [make_python(python_timeout), calculator]
    if workspace:
        tools += make_files(workspace)
    return Toolbox(tools)
