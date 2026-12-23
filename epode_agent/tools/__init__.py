"""Built-in tools and the default toolbox."""
from __future__ import annotations

from typing import Iterable, Optional

from .base import KINDS, READ_ONLY, Param, Policy, Tool, Toolbox, ToolResult, clip, tool
from .docs import doc_tools
from .files import Workspace
from .run import calculator, make_fetch, make_notes, make_python, make_shell


def make_files(root, writable=False):
    """File tools of one workspace folder (read-only unless writable)."""
    return Workspace(root).tools(writable)


def default_toolbox(workspace: Optional[str] = None, allow: Iterable[str] = ("read",), python_timeout: int = 20,
                    shell: bool = True, docs: bool = True, web: bool = False, notes: bool = True, confirm: Iterable[str] = (),
                    ask=None, max_output_chars: int = 8000) -> Toolbox:
    """python + calculator, and with a workspace: file tools, document tools and run_command. `allow` lists the enabled tool kinds
    (read, write, exec, net, agent); only their tools are shown to the model and only they can run. The default is read-only: pass
    allow=("read", "write") to let the agent change workspace files and add "exec" to let it run Python and shell commands, which
    are not sandboxed (tools/run.py). toolbox.workspace is the Workspace (or None)."""
    allow = tuple(allow)
    ws = Workspace(workspace) if workspace else None
    ts = []
    if ws:
        ts += ws.tools(writable=True)
        if docs:
            ts += doc_tools(ws, writable=True)
        if shell:
            ts.append(make_shell(ws.root))
    ts += [make_python(ws.root if ws else None, python_timeout), calculator]
    if notes:
        ts.append(make_notes())
    if web:
        ts.append(make_fetch())
    tb = Toolbox(ts, Policy(allow=allow, confirm=tuple(confirm), ask=ask), max_output_chars)
    tb.workspace = ws
    return tb


__all__ = ["KINDS", "READ_ONLY", "Param", "Policy", "Tool", "Toolbox", "ToolResult", "clip", "tool", "Workspace", "doc_tools",
           "calculator", "make_fetch", "make_notes", "make_python", "make_shell", "make_files", "default_toolbox"]
