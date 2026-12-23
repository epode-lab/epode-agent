"""epode_agent: agent harness for Epode chat models and any OpenAI-compatible model.

Agent (tool-calling loop with context fitting, parallel calls and recovery), Team (lead + parallel helper agents), workspace file and
document tools with a change journal, shell / Python / calculator / web tools, model profiles, verifiable task environments and a bench
runner, and export of runs as training rows.

Tools are read-only unless more is allowed: writing files (kind "write"), running code or commands ("exec") and the network ("net")
each have to be named in `allow`. The exec tools are plain subprocesses, not a sandbox (see tools/run.py)."""
from ._version import __version__
from .agent import SYSTEM, Agent, Event, RunResult, estimate_tokens, parse_calls, strip_calls
from .client import PROFILES, ChatClient, ContextOverflow, ModelError, Profile, ScriptedModel
from .export import to_row, write_rows
from .multi import Team, make_delegate
from .tools import (
                    READ_ONLY,
                    Policy,
                    Tool,
                    Toolbox,
                    ToolResult,
                    Workspace,
                    calculator,
                    default_toolbox,
                    doc_tools,
                    make_fetch,
                    make_files,
                    make_notes,
                    make_python,
                    make_shell,
                    tool,
)

__all__ = ["SYSTEM", "Agent", "Event", "RunResult", "estimate_tokens", "parse_calls", "strip_calls", "PROFILES", "ChatClient",
           "ContextOverflow", "ModelError", "Profile", "ScriptedModel", "to_row", "write_rows", "Team", "make_delegate", "READ_ONLY",
           "Policy", "Tool", "Toolbox", "ToolResult", "Workspace", "calculator", "default_toolbox", "doc_tools", "make_fetch",
           "make_files", "make_notes", "make_python", "make_shell", "tool", "__version__"]
