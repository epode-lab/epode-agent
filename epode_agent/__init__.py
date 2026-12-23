"""epode_agent: a small, dependency-light agent runtime for Epode chat models (tool calling over an OpenAI-compatible server)."""
from .agent import Agent, ChatClient, parse_calls, strip_calls
from .tools import Tool, Toolbox, calculator, default_toolbox, make_files, make_python, tool

__all__ = ["Agent", "ChatClient", "parse_calls", "strip_calls", "Tool", "Toolbox", "tool", "calculator", "make_python", "make_files",
           "default_toolbox"]
__version__ = "0.1.0"
