"""Multi-agent work: a lead agent hands self-contained sub-tasks to worker agents.

`delegate` is a tool of kind "agent". Each call starts a fresh worker (its own context, the same workspace and journal), and returns
the worker's report and the files it changed. Several delegate calls made in one step run at the same time, so the lead can fan work
out and then check and combine the results. Workers cannot delegate further (one level), which keeps runs bounded.

Concurrent workers are safe on one workspace: every write holds the workspace lock, and edit_file only applies when its exact old
text is still there, so a worker can never overwrite another worker's change without seeing it.
"""
from __future__ import annotations

from typing import Callable, Optional

from .agent import SYSTEM, Agent, RunResult
from .tools.base import Policy, Toolbox, clip, tool

LEAD_SYSTEM = SYSTEM + """
You lead a team. For work that splits into independent parts, call delegate once per part in the same step: each helper starts with
no knowledge of this conversation, so give it a complete, self-contained task (files, what to change, how to check). Then review what
the helpers did (read the files, run the checks), fix what is wrong, and give the final answer."""

WORKER_SYSTEM = SYSTEM + """
You are a helper agent working on one sub-task of a larger job, in a workspace shared with other helpers. Do only your sub-task.
Finish with a short report: what you changed (files) and how you checked it."""


def make_delegate(worker_factory: Callable[[str], Agent], report_chars: int = 3000):
    @tool("Hand a self-contained sub-task to a helper agent that works in the same workspace with its own fresh context, and get its "
          "report back. Several delegate calls in one step run in parallel. The helper does not see this conversation, so describe the "
          "sub-task completely.", kind="agent",
          task=("string", "complete description of the sub-task, including files and how to check the result"),
          role=("string", "short role name for the helper, e.g. 'tester' or 'docs writer'", "helper"))
    def delegate(task, role="helper"):
        worker = worker_factory(role)
        r: RunResult = worker.run(task)
        files = ", ".join(r.changed_files) or "none"
        status = "finished" if r.stopped == "answer" else f"stopped ({r.stopped}{': ' + r.error if r.error else ''})"
        return clip(f"[{role} {status} after {r.steps} steps and {r.calls} tool calls; files changed: {files}]\n{r.answer}", report_chars)
    return delegate


class Team:
    """A lead agent with a delegate tool over worker agents that share its workspace.

    model / worker_model: chat clients (the workers may use a smaller or a different model). toolbox: the tools of the workers; the
    lead gets the same tools plus delegate."""

    def __init__(self, model, toolbox: Toolbox, worker_model=None, lead_steps: int = 30, worker_steps: int = 20, max_parallel: int = 4,
                 lead_system: str = LEAD_SYSTEM, worker_system: str = WORKER_SYSTEM, on_event: Optional[Callable] = None,
                 trace: Optional[str] = None, profile=None):
        self.model, self.worker_model = model, worker_model or model
        self.toolbox, self.on_event, self.trace, self.profile = toolbox, on_event, trace, profile
        self.lead_steps, self.worker_steps, self.max_parallel = lead_steps, worker_steps, max_parallel
        self.lead_system, self.worker_system = lead_system, worker_system
        self.workers = []

    def _worker(self, role):
        tb = self.toolbox.subset(kinds=[k for k in ("read", "write", "exec", "net") if k in set(self.toolbox.policy.allow)])
        a = Agent(self.worker_model, tb, system=self.worker_system, max_steps=self.worker_steps, on_event=self.on_event,
                  trace=self.trace, name=f"worker:{role}:{len(self.workers) + 1}", profile=self.profile)
        self.workers.append(a)
        return a

    def lead(self) -> Agent:
        p = self.toolbox.policy
        tb = self.toolbox.subset()
        tb.policy = Policy(allow=tuple(set(p.allow) | {"agent"}), confirm=p.confirm, ask=p.ask)
        tb.add(make_delegate(self._worker))
        return Agent(self.model, tb, system=self.lead_system, max_steps=self.lead_steps, max_parallel=self.max_parallel,
                     on_event=self.on_event, trace=self.trace, name="lead", profile=self.profile)

    def run(self, task: str) -> RunResult:
        return self.lead().run(task)
