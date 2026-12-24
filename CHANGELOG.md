# Changelog

## 0.5.0 (2026-12-25)

- Every tool call checks the deadline when it is about to start: a call due after it is not run (an error result says so),
  also within one reply.
- `stopped: "truncated"`: a last reply cut by the token limit is not a finished answer (`ok()` is false). It used to count
  as "answer".

Correctness (with tests):

- **The deadline bounds the run.** `ChatClient(...)(..., deadline=t)` cuts each attempt's timeout to the time left and starts no
  retry after it. The agent passes its deadline to every model request, starts no tool after it, and asks for the answer with one
  last request of at most `final_answer_s` (60 s). Before this, the deadline was checked only between steps, so one request with
  retries could run for 600 s x 5.

- `epode-agent --tools NAMES` keeps only the named tools, out of the enabled kinds; naming a tool that is not enabled is an
  error. `--system TEXT|@FILE` replaces the default system prompt.
- Packaging: README as the long description, SPDX licence, classifiers for Python 3.10–3.12, project URLs, bounded
  dependencies, and a `[dev]` extra. CI installs the built wheel alone and uses it on 3.10, 3.11 and 3.12. On a tag, the release
  files and `SHA256SUMS` are attached to the GitHub release.

## 0.4.0 (2026-12-24)

Changes that alter what a run does:

- **Read-only by default.** `Policy()`, `Toolbox(...)`, `default_toolbox(...)` and the command line allow only tools of kind
  `read`. Writing files needs `allow=("read", "write")` / `--allow read,write`; running Python or shell commands needs `exec`
  as well. Before, `write` and `exec` were on by default. Unknown kinds are an error.
- `epode-agent bench` counts runs that ended in a model error (server unreachable, request refused) as `run_errors`, marks the
  report `complete: false` and exits with status 2 (`--allow-errors` exits 0).

- With `--out`, `epode-agent bench` also writes `scores.json` in the evaluation-result format of the Epode specifications (one
  task per family) and `samples.jsonl` with the per-run marks, so that `epode-eval report` and `epode-eval compare` read agent runs.

Fixed:

- The package version has one source (`epode_agent/_version.py`), read by `pyproject.toml` and the User-Agent header. Release
  v0.3.0 shipped with metadata that still said 0.2.0.
- The package description no longer calls the Python tool sandboxed. The README and `tools/run.py` say what the `exec` tools
  isolate (working folder, time limit, a reduced environment) and what they do not (the file system outside the workspace, the
  network).

## 0.3.0

Reasoning and long-context task families, per-task tool permissions, final-line answer checking.

## 0.2.0

Workspace file and document tools with a change journal, permissions, parallel calls, context fitting, recovery, team mode,
model profiles, verifiable task environments and bench, export of runs as training rows.

## 0.1.0

First release.
