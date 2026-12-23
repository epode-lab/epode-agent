# Changelog

## 0.4.0 (not yet released)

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
