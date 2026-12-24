# epode-agent

An agent harness for Epode chat models and any model behind an OpenAI-compatible server. Agents read, search and edit files and documents in a workspace, run code and shell commands, and split work across helper agents. Every task family comes with a mechanical checker, so the same harness evaluates agents and produces training data and RL rewards.

```bash
pip install -e ".[docx]"
epode-agent "Where is the retry limit set, and what is it?" --workspace ./myproject --url http://127.0.0.1:8000/v1 --model my-model   # read-only
epode-agent "Fix the failing tests" --workspace ./myproject --allow read,write,exec --profile native --diff
epode-agent -i --workspace ./notes --allow read,write,exec --confirm write,exec     # interactive; asks before each write or command
epode-agent "Update the three service configs and write CHANGES.md" --workspace ./deploy --allow read,write --team
epode-agent bench --n 20 --out results/my_model                  # the verifiable task suite
epode-agent "What is 23*47?" --tools calculator --system "Use the calculator, then answer."   # only some tools, own system prompt
```

By default the agent can only read: list, read and search the workspace, and calculate. Changing files needs `--allow read,write`;
running Python or shell commands needs `exec` as well. See [Permissions and isolation](#permissions-and-isolation) before turning
`exec` on.

```python
from epode_agent import Agent, ChatClient, Team, default_toolbox

client = ChatClient("http://127.0.0.1:8000/v1", "my-model", profile="qwen")
tools = default_toolbox("./myproject", allow=("read", "write", "exec"))   # the default is allow=("read",)
result = Agent(client, tools).run("Rename parse_cfg to parse_config everywhere and run the tests")
print(result.answer, result.changed_files)
print(tools.workspace.diff())                          # every change as a unified diff; tools.workspace.undo() reverts
Team(client, tools).run("Three independent edits ... then summarise")   # a lead agent delegating to parallel helpers
```

## Install

From a release wheel, with one command (Python 3.10 to 3.12; the releases list the wheel of each version with its `SHA256SUMS`):

```bash
pip install https://github.com/epode-lab/epode-agent/releases/download/v0.5.0/epode_agent-0.5.0-py3-none-any.whl
```

Word documents need the `[docx]` extra.
For development, from a checkout: `pip install -e ".[docx,dev]"`. To try it without a GPU or private weights, [Tiny Epode](https://github.com/epode-lab/epode/blob/main/tiny/README.md)
trains a small Epode model on a CPU in a few minutes and runs this package against it.

## What the harness does

**Tools**, grouped by permission kind:

| kind | tools |
|---|---|
| read | `read_file` (numbered lines, paging), `list_files` (glob), `grep` (regex), `outline` (Markdown headings), `read_docx`, `show_changes`, `calculator`, `update_plan` |
| write | `write_file`, `edit_file` (exact, unique replacement), `delete_file` (to the workspace trash), `undo`, `replace_section` / `insert_section` (Markdown), `edit_docx` (Word, style kept) |
| exec | `python`, `run_command` (bash), both in the workspace folder, with time limits |
| net | `fetch_url` (off unless enabled, optional host allow-list) |
| agent | `delegate` (in team mode) |

Only `read` is on by default, on the command line and in the Python API (`Policy()`, `Toolbox(...)`, `default_toolbox(...)`).
`--allow` (or `allow=`) turns kinds on, and `--confirm` asks before each call of a kind. The model is only shown the tools of the
enabled kinds, and a call to any other tool is refused. New tools are one decorator:

```python
from epode_agent import tool

@tool("Look up the price of a product.", product=("string", "product name"), currency=("string", "ISO code", "EUR"))
def price(product, currency="EUR"):
    ...
```

### Permissions and isolation

What is enforced, and what is not:

| | Enforced by the harness | Not enforced |
|---|---|---|
| File tools (`read`, `write`) | Every path, symbolic links included, is resolved inside the workspace and refused outside it. Writes are atomic and journaled, so `diff()` and `undo()` cover them; deleted files go to a trash folder. | — |
| `python`, `run_command` (`exec`) | Off by default. A fresh process started in the workspace, a time limit, and an environment cut down to `PATH`, `HOME`, the locale, `TMPDIR` and `VIRTUAL_ENV`, so API keys in the environment are not passed on. | **Everything else.** The process has your own rights: it can read and write files outside the workspace, start programs and use the network. The path checks and the undo journal do not cover what a command does. |
| `fetch_url` (`net`) | Off by default. Only http(s); an optional host allow-list. | Without an allow-list it reaches any address your machine can reach, local and private ones included. |

So the `exec` tools are a convenience for work you would run yourself; they are not a sandbox. For untrusted tasks, documents or
models, run the agent in a container or VM that holds nothing of value, and give it only the workspace. Container-level isolation
inside the harness is on the [roadmap](docs/ROADMAP.md).

**Guards against the usual agent mistakes:**

- **Paths.** Every path, symbolic links included, is resolved inside the workspace; anything outside is refused.
- **Overwrites.** An existing file has to be read before it can be overwritten.
- **Edits.** `edit_file` changes only an exact text that occurs exactly once. When it misses, the error says why and shows the closest lines; when the text occurs several times, it gives their line numbers. Differences in trailing spaces and line endings are tolerated.
- **Undo.** Every write is atomic and journaled, so `diff()` and `undo()` cover the whole session. Deleted files go to a trash folder.
- **Arguments.** Mistyped arguments are coerced where the meaning is clear (for example `"3"` for an integer). Unknown or missing arguments, unknown tools (with a "did you mean"), bad JSON and refused permissions all come back as readable errors. A tool error never ends the run.
- **Tool calls.** Calls are read from the server's `tool_calls`, from `<tool_call>` text (including fenced JSON, a missing closing tag and a trailing comma), or, for models without tool training, from Python code blocks. A call that cannot be read is answered with the exact format to use.
- **Loops.** The same call with the same arguments, repeated, gets a note that its result will not change.
- **Context.** Long runs are fitted to the model's context: old tool outputs are shortened first, then the oldest steps are dropped (the task always stays). A context-overflow error from the server triggers a harder fit and a retry. Outputs are clipped in the middle.
- **Endings.** A reply cut off by the length limit is continued. At the step limit or deadline, the model gets one last request without tools to give its answer.
- **Speed.** Calls made in one step run in parallel; writes take the workspace lock one at a time.
- **Tracing.** Every event goes to a callback and, optionally, to a JSONL trace.

**Multi-agent.** In team mode the lead agent gets a `delegate` tool. Each call starts a helper with a fresh context in the same workspace and returns its report and the files it changed. Delegate calls made together run at the same time. Helpers cannot delegate further. Concurrent edits are safe: each one is atomic and applies only if its exact text is still there.

**Model profiles** cover where the system prompt goes, whether tool signatures are sent, stop tokens, context length and reply budget:

| profile | for |
|---|---|
| `native` | any model with tool calling |
| `qwen`, `qwen-think` | Qwen3.x served by vLLM with `--tool-call-parser qwen3_coder` |
| `epode` | Epode chat models after agent training (native calls through the Epode chat template, end tokens 9 0 4) |
| `odyssey-r003` | the current Odyssey chat model, which has no agent training: no system prompt, no tool list, Python code blocks |

## Task environments

`epode_agent.envs` has 15 task families. Each one generates tasks from a seed and checks the result mechanically. A task can also restrict the tools: the reasoning tasks allow reading but not running code.

| family | the agent must | checked by |
|---|---|---|
| `config_edit` | change several JSON settings, keep the rest | parsed JSON equals the target |
| `ini_edit` | change and add INI sections | parsed sections equal the target |
| `code_fix` | find and fix one or two bugs so the tests pass, tests untouched | test file unchanged, hidden tests pass |
| `rename_symbol` | rename a function across a package and its notes | no old name left, the program prints the right output |
| `doc_edit` | edit a README: version, table cell, a new section in the right place | section order, contents, other sections unchanged |
| `data_answer` | compute from a CSV and write the answer file | exact values |
| `find_fact` | follow imports to the value actually used (decoys exist) | the number in the answer |
| `write_function` | implement a function from a description and add a test | hidden tests pass, own test passes |
| `multi_part` | three independent file changes plus a change log | every file and log line |
| `no_tool` | answer a plain question without touching the workspace | answer and unchanged workspace |
| `trace_exec` | read-only: work out by hand what a program spread over several modules prints (settings overrides, decoy modules) | the printed number |
| `logic_premises` | read-only: order people from facts scattered over dated notes, where a later note corrects an earlier one | the exact order or name |
| `math_tool` | exact answers that need computation (compound savings, inclusion-exclusion counts, big-number digit sums, coin change, prime sums); Python allowed | the number |
| `trace_exec_long`, `logic_premises_long` | the same two read-only reasoning tasks inside about 12 times more text (around 45K characters) | as above |

The tests check every checker on many seeds: the untouched workspace must fail and the reference solution must pass. The default suite leaves out the two long families, so it fits a 4K-token model; name them with `--families` to measure long-context reasoning.

`epode-agent bench` runs a suite in parallel, one temporary workspace per task, with exactly the tool kinds each task names. It reports the pass rate per family, steps, calls, tool errors, unreadable calls and time, and saves every trajectory as a training row (OpenAI messages + tools) together with the checker's verdict. Runs that ended because the server could not be reached or refused the request are counted apart from failed tasks (`run_errors`); with any of them the report says `complete: false` and the command exits with status 2. Evaluation uses seeds from 0 and training uses seeds from 100,000, so the two never overlap.

### Results

Evaluation seeds 0–19 of every family, greedy decoding, served by vLLM on one GPU:

| model | profile | pass rate (10 × 20 tasks) | team mode (3 × 20) | tool errors per task | unreadable calls per task | time |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (FP8, thinking off) | `qwen` | **99.5%** | **100%** | 0.08 | 0 | 67 s |
| Odyssey chat r003 (no agent training) | `epode` | 11.0% | – | 1.23 | 1.92 | 219 s |
| Odyssey chat r003 | `odyssey-r003` | 10.0% | – | 0.93 | 0.10 | 100 s |

The harness reported no errors of its own in any run. The one failure of the strong model was an INI edit it got wrong.

Reasoning and long-context families (seeds 0–19, long variants 0–9):

| model | `trace_exec` | `logic_premises` | `math_tool` | `trace_exec_long` | `logic_premises_long` |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 95% | 100% | 100% | 100% | 100% |
| Odyssey r003 (`epode` profile) | 0% | 10% | 0% | – (does not fit its 4K window) | – |

r003 passes only `no_tool` (100%) and one `find_fact` task. Every task that needs a file changed fails. In three of four runs it answers before looking at anything, writes tool results itself instead of calling a tool, uses placeholder paths such as `path/to/file.txt`, and repeats failing calls. The harness now catches the invented tool results, but the behaviour itself has to be trained. The next step is agent post-training: [docs/ROADMAP.md](docs/ROADMAP.md).

### Training data from the environments

```bash
epode-agent bench --url URL --model teacher --profile qwen --n 300 --seed0 100000 --out runs/train   # training seeds only
python scripts/build_sft.py runs/train/trajectories.jsonl agent_sft.jsonl
```

`build_sft.py` keeps runs that passed and ended with an answer, drops unreadable calls and exact duplicates, and writes rows in the layout of the Epode tool renderer. Each row offers the compact core tools the `epode` profile serves. 3,000 teacher runs gave 2,463 rows: 2,209 tokens median and 3,472 at most, so every row fits Odyssey's 4K context, with 1.26M supervised tokens.

## Tests

```bash
pip install pytest -e ".[docx]"
pytest -q
```

64 tests, CPU only, no server. Scripted models drive the loop, parallel calls, recovery, context fitting, delegation and the command line. Every tool and every task checker is exercised.

## Licence

Apache-2.0.
