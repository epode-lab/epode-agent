# epode-agent

A small agent runtime for Epode chat models. It talks to any OpenAI-compatible server and runs a tool-calling loop: the model sees the task, may call a tool or write a Python block, sees the result, and keeps going until it answers. The only dependency is `requests`.

```bash
pip install -e .
epode-agent "What is the sum of all prime numbers below 1000?" --trace
```

```python
from epode_agent import Agent, ChatClient, default_toolbox

agent = Agent(ChatClient("http://127.0.0.1:8401/v1", "odyssey-chat"), default_toolbox(workspace="docs/"))
print(agent.run("How many routed experts does Odyssey use per layer?")["answer"])
```

## Tools

| tool | what it does |
|---|---|
| `python` | runs a Python 3 snippet in a fresh `python -I` process in a temporary folder, with a time limit; returns stdout and the end of stderr |
| `calculator` | exact arithmetic through an AST whitelist (no names or calls outside it) |
| `list_files`, `read_file`, `search_files` | read-only access to one workspace folder; paths outside it are refused |

A new tool is a decorated function:

```python
from epode_agent import Toolbox, tool

@tool("Look up the price of a product.", product=("string", "product name"))
def price(product):
    return {"apple": "0.40"}.get(product, "unknown")

toolbox = Toolbox([price])
```

The `python` tool is not a security sandbox. Run agents that handle untrusted input inside a container.

## How calls are read

- **Native calls.** With a vLLM server started as `--chat-template chat_template.jinja --enable-auto-tool-choice --tool-call-parser hermes` ([epode-inference](https://github.com/epode-lab/epode-inference)), calls arrive as `tool_calls`.
- **Calls written as text.** `<tool_call>{"name": …, "arguments": …}</tool_call>` blocks in the reply are parsed directly.
- **Code-block mode** (`run_code_blocks=True`, the default). When a reply has no call but contains a `python` block, the block is run as a `python` call and the output goes back to the model. Each distinct block runs once.
- **Leaving out the tool list** (`send_schemas=False`). Tool signatures are not sent at all; the model is told in the task that Python blocks will be run. This is the mode that works with the current chat model (see below).

Tool errors (unknown tool, bad JSON, a missing argument, an exception) go back to the model as text and never stop the loop. When the step limit is reached, the model gets one last request without tools.

## Results with the Odyssey chat model

Model: Odyssey r003, served by vLLM at BF16, greedy decoding.

**Tool use on the full GSM8K test set (1,319 problems)**, `evals/agent_gsm8k.py`:

| setting | accuracy | runs with a tool call |
|---|---|---|
| direct answer, no tools | 57.3 | – |
| tool list in the request, no system prompt | 14.8 | 0.0 |
| tool list + default system prompt | 13.5 | 0.0 |
| no tool list, Python hint in the task (code-block mode) | **51.8** | 98.9 (1.01 calls per run, 0 malformed) |

**Function calling on BFCL v3** (single-turn AST categories, all 1,240 items, `epode-eval --tasks bfcl --full`):

| | overall | simple | multiple | parallel | parallel multiple | irrelevance |
|---|---|---|---|---|---|---|
| r003 | 23.5 | 37.0 | 31.0 | 12.0 | 14.0 | 92.5 |

### What this shows

- **The chat model is not yet trained for tool use.** When a tool list or a system prompt is present, it usually answers with a bare number and skips its reasoning. GSM8K drops from 57 to about 14, and the model almost never emits a call.
- **Code-block mode works with no extra training.** Given a one-line hint, the model writes a short program for 99% of problems; the runtime runs it and the model answers from the output, reaching 51.8. That is still 5.5 points below its own step-by-step answers. Its programs follow the wording too literally, for example dropping a cost that the text mentions only once.
- **Data comes next.** The model needs tool-call trajectories (native `<tool_call>` format, results and final answers) and system-prompt rows in its post-training mix.

## Tests

```bash
pip install pytest -e .
pytest -q
```

The tests drive the loop with a scripted model and exercise every tool on CPU. No server is needed.

## Licence

Apache-2.0.
