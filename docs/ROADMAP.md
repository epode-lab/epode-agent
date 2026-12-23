# Roadmap: from harness to a strong Epode agent

The harness is the fixed part: the same tools, guards, profiles and checkers serve evaluation, data generation and RL. The model is
what has to improve. This page lists what is in place, what each next step is for, and how each step is measured.

## Where things stand

| | status |
|---|---|
| Harness | Tool loop with context fitting, parallel calls, recovery from bad calls, journaled edits with undo, permissions, team mode, traces, 48 CPU tests |
| Task environments | 15 families with seeded generators and verified checkers (evaluation seeds 0+, training seeds 100,000+), including read-only code tracing and deduction over scattered notes, in normal and long (about 45K characters) form, and tool-integrated maths |
| Teacher (Qwen3.6-35B-A3B FP8) | 99.5% single-agent, 100% team mode, 0.08 tool errors per task, no unreadable calls; reasoning families 59/60, long variants 20/20 |
| Odyssey r003 (chat, no agent training) | Agent bench 11.0% (it passes only the no-tool family). BFCL v3 23.5. With a system prompt or a tool list in the request it answers tersely: GSM8K falls from 57.3 to 8.7–14.8. With a one-line Python hint and no tool list it reaches 51.8 |
| Agent SFT data v1 | 2,463 passing teacher runs on training seeds: 2,209 tokens median, all within 4K, 1.26M supervised tokens |

The gap is in the model, not the harness. r003 has never seen a system prompt, a tool signature or a tool result during training. On
the bench it answers before looking (three runs in four make no call in the first step), invents tool results, uses placeholder
paths and repeats failing calls. Each of these is a behaviour that trajectories which look first, wait for results and stop on
success teach directly.

## 1. Agent post-training

### Data (SFT)

1. **Environment trajectories.** The teacher solves training seeds of every family, and only runs its checker passes are kept, as
   OpenAI messages + tools rendered by the Epode chat template (Hermes `<tool_call>` / `<tool_response>`). The loss covers
   assistant turns only, tool calls included; tool outputs are context. v1: 3,000 runs, 2,463 rows after dropping failed runs and
   duplicates. `no_tool` and `find_fact` produced many exact duplicates (only a few distinct prompts), so their generators need
   more variety before the next round.
2. **More and harder families.** The current ones are close to the ceiling for the teacher, so add harder tiers: deeper call
   chains, more people and several corrections, 64K-128K variants. Also: multi-file refactors, debugging from a stack trace, long documents (outline-then-edit), spreadsheets
   (CSV/xlsx), log analysis, tasks that need asking for clarification, tasks where the right move is to refuse an unsafe command,
   and multi-agent tasks with dependencies. Each family needs a generator, a checker and a reference solution, and the checker test
   (untouched fails, solved passes) before it is used.
3. **Public function-calling data.** Single- and multi-turn calls, parallel calls and irrelevance (no call). Candidates, each checked
   for its licence and deduplicated against BFCL before use: xLAM / APIGen, ToolACE, Hermes function calling, Glaive function
   calling, APIGen-MT.
4. **System-prompt rows.** Ordinary chat and instruction rows with varied system prompts, so a system prompt stops causing terse
   replies.
5. **Replay.** Chat, maths, code, multiple-choice and instruction-following rows from the current mix (the cleaned teacher set), so
   that no benchmark regresses.

### RL

GRPO (or RLOO) on the environments, with multi-turn rollouts through the harness and the vLLM sampler, using the big-batch setup
that already worked for chat RL:

- **Reward.** The checker's verdict, minus small penalties for unreadable calls, tool errors, repeated calls and steps beyond a
  per-family budget.
- **Curriculum.** Families and difficulty tiers are ordered by the current pass rate, and prompts with no signal are dropped (all
  rollouts pass or all fail).
- **Constraints.** A KL penalty to the SFT model. Held-out families are never trained on.

### Gates (every candidate, against the previous model)

- The agent bench on held-out seeds and held-out families: pass rate, tool errors per task, unreadable calls, steps.
- BFCL v3 (single-turn AST and multi-turn), plus a check that irrelevance is not lost.
- GSM8K with tools and without, to show tool use helps instead of hurting.
- The full base and chat suite under the no-regression rule (MMLU, GSM8K, MATH, HumanEval, MBPP, IFEval, ...).
- Later: τ-bench (needs a user simulator) and Terminal-Bench / SWE-bench Lite (need containers).

## 2. Inference for agents

- **Context.** Serve Odyssey at 16K–32K for agent use (the long-context training and the length-aware attention patch already
  exist), so whole files and long tool outputs fit. The context fitter keeps runs alive at 4K, but it loses information.
- **Prefix caching.** The system prompt and tool list stay byte-identical across steps and runs, so every step reuses the cached
  prefix. Keep them stable: no timestamps or per-run text in them.
- **Constrained decoding** for tool arguments (vLLM structured outputs) once the model emits native calls, so a call can never be
  malformed.
- **Throughput for parallel agents.** Data-parallel replicas (epode-inference) for team mode and for RL rollouts, and speculative
  decoding for long file writes.
- **Local use.** 4-bit experts and llama.cpp, so the harness runs on a laptop.

## 3. Harness

- **Sandboxing.** Run each workspace in a container (no network unless enabled, CPU, memory and time limits). Today's process limits
  are not a security boundary.
- **Isolated helper workspaces.** In team mode, give each helper a copy-on-write copy of the workspace and merge the results with
  conflict detection, so helpers can make overlapping changes safely.
- **More tool sources.** MCP client support (tools from any MCP server), OpenAPI-described HTTP tools, and spreadsheet and slide
  tools (xlsx, pptx) next to Markdown and Word.
- **Memory and context.** A project notes file the agent reads at the start, retrieval over large workspaces, and summarising
  compaction (the model writes the summary) in place of dropping old steps.
- **Operations.** Sessions that can be saved and resumed, streaming output, a trace viewer, and per-run cost and latency.
- **Reliability tests.** Fuzzing of the call parser and the argument coercion, property tests of edit and undo, and fault-injection
  tests (server errors, time-outs, overflows).
