# Ostro

An agent framework built to get the most out of models: fast, accurate, on any provider, and
plugin-based throughout.

- **Fast.** Prompt caching is on by default, and the loop adds little time of its own between
  model calls.
- **Accurate.** What each model is sent is chosen by measuring it, including the wording of a tool
  error and how a reply goes back.
- **Any provider.** Anthropic, OpenAI and any OpenAI-compatible server, over raw HTTP with no vendor
  SDK. Each provider declares what it does natively, and Ostro fills the gaps.
- **Plugins.** Approvals, guards, tool search, effort tuning and durability are all plugins you
  name on an agent, and your own work the same way.

```python
import asyncio, os
from ostro import Agent, tool
from ostro.providers import Anthropic

@tool
async def forecast(city: str) -> str:
    """Get today's forecast for a city."""
    return "18C and sunny"

agent = Agent(
    provider=Anthropic(model="claude-opus-5-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
    tools=[forecast],
)
print(asyncio.run(agent.run("Do I need a jacket in Paris?")).text)
```

## Contents

- [Install](#install)
- [Agents and runs](#agents-and-runs)
- [Tools](#tools)
- [MCP servers](#mcp-servers)
- [Typed output](#typed-output)
- [Conversations and sessions](#conversations-and-sessions)
- [Providers](#providers)
- [Settings](#settings)
- [Limits, cost and compaction](#limits-cost-and-compaction)
- [Skills](#skills)
- [Plugins](#plugins)
- [Coding harness](#coding-harness)
- [Tracing](#tracing)
- [Durable runs](#durable-runs)
- [Messages](#messages)
- [Errors](#errors)
- [Examples](#examples)
- [Development](#development)

## Install

Ostro needs Python 3.15. It is not on PyPI yet, so install it from GitHub:

```bash
uv add "ostro @ git+https://github.com/adamloec/ostro"
uv add "ostro[temporal] @ git+https://github.com/adamloec/ostro"        # durable runs
uv add "ostro[opentelemetry] @ git+https://github.com/adamloec/ostro"   # tracing
```

It depends only on `httpx2` and `pydantic`.

## Agents and runs

An `Agent` is a provider, the instructions, the tools, and the loop. It keeps no state between
runs.

```python
agent = Agent(provider=provider, instructions="Answer briefly.", tools=[forecast])

run = await agent.run("Do I need a jacket in Paris?")
run.text       # the answer
run.output     # the answer as the agent's output type (str unless you set one)
run.added      # every message this run added: the prompt, replies, tool results
run.messages   # the whole conversation, to go on from
run.usage      # tokens, and cost in dollars when the model's price is known
```

`agent.stream(...)` starts the same run and yields what happens as it happens. Text and thinking
arrive in pieces. A tool call arrives whole, followed by its result.

```python
from ostro.messages import Text, ToolCall

stream = agent.stream("Do I need a jacket in Paris?")
async for piece in stream:
    match piece:
        case Text():
            print(piece.text, end="")
        case ToolCall():
            print(f"[{piece.name}({piece.arguments})]")
```

Both take `history=`, `session=`, `deps=`, `plugins=` and `kernel=`, each described below. The loop runs
until the model answers without calling a tool. A reply's tool calls run concurrently, and their
results go back as one message. Before the last turn `max_turns` allows, the model is told to
finish, and it may call no tools.

`agent.preview(...)` takes the same arguments and returns the first request a run would send,
without sending it: the system prompt as every plugin adds to it, the tools, and the
conversation. Nothing is kept in the store.

```python
prompt = await agent.preview("Do I need a jacket in Paris?")
print(prompt.messages[0].text)
print([tool.name for tool in prompt.tools])
```

## Tools

`@tool` makes a tool of any function:
- The function's name names the tool.
- Its docstring describes the tool to the model.
- Its annotated parameters are the arguments, validated before it runs.

```python
from typing import Annotated
from pydantic import Field

@tool(timeout_seconds=10)
async def order_status(
    order: Annotated[str, Field(description="The order's id, such as ORD-0042.")],
    deps: Shop,
) -> str:
    """Get an order's status."""
    if order not in deps.orders:
        raise ValueError(f"No order {order!r}. An id is ORD- and four digits: 42 is ORD-0042.")
    return deps.orders[order]

@tool
def shipping_days(country: str) -> str:
    """A plain function runs in a thread, so a blocking call holds up nothing."""
    ...

run = await agent.run("Where is order 42?", deps=Shop(...))
```

- **`deps`:** a parameter named `deps` receives what the run was given, such as a database or the
  signed-in user. It is not shown to the model.
- **Errors:** an error a tool raises goes back to the model as `TypeName: message`, so it can fix
  its call. In measured runs on GPT-5.4 nano, this wording got far more calls fixed than a JSON
  error object.
- **Schemas:** schemas are sent without titles and closed to extra arguments. That makes them
  smaller and, on Anthropic, faster to first byte.
- **Reuse:** a function becomes one tool, made once.
- **Read only:** `@tool(reads_only=True)` marks a tool that changes nothing, so `Approvals` runs
  it in every mode. The model never sees the mark.

The full version is in [`examples/03_tools.py`](examples/03_tools.py).

## MCP servers

An MCP server goes in the same `tools` list as your functions. A tool is a tool wherever it comes
from.

```python
from ostro.mcp import HttpServer, StdioServer

docs = HttpServer(url="https://example.com/mcp", headers={"authorization": "Bearer ..."})
notes = StdioServer(command=["python", "notes_server.py"])

agent = Agent(provider=provider, tools=[forecast, docs, notes])
```

A run opens each server, lists its tools and closes it at the end. To keep one connection across
runs, hold it open with `async with notes:`. Ostro speaks the current protocol (`2026-07-28`) and
falls back to the `2025-11-25` handshake. It handles paged tool lists and image results. A
server's error reaches the model like any tool error. A tool the server marks with
`readOnlyHint` only reads, as `@tool(reads_only=True)` does.

## Typed output

```python
from pydantic import BaseModel

class Invoice(BaseModel):
    vendor: str
    total_usd: float

agent = Agent[Invoice](provider=provider, output=Invoice)
run = await agent.run("ACME Supplies, due $57.50")
run.output.total_usd   # 57.5
```

A provider with native structured output is held to the schema. Every answer is validated, and
one that does not fit goes back to the model with the error until it does, within `max_turns`.
If it never fits, the run raises `OutputError`.

## Conversations and sessions

To go on from an earlier run, pass its messages:

```python
first = await agent.run("My name is Ada.")
second = await agent.run("What is my name?", history=first.messages)
```

Or give the agent a store and each run a session. The run loads the session and keeps each
message the moment it completes:

```python
from ostro import FileStore, MemoryStore

agent = Agent(provider=provider, store=FileStore(directory=Path("sessions")))
await agent.run("Remember: my favorite color is green.", session="ada")
await agent.run("What is my favorite color?", session="ada")
```

`FileStore` writes one JSON Lines file per session and only ever appends to it. `MemoryStore`
keeps sessions in memory. A store of your own subclasses `BaseStore` with `load` and `append`.

## Providers

A provider holds its model and its API key. Ostro never reads a key from the environment: you
pass it.

```python
from ostro.providers import Anthropic, OpenAI, OpenAIChat

Anthropic(model="claude-opus-5-5", api_key=...)
OpenAI(model="gpt-6-luna", api_key=...)                    # the Responses API, stateless
OpenAIChat(model="llama3.3", api_key="unused", base_url="http://localhost:11434/v1")
```

- **`Anthropic`** is the Messages API.
- **`OpenAI`** is the Responses API, run statelessly (`store: false`). Each output item OpenAI
  streams, encrypted reasoning included, goes back unchanged.
- **`OpenAIChat`** is Chat Completions, which most other servers copy. Point its `base_url` at
  Ollama, vLLM, OpenRouter or a gateway.

Providers made for the same address share one HTTP client per event loop, so a provider made for
each run opens no connection of its own. `provider.open(client)` gives one a client of your own.
Transient failures (408, 429, 5xx, 529 and network errors) are retried, honoring `retry-after`.

Each provider lists what its API does natively. A setting goes only to a provider that lists its
capability; otherwise it is left out, and Ostro's own fallback does the work where one exists.
Each provider is listed for its reference model:

| Capability | Anthropic | OpenAI | OpenAIChat |
|---|---|---|---|
| `structured_output` | yes | yes | yes |
| `effort` | yes | yes | |
| `readable_thinking` | yes | yes | |
| `sampling` | | yes | yes |
| `stop_sequences` | yes | | yes |
| `prompt_cache` | yes | yes | yes |
| `compaction` | yes | yes | |

A conformance suite (`tests/providers/test_conformance.py`) runs every provider through the same
recorded tests. A new provider is ready when it passes them.

## Settings

`Settings` shape each reply:

```python
from ostro.providers import Effort, Settings

agent = Agent(
    provider=provider,
    settings=Settings(effort=Effort.HIGH, show_thinking=True, cache=True, max_tokens=8_000),
)
```

| Setting | What it does | Needs |
|---|---|---|
| `max_tokens` | The longest reply | |
| `effort` | `low` … `max`: how hard the model works | `effort` |
| `temperature`, `top_p` | Sampling | `sampling` |
| `show_thinking` | Readable thinking, or a summary of it | `readable_thinking` |
| `stop_sequences` | Text that ends a reply | `stop_sequences` |
| `cache` | Cache each prompt, so the next request reads what it repeats. On by default | `prompt_cache` |

## Limits, cost and compaction

```python
agent = Agent(
    provider=provider,
    max_turns=50,              # the most replies a run asks for
    token_budget=200_000,      # a run past it raises LimitError
    cost_budget_usd=1.00,      # likewise, in dollars
    compact_at_tokens=150_000, # compact a long conversation past this size
)
```

- **Cost:** each reply's usage carries its cost, from a price table built from OpenRouter's public
  model list (`scripts/model_lists.py`). It counts cache reads and writes and long-prompt rates.
  Pass `price=` to a provider for a model the table lacks.
- **Native compaction:** `compact_at_tokens` uses the provider's own compaction when it lists
  `compaction` and the threshold is at least its `compaction_floor`: 50,000 tokens on Anthropic,
  1,000 on OpenAI. The reply then opens with a `Compaction` part, Anthropic's readable summary or
  OpenAI's opaque item, and later requests start from it.
- **Ostro's own compaction:** anywhere else, Ostro asks the model to sum the conversation up and
  continues from that summary.
- **History:** either way, the whole history stays in `run.messages`, and requests send only what
  follows the latest summary.

## Skills

A skill is a folder whose `SKILL.md` frontmatter names it and says when to use it. The model sees
each skill's name and description, and reads the skill and any other file in its folder only when
a task calls for it.

```markdown
---
name: release-notes
description: Write release notes from a list of changes. Use when asked for release notes.
---
Write the notes in this shape ...
```

```python
from ostro import Skill

agent = Agent(provider=provider, skills=[Skill.load("skills/release-notes")])
```

## Plugins

A plugin registers handlers on the events a run emits. It wraps calls the way middleware does,
and listens to signals:

| Event | When | A handler can |
|---|---|---|
| `StreamReply` | each model reply | change the prompt, watch or replace the reply |
| `RunTool` | each tool call | refuse it, change it, change its result |
| `ListTools` | once per run | offer tools, hide tools |
| `ListInstructions` | once per run | add a part to the system prompt, ahead of the agent's instructions |
| `ListSkills` | once per run | offer skills |
| `StartRun` | a run starts: its tools are listed and its history loaded | act around the start |
| `KeepMessages` | each message a run keeps in its session's store | watch it, act around it |
| `RunEnded` | a run ends | watch it; it carries what ended it |

A plugin's fields are its settings, validated when it is made. Name plugins on the agent, and
each run applies a fresh copy of each, in the order listed, and undoes them when it ends:

```python
from ostro.plugins.guards import LoopGuard
from ostro.plugins.tools import Approvals, ResultLimits
from ostro.tools import RunTool

async def on_call_only(event: RunTool) -> str | None:
    if event.call.name == "restart" and event.run.deps != "on-call":
        return "Only the engineer on call may restart a service."
    return None

agent = Agent(
    provider=provider,
    tools=[read_log, restart],
    plugins=[Approvals(review=on_call_only), ResultLimits(max_chars=2_000), LoopGuard()],
)
run = await agent.run("Restart billing.", deps="intern")
```

A run takes plugins of its own too, applied inside the agent's, such as `Temporal()` in a
workflow: `await agent.run(prompt, plugins=[Temporal()])`.

The built-in plugins:

| Plugin | From | What it does |
|---|---|---|
| `Approvals` | `ostro.plugins.tools` | Lets a call run as its mode allows: read, ask or auto |
| `ResultLimits` | `ostro.plugins.tools` | Cuts a long result to its start, optionally keeping the rest somewhere |
| `ToolSearch` | `ostro.plugins.tools` | Holds tools back behind a `search_tools` tool until the model finds them |
| `LoopGuard` | `ostro.plugins.guards` | Refuses a call the run has repeated too often |
| `InjectionScreen` | `ostro.plugins.guards` | A judge model screens results of chosen tools and withholds planted instructions |
| `AdaptiveEffort` | `ostro.plugins.tuning` | High effort to plan, low after clean tool results, higher again after a failure |
| `InheritedHistory` | `ostro.plugins.context` | Tells the model when earlier replies came from other models |
| `Tracing` | `ostro.plugins.observability` | Makes runs, replies and tool calls OpenTelemetry spans, and counts each reply |
| `Temporal` | `ostro.plugins.durability.temporal` | Makes each reply and tool call a durable activity |
| `LocalWorkspace` | `ostro.plugins.workspaces` | A folder on this machine, and a shell in it, for tools to act on |

A workspace gives tools a place to act: it reads and writes files and runs commands, every path
relative to its root. A plugin whose tools need one lists `BaseWorkspace` in `requires` and finds
it with `ctx.get(BaseWorkspace)`, so the same tools run on any workspace. `LocalWorkspace` keeps
every path inside its folder, but its commands run as your user, with your access. A command
still running after its timeout is stopped, and nothing it started in the background outlives it.

```python
from ostro.plugins.workspaces import LocalWorkspace

ran = await LocalWorkspace(root=".").execute("git status --short", timeout_seconds=30)
print(ran.exit_code, ran.output)
```

A plugin of your own is a class with an `apply` method:

```python
from ostro.kernel import BasePlugin, Context

class Timing(BasePlugin):
    async def apply(self, ctx: Context) -> None:
        ctx.on(RunTool, self.timed)

    async def timed(self, event: RunTool, proceed) -> ToolResult:
        started = time.perf_counter()
        result = await proceed(event)
        print(event.call.name, time.perf_counter() - started)
        return result
```

- **Settings:** a plugin is a pydantic model, and its fields are its settings. A setting needs a
  `Field(description=...)`, and state a run keeps is a private attribute set in `apply`.
- **Services:** plugins share services through `ctx.provide` and `ctx.get`, and declare them in
  `requires` and `provides`. In a run, a plugin finds what an earlier one in the list provides.
- **Order:** a kernel's plugins wrap the agent's, and the agent's wrap the run's own. Within a
  list, the first wraps the rest.

### The kernel

An application can also keep a `Kernel` and load plugins into it. A run given the kernel applies
every plugin loaded there, around the agent's own. A loaded plugin is applied once, not per run,
so a kernel suits a plugin shared by every agent, one whose setup is heavy, such as `Tracing`,
and one whose settings change while runs go, such as the mode of `Approvals`.

```python
from ostro.kernel import Kernel

async with Kernel() as kernel:
    approvals = await kernel.load(Approvals(review=on_call_only))
    run = await agent.run("Restart billing.", deps="intern", kernel=kernel)
```

- **Dependencies:** the kernel starts plugins in the order their `requires` and `provides` need,
  refuses a cycle, and starts a plugin waiting on a service once something provides it.
- **Reload:** `kernel.reload(plugin)` re-imports an edited plugin and swaps it in without a
  restart, keeping the settings it was made with. `kernel.reload(plugin, max_chars=500)` changes
  one as it reloads. If the edit fails to start, the previous version runs again.

## Coding harness

A harness is a plugin that turns any agent into one for a kind of work. `Coding` is the first,
for working in a repository. It lives in this repository as its own package, `ostro-coding`,
which `uv sync` installs. Its prompt is `prompt.md`, its skills are folders in `skills/`, and its
tools are in `harness.py`, each described by its docstring. Name it after a workspace:

```python
from ostro.plugins.workspaces import LocalWorkspace
from ostro_coding import Coding

agent = Agent(provider=provider, plugins=[LocalWorkspace(root="."), Coding(timeout_seconds=300)])
run = await agent.run("The tests fail. Fix the bug.")
```

| Tool | What it does |
|---|---|
| `read` | Reads a file, each line after its number, a long one in parts |
| `glob` | Lists the files whose paths match a pattern, such as `src/**/*.py` |
| `grep` | Finds the lines that match a regular expression, with file and line number |
| `write` | Writes a file whole |
| `edit` | Replaces text that appears exactly once, or every time when asked |
| `run` | Runs a shell command and reads its exit code and output |

- **Instructions:** every run gets the harness's `prompt.md`, then what the repository's
  `AGENTS.md` says, ahead of the agent's own instructions.
- **Skills:** `commit` and `review-a-change`, each read only when the model needs it.
- **Permissions:** `read`, `glob` and `grep` only read. `Approvals` runs them in every mode and
  decides about the rest, so the prompt and the tools stay the same whatever is allowed.
- **Long output:** a command's output past `output_chars` keeps its start and its end, and says
  how much was cut between them.
- **Paths:** `glob` and `grep` refuse a path outside the repository. `run` is not confined: on a
  `LocalWorkspace` it runs as your user.

### Terminal-Bench

With the `harbor` extra, `ostro-coding` is an agent for [Harbor](https://docs.harborframework.com),
which runs [Terminal-Bench](https://github.com/harbor-framework/terminal-bench) and other task
sets. The agent loop runs on your machine, and the harness's tools act in each task's container.
`-m` names the provider and model, and the key comes from the environment. Terminal-Bench 4.1.1
is Harbor's revision 6 of `terminal-bench/terminal-bench`, and `--official-config` applies the
settings published with it: five samples of each of its 66 tasks, retried up to three times.

```bash
ANTHROPIC_API_KEY=... uv run harbor run -d terminal-bench/terminal-bench@6 --official-config \
    -a ostro_coding.harbor:OstroCoding -m anthropic/claude-haiku-5-5
```

Three tasks need an H100. Without one, leave them out by their full names:
`-x terminal-bench/fp8-rmsnorm-gemm -x terminal-bench/jax-speedrun-gpu
-x terminal-bench/math-eval-grader`.

A task gives the agent up to eight hours, so a run takes up to 1,000 turns and compacts its
conversation at 150,000 tokens. `--ak` sets either, such as `--ak max_turns=200`.

Each trial reports its tokens and cost to Harbor as it goes, and keeps its conversation in the
trial's logs as `ostro-messages.json`. In a container a path may be absolute, and a command past
its timeout is stopped inside the container with what it wrote so far.

### Approval modes

`Approvals` has a mode, which decides what a call to a tool that changes things needs. A tool
that only reads runs in every mode.

| Mode | A tool that changes things |
|---|---|
| `read` | Is refused, and the model reads why |
| `ask` | Runs once the review approves it. The default |
| `auto` | Runs |

Loaded into a kernel, the mode can change at any moment, even in the middle of a run: the next
call uses it. Named on an agent, each run takes a copy, so a change reaches the next run. Every
tool stays listed whatever the mode, so the prompt never changes and the provider's cache keeps
it.

```python
from ostro.plugins.tools import ApprovalMode, Approvals

async def ask(event: RunTool) -> str | None:
    if input(f"Allow {event.call.name}? ") != "y":
        return "The user declined."
    return None

approvals = await kernel.load(Approvals(review=ask))
approvals.mode = ApprovalMode.READ
```

## Tracing

With the `opentelemetry` extra, load `Tracing` into a kernel. Its spans and metrics follow
OpenTelemetry's GenAI conventions, so any backend that reads `gen_ai.*` names shows them with no
mapping: Jaeger, Honeycomb, Datadog, Grafana, Langfuse and others.

```python
from ostro.plugins.observability import Tracing

async with Kernel() as kernel:
    await kernel.load(Tracing(content=False))
    await agent.run("Should I take an umbrella?", kernel=kernel)
```

```
chat claude-opus-5-5           1040.6 ms  first chunk 522 ms  407 in / 96 out  $0.00355
execute_tool forecast             0.2 ms
execute_tool forecast             0.1 ms
chat claude-opus-5-5           1571.9 ms  first chunk 1570 ms  570 in / 110 out  $0.00232
invoke_agent forecaster        2615.1 ms  977 in / 206 out  $0.00587

2 replies in 2.61 s, first chunk after 1046 ms on average, $0.00587
```

- **Spans:** each run is an `invoke_agent` span under whatever span is current. Under it, each
  reply is a `chat` span, from request to last chunk, and each tool call an `execute_tool` span.
- **Nesting:** a tool call's span is current while the tool runs, and the run's span while the
  run starts and keeps messages. Spans made in those steps nest under them, including another
  agent's run and a store's own queries.
- **Attributes:** the provider, request and response models, settings, finish reasons, token
  usage with cache reads and writes, Ostro's cost (`ostro.usage.cost_usd`), compaction
  (`ostro.compacted`), errors, and how long a streamed reply took to its first chunk of output
  (`gen_ai.response.time_to_first_chunk`).
- **Metrics:** each reply is counted in `gen_ai.client.inference.duration`,
  `gen_ai.client.inference.time_to_first_chunk`, and
  `gen_ai.client.inference.operation.input_tokens` and `.output_tokens`, by provider, model,
  agent and error. Its cost adds to `ostro.client.inference.cost`, in US dollars.
- **Content:** what was sent and written, and tool arguments and results, are recorded only with
  `content=True`.
- **Propagation:** each request carries its `chat` span as W3C `traceparent`, so a provider that
  traces on its side, as Anthropic does, nests its own spans under Ostro's. Turn it off with
  `propagate=False`.
- **Setup:** Ostro uses only the OpenTelemetry API. Your application sets up the SDK and the
  exporters, or passes `tracer_provider=` and `meter_provider=`.
- **Durable runs:** name `Tracing` in the run's plugins beside `Temporal`, and give the
  client Temporal's `OpenTelemetryPlugin` with a tracer provider from its
  `create_tracer_provider`. Spans made in the workflow then survive replays without repeating.
  Each reply's and tool call's activity runs under its span, and the activities that list the
  tools and load and keep the session under the run's. Replies are timed on the workflow's clock
  and counted once, not again on replay. A durable reply arrives whole, so it has no time to
  its first chunk:

```python
from temporalio.contrib.opentelemetry import OpenTelemetryPlugin, create_tracer_provider

provider = create_tracer_provider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
opentelemetry.trace.set_tracer_provider(provider)
reader = PeriodicExportingMetricReader(OTLPMetricExporter())
opentelemetry.metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
spans = OpenTelemetryPlugin(add_temporal_spans=True)
client = await Client.connect("localhost:7233", plugins=[OstroPlugin(...), spans])

# in the workflow
run = await forecaster().run(prompt, plugins=[Temporal(), Tracing()])
```

```
RunWorkflow:Forecast                     2353 ms
  invoke_agent forecaster                2352 ms
    RunActivity:ostro.specs                 0 ms
    chat claude-opus-5-5                 1095 ms
      RunActivity:ostro.reply            1087 ms
    execute_tool forecast                   8 ms
      RunActivity:ostro.tool                0 ms
    execute_tool forecast                   5 ms
      RunActivity:ostro.tool                0 ms
    chat claude-opus-5-5                 1243 ms
      RunActivity:ostro.reply            1238 ms
```

## Durable runs

With the `temporal` extra, run the agent inside a Temporal workflow, with `Temporal` among the
run's plugins. Each model reply, each tool call, the tool listing and each session write
becomes an activity. Activities are retried on failure and never run twice once they finish, so
a worker restarted mid-run picks up where it stopped.

```python
@workflow.defn
class Forecast:
    @workflow.run
    async def run(self, prompt: str) -> str:
        run = await forecaster().run(prompt, plugins=[Temporal(attempts=5)])
        return run.text

plugin = OstroPlugin(agent=lambda name, deps: worker_agent)
client = await Client.connect("localhost:7233", plugins=[plugin])
```

The activities find the worker's copy of the agent by name, so the API key stays on the worker
and never enters the workflow's history. To trace durable runs, see [Tracing](#tracing). `OstroPlugin(publish=...)` streams each reply's chunks
out as they arrive. See [`examples/11_durable.py`](examples/11_durable.py).

## Messages

A transcript is a list of `Message`, each with a role and typed parts. Every provider translates
to and from this one format:

| Part | Holds |
|---|---|
| `Text` | text |
| `File` | an image, PDF or other file, inline or by URL |
| `ToolCall` | a call the model made: id, name, arguments as JSON text |
| `ToolResult` | what a tool returned, and whether it failed |
| `Thinking` | the model's reasoning, or an opaque form of it |
| `Compaction` | a provider's own summary of the conversation before it |

A part keeps what a provider needs back on a later request, such as a thinking signature, in
`provider_data`. A streamed reply arrives as `Chunk`s that `Message.absorb` folds into the same
message a complete reply would be. Messages are pydantic models and round-trip through JSON.

## Errors

Every error Ostro raises derives from `OstroException` (in `ostro.lib.exceptions`) and carries a
`context` dict:

| Error | When |
|---|---|
| `ProviderError` | the API refused the request after retries, or broke off a reply |
| `OutputError` | no answer fit the output type within `max_turns` |
| `LimitError` | a run went past `token_budget` or `cost_budget_usd` |
| `MCPError` | an MCP server refused or failed |

## Examples

Each example runs on its own, with the API key it names in the environment:

| Example | Shows |
|---|---|
| [`01_hello.py`](examples/01_hello.py) | An agent, a run, its usage and cost |
| [`02_streaming.py`](examples/02_streaming.py) | Text, tool calls and results as they happen |
| [`03_tools.py`](examples/03_tools.py) | Async and plain tools, `deps`, timeouts, an error the model fixes |
| [`04_typed_output.py`](examples/04_typed_output.py) | A pydantic model as the answer |
| [`05_conversations.py`](examples/05_conversations.py) | History, and sessions in a `FileStore` |
| [`06_settings_and_limits.py`](examples/06_settings_and_limits.py) | Effort, thinking, caching, budgets, compaction |
| [`07_providers.py`](examples/07_providers.py) | One agent on Anthropic, OpenAI and Chat Completions |
| [`08_mcp.py`](examples/08_mcp.py) | An MCP server beside your own tools |
| [`09_skills.py`](examples/09_skills.py) | A skill the model reads when it needs it |
| [`10_plugins.py`](examples/10_plugins.py) | Approvals, limits, a loop guard, and a plugin of your own |
| [`11_durable.py`](examples/11_durable.py) | A durable run on Temporal |
| [`12_tracing.py`](examples/12_tracing.py) | Runs, replies and tool calls as OpenTelemetry spans |
| [`13_coding.py`](examples/13_coding.py) | The coding harness fixing a failing test |

```bash
ANTHROPIC_API_KEY=... uv run examples/01_hello.py
```

## Development

```bash
uv sync --group dev
uv run pytest            # offline: model calls replay from recorded cassettes
uv run ruff check
```

Tests that call a model replay exchanges recorded in `cassettes/` folders. A replay fails when a
request differs from the recorded one. To record again against the real APIs:

```bash
OSTRO_RECORD=1 ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run pytest tests/providers
```

`tests/performance/` holds 87 tasks in 9 suites: plain replies, tool selection, chains, parallel
calls, typed output, error recovery, long memory, large tool results and long streamed replies.
Each runs on Claude Haiku 5.5 and GPT-5.4 nano:
- **Answers:** each case's answer must pass its checks. A case a model got wrong when recorded is
  an expected failure.
- **Speed:** replayed, a run must take under 25 ms of Ostro's own time.

Recording them again runs every case live, which is how Ostro's accuracy on them is measured:

```bash
OSTRO_RECORD=1 ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run pytest tests/performance
```

## License

MIT.
