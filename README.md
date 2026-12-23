# Ostro

An agent framework built to get the most out of models: fast, accurate, on any provider, and
plugin-based throughout.

- **Fast.** Prompt caching is on by default, and the loop adds little time of its own between
  model calls.
- **Accurate.** What each model is sent is chosen by measuring it, including the wording of a tool
  error and how a reply goes back.
- **Any provider.** Anthropic, OpenAI and any OpenAI-compatible server, over raw HTTP with no vendor
  SDK. Each provider declares what it does natively, and Ostro fills the gaps.
- **Plugins.** Approvals, guards, tool search, effort tuning and durability are all plugins in a
  kernel, and your own work the same way.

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
- [Live sessions](#live-sessions)
- [Providers](#providers)
- [Settings](#settings)
- [Limits, cost and compaction](#limits-cost-and-compaction)
- [Skills](#skills)
- [Plugins](#plugins)
- [Coding harness](#coding-harness)
- [Claude Code](#claude-code)
- [Local models](#local-models)
- [Serving agents to other apps](#serving-agents-to-other-apps)
- [Tracing](#tracing)
- [Durable runs](#durable-runs)
- [Messages](#messages)
- [Errors](#errors)
- [Testing](#testing)
- [Examples](#examples)
- [Development](#development)

## Install

Ostro needs Python 3.13 or later. Every change to `main` is released, once its tests pass.

```bash
uv add ostro
uv add "ostro[temporal]"        # durable runs
uv add "ostro[opentelemetry]"   # tracing
uv add "ostro[claude-code]"     # Claude Code
uv add "ostro[acp]"             # serving other apps
uv add "ostro[vllm]"            # models on this machine
```

vLLM for Macs is not on PyPI, so a project for one names it, and where it is, in its
`pyproject.toml`:

```toml
[project]
requires-python = ">=3.13,<3.14"
dependencies = ["ostro[vllm]", "vllm", "vllm-metal"]

[tool.uv]
environments = ["sys_platform == 'darwin' and platform_machine == 'arm64'"]

[tool.uv.sources]
vllm = { url = "https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl" }
vllm-metal = { url = "https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0/vllm_metal-0.35.0-cp313-cp313-macosx_15_0_arm64.whl" }
```

It depends only on `httpx2`, `pydantic` and `jsonschema`.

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
arrive in pieces. A tool call arrives whole, followed by its result. When a long conversation is
summed up, the summary arrives as a `Compaction`.

```python
from ostro import Text, ToolCall

stream = agent.stream("Do I need a jacket in Paris?")
async for piece in stream:
    match piece:
        case Text():
            print(piece.text, end="")
        case ToolCall():
            print(f"[{piece.name}({piece.arguments})]")
```

Both take `history=`, `session=` and `kernel=`, each described below. The loop runs
until the model answers without calling a tool. A reply's tool calls run concurrently, and their
results go back as one message. Before the last turn `max_turns` allows, the model is told to
finish, and it may call no tools.

`agent.preview(...)` takes the same arguments and returns the first request a run would send,
without sending it: the system prompt as every plugin adds to it, the tools, and the
conversation. Nothing is kept in the store.

```python
prompt = await agent.preview("Do I need a jacket in Paris?", kernel=kernel)
print(prompt.messages[0].text)
print([tool.name for tool in prompt.tools])
```

### Stopping a run

`run.stop()` ends a run at once, whatever it is doing, and keeps what it wrote so far:

```python
run = agent.stream("Write a long story.", session="ada")
async for piece in run:
    show(piece)
    if stop_was_pressed():
        run.stop()
```

The reply being written joins the conversation with the text it had, and its `stop` is `STOPPED`. A
tool still running is cancelled, and its result says so. The iteration then ends, `run.stopped` is
true and `run.output` is not set. The conversation can go on in a later run. A plain function's
tool runs in a thread, which cannot be cancelled: it runs on, and what it returns is dropped.

### Sending a message to a run

`run.send()` gives a run another message while it works:

```python
run = agent.stream("Check the weather in Paris.", session="ada")

# elsewhere, as the run goes
if not run.send("Also check Oslo."):
    ...  # the run is over: start a new one with the message
```

Nothing is cut off. The model reads the message with its next reply, once the reply it is writing and
that reply's tools are done, so a long tool holds the message up. A run that has just answered goes on
to answer the message too, and `run.output` is its last answer.

The message counts against the run's own `max_turns` and budgets. One the run has no turn left to
answer, or is stopped before reading, stays at the end of the conversation, and
`agent.run(None, session="ada")` answers it. `send` returns `False` once the run has its answer, was
stopped or failed.

### Images and files

A prompt can hold files beside its text:

```python
from ostro import File, Text

await agent.run([
    Text(text="What does this invoice come to?"),
    File(media_type="application/pdf", data=Path("invoice.pdf").read_bytes(), name="invoice.pdf"),
])
```

A model is shown images and PDFs as they are, and text files such as CSV and JSON as text. Give a
file its bytes, or a `url` the provider can fetch for as long as the conversation goes on. OpenAI's
Chat Completions takes a `url` for images alone. A tool returns files the same way.

**Files in private storage, or behind links that expire:** keep a permanent address in the `url`,
and give the agent a `load_file` that finds the file by it:

```python
async def load(file: File) -> File | Text:
    data = await bucket.read(file.url)
    if data is None:
        return Text(text=f"{file.name} was deleted.")
    return File(media_type=file.media_type, data=data, name=file.name)

agent = Agent(provider=provider, store=store, load_file=load)
await agent.run(
    [
        Text(text="What does this come to?"),
        File(media_type="application/pdf", url="invoices/7.pdf", name="7.pdf"),
    ],
    session="ada",
)
```

It is called before every request, for each file in the conversation, and the session keeps only
the address. Text sent in a file's place is how to say it is gone, or that a tool must read it, as
for a Word document. Return the same bytes each time, or a link that stays the same, so the
provider's cache still matches. In a durable run the worker's agent loads the files, so they never
pass through Temporal.

## Tools

`@tool` makes a tool of any function:
- The function's name names the tool.
- Its docstring describes the tool to the model.
- Its annotated parameters are the arguments, validated before it runs.

```python
from typing import Annotated
from pydantic import Field

@tool
def shipping_days(country: str) -> str:
    """A plain function runs in a thread, so a blocking call holds up nothing."""
    ...

class Shop:
    def __init__(self, database: Database, customer: str) -> None:
        self.database, self.customer = database, customer

    @tool(timeout_seconds=10)
    async def order_status(
        self, order: Annotated[str, Field(description="The order's id, such as ORD-0042.")],
    ) -> str:
        """Get an order's status."""
        return await self.database.status(order, self.customer)

shop = Shop(database, customer="ada")
agent = Agent(provider=provider, tools=[shop.order_status, shipping_days])
run = await agent.run("Where is order 42?")
```

- **What a tool needs:** a tool that needs a database or the signed-in user is a method, and its
  object holds them. The model never sees the object, and the run is passed nothing. Make the
  object and its agent for each request: ten tools and their agent take about a tenth of a
  millisecond, since the schemas are made once, with the class.
- **Errors:** an error a tool raises goes back to the model as `TypeName: message`, so it can fix
  its call. In measured runs on GPT-5.4 nano, this wording got far more calls fixed than a JSON
  error object.
- **Data for your application:** a tool returns a `Result` to hand the application more than the
  model reads. Its `data` is on the `ToolResult` the run yields and the session keeps, and no
  model is sent it:

  ```python
  @tool
  async def overdue_invoices() -> Result:
      """List the overdue invoices."""
      rows = await database.overdue()
      return Result(f"{len(rows)} invoices are overdue.", data=rows)
  ```

- **Schemas:** schemas are sent without titles and closed to extra arguments. That makes them
  smaller and, on Anthropic, faster to first byte.
- **Reuse:** a function becomes one tool, made once.
- **Read only:** `@tool(reads_only=True)` marks a tool that changes nothing, so `Approvals` runs
  it in every mode. The model never sees the mark.
- **What a call does:** `@tool(acts_on="path", edits=True)` says which parameter names what a call
  acts on, and that it changes that file and nothing else. [`Approvals`](#approval-modes) goes by
  both. The model never sees them.
- **Order:** the calls of one reply run together. `@tool(runs_alone=True)` marks a tool whose calls
  each wait for those before them and hold up those after, such as one that changes what others
  read.
- **Agents as tools:** an agent goes in the same `tools` list. The model calls it by its `name`,
  knows it by its `description`, and gives it a task. It sees nothing else of the conversation:

  ```python
  researcher = Agent(
      name="researcher",
      description="Searches the web and says what it found, with its sources.",
      provider=provider,
      tools=[search, read_page],
  )
  lead = Agent(provider=provider, tools=[researcher])
  ```

  It runs in the lead's kernel, so the same approvals and tracing cover each call it makes. What it
  uses counts in the lead's `run.usage` and budgets as it goes, and is charged to the lead's ledger
  unless it has one of its own. Stopping the lead stops it. Several can work at once.

The full version is in [`examples/03_tools.py`](examples/03_tools.py).

## MCP servers

An MCP server goes in the same `tools` list as your functions. A tool is a tool wherever it comes
from.

```python
from ostro.protocols.mcp import HttpServer, StdioServer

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

For a shape known only as the program runs, such as one a user drew up, `output` takes a JSON
schema, and the answer is plain JSON values:

```python
schema = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "celsius": {"type": "integer"}},
    "required": ["city", "celsius"],
}
run = await Agent[dict](provider=provider, output=schema).run("Report on Paris.")
run.output["celsius"]
```

Ostro holds the answer to every rule in the schema, those the provider's API does not take
included. A link the schema makes to another document is not opened. OpenAI takes a schema only
when its top level is an object.

## Conversations and sessions

To go on from an earlier run, pass its messages:

```python
first = await agent.run("My name is Ada.")
second = await agent.run("What is my name?", history=first.messages)
```

Or give the agent a store and each run a session. The run loads the session and keeps each
message the moment it completes:

```python
from ostro.storage import FileStore, MemoryStore

agent = Agent(provider=provider, store=FileStore(directory=Path("sessions")))
await agent.run("Remember: my favorite color is green.", session="ada")
await agent.run("What is my favorite color?", session="ada")
```

`FileStore` writes one JSON Lines file per session and only ever appends to it. `MemoryStore`
keeps sessions in memory. A store of your own subclasses `BaseStore` with `load`, `append` and
`delete`.
`append` is given the place its messages go, counted from 0, so a write made twice keeps each
message once.

Run one agent at a time on a session. When two runs write to one, the first to reach a place
keeps it, and the other stops with `ConflictError` rather than mix the two conversations. In a
durable run, naming the workflow after the session makes Temporal see to that.

A run with no prompt goes on from its history or session as it stands, asking the model for the
next reply: after a crash, say, or when a durable run hands off. It counts its turns and spending
from the latest prompt, so it keeps to the limits of the run it goes on with:

```python
run = await agent.run(None, session="ada")
```

A tool call the crash cut off is not made again: the model is told that it may have run in part, or
not at all.

`store.delete(session)` deletes one for good.

## Live sessions

A `Session` holds a conversation open for an application to show and steer. It starts a run for
what the user says, or gives it to the run that goes, and shows what is said and done to everyone
who watches:

```python
from ostro import Session

session = Session("ada", agent)
await session.open([Approvals(review=ask)])   # plugins, in a kernel of the session's own

await session.send("Fix the failing test.")   # returns at once: the run goes on by itself
async for entries in session.watch():         # all so far, then each as it comes
    show(entries)

await session.send("And update the docs.")    # joins the run, or starts the next
session.stop()                                # ends the run, and keeps what it did
await session.close()
```

- **Entries:** each is one `part`, and whether the `user` said it. Text and thinking come in pieces,
  which `Entry.joined` joins. The calls a subagent makes are among them.
- **How a run ended:** `await session.turn` waits for its end and raises what failed it.
  `session.start(None)` goes on from there.
- **Kept or not:** with a `store` on the agent, the session opens with what was said before. Without
  one, it lasts until it is closed.
- **Another process:** `session.close(stop=False)` cuts the run off where it is. In a session opened
  later on the same store, `session.start(None)` goes on with it, as it does after a crash.
- **Another model:** set `session.agent`, and the next run uses it.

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
  Ollama, OpenRouter or a gateway.
- **`VLLM`** runs an open model on this machine: see [Local models](#local-models).

Providers made for the same address share one HTTP client per event loop, so a provider made for
each run opens no connection of its own. `provider.open(client)` gives one a client of your own.
Transient failures (408, 429, 5xx, 529 and network errors) are retried, honoring `retry-after`.
A 429 that says the account's quota is spent is not.

`await provider.list_models()` returns the models a provider can be asked for, each with its `id` and
a `name` for people: those the API lists for your key, those Claude Code offers, or for `VLLM`, the
chat models already on this machine.

Each provider lists what its API does natively. A setting goes only to a provider that lists its
capability; otherwise it is left out, and Ostro's own fallback does the work where one exists.
Each provider is listed for its reference model:

| Capability | Anthropic | OpenAI | OpenAIChat | VLLM |
|---|---|---|---|---|
| `structured_output` | yes | yes | yes | yes |
| `effort` | yes | yes | | |
| `readable_thinking` | yes | yes | | |
| `sampling` | | yes | yes | yes |
| `stop_sequences` | yes | | yes | yes |
| `prompt_cache` | yes | yes | yes | yes |
| `compaction` | yes | | | |
| `embedding` | | yes | yes | |

A provider that lists `embedding` turns text into vectors with an embedding model, through the
`/embeddings` API that OpenAI and the servers compatible with it share:

```python
embedded = await OpenAI(model="text-embedding-3-small", api_key=...).embed(
    ["first text", "second text"], dimensions=256,
)
embedded.vectors   # one list of floats per text, in order
embedded.usage     # tokens read, and their cost when the model's price is listed
```

A provider of your own subclasses one of two bases, and streams each reply from `stream`:
- **`BaseAPI`** is for a model API. It has the key, the address, the shared client and the retries.
- **`BaseProvider`** is for anything else that can power an agent. One that is a program
  with a loop of its own, as Claude Code is, returns a `BaseProgram` from `program`. The run and
  the program pass each other only messages, so plugins, approvals and budgets hold for it too.

A conformance suite (`tests/providers/apis/test_conformance.py`) runs every model
API's provider through the same recorded tests. A new one is ready when it passes them.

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
    max_turns=50,              # the most replies a run asks for, or None
    token_budget=200_000,      # a run past it raises LimitError
    cost_budget_usd=1.00,      # likewise, in dollars
    compact_at_tokens=150_000, # sum a long conversation up at this size, the default
    result_chars=20_000,       # the most of a tool result the model reads at once
    ledger=ledger,             # spending across runs, against per-scope limits
)
```

- **Cost:** each reply's usage carries its cost, from a model table built from OpenRouter's public
  model list (`scripts/model_lists.py`). It counts cache reads and writes and long-prompt rates.
  Pass `price=` to a provider for a model the table lacks.
- **Context window:** `provider.context_window` comes from the same table, or pass
  `context_window=`. Before each request the run emits `ContextRead`, for a context meter.
- **Compaction:** every agent sums a long conversation up at `compact_at_tokens`, and later
  requests start from the summary. Left unset, that is 150,000 tokens, or four fifths of the
  size at which the model starts to cost more or its context window ends, when that is less.
  `None` never compacts.
- **When a step ends:** from just over half of the limit (80,000 of 150,000), a new prompt has the
  conversation before it summed up first, since nothing is half done then. With
  `step_tool=True` the model gets a `step_done` tool too, to say when a piece of a long run is
  finished. Models differ in how well they judge that, so try it on yours.
- **What a summary keeps:** the user's own messages go back word for word after it, those sent to a
  run as it went included, so a rule the user gave early on is not lost. A very long one, such as a pasted log, is cut to its start.
  Files are not sent again.
- **Who writes it:** Claude sums a conversation up itself, on every model since 4.6. Any other
  model is asked to. Either way the request repeats the conversation, so it is read from the
  cache, and the summary is text any other provider can go on from.
- **History:** the whole history stays in `run.messages`, and requests send only what follows the
  latest summary.
- **Long results:** a tool result past `result_chars` is cut to its start, or past the tool's own
  `@tool(result_chars=...)`. With a store, the whole text is kept there under a handle, and the
  model reads on with the built-in `read_result` tool, `result_chars` at a time. Without one,
  the note only says how much was cut.
- **Spend across runs:** a ledger keeps what runs spend against limits that outlast one run, such
  as a user's or a team's. The agent's `scopes` name who it runs for. Each request is refused with
  `LimitError` once one of them is spent, and each reply's cost, a broken-off one's included, is
  charged to every one. Give every agent the same ledger.
  `MemoryLedger` keeps it in memory; a ledger of your own subclasses `BaseLedger` with `check` and
  `charge`, such as one on your database. It needs the provider's price.

```python
from ostro.storage import MemoryLedger

ledger = MemoryLedger(limits_usd={"team-ops": 50.0})
agent = Agent(provider=provider, ledger=ledger, scopes=["ada", "team-ops"])
```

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

A `Kernel` holds plugins, and a run given the kernel applies every one. A plugin registers
handlers on the events a run emits. It wraps calls the way middleware does, and listens to
signals:

| Event | When | A handler can |
|---|---|---|
| `StreamReply` | each model reply | change the prompt, watch or replace the reply |
| `RunTool` | each tool call | refuse it, change it, change its result |
| `ListTools` | once per run | offer tools, hide tools |
| `ListInstructions` | once per run | add a part to the system prompt, ahead of the agent's instructions |
| `ListSkills` | once per run | offer skills |
| `StartRun` | a run starts: its tools are listed and its history loaded | act around the start |
| `KeepMessages` | each message a run keeps in its session's store | watch it, act around it |
| `ContextRead` | before each model request | read how full the context is: about how many tokens the request starts from, and the model's window |
| `RunEnded` | a run ends | watch it; it carries what ended it |

```python
from ostro import Kernel, RunTool
from ostro.plugins.guards import LoopGuard
from ostro.plugins.tools import Approvals

async def on_call_only(event: RunTool) -> str | None:
    if event.call.name == "restart" and "on-call" not in event.run.agent.scopes:
        return "Only the engineer on call may restart a service."
    return None

agent = Agent(provider=provider, tools=[restart], scopes=["ada", "intern"])
async with Kernel() as kernel:
    await kernel.load(Approvals(review=on_call_only))
    await kernel.load(LoopGuard())
    run = await agent.run("Restart billing.", kernel=kernel)
```

The built-in plugins:

| Plugin | From | What it does |
|---|---|---|
| `Approvals` | `ostro.plugins.tools` | Lets a call run as its mode allows: read, ask, edit or auto |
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

async with Kernel() as kernel:
    workspace = await kernel.load(LocalWorkspace(root="."))
    ran = await workspace.execute("git status --short", timeout_seconds=30)
    print(ran.exit_code, ran.output)
```

A plugin of your own is a class with an `apply` method:

```python
from ostro import BasePlugin, Context

class Timing(BasePlugin):
    async def apply(self, ctx: Context) -> None:
        ctx.on(RunTool, self.timed)

    async def timed(self, event: RunTool, proceed) -> ToolResult:
        started = time.perf_counter()
        result = await proceed(event)
        print(event.call.name, time.perf_counter() - started)
        return result
```

Kernel behavior:
- **Settings:** a plugin is a pydantic model, and its fields are its settings, validated when it
  is made, as in `LoopGuard(max_repeats=5)`. A setting can change while the plugin runs.
- **Services:** plugins share services through `ctx.provide` and `ctx.get`, and declare them in
  `requires` and `provides`. The kernel starts plugins in dependency order and refuses cycles.
- **Reload:** `kernel.reload(plugin)` re-imports an edited plugin and swaps it in without a
  restart, keeping its settings. `kernel.reload(plugin, max_chars=500)` changes one as it
  reloads. If the edit fails to start, the previous version runs again.

## Coding harness

A harness is a plugin that turns any agent into one for a kind of work. `Coding` is the first,
for working in a repository. It lives in this repository as its own package, `ostro-coding`,
which `uv sync` installs. Its prompt is `prompt.md`, its skills are folders in `skills/`, and its
tools are in `harness.py`, each described by its docstring. Load it beside a workspace:

```python
from ostro.plugins.workspaces import LocalWorkspace
from ostro_coding import Coding

async with Kernel() as kernel:
    await kernel.load(LocalWorkspace(root="."))
    await kernel.load(Coding(timeout_seconds=300))
    run = await agent.run("The tests fail. Fix the bug.", kernel=kernel)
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
- **Searches:** `glob` and `grep` leave out what git ignores, and installed packages such as
  `node_modules`, unless asked for a path inside. Past 200 results, they say how many more there
  are.
- **Order:** `write`, `edit` and `run` each run alone, in the order the model sent them, so a reply
  can hold several edits to a file and the command that checks them. `Approvals` asks about each in
  its turn.
- **Long output:** a command's output past `output_chars` keeps its start and its end, and says
  how much was cut between them.
- **Paths:** `glob` and `grep` refuse a path outside the repository. `run` is not confined: on a
  `LocalWorkspace` it runs as your user.
- **Durable runs:** give the workspace and `Coding` to the worker's `OstroPlugin`, not to the
  workflow's kernel. See [Durable runs](#durable-runs).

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

A task gives the agent up to eight hours, so a run takes up to 1,000 turns. `--ak` changes that,
such as `--ak max_turns=200`, and sets the agent's `compact_at_tokens` and `step_tool` too.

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
| `edit` | Runs when it only changes a file under `root` that is not hidden. Others need the review |
| `auto` | Runs |

The mode can change at any moment, even in the middle of a run: the next call uses it. Every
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

`approvals.allow(event)` lets calls like one run without the review from then on. For a shell command
that is the same command, and for a tool with no `acts_on`, any call of it. They are kept in
`approvals.allowed`, such as `run(pytest -q)`, to give to the next `Approvals`.

## Claude Code

`ClaudeCode` is a provider: an agent given it is powered by Claude Code, on your Claude plan or an
API key.

```python
from ostro.providers import ClaudeCode

agent = Agent(provider=ClaudeCode(root="my-project"), tools=[look_up_order])
async with Kernel() as kernel:
    await kernel.load(Approvals(mode=ApprovalMode.ASK, review=review))
    run = await agent.run("Why does checkout fail?", kernel=kernel)
```

It needs the `claude-code` extra, [Claude Code](https://code.claude.com/docs/en/setup), and the
adapter that speaks the [Agent Client Protocol](https://agentclientprotocol.com) for it. Install
this version of the adapter, since the part of the protocol that carries tools is still changing:

```bash
npm install -g @agentclientprotocol/claude-agent-acp@0.119.2
```

The agent is like any other: tools, MCP servers, skills, `output`, sessions, `stream`, `send`,
`stop`, limits and plugins.

- **Claude Code is as you know it:** its system prompt, which `instructions` add to, its tools and
  subagents, and your settings, commands, skills, hooks, MCP servers and `CLAUDE.md`. A prompt is
  read as if typed there, so `/commands` and `@files` work.
- **Every tool call goes through `RunTool`,** Claude Code's own and its subagents' included. A call
  a plugin refuses never runs, and the model reads a result as the plugins left it. When Claude
  Code cannot take a changed result, as for a command that failed, the run fails before the model
  reads it.
- **Budgets, `max_turns` and the ledger are checked between replies:** Claude Code waits for the
  run before it asks its model again. On a plan, a reply costs nothing.
- **What its subagents use counts** in `run.usage`, the budgets and the ledger, as do the requests
  Claude Code makes by itself, such as to sum up a long conversation. It is on the reply after,
  as `beside`. Until the turn ends, only part of what a subagent wrote is known, so a budget can
  end a run a little late, and a run that is stopped counts a little less than it used.
- **A conversation goes on** from what Claude Code saved of it. When that is gone, as on another
  machine, it is told the conversation instead, with what each tool call returned, so work that is
  done is not done again. It can also move to another provider and back.
- **`root`** is the folder it works in. The tools that only read are kept to it. An approved write
  or shell command is not.
- **It can name the conversation.** With `ClaudeCode(titled=True)`, Claude Code gives it a title as
  it does in a terminal, and each reply carries it as `title`. That asks a small model once.
- **Settings are fixed when a run starts,** so a plugin that changes them between replies, such as
  `AdaptiveEffort` or `ToolSearch`, fails the run.
- **Durable runs** hold it on one worker, and another takes over when that one is lost: see
  [Durable runs](#durable-runs).

### Its account

```python
from ostro.providers import ClaudeCodeAccount

account = ClaudeCodeAccount()              # the Claude plan signed in to on this machine
account = ClaudeCodeAccount(api_key=...)   # or each request billed to a key

if not (await account.status()).signed_in:
    await account.sign_in()                # opens Anthropic's own sign-in

agent = Agent(provider=ClaudeCode(account=account))
```

- **Ostro never sees a token.** Claude Code signs the person in and keeps the sign-in. For a machine
  with no browser, make a year-long token with `claude setup-token` and set it as
  `CLAUDE_CODE_OAUTH_TOKEN`: Claude Code reads it there.
- **Only the account you chose is billed.** Claude Code prefers an `ANTHROPIC_API_KEY` in the
  environment to a plan, so one meant for something else would be billed. Ostro blanks it, and
  every other credential that comes before the account's.
- **A shell command can read an API key,** since Claude Code passes its variables on. It does not
  pass on the year-long token, but on Linux a command can still find it in `/proc`. To hide both,
  set [`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1`](https://code.claude.com/docs/en/env-vars), which on
  Linux needs `bubblewrap`.
- **`status()`** gives `signed_in`, the `method` Claude Code would use, and `expires_at` when it is
  known. It does not try the credential, so a revoked one shows as signed in until a run fails.
- **A run with nobody signed in** fails with `SignedOutError`. Any other `SignInError` is one that
  signing in does not put right, such as Claude Code missing.
- **`sign_in()`** waits for the person, and cancelling it gives up. Use it again to renew a sign-in
  that is about to end.
- **Whose plan:** Anthropic allows a plan for your own use. A product for others
  [needs an API key](https://code.claude.com/docs/en/legal-and-compliance).

## Local models

`VLLM` runs an open model from Hugging Face on this machine, with [vLLM](https://docs.vllm.ai). It
is a provider like any other: tools, typed output, plugins and sessions work the same.

```python
from ostro.providers import VLLM

model = VLLM(model="mlx-community/Qwen3.5-4B-MLX-4bit", context_window=32_768)
agent = Agent(provider=model, tools=[order_status])
run = await agent.run("When does order 81 arrive?")
await model.stop()   # frees the memory
```

The first reply downloads the model and loads it. An app can do each itself, and show how far it is:

```python
found = await VLLM.search("qwen")       # id, size_bytes, license, downloads, gated, fits

async for step in model.download():     # goes on where it was broken off
    print(step.done_bytes, step.total_bytes)
await model.start()
```

- **Where it runs:** a Mac with Apple silicon, macOS 15 and Python 3.13, or Linux with an NVIDIA
  GPU. On Windows, run Ostro in WSL. On a Mac, take a model converted for it, as `search` returns.
- **What it needs:** `ostro[vllm]`, about 2 GB of packages. vLLM asks for exact versions of some, so
  it can clash with others you use. On a Mac, installing it needs `git`.
- **Models** go in Hugging Face's own cache, `~/.cache/huggingface`, which other programs share.
- **Sharing:** agents whose providers load a model the same way share it. It stays loaded until
  `stop`, or until your process ends, however that ends.
- **Reach:** it answers on a socket only your user can open, not on a network port.
- **Memory:** a model whose files are larger than the free memory is refused. `fits` in a search
  says whether it could load with nothing else running.
- **Tools and thinking:** models write these in different ways, told by the model's chat template.
  For one Ostro does not know, set `tool_parser` and `reasoning_parser` to vLLM's names for them.
- **Typed output:** the model is told the schema. vLLM can hold it to the schema or let it call
  tools, not both in one reply, so while it has tools Ostro checks the answer and asks again.

Small models can think for a long time, even about simple things. `thinking=False` has one answer at
once.

These settings load the model, so another value loads it again: `context_window`, `memory`,
`parallel`, `tool_parser`, `reasoning_parser`, and `options` for anything else vLLM's command takes.
These hold for each reply: `thinking`, `top_k`, `min_p`, `repetition_penalty` and `seed`, beside
`Settings(temperature=..., top_p=...)`. Left unset, they are as the model's makers advise.

For a vLLM that already runs somewhere, use `OpenAIChat` with its address.

## Serving agents to other apps

An editor or app that speaks the Agent Client Protocol (ACP), such as Zed, can run your agent. It
starts your program and talks to it over standard input and output:

```python
from ostro.protocols.acp import ACPServer, ACPSession

server = ACPServer(
    agent=lambda root: Agent(name="coder", provider=provider, store=store),
    plugins=lambda root: [
        LocalWorkspace(root=root), Coding(), Approvals(review=ACPSession.review),
    ],
)
asyncio.run(server.serve())
```

Each conversation is a session in a kernel of its own. `agent` and `plugins` are given the folder
it works in. In Zed, add the program to `agent_servers` in the settings:

```json
{
  "agent_servers": {
    "coder": {"type": "custom", "command": "python", "args": ["/path/to/server.py"], "env": {}}
  }
}
```

- **It is shown as it goes:** text, thinking, tool calls and their results, and how full the context
  is with what the session cost.
- **Approvals:** `Approvals(review=ACPSession.review)` asks the app's user about each call that
  changes things. "Always allow" lasts for the tool and the session. Without `Approvals`, every call
  runs unasked.
- **Sessions:** with a `store`, the app can open an earlier conversation again. Without one, a
  session lasts as long as the program.
- **What the user gives it** is used: images, files, and MCP servers over stdio or HTTP.
- **Cancelling** stops the run. A prompt sent while a run goes joins it, as `run.send` does.
- **Standard output is the app's:** print nothing to it. Logs go to standard error.

It needs `ostro[acp]`. The full version is in
[`examples/15_acp_server.py`](examples/15_acp_server.py).

## Tracing

With the `opentelemetry` extra, load `Tracing` into the kernel. Its spans and metrics follow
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
- **Durable runs:** load `Tracing` in the workflow's kernel beside `Temporal`, and give the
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
await kernel.load(Temporal())
await kernel.load(Tracing())
```

```
RunWorkflow:Forecast                     2353 ms
  invoke_agent forecaster                2352 ms
    RunActivity:ostro.offer                 0 ms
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

With the `temporal` extra, run the agent inside a Temporal workflow, in a kernel with the
`Temporal` plugin. A run starts with one activity, which lists what it offers and loads its
session. After that, each model reply and each tool call is an activity. Activities are retried
on failure and never run twice once they finish, so a worker restarted mid-run picks up where it
stopped.

```python
@workflow.defn
class Forecast:
    @workflow.run
    async def run(self, prompt: str) -> str:
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await forecaster().run(prompt, kernel=kernel)
        return run.text

plugin = OstroPlugin(agent=lambda name, given: worker_agent)
client = await Client.connect("localhost:7233", plugins=[plugin])
```

The activities find the worker's copy of the agent by name, so the API key stays on the worker
and never enters the workflow's history. So do its ledger and store: the reply step checks and
charges the worker's ledger, and the tool step cuts a long result and keeps the rest in the
worker's store, so it never enters the history whole. A ledger's refusal is not retried. To
trace durable runs, see [Tracing](#tracing). `OstroPlugin(publish=...)` shows the run live from the
worker, given each event and what the workflow gave: a `ContextRead` before each reply, the reply's
chunks as they arrive, and each tool call before it runs and its result after. See
[`examples/11_durable.py`](examples/11_durable.py).

**Tell the worker who a run is for.** The worker is another process, so it makes the agent again for
each step. What it needs to know goes in `Temporal(given=...)`, and reaches the function that makes
the agent:

```python
await kernel.load(Temporal(given={"customer": customer}))  # in the workflow

def found(name: str, given: dict[str, str]) -> Agent:      # on the worker
    shop = Shop(database, given["customer"])
    return Agent(name=name, provider=provider, tools=[shop.order_status])

plugin = OstroPlugin(agent=found)
```

`given` is anything JSON can hold. Set `OstroPlugin(given_type=...)` to get a dataclass or a pydantic
model back as one. It joins the workflow's history, so leave secrets out. The workflow's agent needs
no tools but those that orchestrate, described below. Give both agents the `scopes`: approvals in
the workflow read its agent's, and the ledger charges the worker's.

**Give a durable run a session.** The reply activity then keeps the session itself, and is sent
only what the store does not hold: the latest results whole, earlier messages by their place in
the session, and tools by name. The workflow's history grows by the same amount with every call,
however long the conversation is. Without a session, every reply activity carries all of it. A
tool's result is stored when the next reply starts; `publish` shows it at once.

**Long conversations and images.** Temporal refuses any one payload over 2 MB: a session that
long when a run loads it, or a single result with a large image. A session Ostro or the provider
summed up is loaded from its latest summary on, so it stays small. For the rest, give the client
storage for large payloads, as Temporal's S3 and Google Cloud drivers are. Anything past 256 KB
then goes there, and the workflow's history holds a pointer to it:

```python
from dataclasses import replace

from temporalio.contrib.aws.s3driver import S3StorageDriver
from temporalio.contrib.aws.s3driver.aioboto3 import new_aioboto3_client
from temporalio.converter import DataConverter, ExternalStorage

driver = S3StorageDriver(client=new_aioboto3_client(s3), bucket="large-payloads")
client = await Client.connect(
    "localhost:7233",
    data_converter=replace(
        DataConverter.default, external_storage=ExternalStorage(drivers=[driver]),
    ),
    plugins=[plugin],
)
```

Nothing deletes what is stored: have the bucket expire it, later than Temporal's own retention.
A codec that encrypts payloads goes in the same `data_converter`. `OstroPlugin` keeps both.

**Stopping a run.** Keep the run where a signal can reach it, and the workflow lives on:

```python
@workflow.defn
class Chat:
    going: Run | None = None

    @workflow.signal
    def stop(self) -> None:
        if self.going:
            self.going.stop()

    @workflow.run
    async def run(self, prompt: str, session: str) -> str:
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            self.going = agent.stream(prompt, session=session, kernel=kernel)
            async for _ in self.going:
                pass
        return self.going.text
```

A step hears of it with its next heartbeat, within about two seconds. Those heartbeats also tell
Temporal soon when a worker is lost. Temporal Cloud bills each one as an action.

**Sending a message to a run.** A signal does this too. One that comes before the run starts, or once
it is over, is the workflow's to run next:

```python
    @workflow.signal
    def send(self, text: str) -> None:
        if not (self.going and self.going.send(text)):
            self.unsent.append(text)
```

**Plugins in a durable run.** Workflow code does no I/O, so where a plugin loads depends on what
it does:
- **It only decides**, as `Approvals`, `Tracing`, `ToolSearch` and the guards do: load it in the
  workflow's kernel, beside `Temporal`.
- **It does I/O**, as a workspace and the [coding harness](#coding-harness) do: give it to
  `OstroPlugin`. The start of the run and each tool call open a kernel on the worker with these
  plugins, and close it after. Their tools, skills and instructions join the run's.

```python
plugin = OstroPlugin(
    agent=lambda name, given: coder,
    plugins=lambda name, given: [LocalWorkspace(root=given["repo"]), Coding()],
)
```

Return new plugins each time. A call can run on any worker, so a plugin keeps nothing from one to
the next, and `given` says where what it acts on lives. A command `Coding` runs may take
300 seconds, as long as a tool call may: for longer ones, set `Temporal(tool_seconds=...)` above
`Coding(timeout_seconds=...)`, so the harness stops a command before Temporal stops the call.

**Claude Code in a durable run.** Give the workflow's agent and the worker's a `ClaudeCode` with the
same model, and the worker's its account and `root`. One worker holds Claude Code until the run
ends, on a task queue of the run's own. Its replies and its own tools run there as steps, and
plugins in the workflow decide on each call, its subagents' included. When that worker is lost or
shut down, another takes over and tells a new Claude Code the conversation:
- Work that is done is not done again. A call that was running comes back as an error that says so,
  for the model to look at what it left behind.
- `root` must hold the same files on every worker: keep them with a project, described below, or
  use a shared volume.
- Each run under way takes one of its worker's places for activities, which are 100 unless you set
  `max_concurrent_activities`.
- `tool_seconds` does not limit Claude Code's own tools, which have limits of their own.

**Keeping a project's files.** A run that changes files needs them on whichever worker goes on with
it. When the project is a git repository whose remote the workers can push to, name it in the
workflow and say on the worker where it is:

```python
await kernel.load(Temporal(project=session))  # in the workflow

root = Path("/work/shop")
plugin = OstroPlugin(                          # on the worker
    agent=found,
    plugins=lambda name, given: [LocalWorkspace(root=root), Coding()],
    project=lambda given: GitProject(root=root, url="git@github.com:me/shop.git", setup="npm ci"),
)
```

`GitProject` is in `ostro.plugins.durability`. One worker takes every step of the run, and after each
tool call that changed files it pushes a checkpoint to `refs/ostro/` and the name on `origin`. When
that worker is lost, another clones the project if it is not there, sets it to the latest
checkpoint, and goes on. What a command had half done is gone. A later run with the same name goes
on with the same files.

- Your branches on the remote are not touched, nor is what you have staged in `root`. A checkpoint
  keeps the branch the folder is on and the commits made there.
- Everything git does not ignore is pushed, committed or not, and whoever can read the remote can
  read it. Ignore files that hold secrets.
- What git ignores is not kept. `setup` makes it again, once in each folder.
- Changes inside submodules and files in Git LFS are not kept.
- Give each run a `root` of its own: opening a project sets the folder to its checkpoint. What was
  there and differs is kept first, in that folder's repository, under `refs/ostro-replaced/`.
- git signs in as it does for the worker's user, and never asks for a password. A run whose project
  cannot be set up fails with a `GitError`. A checkpoint that cannot be pushed is logged, and the
  next one holds its changes too.
- Nothing deletes checkpoints. `git push origin --delete refs/ostro/NAME` does.

**Waiting for a person.** `Approvals.review` runs in the workflow, around the tool step, so it can
wait on a signal for as long as a person takes. The app learns that a call is waiting from the
reply's chunks, which carry the call:

```python
@workflow.defn
class Chat:
    def __init__(self) -> None:
        self.decisions: dict[str, str | None] = {}

    @workflow.signal
    def decide(self, call_id: str, refusal: str | None) -> None:
        self.decisions[call_id] = refusal

    async def review(self, event: RunTool) -> str | None:
        try:
            await workflow.wait_condition(
                lambda: event.call.id in self.decisions, timeout=timedelta(days=1),
            )
        except TimeoutError:
            return "No one decided in time."
        return self.decisions.pop(event.call.id)
```

Load `Approvals(review=self.review)` in the workflow's kernel.

**Continuing as new.** A long run's workflow history can grow past what Temporal keeps well.
`Temporal(continue_as_new=...)` is called with the run before each reply. Continue as new there,
and the new workflow run goes on from the session with no prompt, its turns and budgets still
counted from the prompt:

```python
async def hand_off(run: Run) -> None:
    if workflow.info().is_continue_as_new_suggested():
        workflow.continue_as_new(args=[None, run.session])

await kernel.load(Temporal(continue_as_new=hand_off))
```

**Agents as tools.** An agent among the workflow's agent's tools runs in the same workflow, and each
of its replies and tool calls is a durable step. The worker finds it among its own agent's tools.
`publish` is given only what the lead writes.

**Child workflows.** `@tool(orchestrates=True)` marks a tool whose function only starts durable
work. A durable run calls it in the workflow, where it can start a child workflow, instead of as
a step on a worker. It suits an agent whose work is long enough to need a history of its own: the
child workflow runs it in a kernel of its own, and its answer is the tool's result. What it uses is
not counted in the run.

```python
@tool(orchestrates=True)
async def research(question: str) -> str:
    """Ask the researcher."""
    return await workflow.execute_child_workflow(Research.run, question)
```

The tool must be one of the workflow's agent's own tools. Outside a durable run, the mark changes
nothing.

With `InjectionScreen` in the workflow's kernel, its judge's request is a reply step too. The
factory is asked for the name `InjectionScreen.judging` and returns an agent with the judge's
provider:

```python
def found(name: str, given: Any) -> Agent:
    if name == InjectionScreen.judging:
        return Agent(name=name, provider=Anthropic(model="claude-haiku-5-5", api_key=key))
    return worker_agent
```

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
| `Compaction` | a summary of the conversation before it |

A part keeps what a provider needs back on a later request, such as a thinking signature, in
`provider_data`. A streamed reply arrives as `Chunk`s that `Message.absorb` folds into the same
message a complete reply would be. Messages are pydantic models and round-trip through JSON.

## Errors

Every error Ostro raises derives from `OstroException` (in `ostro.lib.exceptions`) and carries a
`context` dict:

| Error | When |
|---|---|
| `ProviderError` | the API refused the request after retries, or broke off a reply. `retryable` says whether trying again could help: in a durable run, one that can't is not tried again |
| `OutputError` | no answer fit the output type within `max_turns` |
| `ConflictError` | another run wrote to the run's session |
| `LimitError` | a run went past `token_budget` or `cost_budget_usd`, or its agent's ledger refused a request |
| `MCPError` | an MCP server refused or failed |
| `ACPError` | an agent program reached over ACP refused a request, broke off, or could not be started |
| `GitError` | a durable run's project could not be cloned, set up or kept |
| `SignInError` | an outside agent, such as Claude Code, could not be signed in, or its program is missing |
| `SignedOutError` | nobody is signed in to one. It is a `SignInError` |

## Testing

`ostro.testing.Scripted` is a provider that plays back replies you write, so a test drives an
agent, its tools and its plugins with no model and no recording. It keeps every request it was
sent in `prompts`.

```python
from ostro.testing import Scripted, answering, calling

looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
provider = Scripted(replies=[calling(looking), answering("Paris is city_042.")])
run = await Agent(provider=provider, tools=[city_id]).run("Find Paris.")
assert run.text == "Paris is city_042." and len(provider.prompts) == 2
```

`Scripted(reply=...)` takes a function from each request to its reply instead, for a test whose
replies depend on what the agent sent.

## Examples

Each example runs on its own, with the API key it names in the environment:

| Example | Shows |
|---|---|
| [`01_hello.py`](examples/01_hello.py) | An agent, a run, its usage and cost |
| [`02_streaming.py`](examples/02_streaming.py) | Text, tool calls and results as they happen |
| [`03_tools.py`](examples/03_tools.py) | Async and plain tools, a tool that holds its database, timeouts, an error the model fixes |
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
| [`14_claude_code.py`](examples/14_claude_code.py) | Claude Code fixing one on your Claude plan, asking before each change |
| [`15_acp_server.py`](examples/15_acp_server.py) | A coding agent for an editor that speaks ACP, such as Zed |
| [`16_local_model.py`](examples/16_local_model.py) | An open model on this machine, downloaded, loaded and asked |

```bash
ANTHROPIC_API_KEY=... uv run examples/01_hello.py
```

## Development

```bash
uv sync --group dev
uv run pytest            # offline: model calls replay from recorded cassettes
uv run ruff check
```

Where the code is, in `src/ostro/`:

| Folder | What it holds |
|---|---|
| `core/` | what an agent is and how it runs, and the base of everything that plugs into it |
| `providers/` | what powers an agent: model APIs, and Claude Code |
| `plugins/` | what changes how an agent behaves, such as approvals, guards and tracing |
| `storage/` | where conversations and spending are kept |
| `protocols/` | how Ostro talks to other programs, such as MCP servers and agents that speak ACP |
| `lib/` | small helpers, and the errors |

`core/` imports no other folder but `lib/`, and an application imports from `ostro` rather than
`ostro.core`, so the core can change inside without breaking it. `tests/` has the same folders, and
`tests/test_layout.py` checks both rules.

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
- **Durable speed:** on Temporal's test server, a run that keeps a session must cost less than
  the same run on pydantic-ai that keeps none, in time, history and replay. It must take one step
  more than a workflow written by hand, and its history must grow by the same amount with every
  call. `uv run python -m tests.performance.durable` prints what each costs.

Recording them again runs every case live, which is how Ostro's accuracy on them is measured:

```bash
OSTRO_RECORD=1 ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run pytest tests/performance
```

## License

MIT.
