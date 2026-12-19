# Ostro

An agent framework in which everything is a plugin.

In development. The kernel, messages, providers and the agent loop are built; the harness
(skills, compaction, limits) is next.

## The kernel

`ostro.kernel` keeps the running plugins in line with the loaded ones: it starts each plugin
once the services it requires are provided, stops it when one goes away, and undoes everything a
plugin registered when it unloads or reloads.

```python
from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context, Kernel


class Greeter:
    def __init__(self, greeting: str) -> None:
        self.greeting = greeting


class GreeterConfig(BaseModel):
    greeting: str = "Hello"


class GreeterPlugin(BasePlugin[GreeterConfig]):
    provides = (Greeter,)

    async def apply(self, ctx: Context, config: GreeterConfig) -> None:
        ctx.provide(Greeter, Greeter(config.greeting))


async def main() -> None:
    async with Kernel() as kernel:
        await kernel.load(GreeterPlugin)
        print(kernel.root.get(Greeter).greeting)
```

- **Services** are found by class: `ctx.provide(Service, impl)`, `ctx.get(Service)`. A plugin
  declares what it reads in `requires` and what it provides in `provides`, so the kernel knows
  the dependency graph before running anything: it starts plugins in order, starts those ready
  together in parallel, and refuses conflicts and dependency cycles.
- **One writer:** loads, unloads and reloads are jobs for a single supervisor task, so they never
  interleave and nothing needs a lock. Reloads of one plugin requested together run once.
- **Generations:** a run (a scope) keeps the set of plugins it opened with. A plugin that stops or
  reloads during a run stays alive for it, and is cleaned up when the last such run ends.
- **Effects:** every registration is undone, newest first, when its context is disposed, and
  returns a function that undoes it sooner.
- **Events:** `ctx.on(Event, handler)` for all three kinds: a `Signal` reaches every listener
  (`ctx.emit`), a `Call[R]` runs inside its wrappers (`ctx.call`), and a `Query[R]` takes the
  first answer (`ctx.ask`).
- **Scopes:** `ctx.scope()` opens a per-run context whose services and listeners stay local to it.
  A plugin's `apply` cannot load, unload or reload plugins; it fails instead of deadlocking.
- **Hot reload:** `kernel.reload(plugin)` re-imports the plugin's module and swaps it in. The
  plugin must live in an importable module, not the script being run, and service classes in
  modules that are not reloaded.
- **I/O mark:** `@io` marks methods a durable runtime must run as activities.

## Messages

`ostro.messages` is the one transcript format every provider adapter translates to and from. A
transcript is a list of `Message`, each holding typed parts: `Text`, `File` (images, PDFs, audio,
inline or by URL), `ToolCall`, `ToolResult` and `Thinking`. Data a provider needs back later, such
as a thinking signature, rides along on its part in `provider_data`. `cache_point` marks where a
provider that caches prompts should cache up to. A streamed reply arrives as `Chunk` objects, and
`Message.absorb` folds them into the same message a complete reply would be.

## Providers

`ostro.providers` streams a `Prompt` (model, messages, tools, effort) to a model API over raw
HTTP and yields the reply as `Chunk`s. Each adapter is a plugin that answers `ProviderFor`
lookups for its name, so `anthropic:claude-opus-5-5` reaches the plugin named `anthropic`.

- `AnthropicPlugin`: the Anthropic Messages API, with adaptive thinking, effort, cache points and
  thinking signatures carried back on the next request.
- `OpenAIPlugin`: any OpenAI-compatible Chat Completions API: OpenAI, Ollama, vLLM, llama.cpp,
  LM Studio. Load it once per server, each under its own name.


## Agents and tools

An `Agent` is a pydantic model holding a model name, instructions, effort, a turn limit and the
tools it may use. `agent.run(ctx, messages)` asks the model, runs the tools it calls (several at
once when one reply asks for several), and repeats until the model answers. Replies stream as
`Streamed` signals to the run's own scope. For a different loop, subclass `Agent` and override
`run`.

A `Tool` pairs a pydantic parameter model with an async function. A plugin offers tools by
wrapping `ListTools`, and every call runs through `RunTool`, which wrappers can watch, approve,
refuse or trim.

```python
async with Kernel() as kernel:
    await kernel.load(AnthropicPlugin, AnthropicProvider(api_key=SecretStr("...")))
    await kernel.load(WeatherTools)
    agent = Agent(model="anthropic:claude-opus-5-5", instructions="Answer with the tools.")
    async with kernel.root.scope() as run:
        added = await agent.run(run, messages)
```

## Development

```bash
uv sync
uv run ruff check
uv run pytest
```

Tests that talk to a model replay recorded HTTP exchanges from a `cassettes/` folder beside the
test. To record them again against the live APIs:

```bash
OSTRO_RECORD=1 ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run pytest tests/providers tests/test_agent.py
```

## License

MIT. See [LICENSE](LICENSE).
