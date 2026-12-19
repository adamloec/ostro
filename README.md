# Ostro

An agent framework in which everything is a plugin.

In development. The plugin kernel is built; message format, providers and the agent loop are next.

## The kernel

`ostro.kernel` loads plugins, wires the services they provide to the plugins that require them,
and undoes everything a plugin registered when it unloads or reloads.

```python
from pydantic import BaseModel

from ostro.kernel import BasePlugin, Context, Kernel


class Greeter:
    def __init__(self, greeting: str) -> None:
        self.greeting = greeting


class GreeterConfig(BaseModel):
    greeting: str = "Hello"


class GreeterPlugin(BasePlugin[GreeterConfig]):
    async def apply(self, ctx: Context, config: GreeterConfig) -> None:
        ctx.provide(Greeter, Greeter(config.greeting))


async def main() -> None:
    async with Kernel() as kernel:
        await kernel.load(GreeterPlugin)
        print(kernel.root.get(Greeter).greeting)
```

- **Services** are found by class: `ctx.provide(Service, impl)`, `ctx.get(Service)`. A plugin lists
  the services it reads in `requires`, and starts once all of them are provided.
- **Effects:** every registration is undone, newest first, when its context is disposed, and
  returns a function that undoes it sooner.
- **Events:** `ctx.on(Event, handler)` for all three kinds: a `Signal` reaches every listener
  (`ctx.emit`), a `Call[R]` runs inside its wrappers (`ctx.call`), and a `Query[R]` takes the
  first answer (`ctx.ask`).
- **Scopes:** `ctx.scope()` opens a per-run context whose services and listeners stay local to it.
- **Hot reload:** `kernel.reload(plugin)` re-imports the plugin's module and swaps it in. The
  plugin must live in an importable module, not the script being run, and service classes in
  modules that are not reloaded.
- **I/O mark:** `@io` marks methods a durable runtime must run as activities.

## Development

```bash
uv sync
uv run ruff check
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
