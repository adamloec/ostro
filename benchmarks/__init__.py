"""Benchmarks: Ostro and other agent frameworks on the same tasks, model, tools and prompts.

Run them with the ``bench`` group and the model's API key in the environment; see
``__main__`` for the commands:

    export ANTHROPIC_API_KEY=...
    uv run --group bench python -m benchmarks live --model anthropic:claude-sonnet-5-5

``tasks`` holds the tasks, scored with pydantic-evals. ``frameworks`` holds one adapter per
framework; adding a framework is adding an adapter.
"""
