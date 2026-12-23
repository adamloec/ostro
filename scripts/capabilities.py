"""Print what each provider supports natively, as a Markdown table.

    uv run scripts/capabilities.py

Each provider lists its own capabilities, as they hold with the reference model its docstring
names, and tests/providers/apis/test_conformance.py checks every one against the real API. A blank
cell is a setting the provider leaves out, and Ostro's fallback covers where there is one.
"""

from ostro.providers import VLLM, Anthropic, Capability, OpenAI, OpenAIChat


def main() -> None:
    """Print the table."""
    providers = [Anthropic, OpenAI, OpenAIChat, VLLM]
    print("| capability | " + " | ".join(kind.__name__ for kind in providers) + " |")
    print("|---" * (len(providers) + 1) + "|")
    for capability in Capability:
        marks = ["yes" if capability in kind.capabilities else "" for kind in providers]
        print(f"| {capability.value} | " + " | ".join(marks) + " |")


if __name__ == "__main__":
    main()
