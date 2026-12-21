"""The errand as a Temporal workflow with no framework: the floor."""

from datetime import timedelta
from typing import Any

from temporalio import activity, workflow


@activity.defn
async def think(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the next reply to the conversation."""
    found = sum(message["role"] == "tool" for message in messages)
    if found == int(messages[0]["text"]):
        return {"role": "assistant", "text": "Done."}
    return {"role": "assistant", "call": {"id": str(found), "name": "look", "number": found}}


@activity.defn
async def look(number: int) -> str:
    """Return what a lookup finds: 400 characters."""
    return f"Place {number}: ".ljust(400, "x")


@workflow.defn
class ByHand:
    """Runs the errand."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the answer."""
        messages: list[dict[str, Any]] = [{"role": "user", "text": prompt}]
        limit = timedelta(seconds=60)
        while True:
            reply = await workflow.execute_activity(think, messages, start_to_close_timeout=limit)
            messages.append(reply)
            if "call" not in reply:
                return reply["text"]
            call = reply["call"]
            text = await workflow.execute_activity(
                look, call["number"], start_to_close_timeout=limit,
            )
            messages.append({"role": "tool", "id": call["id"], "text": text})
