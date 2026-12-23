"""A small agent that speaks ACP on standard input and output, for the ACP client's tests.

What a prompt says picks what it does. With ``--plain`` it takes no tools over the connection, and
with ``--old`` it speaks a version of the protocol that never was.
"""

import json
import os
import sys
from typing import Any


class Agent:
    """The agent's state: the session's request, and the ids of its own requests."""

    def __init__(self) -> None:
        self.opened: dict[str, Any] = {}
        self.asked = 0

    def send(self, message: dict[str, Any]) -> None:
        print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)

    def say(self, said: Any) -> None:
        text = said if isinstance(said, str) else json.dumps(said)
        update = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}
        self.send({"method": "session/update", "params": {"sessionId": "s1", "update": update}})

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Ask the client for something, and return the message that answers it."""
        self.asked += 1
        self.send({"id": f"a{self.asked}", "method": method, "params": params})
        while (message := json.loads(sys.stdin.readline())).get("id") != f"a{self.asked}":
            pass
        return message

    def mcp(self, method: str, server: str = "shop", **more: Any) -> Any:
        asked = {"serverId": server, "requestId": f"r{self.asked}", "method": method, **more}
        return self.request("mcp/message", asked)["result"]

    def serve(self) -> None:
        for line in sys.stdin:
            message = json.loads(line)
            if "id" in message:
                outcome = self.answer(message["method"], message["params"])
                self.send({"id": message["id"], **outcome})

    def answer(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        match method:
            case "initialize":
                able = {"mcpCapabilities": {"acp": "--plain" not in sys.argv}}
                version = 99 if "--old" in sys.argv else 1
                return {"result": {"protocolVersion": version, "agentCapabilities": able}}
            case "session/new":
                self.opened = params
                return {"result": {"sessionId": "s1"}}
            case "session/resume" if params["sessionId"] == "s1":
                self.opened = params
                return {"result": {}}
            case "session/set_mode" if params["modeId"] == "careful":
                return {"result": {}}
            case "session/prompt":
                return {"result": {"stopReason": self.prompted(params["prompt"])}}
            case _:
                return {"error": {"code": -32002, "message": "Not found", "data": params}}

    def prompted(self, prompt: list[dict[str, Any]]) -> str:
        """Do what the prompt says, and return why it stopped."""
        match prompt[0].get("text"):
            case "count":
                for number in range(200):
                    self.say(str(number))
            case "opened":
                self.say({"opened": self.opened, "env": os.environ.get("SHOP"), "in": os.getcwd()})
            case "tools":
                meta = {"_meta": {"use": "u1"}}
                call = {"name": "look_up", "arguments": {"order": "A7"}, **meta}
                self.say([
                    self.mcp("server/discover"),
                    self.mcp("tools/list"),
                    self.mcp("tools/call", sessionId="s1", toolCallId="t1", params=call),
                    self.mcp("tools/call", params={"name": "nobody"}),
                    self.mcp("prompts/list"),
                    self.mcp("tools/list", server="other"),
                ])
            case "permission":
                once = {"optionId": "no", "name": "No", "kind": "reject_once"}
                always = {"optionId": "yes", "name": "Yes", "kind": "allow_always"}
                asked = {"sessionId": "s1", "toolCall": {"toolCallId": "t1"}}
                self.say([
                    self.request("session/request_permission", {**asked, "options": offered})
                    ["result"]["outcome"]
                    for offered in ([always, once], [always])
                ])
            case "files":
                read = {"sessionId": "s1", "path": "/etc/hosts"}
                self.say(self.request("fs/read_text_file", read)["error"])
            case "wait":
                self.say("waiting")
                while json.loads(sys.stdin.readline())["method"] != "session/cancel":
                    pass
                return "cancelled"
            case "news":
                self.send({"method": "_shop/news", "params": {"open": True}})
                self.send({"method": "auth/status_update", "params": {"state": "unknown"}})
                self.send({"method": "quota/status_update", "params": {"left": 1}})
                self.say("told")
            case "noise":
                sys.stderr.write("noise\n" * 100_000)
                self.say("quiet")
            case "die":
                self.say("last words")
                print("out of paper", file=sys.stderr)
                sys.exit(3)
            case _:
                self.say(prompt)
        return "end_turn"


if __name__ == "__main__":
    Agent().serve()
