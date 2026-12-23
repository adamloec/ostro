"""Stands in for vLLM: a model that loads at once and answers on a socket, as vLLM's server does.

What it is asked is added to ``asked`` beside the model, and its process id to ``loads``. A model
folder holding ``broken`` does not load. Told to CRASH NOW, it does.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingUnixStreamServer

model = Path(sys.argv[2]).resolve()


class Handler(BaseHTTPRequestHandler):
    def address_string(self) -> str:
        return "socket"

    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        asked = self.rfile.read(int(self.headers["content-length"])).decode()
        with (model / "asked").open("a") as kept:
            kept.write(asked + "\n")
        if "CRASH NOW" in asked:
            os._exit(1)
        self.send_response(200)
        self.end_headers()
        used = {
            "prompt_tokens": 9, "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
        for event in (
            {"choices": [{"delta": {"content": "Hello."}, "finish_reason": "stop"}]},
            {"choices": [], "usage": used},
        ):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    if (model / "broken").exists():
        sys.exit("loading\nValueError: the model is too large\nbye")
    with (model / "loads").open("a") as loads:
        loads.write(f"{os.getpid()}\n")
    ThreadingUnixStreamServer(sys.argv[sys.argv.index("--uds") + 1], Handler).serve_forever()
