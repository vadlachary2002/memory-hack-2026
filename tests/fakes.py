from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ledger.act import Actor
from ledger.ingest import Ingestor
from ledger.llm import LlmClient
from ledger.store import LedgerStore

ToolHandler = Callable[[dict[str, object]], object]


class FakeChat:
    def __init__(self, replies: list[str] | None = None, responder: Callable[[list[dict[str, str]]], str] | None = None) -> None:
        self.replies = list(replies or [])
        self.responder = responder
        self.calls: list[list[dict[str, str]]] = []
        self.temperatures: list[float] = []

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 0, temperature: float = 0.0, **_: object) -> str:
        self.calls.append(messages)
        self.temperatures.append(temperature)
        if self.responder is not None:
            return self.responder(messages)
        return self.replies.pop(0) if self.replies else ""

    def prompt_text(self) -> str:
        return "\n".join(message["content"] for call in self.calls for message in call)


class FakeToolServer:
    def __init__(self, tools: dict[str, ToolHandler]) -> None:
        self.handlers = tools
        self.requests: list[tuple[str, dict[str, object]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def _send(self, status: int, payload: object) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                schemas = [
                    {"type": "function", "function": {"name": name, "description": f"{name}.", "parameters": {"type": "object", "properties": {}}}}
                    for name in outer.handlers
                ]
                self._send(200, {"tools": schemas})

            def do_POST(self) -> None:
                name = self.path.rsplit("/", 1)[-1]
                length = int(self.headers.get("Content-Length") or 0)
                args = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append((name, args))
                self._send(200, {"result": outer.handlers[name](args)})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def tools_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/tools"

    def __enter__(self) -> FakeToolServer:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def calls_to(self, name: str) -> list[dict[str, object]]:
        return [args for tool, args in self.requests if tool == name]


class Rig:
    def __init__(self, chat: FakeChat | None = None) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.directory.name, "ledger.db")
        self.chat = chat or FakeChat()
        self.store = LedgerStore(self.database_path)
        self.llm = LlmClient(self.store, self.chat, "fake-model")
        self.ingestor = Ingestor(self.store, self.llm)
        self.ingestor.reset()
        self.actor = Actor(self.store, self.llm)

    def close(self) -> None:
        self.store.close()
        self.directory.cleanup()

    def say(self, message_id: str, timestamp: str, text: str) -> None:
        self.ingestor.add_message({"id": message_id, "ts": timestamp, "type": "chat", "turns": [{"role": "user", "content": text}]})
