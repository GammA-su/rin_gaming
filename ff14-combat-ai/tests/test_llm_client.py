"""Tests for async LLM client calls and action grammar/schema checks."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.brain.llm_client import LLMClient
from src.models.action import Action


class _MockHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/health", "/v1/models"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        request_payload = json.loads(body.decode("utf-8"))
        has_grammar = "grammar" in request_payload

        content = {
            "action": "wait",
            "ability_name": None,
            "direction": None,
            "target_index": None,
            "reason": "mock_response_with_grammar" if has_grammar else "mock_response",
        }
        response_payload = {
            "id": "mock-chatcmpl",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(content)},
                    "finish_reason": "stop",
                }
            ],
        }

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response_payload).encode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        _ = format, args


def _start_server() -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _validate_action_dict(payload: dict[str, Any]) -> bool:
    normalized = dict(payload)
    if "action" in normalized and "type" not in normalized:
        normalized["type"] = normalized["action"]
    try:
        Action.model_validate(
            {
                "type": normalized.get("type"),
                "ability_name": normalized.get("ability_name"),
                "direction": normalized.get("direction"),
                "target_index": normalized.get("target_index"),
                "reason": normalized.get("reason", ""),
            }
        )
        return True
    except Exception:
        return False


def test_llm_client_query_with_mock_server() -> None:
    server, thread = _start_server()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        client = LLMClient(
            {
                "endpoint": endpoint,
                "model": "mock-model",
                "max_tokens": 150,
                "temperature": 0.1,
                "timeout_ms": 2000,
            }
        )

        result = asyncio.run(client.query(prompt="state", system_prompt="sys", priority="high"))

        assert isinstance(result, dict)
        assert result.get("type") == "wait"
        assert result.get("reason") == "mock_response"
        assert client.health_check() is True
    finally:
        server.shutdown()
        thread.join(timeout=1.0)


def test_llm_client_query_with_grammar_mock_server() -> None:
    server, thread = _start_server()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        client = LLMClient({"endpoint": endpoint, "model": "mock-model", "timeout_ms": 2000})
        grammar = Path(__file__).resolve().parents[1] / "config" / "action_grammar.gbnf"
        grammar_text = grammar.read_text(encoding="utf-8")

        result = asyncio.run(
            client.query_with_grammar(
                prompt="state",
                system_prompt="sys",
                grammar=grammar_text,
            )
        )

        assert result.get("reason") == "mock_response_with_grammar"
        assert _validate_action_dict(result)
    finally:
        server.shutdown()
        thread.join(timeout=1.0)


def test_action_grammar_schema_accepts_valid_rejects_invalid() -> None:
    grammar_path = Path(__file__).resolve().parents[1] / "config" / "action_grammar.gbnf"
    grammar = grammar_path.read_text(encoding="utf-8")

    assert '"action"' in grammar
    assert '"ability"' in grammar
    assert '"wait"' in grammar
    assert '"left"' in grammar
    assert '"stack"' in grammar

    valid_payload = {
        "action": "dodge",
        "ability_name": None,
        "direction": "left",
        "target_index": None,
        "reason": "aoe under player",
    }
    invalid_payload = {
        "action": "teleport",
        "ability_name": None,
        "direction": "up",
        "target_index": None,
        "reason": "bad action",
    }

    assert _validate_action_dict(valid_payload) is True
    assert _validate_action_dict(invalid_payload) is False
