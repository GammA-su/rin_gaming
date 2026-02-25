"""Async client for local OpenAI-compatible LLM endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import requests


class LLMClient:
    """Client for local LLM servers (llama.cpp server, vLLM, etc.)."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Configure endpoint/model/options for local inference calls."""
        self.config = dict(config)
        self.endpoint = str(
            self.config.get(
                "endpoint",
                self.config.get(
                    "endpoint_url",
                    "http://localhost:8080/v1/chat/completions",
                ),
            )
        )
        self.model = str(self.config.get("model", self.config.get("model_name", "mistral-7b-instruct")))
        self.max_tokens = int(self.config.get("max_tokens", 150))
        self.temperature = float(self.config.get("temperature", 0.1))
        self.timeout_ms = int(self.config.get("timeout_ms", self.config.get("timeout_seconds", 2.0) * 1000))
        grammar_path = self.config.get("grammar_path")
        self.grammar_path = Path(grammar_path) if grammar_path else None

    async def query(self, prompt: str, system_prompt: str, priority: str) -> dict[str, Any]:
        """Call `/v1/chat/completions` and return parsed action JSON."""
        token_budget = self._max_tokens_for_priority(priority)
        grammar = self._load_grammar_if_present()
        payload = self._build_payload(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=token_budget,
            grammar=grammar,
        )

        data = await self._post_json(payload)
        content = self._extract_content(data)
        return self._parse_action_payload(content)

    async def query_with_grammar(self, prompt: str, system_prompt: str, grammar: str) -> dict[str, Any]:
        """Call the endpoint using an explicit GBNF grammar constraint."""
        payload = self._build_payload(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=self.max_tokens,
            grammar=grammar,
        )
        data = await self._post_json(payload)
        content = self._extract_content(data)
        return self._parse_action_payload(content)

    def health_check(self) -> bool:
        """Return True if the LLM endpoint responds successfully."""
        timeout = max(0.2, self.timeout_ms / 1000.0)
        try:
            response = requests.get(self.endpoint.replace("/v1/chat/completions", "/health"), timeout=timeout)
            if 200 <= response.status_code < 300:
                return True
        except Exception:
            pass

        try:
            response = requests.get(self.endpoint.replace("/v1/chat/completions", "/v1/models"), timeout=timeout)
            return 200 <= response.status_code < 300
        except Exception:
            return False

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        timeout_seconds = max(0.2, self.timeout_ms / 1000.0)

        def _do_post() -> dict[str, Any]:
            response = requests.post(self.endpoint, json=payload, timeout=timeout_seconds)
            response.raise_for_status()
            return response.json()

        try:
            return await asyncio.wait_for(asyncio.to_thread(_do_post), timeout=timeout_seconds + 0.1)
        except asyncio.TimeoutError as error:
            raise TimeoutError(f"LLM request timed out after {self.timeout_ms}ms") from error
        except requests.Timeout as error:
            raise TimeoutError(f"LLM request timed out after {self.timeout_ms}ms") from error

    def _build_payload(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        grammar: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": int(max_tokens),
        }

        if grammar:
            # llama.cpp OpenAI-compatible servers accept `grammar`.
            payload["grammar"] = grammar
        return payload

    @staticmethod
    def _extract_content(response_json: dict[str, Any]) -> str:
        choices = response_json.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("LLM response missing `choices`")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        return str(content)

    @staticmethod
    def _extract_json_object(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return stripped

        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            return stripped[start : end + 1]
        raise ValueError("No JSON object found in LLM response")

    def _parse_action_payload(self, content: str) -> dict[str, Any]:
        json_text = self._extract_json_object(content)
        payload = json.loads(json_text)
        if not isinstance(payload, dict):
            raise ValueError("LLM action payload must be a JSON object")

        # Normalize accepted schema variants.
        if "action" in payload and "type" not in payload:
            payload["type"] = payload.get("action")
        if "ability" in payload and "ability_name" not in payload:
            payload["ability_name"] = payload.get("ability")
        payload.setdefault("reason", "llm_decision")
        payload.setdefault("type", "wait")
        payload.setdefault("ability_name", None)
        payload.setdefault("direction", None)
        payload.setdefault("target_index", None)
        return payload

    def _max_tokens_for_priority(self, priority: str) -> int:
        value = str(priority).lower()
        if value == "critical":
            return min(self.max_tokens, 50)
        if value == "high":
            return min(self.max_tokens, 100)
        return min(self.max_tokens, 150)

    def _load_grammar_if_present(self) -> str | None:
        if self.grammar_path is None:
            return None
        if not self.grammar_path.exists():
            return None
        try:
            return self.grammar_path.read_text(encoding="utf-8")
        except Exception:
            return None


class LocalLLMClient:
    """Compatibility wrapper used by the existing main loop scaffold."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.client = LLMClient(
            {
                "endpoint": config.get("endpoint", config.get("endpoint_url")),
                "model": config.get("model", config.get("model_name")),
                "max_tokens": config.get("max_tokens", 150),
                "temperature": config.get("temperature", 0.1),
                "timeout_ms": config.get("timeout_ms", int(float(config.get("timeout_seconds", 2.0)) * 1000)),
                "grammar_path": config.get("grammar_path"),
            }
        )

    def complete(self, prompt: str) -> str:
        """Return a JSON action string compatible with `DecisionParser`."""
        try:
            result = asyncio.run(self.client.query(prompt=prompt, system_prompt="", priority="normal"))
            return json.dumps(result, ensure_ascii=True)
        except TimeoutError:
            return json.dumps({"type": "wait", "reason": "llm_timeout"}, ensure_ascii=True)
        except Exception:
            return json.dumps({"type": "wait", "reason": "llm_unavailable"}, ensure_ascii=True)
