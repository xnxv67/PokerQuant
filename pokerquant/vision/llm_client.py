"""OpenAI-compatible Vision client (GPT-4o / DeepSeek-VL / Qwen-VL / local).

Two calls matter:

``analyze(frame)``
    Full screenshot -> strict JSON -> :class:`TableState`.
``advise(context)``
    Numeric engine context -> strict one-word decision.

Both normalise the reply through :mod:`schema`, so a chatty model cannot leak
"it depends" into the HUD.  Every failure is raised as :class:`VisionError` and
the pipeline falls back to the deterministic engine.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Mapping

from ..engine.advisor import normalize_action_word
from .capture import CapturedFrame
from .schema import (
    ADVICE_PROMPT,
    PROMPT,
    TableState,
    extract_json,
    parse_table_state,
)


class VisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class VisionConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    advisor_model: str = ""
    temperature: float = 0.0
    max_tokens: int = 900
    timeout: float = 90.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "VisionConfig":
        key = (
            os.getenv("POKER_VISION_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        ).strip()
        model = (os.getenv("POKER_VISION_MODEL") or "gpt-4o").strip()
        return cls(
            api_key=key,
            base_url=(os.getenv("POKER_VISION_BASE_URL") or "https://api.openai.com/v1").strip(),
            model=model,
            advisor_model=(os.getenv("POKER_ADVISOR_MODEL") or model).strip(),
            temperature=float(os.getenv("POKER_VISION_TEMPERATURE", "0")),
            timeout=float(os.getenv("POKER_VISION_TIMEOUT", "90")),
        )

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


class VisionLLM:
    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_env()
        self._client = None
        self.last_latency: float = 0.0

    @property
    def available(self) -> bool:
        return self.config.configured

    def _client_or_raise(self):
        if self._client is None:
            if not self.config.configured:
                raise VisionError(
                    "no API key: set POKER_VISION_API_KEY or OPENAI_API_KEY"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise VisionError("openai package is not installed") from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
            )
        return self._client

    # ------------------------------------------------------------------
    def analyze(self, frame: CapturedFrame, hint: str = "") -> TableState:
        """Send a full screenshot and parse the table state."""
        self._client_or_raise()
        user_text = PROMPT
        if hint:
            user_text += f"\nContext hint: {hint}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": frame.data_url(), "detail": "high"},
                    },
                ],
            }
        ]
        payload = self._chat_with_retry(
            messages, model=self.config.model, json_mode=True
        )
        state = parse_table_state(extract_json(payload))
        return state

    # ------------------------------------------------------------------
    def advise(self, context: Mapping[str, Any]) -> dict[str, Any]:
        """Ask for a one-word decision, validated against the engine's options."""
        self._client_or_raise()
        messages = [
            {"role": "system", "content": ADVICE_PROMPT},
            {
                "role": "user",
                "content": json.dumps(context, ensure_ascii=False, default=str),
            },
        ]
        payload = self._chat_with_retry(
            messages, model=self.config.advisor_model or self.config.model, json_mode=True
        )
        data = extract_json(payload)
        action = normalize_action_word(str(data.get("action", "")))
        size = data.get("size")
        try:
            size = float(size) if size is not None else None
        except (TypeError, ValueError):
            size = None
        return {
            "action": action,
            "size": size,
            "reason": str(data.get("reason", ""))[:80],
        }

    # ------------------------------------------------------------------
    def _chat_with_retry(
        self, messages: list[dict[str, Any]], model: str, json_mode: bool
    ) -> str:
        client = self._client_or_raise()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)
                self.last_latency = time.perf_counter() - started
                content = response.choices[0].message.content or ""
                if not content.strip():
                    raise VisionError("empty model reply")
                return content
            except Exception as exc:  # noqa: BLE001 - provider SDKs vary wildly
                last_error = exc
                # Some providers reject response_format; retry without it.
                if json_mode:
                    json_mode = False
                    time.sleep(0.4)
                    continue
                if attempt < self.config.max_retries:
                    time.sleep(0.8 * (attempt + 1))
        raise VisionError(f"vision request failed: {last_error}")
