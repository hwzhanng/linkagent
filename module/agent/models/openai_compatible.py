"""OpenAI-compatible /chat/completions adapter with optional vision keyframe support."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
from typing import Any

from module.agent._contracts import AgentToolSpec, ModelTurn, ToolCall
from module.agent.models._http import (
    JsonTransport,
    ProviderConfigurationError,
    ProviderProtocolError,
    UrllibJsonTransport,
    validate_provider_base_url,
)
from module.agent.models.base import BaseChatModel


_ENV_NAME_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
_MAX_ARGUMENT_BYTES = 65_536
_ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_DEFAULT_MAX_IMAGE_BYTES = 2 * 1024 * 1024


class OpenAIChatCompletionsModel(BaseChatModel):
    """Standard OpenAI Chat Completions adapter (OpenAI, DeepSeek, Qwen, vLLM, Ark).

    Supports structured tool round-trips, opt-in bounded retries, opt-in loopback
    HTTP for local inference servers, and opt-in local keyframe ``image_ref``
    encoding at the transport boundary so raw binary image bytes never enter
    agent transcripts or logs.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        require_api_key: bool = True,
        timeout_s: float = 60.0,
        max_output_tokens: int = 2_048,
        temperature: float | None = None,
        max_retries: int = 0,
        retry_backoff_s: float = 0.5,
        allow_loopback_http: bool = False,
        enable_vision: bool = False,
        max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
        transport: JsonTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("provider model must be a non-empty string")
        normalized_model = model.strip()
        if len(normalized_model) > 256 or any(ord(ch) < 32 for ch in normalized_model):
            raise ValueError(
                "provider model must contain at most 256 printable characters"
            )
        if not isinstance(api_key_env, str) or not _ENV_NAME_PATTERN.fullmatch(
            api_key_env
        ):
            raise ValueError(
                "api_key_env must be an upper-case environment variable name"
            )
        if not isinstance(require_api_key, bool):
            raise TypeError("require_api_key must be a bool")
        if not isinstance(allow_loopback_http, bool):
            raise TypeError("allow_loopback_http must be a bool")
        if not require_api_key and not allow_loopback_http:
            raise ValueError(
                "require_api_key=False is only permitted when allow_loopback_http=True"
            )
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError("timeout_s must be a number")
        if not 0.1 <= float(timeout_s) <= 300.0:
            raise ValueError("timeout_s must be between 0.1 and 300")
        if isinstance(max_output_tokens, bool) or not isinstance(
            max_output_tokens, int
        ):
            raise TypeError("max_output_tokens must be an integer")
        if not 1 <= max_output_tokens <= 65_536:
            raise ValueError("max_output_tokens must be between 1 and 65536")
        if temperature is not None:
            if isinstance(temperature, bool) or not isinstance(
                temperature, (int, float)
            ):
                raise TypeError("temperature must be a number or None")
            if not 0.0 <= float(temperature) <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0")
        if not isinstance(enable_vision, bool):
            raise TypeError("enable_vision must be a bool")
        if isinstance(max_image_bytes, bool) or not isinstance(max_image_bytes, int):
            raise TypeError("max_image_bytes must be an integer")
        if not 1_024 <= max_image_bytes <= 10 * 1024 * 1024:
            raise ValueError("max_image_bytes must be between 1024 and 10485760")

        self._base_url = validate_provider_base_url(
            base_url,
            allow_loopback_http=allow_loopback_http,
        )
        selected_transport = transport or UrllibJsonTransport(
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
            allow_loopback_http=allow_loopback_http,
        )
        if not isinstance(selected_transport, JsonTransport):
            raise TypeError("transport must implement JsonTransport")

        self._model_name = normalized_model
        self._api_key_env = api_key_env
        self._require_api_key = require_api_key
        self._timeout_s = float(timeout_s)
        self._max_output_tokens = max_output_tokens
        self._temperature = None if temperature is None else float(temperature)
        self._enable_vision = enable_vision
        self._max_image_bytes = max_image_bytes
        self._transport = selected_transport

        if self._require_api_key:
            self._resolve_api_key()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def enable_vision(self) -> bool:
        return self._enable_vision

    def invoke(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[AgentToolSpec],
    ) -> ModelTurn:
        _validate_inputs(messages, tools)
        provider_messages = _build_chat_messages(
            messages,
            enable_vision=self._enable_vision,
            max_image_bytes=self._max_image_bytes,
        )
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": provider_messages,
            "max_tokens": self._max_output_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.as_dict()["parameters"],
                    },
                }
                for tool in tools
            ]

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "realagent/0.3",
        }
        api_key = self._resolve_api_key()
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"

        response = self._transport.post_json(
            f"{self._base_url}/chat/completions",
            headers=headers,
            payload=payload,
            timeout_s=self._timeout_s,
        )
        return _parse_chat_completion_response(response)

    def _resolve_api_key(self) -> str | None:
        raw = os.environ.get(self._api_key_env)
        if not isinstance(raw, str) or not raw.strip():
            if self._require_api_key:
                raise ProviderConfigurationError(
                    f"required provider credential environment variable "
                    f"{self._api_key_env!r} is not set"
                )
            return None
        normalized = raw.strip()
        if len(normalized) > 4_096 or any(
            not 33 <= ord(ch) <= 126 for ch in normalized
        ):
            raise ProviderConfigurationError(
                f"provider credential in {self._api_key_env!r} is invalid"
            )
        return normalized


def encode_image_ref_data_url(
    image_ref: Mapping[str, Any],
    *,
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[str, str]:
    """Encode a bounded local keyframe ``image_ref`` into ``(data_url, caption)``."""

    raw_path = image_ref.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ProviderProtocolError("image_ref requires a non-empty 'path'")
    mime_type = image_ref.get("mime_type", "image/png")
    if not isinstance(mime_type, str) or mime_type not in _ALLOWED_IMAGE_MIME_TYPES:
        raise ProviderProtocolError(
            f"unsupported image_ref mime_type {mime_type!r}"
        )
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise ProviderProtocolError(f"image_ref file does not exist: {path.name}")
    size = path.stat().st_size
    if size <= 0 or size > max_image_bytes:
        raise ProviderProtocolError(
            f"image_ref file size {size} exceeds limit {max_image_bytes}"
        )
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    caption = image_ref.get("caption", "")
    caption_str = caption if isinstance(caption, str) else ""
    return f"data:{mime_type};base64,{encoded}", caption_str


def _validate_inputs(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[AgentToolSpec],
) -> None:
    if isinstance(messages, (str, bytes, bytearray)) or not isinstance(
        messages, Sequence
    ):
        raise TypeError("provider messages must be a sequence")
    if isinstance(tools, (str, bytes, bytearray)) or not isinstance(tools, Sequence):
        raise TypeError("provider tools must be a sequence")
    if any(not isinstance(m, Mapping) for m in messages):
        raise TypeError("provider messages must contain mappings")
    if any(not isinstance(t, AgentToolSpec) for t in tools):
        raise TypeError("provider tools must contain AgentToolSpec values")


def _build_chat_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_vision: bool,
    max_image_bytes: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ProviderProtocolError(
                f"unsupported Chat Completions message role {role!r}"
            )
        mapped_role = "system" if role == "developer" else role

        if mapped_role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise ProviderProtocolError(
                    "tool message requires a non-empty tool_call_id"
                )
            tool_payload = {
                "status": message.get("status", "success"),
                "content": message.get("content"),
            }
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _content_text(tool_payload),
                }
            )
            continue

        if mapped_role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": _content_text(message.get("content", "")),
            }
            raw_calls = message.get("tool_calls")
            if raw_calls:
                if isinstance(raw_calls, (str, bytes, bytearray)) or not isinstance(
                    raw_calls, Sequence
                ):
                    raise ProviderProtocolError("assistant tool_calls must be a sequence")
                formatted_calls: list[dict[str, Any]] = []
                for raw_call in raw_calls:
                    if not isinstance(raw_call, Mapping):
                        raise ProviderProtocolError(
                            "assistant tool_calls entries must be mappings"
                        )
                    call_id = raw_call.get("id")
                    name = raw_call.get("name")
                    arguments = raw_call.get("arguments", {})
                    if not isinstance(call_id, str) or not call_id:
                        raise ProviderProtocolError("assistant tool call requires an id")
                    if not isinstance(name, str) or not name:
                        raise ProviderProtocolError("assistant tool call requires a name")
                    formatted_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": _content_text(arguments),
                            },
                        }
                    )
                entry["tool_calls"] = formatted_calls
            result.append(entry)
            continue

        # system or user message
        raw_content = message.get("content", "")
        image_refs = message.get("image_refs")
        if (
            mapped_role == "user"
            and enable_vision
            and isinstance(image_refs, Sequence)
            and not isinstance(image_refs, (str, bytes, bytearray))
            and image_refs
        ):
            parts: list[dict[str, Any]] = [
                {"type": "text", "text": _content_text(raw_content)}
            ]
            for ref in image_refs:
                if not isinstance(ref, Mapping):
                    raise ProviderProtocolError("image_refs entries must be mappings")
                data_url, caption = encode_image_ref_data_url(
                    ref,
                    max_image_bytes=max_image_bytes,
                )
                if caption:
                    parts.append({"type": "text", "text": f"[Keyframe] {caption}"})
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    }
                )
            result.append({"role": "user", "content": parts})
        else:
            result.append(
                {
                    "role": mapped_role,
                    "content": _content_text(raw_content),
                }
            )
    if not result:
        raise ProviderProtocolError("Chat Completions request requires at least one message")
    return result


def _parse_chat_completion_response(response: Mapping[str, Any]) -> ModelTurn:
    choices = response.get("choices")
    if isinstance(choices, (str, bytes, bytearray)) or not isinstance(
        choices, Sequence
    ) or not choices:
        raise ProviderProtocolError(
            "Chat Completions response requires a non-empty choices sequence"
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ProviderProtocolError("Chat Completions choice must be a mapping")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ProviderProtocolError("Chat Completions choice requires a message object")

    raw_content = message.get("content")
    if raw_content is None:
        text = ""
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        raise ProviderProtocolError("Chat Completions message content must be string or null")

    raw_calls = message.get("tool_calls") or []
    if isinstance(raw_calls, (str, bytes, bytearray)) or not isinstance(
        raw_calls, Sequence
    ):
        raise ProviderProtocolError("Chat Completions tool_calls must be a sequence")

    calls: list[ToolCall] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, Mapping):
            raise ProviderProtocolError("Chat Completions tool_call must be an object")
        call_id = raw_call.get("id")
        fn = raw_call.get("function")
        if not isinstance(call_id, str) or not call_id:
            raise ProviderProtocolError("Chat Completions tool_call requires an id")
        if not isinstance(fn, Mapping):
            raise ProviderProtocolError(
                "Chat Completions tool_call requires a function object"
            )
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ProviderProtocolError("Chat Completions tool_call requires function.name")
        arguments = _decode_arguments(fn.get("arguments", "{}"))
        try:
            calls.append(ToolCall(name=name, arguments=arguments, id=call_id))
        except (TypeError, ValueError) as exc:
            raise ProviderProtocolError(
                "Chat Completions response contained an invalid tool call"
            ) from exc

    if not text and not calls:
        raise ProviderProtocolError(
            "Chat Completions response contained neither content nor tool_calls"
        )
    call_ids = [c.id for c in calls]
    if len(call_ids) != len(set(call_ids)):
        raise ProviderProtocolError(
            "Chat Completions response contained duplicate tool call ids"
        )
    finish_reason = first.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ProviderProtocolError("Chat Completions finish_reason must be string or null")
    return ModelTurn(
        content=text,
        tool_calls=tuple(calls),
        stop_reason=finish_reason or "completed",
    )


def _decode_arguments(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str):
        raise ProviderProtocolError("tool_call function.arguments must be JSON text")
    if len(value.encode("utf-8")) > _MAX_ARGUMENT_BYTES:
        raise ProviderProtocolError("tool_call arguments exceeded byte limit")
    if not value.strip():
        return {}
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ProviderProtocolError("tool_call arguments were not valid JSON") from exc
    if not isinstance(decoded, Mapping):
        raise ProviderProtocolError("tool_call arguments must decode to an object")
    return decoded


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ProviderProtocolError(
            "provider message content was not JSON-compatible"
        ) from exc


__all__ = ["OpenAIChatCompletionsModel", "encode_image_ref_data_url"]
