"""Unit tests for OpenAI Chat Completions adapter, retries, loopback, and vision refs."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from module.agent import (
    AgentTool,
    OpenAIChatCompletionsModel,
    ProviderTransportError,
    TopAgent,
    UrllibJsonTransport,
    build_model,
)


class _RecordingTransport:
    def __init__(self, responses: list[Mapping[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
    ) -> Mapping[str, Any]:
        self.calls.append(
            {"url": url, "headers": dict(headers), "payload": payload, "timeout_s": timeout_s}
        )
        return self._responses.pop(0)


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, limit: int = -1) -> bytes:
        return self._body[:limit] if limit >= 0 else self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class ModelUpgradeTests(unittest.TestCase):
    def test_openai_chat_completions_tool_round_trip(self) -> None:
        transport = _RecordingTransport(
            [
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "ping_tool",
                                            "arguments": json.dumps({"x": 3}),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Done: 6",
                            },
                        }
                    ]
                },
            ]
        )

        def ping_tool(x: int) -> dict[str, int]:
            """Double an integer."""
            return {"doubled": x * 2}

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-123456"}):
            model = build_model(
                {
                    "type": "openai_chat_completions",
                    "model": "gpt-test",
                    "base_url": "https://api.example.com/v1",
                },
                transport=transport,
            )
            agent = TopAgent(
                model=model,
                tools=[AgentTool.from_callable(ping_tool)],
                system_prompt="Be concise.",
            )
            res = agent.invoke({"messages": [{"role": "user", "content": "double 3"}]})

        self.assertEqual("Done: 6", res["output"])
        self.assertEqual(2, len(transport.calls))
        self.assertTrue(transport.calls[0]["url"].endswith("/chat/completions"))
        second_msgs = transport.calls[1]["payload"]["messages"]
        self.assertEqual("tool", second_msgs[-1]["role"])
        self.assertEqual("call-1", second_msgs[-1]["tool_call_id"])

    def test_vision_image_ref_encodes_only_at_transport_boundary(self) -> None:
        transport = _RecordingTransport(
            [
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Saw red tomato."},
                        }
                    ]
                }
            ]
        )
        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "keyframe.png"
            # Minimal valid-header bytes for transport encoding test
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            model = OpenAIChatCompletionsModel(
                model="local-vlm",
                base_url="http://127.0.0.1:8000/v1",
                require_api_key=False,
                allow_loopback_http=True,
                enable_vision=True,
                transport=transport,
            )
            agent = TopAgent(model=model)
            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Inspect keyframe.",
                            "image_refs": [
                                {
                                    "type": "image_ref",
                                    "path": str(img_path),
                                    "mime_type": "image/png",
                                    "caption": "before_pick",
                                }
                            ],
                        }
                    ]
                }
            )
        self.assertEqual("Saw red tomato.", result["output"])
        sent_user = transport.calls[0]["payload"]["messages"][0]
        self.assertIsInstance(sent_user["content"], list)
        image_blocks = [p for p in sent_user["content"] if p.get("type") == "image_url"]
        self.assertEqual(1, len(image_blocks))
        self.assertTrue(
            image_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
        )
        # Transcript retains safe reference, never raw base64 payload
        self.assertNotIn("data:image/png;base64", json.dumps(result))

    def test_loopback_http_rejected_for_remote_hosts(self) -> None:
        with self.assertRaises(ValueError):
            OpenAIChatCompletionsModel(
                model="m",
                base_url="http://example.com/v1",
                require_api_key=False,
                allow_loopback_http=True,
            )

    def test_transport_retries_transient_http_503_then_succeeds(self) -> None:
        sleeps: list[float] = []
        attempts = {"n": 0}

        def fake_urlopen(request: object, timeout: float = 1.0) -> _FakeResponse:
            del request, timeout
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise HTTPError(
                    url="https://api.example.com/v1/chat/completions",
                    code=503,
                    msg="Service Unavailable",
                    hdrs={},
                    fp=io.BytesIO(b'{"error":{"message":"overloaded"}}'),
                )
            return _FakeResponse(b'{"ok":true}')

        transport = UrllibJsonTransport(
            max_retries=2,
            retry_backoff_s=0.1,
            sleep_fn=sleeps.append,
        )
        with patch("module.agent.models._http.urlopen", side_effect=fake_urlopen):
            out = transport.post_json(
                "https://api.example.com/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                payload={"a": 1},
                timeout_s=5.0,
            )
        self.assertEqual({"ok": True}, out)
        self.assertEqual(3, attempts["n"])
        self.assertEqual([0.1, 0.2], sleeps)

    def test_transport_does_not_retry_http_400(self) -> None:
        sleeps: list[float] = []

        def fake_urlopen(request: object, timeout: float = 1.0) -> _FakeResponse:
            del request, timeout
            raise HTTPError(
                url="https://api.example.com/v1/chat/completions",
                code=400,
                msg="Bad Request",
                hdrs={},
                fp=io.BytesIO(b'{"error":{"message":"bad schema"}}'),
            )

        transport = UrllibJsonTransport(
            max_retries=3,
            retry_backoff_s=0.1,
            sleep_fn=sleeps.append,
        )
        with patch("module.agent.models._http.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(ProviderTransportError):
                transport.post_json(
                    "https://api.example.com/v1/chat/completions",
                    headers={"Content-Type": "application/json"},
                    payload={"a": 1},
                    timeout_s=5.0,
                )
        self.assertEqual([], sleeps)


if __name__ == "__main__":
    unittest.main()
