from __future__ import annotations

import asyncio
import base64
import json
import uuid
from typing import Any

import websockets
from config import DemoConfig
from protocol import (
    TYPE_CONVERSATION_ITEM_CREATE,
    TYPE_CONVERSATION_ITEM_DELETE,
    TYPE_CONVERSATION_ITEM_RETRIEVE,
    TYPE_CONVERSATION_ITEM_UPDATE,
    TYPE_ERROR,
    TYPE_INPUT_AUDIO_BUFFER_APPEND,
    TYPE_INPUT_AUDIO_BUFFER_COMMIT,
    TYPE_RESPONSE_OUTPUT_AUDIO_DELTA,
    TYPE_SESSION_CLOSE,
    TYPE_SESSION_CLOSED,
    TYPE_SESSION_CREATE,
    TYPE_SESSION_CREATED,
    TYPE_SESSION_UPDATE,
    TYPE_SPEECH_TEXT_BUFFER_APPEND,
    TYPE_SPEECH_TEXT_BUFFER_COMMIT,
    TYPE_SPEECH_TEXT_BUFFER_REPLACEMENT_APPEND,
    TYPE_SPEECH_TEXT_BUFFER_REPLACEMENT_COMMIT,
)
from tools import FunctionCallItem, build_tools, run_tool


class RealtimeClient:
    def __init__(self, cfg: DemoConfig):
        self.cfg = cfg
        self.ws: websockets.WebSocketClientProtocol | None = None
        self.session_id = str(uuid.uuid4())
        self.dialog_id = ""
        self._event_id = 0
        self._write_lock = asyncio.Lock()

    def new_event_id(self) -> str:
        self._event_id += 1
        return f"event_{self._event_id}"

    async def connect(self) -> None:
        headers = {
            # 二选一
            # "Authorization": "Bearer " + self.cfg.api_key,
            "X-Api-Key": self.cfg.api_key,
        }
        print(f"connect url={self.cfg.endpoint_url}")
        try:
            self.ws = await websockets.connect(
                self.cfg.endpoint_url,
                extra_headers=headers,
                ping_interval=None,
            )
        except websockets.exceptions.InvalidStatusCode as error:
            response_headers = getattr(error, "headers", None)
            logid = response_headers.get("X-Tt-Logid") if response_headers else None
            detail = f"server rejected WebSocket connection: HTTP {error.status_code}"
            if logid:
                detail += f"; X-Tt-Logid={logid}"
            raise RuntimeError(detail)
        logid = self.ws.response_headers.get("X-Tt-Logid")
        if logid:
            print(f"dialog server response logid: {logid}")

    async def close(self) -> None:
        if self.ws is None:
            return
        try:
            await self.session_close()
            # 发送 session.close 后等待服务端回 session.closed（带超时）。
            # 接收循环此时已退出，这里负责读取剩余下行帧。
            await self._wait_session_closed()
        except Exception as e:
            print(f"session.close error: {e}")
        await self.ws.close()

    async def _wait_session_closed(self, timeout: float = 3.0) -> None:
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                print("[session.closed] not received before timeout")
                return
            try:
                event = await asyncio.wait_for(self.recv_event(), timeout=remaining)
            except asyncio.TimeoutError:
                print("[session.closed] not received before timeout")
                return
            except Exception:
                return
            if event.get("type") == TYPE_SESSION_CLOSED:
                print("[session.closed]")
                return

    async def send_event(self, event: dict[str, Any]) -> None:
        if self.ws is None:
            raise RuntimeError("websocket is not connected")
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        if event.get("type") != TYPE_INPUT_AUDIO_BUFFER_APPEND:
            print(f"[send event] {payload}")
        async with self._write_lock:
            await self.ws.send(payload)

    async def recv_event(self) -> dict[str, Any]:
        if self.ws is None:
            raise RuntimeError("websocket is not connected")
        frame = await self.ws.recv()
        if isinstance(frame, bytes):
            frame = frame.decode("utf-8")
        event = json.loads(frame)
        event_type = event.get("type")
        if event_type != TYPE_RESPONSE_OUTPUT_AUDIO_DELTA:
            print(f"[recv event] type={event_type} frame={frame[:500]}")
        return event

    def build_session_config(self) -> tuple[dict[str, Any], dict[str, Any]]:
        session = {
            "id": self.session_id,
            "model": self.cfg.model,
            "instructions": self.cfg.instructions,
            "audio": {
                "input": {
                    "format": {"type": self.cfg.asr_format, "rate": 16000},
                },
                "output": {
                    "format": {"type": self.cfg.tts_format, "rate": 24000},
                    "voice": self.cfg.speaker,
                },
            },
            # Tool calls are disabled by default for deterministic benchmark
            # runs. They can still be enabled explicitly for the original demo.
            "tools": build_tools() if self.cfg.enable_tools else [],
        }
        extension = {
            "asr": {"extra": {}},
            "tts": {"extra": {}},
            "dialog": {
                "extra": {
                    "audit_response": "抱歉，这个问题我无法回答，你可以换个其他话题，我会尽力为你提供帮助。",
                    "enable_loudness_norm": True,
                    "enable_music": False,
                },
            },
        }
        return session, extension

    async def session_create(self) -> dict[str, Any]:
        session, extension = self.build_session_config()
        await self.send_event(
            {
                "type": TYPE_SESSION_CREATE,
                "event_id": self.new_event_id(),
                "session": session,
                "extension": extension,
            }
        )
        while True:
            event = await self.recv_event()
            event_type = event.get("type")
            if event_type == TYPE_SESSION_CREATED:
                self.dialog_id = event.get("session", {}).get("id", "")
                print(f"Session created, dialog_id={self.dialog_id}")
                return event
            if event_type == TYPE_ERROR:
                raise RuntimeError(f"session.create error: {event}")
            print(f"Ignore event before session.created: {event_type}")

    async def session_update(self, session: dict[str, Any], extension: dict[str, Any] | None = None) -> None:
        if "id" not in session:
            session["id"] = self.session_id
        await self.send_event(
            {
                "type": TYPE_SESSION_UPDATE,
                "event_id": self.new_event_id(),
                "session": session,
                "extension": extension,
            }
        )

    async def session_close(self) -> None:
        await self.send_event({"type": TYPE_SESSION_CLOSE, "event_id": self.new_event_id()})

    async def input_audio_append(self, data: bytes) -> None:
        await self.send_event(
            {
                "type": TYPE_INPUT_AUDIO_BUFFER_APPEND,
                "audio": base64.b64encode(data).decode("ascii"),
            }
        )

    async def input_audio_commit(self) -> None:
        await self.send_event({"type": TYPE_INPUT_AUDIO_BUFFER_COMMIT, "event_id": self.new_event_id()})

    async def speech_text_append(self, speech_id: str, text: str) -> None:
        await self.send_event(
            {
                "type": TYPE_SPEECH_TEXT_BUFFER_APPEND,
                "event_id": self.new_event_id(),
                "speech_id": speech_id,
                "text": text,
            }
        )

    async def speech_text_commit(self, speech_id: str, text: str) -> None:
        await self.send_event(
            {
                "type": TYPE_SPEECH_TEXT_BUFFER_COMMIT,
                "event_id": self.new_event_id(),
                "speech_id": speech_id,
                "text": text,
            }
        )

    async def speech_text_replacement_append(self, speech_id: str, text: str) -> None:
        await self.send_event(
            {
                "type": TYPE_SPEECH_TEXT_BUFFER_REPLACEMENT_APPEND,
                "event_id": self.new_event_id(),
                "speech_id": speech_id,
                "text": text,
            }
        )

    async def speech_text_replacement_commit(self, speech_id: str, text: str) -> None:
        await self.send_event(
            {
                "type": TYPE_SPEECH_TEXT_BUFFER_REPLACEMENT_COMMIT,
                "event_id": self.new_event_id(),
                "speech_id": speech_id,
                "text": text,
            }
        )

    async def conversation_item_create(self, items: list[dict[str, Any]]) -> None:
        await self.send_event(
            {
                "type": TYPE_CONVERSATION_ITEM_CREATE,
                "event_id": self.new_event_id(),
                "items": items,
            }
        )

    async def conversation_item_update(self, items: list[dict[str, Any]]) -> None:
        await self.send_event(
            {
                "type": TYPE_CONVERSATION_ITEM_UPDATE,
                "event_id": self.new_event_id(),
                "items": items,
            }
        )

    async def conversation_item_retrieve(self, items: list[dict[str, Any]] | None = None) -> None:
        await self.send_event(
            {
                "type": TYPE_CONVERSATION_ITEM_RETRIEVE,
                "event_id": self.new_event_id(),
                "items": items or [],
            }
        )

    async def conversation_item_delete(self, items: list[dict[str, Any]]) -> None:
        await self.send_event(
            {
                "type": TYPE_CONVERSATION_ITEM_DELETE,
                "event_id": self.new_event_id(),
                "items": items,
            }
        )

    async def handle_function_call(self, event: dict[str, Any]) -> None:
        raw_items = event.get("items") or []
        calls = [
            FunctionCallItem(
                call_id=str(item.get("call_id", "")),
                name=str(item.get("name", "")),
                arguments=str(item.get("arguments", "")),
            )
            for item in raw_items
        ]
        if not calls:
            print("[FC] function_call_arguments.done with empty items")
            return
        outputs = await asyncio.gather(
            *(run_tool(call, self.cfg.search_api_key) for call in calls),
            return_exceptions=True,
        )
        response_items: list[dict[str, Any]] = []
        for call, output in zip(calls, outputs):
            if isinstance(output, Exception):
                print(f"[FC] tool call fail, call_id={call.call_id}, err={output}")
                output_text = f"{call.name}工具调用失败"
            else:
                output_text = output
            response_items.append(
                {
                    "type": "message",
                    "role": "tool",
                    "call_id": call.call_id,
                    "content": [{"type": "input_text", "text": output_text}],
                }
            )
        print(f"[FC] function_call_output, items={len(response_items)}")
        await self.conversation_item_create(response_items)
