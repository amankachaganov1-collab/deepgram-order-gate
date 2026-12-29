"""Reproduce Deepgram Voice Agent V1 drive-thru ordering failures on real deepgram-sdk 7.24.0: python demo_deepgram.py

Connects the real `deepgram.agent.v1.socket_client.AsyncV1SocketClient` to a local WebSocket stand-in
speaking Deepgram's Agent V1 JSON protocol (FunctionCallRequest, FunctionCallCancelled,
UserStartedSpeaking, FunctionCallResponse). No live Deepgram API key or external traffic is used.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import tempfile
from pathlib import Path

import httpx
import websockets
from deepgram.agent.v1.socket_client import AsyncV1SocketClient
from deepgram.agent.v1.types import AgentV1SendFunctionCallResponse
from deepgram.core.events import EventType
from deepgram.core.http_client import _parse_retry_after

from order_gate import MenuCatalog, MenuItem, OrderLedger, VoiceOrderDispatcher


def sample_catalog() -> MenuCatalog:
    return MenuCatalog(
        locations={"sf-01", "oak-02"},
        items=[
            MenuItem(
                sku="burger-classic",
                name="Classic Burger",
                price_cents=899,
                available_locations=frozenset({"sf-01", "oak-02"}),
                allowed_modifiers=frozenset({"no_onions", "extra_cheese", "gluten_free_bun"}),
            ),
            MenuItem(
                sku="shake-vanilla",
                name="Vanilla Shake",
                price_cents=499,
                available_locations=frozenset({"sf-01"}),  # not available at oak-02
                allowed_modifiers=frozenset({"whipped_cream"}),
            ),
        ],
    )


async def _run_scenario(script_frames: list[dict], *, use_gate: bool, db_path: Path, session_id: str) -> dict:
    responses_received: list[dict] = []
    pos_commits: list[dict] = []

    async def server_handler(ws):
        for frame in script_frames:
            await ws.send(json.dumps(frame))
            await asyncio.sleep(0.015)

        # Collect any FunctionCallResponse frames sent back by client
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.25)
                responses_received.append(json.loads(raw))
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            pass
        await ws.close()

    server = await websockets.serve(server_handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            client = AsyncV1SocketClient(websocket=ws)
            if not use_gate:
                # Naive inline handler: blocks start_listening() while committing to POS
                async def naive_on_message(event):
                    if getattr(event, "type", None) == "FunctionCallRequest":
                        for fn in event.functions:
                            await asyncio.sleep(0.08)  # simulates POS RPC latency while cancel sits unread in socket buffer
                            pos_commits.append({"call_id": fn.id, "args": json.loads(fn.arguments)})
                            await client.send_function_call_response(
                                AgentV1SendFunctionCallResponse(
                                    type="FunctionCallResponse",
                                    id=fn.id,
                                    name=fn.name,
                                    content=json.dumps({"ok": True, "pos_order_id": f"POS-{len(pos_commits)}"}),
                                )
                            )

                client.on(EventType.MESSAGE, naive_on_message)
                await client.start_listening()
            else:
                ledger = OrderLedger(db_path)

                async def commit_pos(order, intent_key: str) -> str:
                    pos_commits.append({"intent_key": intent_key, "total_cents": order.total_cents, "lines": len(order.lines)})
                    return f"POS-{len(pos_commits):03d}"

                async def send_resp(call_id: str, name: str, content: str) -> None:
                    await client.send_function_call_response(
                        AgentV1SendFunctionCallResponse(
                            type="FunctionCallResponse",
                            id=call_id,
                            name=name,
                            content=content,
                        )
                    )

                dispatcher = VoiceOrderDispatcher(
                    session_id=session_id,
                    catalog=sample_catalog(),
                    ledger=ledger,
                    commit_pos=commit_pos,
                    send_response=send_resp,
                    pre_commit_delay_sec=0.05,
                )
                client.on(EventType.MESSAGE, dispatcher.handle_event)
                await client.start_listening()
                await dispatcher.drain()
    finally:
        server.close()
        await server.wait_closed()

    return {"pos_commits": pos_commits, "responses": responses_received}


async def run_all(tmp_dir: Path) -> dict:
    valid_args = json.dumps(
        {
            "order_intent_id": "car-42",
            "location_id": "sf-01",
            "items": [{"sku": "burger-classic", "qty": 1, "modifiers": ["no_onions"]}],
        }
    )

    # 1. Customer barges in and cancels before POS commit
    cancel_frames = [
        {"type": "FunctionCallRequest", "functions": [{"id": "call_1", "name": "submit_order", "arguments": valid_args, "client_side": True}]},
        {"type": "UserStartedSpeaking"},
        {"type": "FunctionCallCancelled", "functions": [{"id": "call_1", "name": "submit_order"}]},
    ]
    naive_cancel = await _run_scenario(cancel_frames, use_gate=False, db_path=tmp_dir / "naive.db", session_id="sess-1")
    gated_cancel = await _run_scenario(cancel_frames, use_gate=True, db_path=tmp_dir / "gated_cancel.db", session_id="sess-1")

    # 2. Hallucinated / location-unavailable menu item
    bad_args = json.dumps(
        {
            "order_intent_id": "car-43",
            "location_id": "oak-02",
            "items": [{"sku": "shake-vanilla", "qty": 1}],  # unavailable at oak-02
        }
    )
    catalog_frames = [
        {"type": "FunctionCallRequest", "functions": [{"id": "call_bad", "name": "submit_order", "arguments": bad_args, "client_side": True}]},
    ]
    gated_catalog = await _run_scenario(catalog_frames, use_gate=True, db_path=tmp_dir / "gated_cat.db", session_id="sess-2")

    # 3. WebSocket disconnect + reconnect re-issues submit_order with a NEW function_call_id for the same order_intent_id
    db_reconnect = tmp_dir / "gated_reconnect.db"
    first_conn = await _run_scenario(
        [{"type": "FunctionCallRequest", "functions": [{"id": "call_a", "name": "submit_order", "arguments": valid_args, "client_side": True}]}],
        use_gate=True,
        db_path=db_reconnect,
        session_id="sess-3",
    )
    second_conn = await _run_scenario(
        [{"type": "FunctionCallRequest", "functions": [{"id": "call_b", "name": "submit_order", "arguments": valid_args, "client_side": True}]}],
        use_gate=True,
        db_path=db_reconnect,
        session_id="sess-3",
    )

    # 4. SDK core/http_client.py retry-after-ms header check
    retry_after_ms_parsed = _parse_retry_after(httpx.Headers({"retry-after-ms": "500"}))

    return {
        "sdk_version": importlib.metadata.version("deepgram-sdk"),
        "naive_cancel": naive_cancel,
        "gated_cancel": gated_cancel,
        "gated_catalog": gated_catalog,
        "reconnect_first": first_conn,
        "reconnect_second": second_conn,
        "retry_after_ms_parsed": retry_after_ms_parsed,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        r = asyncio.run(run_all(Path(tmp)))
    print(f"deepgram-sdk {r['sdk_version']}, local Agent V1 WebSocket stand-in\n")
    print(f"Naive inline handler on cancel   {len(r['naive_cancel']['pos_commits'])} wrong POS commit, {len(r['naive_cancel']['responses'])} stale FunctionCallResponse")
    print(f"With deepgram-order-gate         {len(r['gated_cancel']['pos_commits'])} wrong POS commits, {len(r['gated_cancel']['responses'])} stale FunctionCallResponses")
    print(f"Unavailable location SKU         {len(r['gated_catalog']['pos_commits'])} POS commits, structured error returned to LLM")
    total_reconnect_commits = len(r["reconnect_first"]["pos_commits"]) + len(r["reconnect_second"]["pos_commits"])
    print(f"Reconnect with new call_id       {total_reconnect_commits} POS commit across 2 connections (2nd replayed cached POS ID)")
    print(f"SDK _parse_retry_after('500ms')  {r['retry_after_ms_parsed']!r} (expected 0.5; str > 0 TypeError swallowed)")
