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


async def _run_scenario(
    script_frames: list[dict],
    *,
    use_gate: bool,
    db_path: Path,
    session_id: str,
    gap: float = 0.015,
    hold: float = 0.3,
    order_id=None,
) -> dict:
    responses_received: list[dict] = []
    pos_commits: list[dict] = []
    ledger = OrderLedger(db_path)  # opened before the socket, so slow disk cannot hide the timing

    async def server_handler(ws):
        for frame in script_frames:
            await ws.send(json.dumps(frame))
            await asyncio.sleep(gap)

        # Collect any FunctionCallResponse frames sent back by client
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=hold + 0.3)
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
                    pre_commit_delay_sec=hold,
                    order_id=order_id,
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

    # 1b. The same cancel, but it arrives after the hold window: the gate cannot stop it
    late_cancel = await _run_scenario(
        cancel_frames, use_gate=True, db_path=tmp_dir / "late.db", session_id="sess-late", gap=0.2, hold=0.05
    )

    # 1c. The customer only speaks up; Deepgram does not cancel the call and still waits for a response
    speech_only = await _run_scenario(cancel_frames[:2], use_gate=True, db_path=tmp_dir / "speech.db", session_id="sess-speech")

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

    # 3. WebSocket disconnect + reconnect re-issues submit_order with a NEW function_call_id, and the model also
    #    writes a different order_intent_id. The application knows it is the same car.
    args_b = json.dumps({**json.loads(valid_args), "order_intent_id": "order-one"})
    args_more = json.dumps({**json.loads(valid_args), "items": [{"sku": "burger-classic", "qty": 1}, {"sku": "shake-vanilla", "qty": 1}]})
    db_reconnect = tmp_dir / "gated_reconnect.db"
    first_conn = await _run_scenario(
        [{"type": "FunctionCallRequest", "functions": [{"id": "call_a", "name": "submit_order", "arguments": valid_args, "client_side": True}]}],
        use_gate=True,
        db_path=db_reconnect,
        session_id="sess-3",
        order_id=lambda: "lane-3",
    )
    second_conn = await _run_scenario(
        [{"type": "FunctionCallRequest", "functions": [{"id": "call_b", "name": "submit_order", "arguments": args_b, "client_side": True}]}],
        use_gate=True,
        db_path=db_reconnect,
        session_id="sess-3",
        order_id=lambda: "lane-3",
    )

    # 3b. The order is in the kitchen and the customer adds a shake to it
    changed = await _run_scenario(
        [{"type": "FunctionCallRequest", "functions": [{"id": "call_c", "name": "submit_order", "arguments": args_more, "client_side": True}]}],
        use_gate=True,
        db_path=db_reconnect,
        session_id="sess-3",
        order_id=lambda: "lane-3",
    )

    # 4. SDK core/http_client.py retry-after-ms header check
    retry_after_ms_parsed = _parse_retry_after(httpx.Headers({"retry-after-ms": "500"}))

    return {
        "sdk_version": importlib.metadata.version("deepgram-sdk"),
        "naive_cancel": naive_cancel,
        "gated_cancel": gated_cancel,
        "late_cancel": late_cancel,
        "speech_only": speech_only,
        "gated_catalog": gated_catalog,
        "reconnect_first": first_conn,
        "reconnect_second": second_conn,
        "changed": changed,
        "retry_after_ms_parsed": retry_after_ms_parsed,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        r = asyncio.run(run_all(Path(tmp)))
    print(f"deepgram-sdk {r['sdk_version']}, local Agent V1 WebSocket stand-in\n")
    print(f"Naive inline handler on cancel   {len(r['naive_cancel']['pos_commits'])} wrong POS commit, {len(r['naive_cancel']['responses'])} stale FunctionCallResponse")
    print(f"With deepgram-order-gate         {len(r['gated_cancel']['pos_commits'])} wrong POS commits, {len(r['gated_cancel']['responses'])} stale FunctionCallResponses")
    print(f"Cancel after the hold window     {len(r['late_cancel']['pos_commits'])} POS commit (too late to stop; the ledger keeps the POS id for a void)")
    print(f"Customer speaks, no cancel       {len(r['speech_only']['pos_commits'])} POS commits, agent told: {json.loads(r['speech_only']['responses'][0]['content'])['error']}")
    print(f"Unavailable location SKU         {len(r['gated_catalog']['pos_commits'])} POS commits, structured error returned to LLM")
    total_reconnect_commits = len(r["reconnect_first"]["pos_commits"]) + len(r["reconnect_second"]["pos_commits"])
    print(f"Reconnect with new call_id       {total_reconnect_commits} POS commit across 2 connections (2nd replayed cached POS ID)")
    print(f"Shake added after the commit     {len(r['changed']['pos_commits'])} POS commits, agent told: {json.loads(r['changed']['responses'][0]['content'])['error']}")
    print(f"SDK _parse_retry_after('500ms')  {r['retry_after_ms_parsed']!r} (expected 0.5; str > 0 TypeError swallowed)")
