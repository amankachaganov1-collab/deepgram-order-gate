# deepgram-order-gate

A drive-thru or phone ordering agent runs on Deepgram Voice Agent V1 (`deepgram-sdk` 7.24.0). Three failure modes repeat across every production deployment:

1. **Barge-in / cancel race:** Running a POS call inline inside `AsyncV1SocketClient.start_listening()` blocks the WebSocket read loop, so `FunctionCallCancelled` and `UserStartedSpeaking` sit unread until after a cancelled order has already hit the kitchen — and a stale `FunctionCallResponse` goes back over the socket.
2. **Menu & location drift:** The LLM invents a SKU, orders an item unavailable at a specific store (`location_id`), passes an invalid modifier, or supplies a bogus quantity/price.
3. **Reconnect duplicates:** After a WebSocket disconnect or turn retry, the agent emits a new `function_call_id` for the same logical order, firing a second POS ticket.

```
python demo_deepgram.py
```

```
deepgram-sdk 7.24.0, local Agent V1 WebSocket stand-in

Naive inline handler on cancel   1 wrong POS commit, 1 stale FunctionCallResponse
With deepgram-order-gate         0 wrong POS commits, 0 stale FunctionCallResponses
Unavailable location SKU         0 POS commits, structured error returned to LLM
Reconnect with new call_id       1 POS commit across 2 connections (2nd replayed cached POS ID)
SDK _parse_retry_after('500ms')  None (expected 0.5; str > 0 TypeError swallowed)
```

The client in the demo is the real `deepgram-sdk` 7.24.0 `AsyncV1SocketClient`. The Agent V1 server is a local WebSocket stand-in on `127.0.0.1` and the menu is synthetic.

## Why

- Deepgram's status page documents real connection interruptions (`2026-12-04` 24.4 h degraded API performance, `2026-11-18` 6.2 h US intermittent connection timeouts, `2026-11-10` Flux TTS latency & WebSocket disconnects) where active voice ordering sessions must recover without double-ordering.
- `AsyncV1SocketClient.start_listening()` awaits `EventType.MESSAGE` callbacks sequentially on the receive loop (`src/deepgram/agent/v1/socket_client.py`). Any slow tool handler stalls incoming `FunctionCallCancelled` and `UserStartedSpeaking` frames.
- While auditing `deepgram-sdk` 7.24.0 (`src/deepgram/core/http_client.py`), `_parse_retry_after` also compares `retry_after_ms > 0` where `retry_after_ms` is a `str` from `httpx.Headers.get(...)`, silently swallowing `TypeError` and returning `None`.

## Use

```python
from deepgram.agent.v1.types import AgentV1SendFunctionCallResponse
from deepgram.core.events import EventType
from order_gate import MenuCatalog, MenuItem, OrderLedger, VoiceOrderDispatcher

catalog = MenuCatalog(
    locations={"sf-01", "oak-02"},
    items=[
        MenuItem(
            sku="burger-classic",
            name="Classic Burger",
            price_cents=899,
            available_locations=frozenset({"sf-01", "oak-02"}),
            allowed_modifiers=frozenset({"no_onions", "extra_cheese"}),
        ),
    ],
)
ledger = OrderLedger("/data/orders.db")

dispatcher = VoiceOrderDispatcher(
    session_id="call-42",
    catalog=catalog,
    ledger=ledger,
    commit_pos=my_pos_submit,
    send_response=lambda cid, name, content: client.send_function_call_response(
        AgentV1SendFunctionCallResponse(type="FunctionCallResponse", id=cid, name=name, content=content)
    ),
)
client.on(EventType.MESSAGE, dispatcher.handle_event)
await client.start_listening()
await dispatcher.drain()
```

Health check for cron or monitoring:

```
python order_gate.py status /data/orders.db
```

Exits `0` when no orders are `unknown` or `pending`, `1` when any commit outcome needs reconciliation, `2` if the database file is missing.

## What it promises

1. **Non-blocking WebSocket dispatch:** `FunctionCallRequest` runs off the read loop so `FunctionCallCancelled` and `UserStartedSpeaking` fence a pending order before POS commit and suppress stale `FunctionCallResponse` frames.
2. **Authoritative multi-location catalog:** Rejects unknown locations, unknown or store-unavailable SKUs, invalid modifiers, and bad quantities (`bool`, float, `<=0`, `>max_qty`) before touching the POS, returning structured errors so the agent corrects itself aloud. Always computes `total_cents` from the catalog.
3. **At-most-once POS commit:** Keys commits by logical `(session_id, order_intent_id)` in SQLite WAL (`BEGIN IMMEDIATE`), not Deepgram's ephemeral `function_call_id`. Reconnect replays return the cached `pos_order_id`.
4. **Fail-closed on ambiguous POS errors:** Deterministic POS rejections (`400`/`404`/`409`/`422`) mark `failed` (safe to retry); timeouts or `5xx` mark `unknown` and block blind duplicate kitchen tickets.
5. **Respects `client_side`:** Ignores `client_side=False` functions and unrelated tool names.

## Limits

- If a customer interrupts *after* the POS HTTP call has already committed, the gate cannot un-cook the ticket — it suppresses the stale `FunctionCallResponse` and keeps the committed `pos_order_id` in the ledger so a void/cancel tool can reference it.
- Tested against the real `deepgram-sdk` 7.24.0 `AsyncV1SocketClient` over a local WebSocket stand-in. Not run against live Deepgram cloud endpoints or a live restaurant POS.

## Tests

```
pip install pytest deepgram-sdk==7.24.0
python -m pytest
python break_it.py
```

14 unit/async/CLI tests + 5 live-SDK WebSocket integration tests (`19 passed`). `break_it.py` mutates `order_gate.py` in 30 ways, one line at a time, and verifies the test suite catches every break (`30 breaks, 0 missed`).

Python 3.11+, `order_gate.py` uses only the standard library. Not affiliated with Deepgram. Built with an AI coding agent. MIT license.
