# deepgram-order-gate

A drive-thru or phone ordering agent runs on Deepgram Voice Agent V1 (`deepgram-sdk` 7.24.0). This module handles three ways it can go wrong:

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
Cancel after the hold window     1 POS commit (too late to stop; the ledger keeps the POS id for a void)
Customer speaks, no cancel       0 POS commits, agent told: interrupted_before_commit
Unavailable location SKU         0 POS commits, structured error returned to LLM
Reconnect with new call_id       1 POS commit across 2 connections (2nd replayed cached POS ID)
Shake added after the commit     0 POS commits, agent told: order_changed_after_commit
SDK _parse_retry_after('500ms')  None (expected 0.5; str > 0 TypeError swallowed)
```

The demo holds each order for 0.3 seconds before the POS call, and the cancel arrives after 0.03. In the third row the hold
is 0.05 seconds and the cancel comes after 0.4.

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
    order_id=lambda: current_car_id,  # your id for the order in progress, not the model's
    pre_commit_delay_sec=0.5,  # the time a cancel has to arrive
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

1. **Non-blocking WebSocket dispatch:** `FunctionCallRequest` runs off the read loop so a `FunctionCallCancelled` or `UserStartedSpeaking` that arrives within `pre_commit_delay_sec` stops the order before the POS call. A cancelled call gets no `FunctionCallResponse`. If the customer only spoke, the agent is told that nothing was sent, so the order does not vanish in silence.
2. **Authoritative multi-location catalog:** Rejects unknown locations, unknown or store-unavailable SKUs, invalid modifiers, and bad quantities (`bool`, float, `<=0`, `>max_qty`) before touching the POS, returning structured errors so the agent corrects itself aloud. Always computes `total_cents` from the catalog.
3. **At-most-once POS commit:** Keys commits by logical `(session_id, order_intent_id)` in SQLite WAL (`BEGIN IMMEDIATE`), not Deepgram's ephemeral `function_call_id`. Reconnect replays return the cached `pos_order_id`. The same order id with different items is never reported as done: the agent gets `order_changed_after_commit`.
4. **Fail-closed on ambiguous POS errors:** Clear POS rejections (`400`/`404`/`422`) mark `failed` (safe to retry); timeouts, `409` or `5xx` mark `unknown` and block blind duplicate kitchen tickets.
5. **Respects `client_side`:** Ignores `client_side=False` functions and unrelated tool names.

## Limits

- The hold is a trade: every order waits `pre_commit_delay_sec` (default 0.5 seconds), and a cancel that comes later is not stopped.
- Pass `order_id`. Without it the key is the `order_intent_id` written by the model. If the model writes another one after a reconnect, the kitchen gets a second ticket.
- An `unknown` or `pending` order stays blocked until a person checks the POS and calls `ledger.mark_committed(...)` or `ledger.mark_failed(...)`.
- Modifiers are checked but have no price of their own. SQLite writes are short, but they run on the event loop.
- If a customer interrupts *after* the POS HTTP call has already committed, the gate cannot un-cook the ticket — it suppresses the stale `FunctionCallResponse` and keeps the committed `pos_order_id` in the ledger so a void/cancel tool can reference it.
- Tested against the real `deepgram-sdk` 7.24.0 `AsyncV1SocketClient` over a local WebSocket stand-in. Not run against live Deepgram cloud endpoints or a live restaurant POS.

## Tests

```
pip install pytest deepgram-sdk==7.24.0
python -m pytest
python break_it.py
```

18 unit/async/CLI tests + 8 tests with the real SDK client over a local WebSocket (`26 passed`). `break_it.py` breaks `order_gate.py` in 36 ways, one at a time, and checks whether the tests notice (`36 breaks, 0 missed`).

## Fixed on 30 December 2026

The first version answered "ok" with a new total when a customer added an item to an order that was already in the kitchen. The item was lost. It also left the agent without an answer when the customer only spoke up, had no hold by default, and treated a POS `409` as safe to retry. The tests were green because none of them changed an order after the commit. Each case now has a test.

Python 3.11+, `order_gate.py` uses only the standard library. Not affiliated with Deepgram. Built with an AI coding agent. MIT license.
