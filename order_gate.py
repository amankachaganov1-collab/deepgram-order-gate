"""Deterministic order-commit & catalog gate for Deepgram Voice Agent V1 (drive-thru / phone ordering).

Handles three failure modes of voice ordering agents:
1. Inline `start_listening()` tool execution blocks `FunctionCallCancelled` / `UserStartedSpeaking`
   frames until after a cancelled order has already been sent to the POS.
2. Hallucinated SKUs, location-unavailable items, invalid modifiers, or bogus quantities reach POS APIs.
3. WebSocket reconnects or LLM retries issue a new `function_call_id` for the same logical order,
   producing duplicate kitchen tickets.

Standard library only. Works with `deepgram-sdk` 7.24.0 (`AsyncV1SocketClient`) or any compatible
event emitter / async socket exposing `send_function_call_response(...)`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

COMMITTED, PENDING, UNKNOWN, FAILED = "committed", "pending", "unknown", "failed"
# 409 is not here: from a POS it often means "I already have this order".
DETERMINISTIC_POS_ERRORS = frozenset({400, 404, 422})


class CatalogValidationError(ValueError):
    """Raised when an LLM order payload violates the authoritative location menu catalog."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class UnknownCommitError(RuntimeError):
    """Raised when POS commit outcome is unknown after a timeout/5xx/crash and cannot be retried blindly."""


@dataclass(frozen=True)
class MenuItem:
    sku: str
    name: str
    price_cents: int
    available_locations: frozenset[str]
    allowed_modifiers: frozenset[str] = frozenset()
    max_qty: int = 20


@dataclass(frozen=True)
class ValidatedLine:
    sku: str
    name: str
    qty: int
    modifiers: tuple[str, ...]
    line_total_cents: int


@dataclass(frozen=True)
class ValidatedOrder:
    location_id: str
    lines: tuple[ValidatedLine, ...]
    total_cents: int
    canonical_hash: str


class MenuCatalog:
    """Authoritative multi-location menu catalog. Never trusts LLM-supplied prices or SKUs."""

    def __init__(self, locations: set[str] | frozenset[str], items: list[MenuItem]) -> None:
        self.locations = frozenset(locations)
        self.items = {item.sku: item for item in items}

    def validate_order(self, raw_args: dict[str, Any]) -> ValidatedOrder:
        if not isinstance(raw_args, dict):
            raise CatalogValidationError("invalid_payload", "order arguments must be a JSON object")

        location_id = str(raw_args.get("location_id") or "").strip()
        if not location_id or location_id not in self.locations:
            raise CatalogValidationError("unknown_location", f"unknown location_id: {location_id!r}")

        raw_items = raw_args.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise CatalogValidationError("empty_order", "order must contain at least one item")

        lines: list[ValidatedLine] = []
        total_cents = 0
        for idx, entry in enumerate(raw_items):
            if not isinstance(entry, dict):
                raise CatalogValidationError("invalid_item", f"item[{idx}] must be an object")
            sku = str(entry.get("sku") or "").strip()
            item = self.items.get(sku)
            if item is None:
                raise CatalogValidationError("unknown_sku", f"unknown menu sku: {sku!r}")
            if location_id not in item.available_locations:
                raise CatalogValidationError("unavailable_at_location", f"sku {sku!r} is unavailable at {location_id!r}")

            qty = entry.get("qty")
            if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1 or qty > item.max_qty:
                raise CatalogValidationError("invalid_qty", f"qty for {sku!r} must be an integer in 1..{item.max_qty}")

            raw_mods = entry.get("modifiers", [])
            if not isinstance(raw_mods, list):
                raise CatalogValidationError("invalid_modifiers", f"modifiers for {sku!r} must be a list")
            mods: list[str] = []
            for mod in raw_mods:
                m = str(mod).strip()
                if m not in item.allowed_modifiers:
                    raise CatalogValidationError("unknown_modifier", f"modifier {m!r} is not allowed on {sku!r}")
                mods.append(m)

            line_total = item.price_cents * qty
            total_cents += line_total
            lines.append(
                ValidatedLine(
                    sku=item.sku,
                    name=item.name,
                    qty=qty,
                    modifiers=tuple(sorted(mods)),
                    line_total_cents=line_total,
                )
            )

        canonical = json.dumps(
            {
                "location_id": location_id,
                "lines": [
                    {"sku": l.sku, "qty": l.qty, "modifiers": list(l.modifiers)}
                    for l in sorted(lines, key=lambda x: (x.sku, x.modifiers, x.qty))
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return ValidatedOrder(
            location_id=location_id,
            lines=tuple(lines),
            total_cents=total_cents,
            canonical_hash=digest,
        )


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    resp = getattr(exc, "response", None)
    rc = getattr(resp, "status_code", None)
    return rc if isinstance(rc, int) else None


def _is_deterministic_pos_rejection(exc: BaseException) -> bool:
    return _status_code(exc) in DETERMINISTIC_POS_ERRORS


class OrderLedger:
    """SQLite WAL at-most-once commit ledger keyed by logical (session_id, order_intent_id)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS order_commits (
                    intent_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    order_intent_id TEXT NOT NULL,
                    order_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('committed', 'pending', 'unknown', 'failed')),
                    pos_order_id TEXT,
                    total_cents INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS order_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    intent_key TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                """
            )

    def _log(self, conn: sqlite3.Connection, intent_key: str, call_id: str, event: str, detail: str = "") -> None:
        conn.execute(
            "INSERT INTO order_events (intent_key, call_id, event, detail, created_at) VALUES (?, ?, ?, ?, ?)",
            (intent_key, call_id, event, detail, time.time()),
        )

    def record_event(self, intent_key: str, call_id: str, event: str, detail: str = "") -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._log(conn, intent_key, call_id, event, detail)
            conn.execute("COMMIT")

    def events(self, intent_key: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if intent_key is None:
                rows = conn.execute(
                    "SELECT intent_key, call_id, event, detail, created_at FROM order_events ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT intent_key, call_id, event, detail, created_at FROM order_events WHERE intent_key = ? ORDER BY id",
                    (intent_key,),
                ).fetchall()
            return [dict(r) for r in rows]

    def summary(self) -> dict[str, int]:
        counts = {COMMITTED: 0, UNKNOWN: 0, PENDING: 0, FAILED: 0}
        with self._connect() as conn:
            for row in conn.execute("SELECT status, COUNT(*) AS c FROM order_commits GROUP BY status"):
                counts[row["status"]] = int(row["c"])
        return counts

    def claim(self, session_id: str, order_intent_id: str, order_hash: str, total_cents: int, call_id: str) -> tuple[str, str | None]:
        """Atomically claim a logical order commit. Returns (action, existing_pos_order_id)."""
        intent_key = f"{session_id}:{order_intent_id}"
        now = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, pos_order_id, order_hash FROM order_commits WHERE intent_key = ?",
                (intent_key,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO order_commits (intent_key, session_id, order_intent_id, order_hash, status, pos_order_id, total_cents, last_error, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, ?)",
                    (intent_key, session_id, order_intent_id, order_hash, PENDING, total_cents, now),
                )
                self._log(conn, intent_key, call_id, "claimed", order_hash[:12])
                conn.execute("COMMIT")
                return ("commit", None)
            if row["status"] == COMMITTED and row["pos_order_id"]:
                if row["order_hash"] != order_hash:
                    # Same order id, different items. Saying "ok" here would lose the added item.
                    self._log(conn, intent_key, call_id, "changed_after_commit", order_hash[:12])
                    conn.execute("COMMIT")
                    return ("changed_after_commit", str(row["pos_order_id"]))
                self._log(conn, intent_key, call_id, "replayed_committed", str(row["pos_order_id"]))
                conn.execute("COMMIT")
                return ("already_committed", str(row["pos_order_id"]))
            if row["status"] == FAILED:
                conn.execute(
                    "UPDATE order_commits SET order_hash = ?, status = ?, total_cents = ?, last_error = NULL, updated_at = ? WHERE intent_key = ?",
                    (order_hash, PENDING, total_cents, now, intent_key),
                )
                self._log(conn, intent_key, call_id, "retried_after_4xx", order_hash[:12])
                conn.execute("COMMIT")
                return ("commit", None)
            # PENDING or UNKNOWN -> fail closed, never fire a duplicate POS ticket
            self._log(conn, intent_key, call_id, "blocked_non_terminal", row["status"])
            conn.execute("COMMIT")
            return ("blocked", None)

    def mark_committed(self, intent_key: str, call_id: str, pos_order_id: str) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE order_commits SET status = ?, pos_order_id = ?, last_error = NULL, updated_at = ? WHERE intent_key = ?",
                (COMMITTED, pos_order_id, time.time(), intent_key),
            )
            self._log(conn, intent_key, call_id, "committed", pos_order_id)
            conn.execute("COMMIT")

    def mark_failed(self, intent_key: str, call_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE order_commits SET status = ?, last_error = ?, updated_at = ? WHERE intent_key = ?",
                (FAILED, error, time.time(), intent_key),
            )
            self._log(conn, intent_key, call_id, "failed_4xx", error)
            conn.execute("COMMIT")

    def mark_unknown(self, intent_key: str, call_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE order_commits SET status = ?, last_error = ?, updated_at = ? WHERE intent_key = ?",
                (UNKNOWN, error, time.time(), intent_key),
            )
            self._log(conn, intent_key, call_id, "unknown_outcome", error)
            conn.execute("COMMIT")


PosCommitFn = Callable[[ValidatedOrder, str], Awaitable[str]]
SendResponseFn = Callable[[str, str, str], Awaitable[None]]


class VoiceOrderDispatcher:
    """Non-blocking Deepgram Agent V1 tool dispatcher with barge-in/cancel fencing and at-most-once commits."""

    def __init__(
        self,
        *,
        session_id: str,
        catalog: MenuCatalog,
        ledger: OrderLedger,
        commit_pos: PosCommitFn,
        send_response: SendResponseFn,
        tool_name: str = "submit_order",
        cancel_on_barge_in: bool = True,
        pre_commit_delay_sec: float = 0.5,
        order_id: Callable[[], str] | None = None,
    ) -> None:
        """pre_commit_delay_sec: how long an order waits before the POS call. Only a cancel or barge-in that arrives
        within this window can stop it. order_id: returns your own id for the order in progress; it wins over the
        order_intent_id written by the model, which can change after a reconnect.
        """
        self.session_id = session_id
        self.catalog = catalog
        self.ledger = ledger
        self.commit_pos = commit_pos
        self.send_response = send_response
        self.tool_name = tool_name
        self.cancel_on_barge_in = cancel_on_barge_in
        self.pre_commit_delay_sec = pre_commit_delay_sec
        self.order_id = order_id
        self.turn_epoch = 0
        self.cancelled_ids: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def _is_fenced(self, call_id: str, start_epoch: int) -> bool:
        if call_id in self.cancelled_ids:
            return True
        if self.cancel_on_barge_in and self.turn_epoch != start_epoch:
            return True
        return False

    async def handle_event(self, event: Any) -> None:
        """Process any Deepgram Agent V1 message without blocking the WebSocket read loop."""
        etype = getattr(event, "type", None)
        if etype == "UserStartedSpeaking":
            self.turn_epoch += 1
            return

        if etype == "FunctionCallCancelled":
            for fn in getattr(event, "functions", None) or []:
                cid = getattr(fn, "id", None)
                if cid:
                    self.cancelled_ids.add(str(cid))
            return

        if etype == "FunctionCallRequest":
            epoch = self.turn_epoch
            for fn in getattr(event, "functions", None) or []:
                if getattr(fn, "client_side", True) is False:
                    continue
                if getattr(fn, "name", None) != self.tool_name:
                    continue
                call_id = str(getattr(fn, "id", ""))
                raw_arguments = getattr(fn, "arguments", "{}")
                task = asyncio.create_task(self._execute_order_call(call_id, raw_arguments, epoch))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for all dispatched background tool tasks to finish."""
        while self._tasks:
            pending = list(self._tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    async def _send_if_not_cancelled(self, call_id: str, payload: dict[str, Any]) -> None:
        if call_id in self.cancelled_ids:
            return
        await self.send_response(call_id, self.tool_name, json.dumps(payload, ensure_ascii=False))

    async def _drop_fenced(self, call_id: str, start_epoch: int, where: str) -> None:
        self.ledger.record_event(
            f"{self.session_id}:fenced", call_id, "cancelled_before_commit", f"{where} epoch={start_epoch}->{self.turn_epoch}"
        )
        # Cancelled by Deepgram: it expects no response for this id. The customer merely spoke: the agent is still
        # waiting for one, and without it the order would vanish in silence.
        await self._send_if_not_cancelled(
            call_id,
            {
                "ok": False,
                "error": "interrupted_before_commit",
                "message": "The customer spoke before the order was sent. Nothing was submitted. Confirm the order, then call the tool again.",
            },
        )

    async def _execute_order_call(self, call_id: str, raw_arguments: Any, start_epoch: int) -> None:
        # Hold the order briefly so that FunctionCallCancelled / UserStartedSpeaking frames are read first
        await asyncio.sleep(self.pre_commit_delay_sec)

        if self._is_fenced(call_id, start_epoch):
            await self._drop_fenced(call_id, start_epoch, "after_hold")
            return

        try:
            args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        except (ValueError, TypeError) as exc:
            await self._send_if_not_cancelled(call_id, {"ok": False, "error": "invalid_json", "message": str(exc)})
            return

        try:
            validated = self.catalog.validate_order(args)
        except CatalogValidationError as exc:
            self.ledger.record_event(f"{self.session_id}:catalog", call_id, "catalog_rejected", f"{exc.code}: {exc.message}")
            await self._send_if_not_cancelled(call_id, {"ok": False, "error": exc.code, "message": exc.message})
            return

        own_id = self.order_id() if self.order_id is not None else args.get("order_intent_id")
        order_intent_id = str(own_id or "").strip() or f"auto-{validated.canonical_hash[:16]}"
        intent_key = f"{self.session_id}:{order_intent_id}"
        action, existing_pos_id = self.ledger.claim(
            self.session_id,
            order_intent_id,
            validated.canonical_hash,
            validated.total_cents,
            call_id,
        )

        if action == "already_committed":
            await self._send_if_not_cancelled(
                call_id,
                {"ok": True, "pos_order_id": existing_pos_id, "total_cents": validated.total_cents, "replayed": True},
            )
            return

        if action == "changed_after_commit":
            await self._send_if_not_cancelled(
                call_id,
                {
                    "ok": False,
                    "error": "order_changed_after_commit",
                    "pos_order_id": existing_pos_id,
                    "message": "This order is already in the kitchen with different items. The change was not sent. Submit the added items as a new order or change the ticket in the POS.",
                },
            )
            return

        if action == "blocked":
            await self._send_if_not_cancelled(
                call_id,
                {
                    "ok": False,
                    "error": "commit_outcome_unknown",
                    "message": "Previous order submission is pending or unknown; confirm with POS before retrying.",
                },
            )
            return

        try:
            pos_order_id = await self.commit_pos(validated, intent_key)
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            if _is_deterministic_pos_rejection(exc):
                self.ledger.mark_failed(intent_key, call_id, err_text)
                await self._send_if_not_cancelled(call_id, {"ok": False, "error": "pos_rejected", "message": str(exc)})
            else:
                self.ledger.mark_unknown(intent_key, call_id, err_text)
                await self._send_if_not_cancelled(
                    call_id,
                    {
                        "ok": False,
                        "error": "commit_outcome_unknown",
                        "message": "POS timed out or failed ambiguously; do not re-submit without checking POS.",
                    },
                )
            return

        if not pos_order_id:
            self.ledger.mark_unknown(intent_key, call_id, "empty pos_order_id")
            await self._send_if_not_cancelled(
                call_id,
                {"ok": False, "error": "commit_outcome_unknown", "message": "POS returned empty order id."},
            )
            return

        self.ledger.mark_committed(intent_key, call_id, str(pos_order_id))
        await self._send_if_not_cancelled(
            call_id,
            {"ok": True, "pos_order_id": str(pos_order_id), "total_cents": validated.total_cents, "replayed": False},
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Check whether any voice order commit is stuck in unknown or pending state.")
    ap.add_argument("command", choices=["status"])
    ap.add_argument("db_path", type=Path)
    args = ap.parse_args()
    if not args.db_path.is_file():
        print(f"no ledger at {args.db_path}")
        return 2
    ledger = OrderLedger(args.db_path)
    counts = ledger.summary()
    print(f"committed {counts[COMMITTED]}, unknown {counts[UNKNOWN]}, pending {counts[PENDING]}, failed {counts[FAILED]}")
    return 1 if (counts[UNKNOWN] > 0 or counts[PENDING] > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
