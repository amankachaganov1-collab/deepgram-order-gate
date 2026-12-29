"""Break order_gate.py one line at a time and check whether test_order_gate.py catches every break."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(__file__).parent
TARGET = "order_gate.py"

MUTANTS = {
    "non-dict payload allowed": ('if not isinstance(raw_args, dict):\n            raise CatalogValidationError("invalid_payload", "order arguments must be a JSON object")', 'if False:\n            raise CatalogValidationError("invalid_payload", "order arguments must be a JSON object")'),
    "unknown location allowed": ('if not location_id or location_id not in self.locations:', 'if False:'),
    "empty items allowed": ('if not isinstance(raw_items, list) or not raw_items:', 'if False:'),
    "non-dict item allowed": ('if not isinstance(entry, dict):\n                raise CatalogValidationError("invalid_item", f"item[{idx}] must be an object")', 'if False:\n                raise CatalogValidationError("invalid_item", f"item[{idx}] must be an object")'),
    "unknown sku allowed": ('if item is None:\n                raise CatalogValidationError("unknown_sku", f"unknown menu sku: {sku!r}")', 'if False:\n                raise CatalogValidationError("unknown_sku", f"unknown menu sku: {sku!r}")'),
    "location unavailable sku allowed": ('if location_id not in item.available_locations:', 'if False:'),
    "bool qty accepted": ('if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1 or qty > item.max_qty:', 'if not isinstance(qty, int) or qty < 1 or qty > item.max_qty:'),
    "zero qty accepted": ('or qty < 1 or qty > item.max_qty:', 'or qty < 0 or qty > item.max_qty:'),
    "over-max qty accepted": ('or qty > item.max_qty:', 'or qty > 999999:'),
    "non-list modifiers accepted": ('if not isinstance(raw_mods, list):\n                raise CatalogValidationError("invalid_modifiers", f"modifiers for {sku!r} must be a list")', 'if False:\n                raise CatalogValidationError("invalid_modifiers", f"modifiers for {sku!r} must be a list")'),
    "unknown modifier accepted": ('if m not in item.allowed_modifiers:', 'if False:'),
    "total cents ignores qty": ('line_total = item.price_cents * qty', 'line_total = item.price_cents'),
    "modifiers not sorted": ('modifiers=tuple(sorted(mods)),', 'modifiers=tuple(mods),'),
    "barge-in does not advance turn_epoch": ('if etype == "UserStartedSpeaking":\n            self.turn_epoch += 1', 'if etype == "UserStartedSpeaking":\n            pass'),
    "function call cancelled ignored": ('if cid:\n                    self.cancelled_ids.add(str(cid))', 'if cid:\n                    pass'),
    "barge-in fence disabled": ('if self.cancel_on_barge_in and self.turn_epoch != start_epoch:\n            return True', 'if False:\n            return True'),
    "cancelled_ids fence disabled": ('if call_id in self.cancelled_ids:\n            return True', 'if False:\n            return True'),
    "server-side tool executed by client": ('if getattr(fn, "client_side", True) is False:\n                    continue', 'if False:\n                    continue'),
    "unrelated tool name executed": ('if getattr(fn, "name", None) != self.tool_name:\n                    continue', 'if False:\n                    continue'),
    "stale response sent after cancel": ('if call_id in self.cancelled_ids:\n            return\n        await self.send_response', 'if False:\n            return\n        await self.send_response'),
    "already committed replays commit instead of cache": ('if row["status"] == COMMITTED and row["pos_order_id"]:', 'if False and row["pos_order_id"]:'),
    "failed 4xx never retried": ('if row["status"] == FAILED:', 'if False:'),
    "unknown commit allowed to retry blindly": ('return ("blocked", None)', 'return ("commit", None)'),
    "4xx treated as unknown": ('return _status_code(exc) in DETERMINISTIC_POS_ERRORS', 'return False'),
    "500 treated as deterministic 4xx": ('DETERMINISTIC_POS_ERRORS = frozenset({400, 404, 422})', 'DETERMINISTIC_POS_ERRORS = frozenset({400, 404, 422, 500})'),
    "409 treated as safe to retry": ('DETERMINISTIC_POS_ERRORS = frozenset({400, 404, 422})', 'DETERMINISTIC_POS_ERRORS = frozenset({400, 404, 409, 422})'),
    "empty pos_order_id marked committed": ('if not pos_order_id:\n            self.ledger.mark_unknown(intent_key, call_id, "empty pos_order_id")', 'if False:\n            self.ledger.mark_unknown(intent_key, call_id, "empty pos_order_id")'),
    "changed order confirmed as the old one": ('if row["order_hash"] != order_hash:', 'if False:'),
    "interrupted agent left without an answer": ('await self._drop_fenced(call_id, start_epoch, "after_hold")\n            return', 'return'),
    "own order id ignored": ('self.order_id() if self.order_id is not None else', ''),
    "no hold by default": ('pre_commit_delay_sec: float = 0.5,', 'pre_commit_delay_sec: float = 0.0,'),
    "hold skipped": ('await asyncio.sleep(self.pre_commit_delay_sec)', 'await asyncio.sleep(0)'),
    "status cli ignores missing db": ('if not args.db_path.is_file():\n        print(f"no ledger at {args.db_path}")\n        return 2', 'if False:\n        print(f"no ledger at {args.db_path}")\n        return 2'),
    "status cli never alarms on unknown": ('return 1 if (counts[UNKNOWN] > 0 or counts[PENDING] > 0) else 0', 'return 0'),
    "status cli ignores pending": ('return 1 if (counts[UNKNOWN] > 0 or counts[PENDING] > 0) else 0', 'return 1 if counts[UNKNOWN] > 0 else 0'),
    "status cli ignores unknown": ('return 1 if (counts[UNKNOWN] > 0 or counts[PENDING] > 0) else 0', 'return 1 if counts[PENDING] > 0 else 0'),
}


def run_one(item: tuple[str, tuple[str, str] | None]) -> tuple[str, int, str]:
    name, change = item
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("__pycache__", ".github", ".pytest_cache", ".git"))
        if change is not None:
            old, new = change
            text = (work / TARGET).read_text(encoding="utf-8")
            assert text.count(old) == 1, f"{name}: expected 1 match, got {text.count(old)}"
            (work / TARGET).write_text(text.replace(old, new), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_order_gate.py"],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=60,
        )
        lines = done.stdout.strip().splitlines() or [done.stderr.strip()[-200:]]
        return name, done.returncode, lines[-1]


if __name__ == "__main__":
    missed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, code, last in pool.map(run_one, [("ORIGINAL", None), *MUTANTS.items()]):
            ok = (code == 0) == (name == "ORIGINAL")
            if not ok:
                missed.append(name)
            print(f"{'ok    ' if ok else 'MISSED'} {name}: {last}")
    print(f"{len(MUTANTS)} breaks, {len(missed)} missed")
    sys.exit(1 if missed else 0)
