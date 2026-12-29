import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import order_gate as og
from order_gate import (
    COMMITTED,
    FAILED,
    PENDING,
    UNKNOWN,
    CatalogValidationError,
    MenuCatalog,
    MenuItem,
    OrderLedger,
    VoiceOrderDispatcher,
)


class FakePOSError(RuntimeError):
    def __init__(self, status_code: int, msg: str = "pos err") -> None:
        super().__init__(msg)
        self.status_code = status_code


@pytest.fixture
def catalog():
    return MenuCatalog(
        locations={"sf-01", "oak-02"},
        items=[
            MenuItem(
                sku="burger",
                name="Classic Burger",
                price_cents=850,
                available_locations=frozenset({"sf-01", "oak-02"}),
                allowed_modifiers=frozenset({"no_onions", "extra_cheese"}),
                max_qty=5,
            ),
            MenuItem(
                sku="shake",
                name="Vanilla Shake",
                price_cents=450,
                available_locations=frozenset({"sf-01"}),
                allowed_modifiers=frozenset({"whipped"}),
                max_qty=3,
            ),
        ],
    )


@pytest.fixture
def ledger(tmp_path):
    return OrderLedger(tmp_path / "orders.db")


def make_call_req(call_id: str, args: dict | str, *, name: str = "submit_order", client_side: bool = True):
    payload = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(
        type="FunctionCallRequest",
        functions=[SimpleNamespace(id=call_id, name=name, arguments=payload, client_side=client_side)],
    )


def test_catalog_validates_and_computes_authoritative_total(catalog):
    order = catalog.validate_order(
        {
            "location_id": "sf-01",
            "items": [
                {"sku": "burger", "qty": 2, "modifiers": ["no_onions", "extra_cheese"], "price_cents": 1},
                {"sku": "shake", "qty": 1},
            ],
        }
    )
    assert order.total_cents == 850 * 2 + 450
    assert order.lines[0].modifiers == ("extra_cheese", "no_onions")


def test_catalog_rejects_bad_location_sku_qty_modifier_and_types(catalog):
    with pytest.raises(CatalogValidationError) as e1:
        catalog.validate_order("not-a-dict")  # type: ignore[arg-type]
    assert e1.value.code == "invalid_payload"

    with pytest.raises(CatalogValidationError) as e2:
        catalog.validate_order({"location_id": "nyc-99", "items": [{"sku": "burger", "qty": 1}]})
    assert e2.value.code == "unknown_location"

    with pytest.raises(CatalogValidationError) as e3:
        catalog.validate_order({"location_id": "sf-01", "items": []})
    assert e3.value.code == "empty_order"

    with pytest.raises(CatalogValidationError) as e4:
        catalog.validate_order({"location_id": "sf-01", "items": ["bad"]})
    assert e4.value.code == "invalid_item"

    with pytest.raises(CatalogValidationError) as e5:
        catalog.validate_order({"location_id": "sf-01", "items": [{"sku": "ghost", "qty": 1}]})
    assert e5.value.code == "unknown_sku"

    with pytest.raises(CatalogValidationError) as e6:
        catalog.validate_order({"location_id": "oak-02", "items": [{"sku": "shake", "qty": 1}]})
    assert e6.value.code == "unavailable_at_location"

    for bad_qty in (0, -1, 6, True, 1.5, "2"):
        with pytest.raises(CatalogValidationError) as eq:
            catalog.validate_order({"location_id": "sf-01", "items": [{"sku": "burger", "qty": bad_qty}]})
        assert eq.value.code == "invalid_qty"

    with pytest.raises(CatalogValidationError) as e7:
        catalog.validate_order({"location_id": "sf-01", "items": [{"sku": "burger", "qty": 1, "modifiers": "no_onions"}]})
    assert e7.value.code == "invalid_modifiers"

    with pytest.raises(CatalogValidationError) as e8:
        catalog.validate_order({"location_id": "sf-01", "items": [{"sku": "burger", "qty": 1, "modifiers": ["truffle_oil"]}]})
    assert e8.value.code == "unknown_modifier"


def test_dispatcher_cancels_on_function_call_cancelled_and_suppresses_stale_response(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        responses.append((cid, name, json.loads(content)))

    async def run():
        d = VoiceOrderDispatcher(
            session_id="s1",
            catalog=catalog,
            ledger=ledger,
            commit_pos=commit_pos,
            send_response=send_resp,
            pre_commit_delay_sec=0.04,
            cancel_on_barge_in=False,
        )
        await d.handle_event(make_call_req("c1", {"order_intent_id": "o1", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
        await d.handle_event(SimpleNamespace(type="FunctionCallCancelled", functions=[SimpleNamespace(id="c1", name="submit_order")]))
        await d.drain()

    asyncio.run(run())
    assert commits == [] and responses == []
    assert any(ev["event"] == "cancelled_before_commit" for ev in ledger.events())


def test_dispatcher_fences_on_user_barge_in(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        responses.append((cid, name, json.loads(content)))

    async def run():
        d = VoiceOrderDispatcher(
            session_id="s1",
            catalog=catalog,
            ledger=ledger,
            commit_pos=commit_pos,
            send_response=send_resp,
            pre_commit_delay_sec=0.04,
            cancel_on_barge_in=True,
        )
        await d.handle_event(make_call_req("c1", {"order_intent_id": "o1", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
        await d.handle_event(SimpleNamespace(type="UserStartedSpeaking"))
        await d.drain()

    asyncio.run(run())
    assert commits == []
    # Deepgram did not cancel the call, so the agent is waiting: it must hear that nothing was sent.
    assert [(cid, r["ok"], r["error"]) for cid, _, r in responses] == [("c1", False, "interrupted_before_commit")]


def test_dispatcher_ignores_server_side_and_other_tools(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        responses.append((cid, name, json.loads(content)))

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("c1", {"location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}, client_side=False))
        await d.handle_event(make_call_req("c2", {"location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}, name="lookup_hours"))
        await d.drain()

    asyncio.run(run())
    assert commits == [] and responses == []


def test_invalid_json_and_catalog_errors_return_structured_response_without_pos_commit(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("c_json", "{bad json"))
        await d.handle_event(make_call_req("c_sku", {"location_id": "sf-01", "items": [{"sku": "missing", "qty": 1}]}))
        await d.drain()

    asyncio.run(run())
    assert commits == []
    by_id = dict(responses)
    assert by_id["c_json"]["error"] == "invalid_json"
    assert by_id["c_sku"]["error"] == "unknown_sku"


def test_replay_with_new_call_id_returns_cached_pos_order_without_duplicate_commit(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-99"

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    args = {"order_intent_id": "car-7", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 2}]}

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("call_1", args))
        await d.drain()
        await d.handle_event(make_call_req("call_2", args))
        await d.drain()

    asyncio.run(run())
    assert commits == ["s1:car-7"]
    assert responses[0][1] == {"ok": True, "pos_order_id": "POS-99", "total_cents": 1700, "replayed": False}
    assert responses[1][1] == {"ok": True, "pos_order_id": "POS-99", "total_cents": 1700, "replayed": True}


def test_ambiguous_pos_timeout_marks_unknown_and_blocks_blind_duplicate_commit(catalog, ledger):
    commits, responses = [], []
    should_fail = True

    async def commit_pos(order, key):
        commits.append(key)
        if should_fail:
            raise TimeoutError("POS socket dropped")
        return "POS-2"

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    args = {"order_intent_id": "car-8", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}

    async def run():
        nonlocal should_fail
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("call_1", args))
        await d.drain()
        should_fail = False
        await d.handle_event(make_call_req("call_2", args))
        await d.drain()

    asyncio.run(run())
    assert len(commits) == 1
    assert ledger.summary()[UNKNOWN] == 1
    assert responses[0][1]["error"] == "commit_outcome_unknown"
    assert responses[1][1]["error"] == "commit_outcome_unknown"


def test_changed_order_after_commit_is_reported_not_confirmed(catalog, ledger):
    """The customer adds a shake to an order that is already in the kitchen. "ok" would mean a lost shake."""
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append([line.sku for line in order.lines])
        return "POS-7"

    async def send_resp(cid, name, content):
        responses.append(json.loads(content))

    first = {"order_intent_id": "car-1", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}
    more = {**first, "items": [{"sku": "burger", "qty": 1}, {"sku": "shake", "qty": 1}]}

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        for cid, args in (("c1", first), ("c2", more), ("c3", first)):
            await d.handle_event(make_call_req(cid, args))
            await d.drain()

    asyncio.run(run())
    assert commits == [["burger"]]
    assert responses[1]["ok"] is False and responses[1]["error"] == "order_changed_after_commit"
    assert responses[1]["pos_order_id"] == "POS-7" and "total_cents" not in responses[1]
    assert responses[2]["ok"] is True and responses[2]["replayed"] is True  # the same order is still a plain replay


def test_own_order_id_wins_over_the_id_written_by_the_model(catalog, ledger):
    commits = []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        pass

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0, order_id=lambda: "lane-3")
        for cid, model_id in (("c1", "car-1"), ("c2", "order-one")):
            await d.handle_event(make_call_req(cid, {"order_intent_id": model_id, "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
            await d.drain()

    asyncio.run(run())
    assert commits == ["s1:lane-3"]


def test_default_settings_leave_time_for_a_cancel(catalog, ledger):
    commits = []

    async def commit_pos(order, key):
        commits.append(key)
        return "POS-1"

    async def send_resp(cid, name, content):
        pass

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp)
        await d.handle_event(make_call_req("c1", {"order_intent_id": "o1", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
        await asyncio.sleep(0.1)
        await d.handle_event(SimpleNamespace(type="FunctionCallCancelled", functions=[SimpleNamespace(id="c1", name="submit_order")]))
        await d.drain()

    asyncio.run(run())
    assert commits == []


@pytest.mark.parametrize("status_code", [409, 500])
def test_ambiguous_pos_status_marks_unknown_and_blocks_blind_duplicate_commit(catalog, ledger, status_code):
    commits, responses = [], []

    async def commit_pos(order, key):
        commits.append(key)
        raise FakePOSError(status_code, "ambiguous")

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    args = {"order_intent_id": "car-500", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("call_1", args))
        await d.drain()
        await d.handle_event(make_call_req("call_2", args))
        await d.drain()

    asyncio.run(run())
    assert len(commits) == 1
    assert ledger.summary()[UNKNOWN] == 1
    assert responses[0][1]["error"] == "commit_outcome_unknown"
    assert responses[1][1]["error"] == "commit_outcome_unknown"


def test_deterministic_pos_4xx_marks_failed_and_allows_retry(catalog, ledger):
    commits, responses = [], []
    attempt = 0

    async def commit_pos(order, key):
        nonlocal attempt
        attempt += 1
        commits.append(key)
        if attempt == 1:
            raise FakePOSError(422, "kitchen closed")
        return "POS-OK"

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    args = {"order_intent_id": "car-9", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("call_1", args))
        await d.drain()
        assert ledger.summary()[FAILED] == 1
        await d.handle_event(make_call_req("call_2", args))
        await d.drain()

    asyncio.run(run())
    assert len(commits) == 2
    assert responses[0][1]["error"] == "pos_rejected"
    assert responses[1][1]["ok"] is True and responses[1][1]["pos_order_id"] == "POS-OK"


def test_empty_pos_order_id_marks_unknown(catalog, ledger):
    responses = []

    async def commit_pos(order, key):
        return ""

    async def send_resp(cid, name, content):
        responses.append(json.loads(content))

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("c1", {"order_intent_id": "o_empty", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
        await d.drain()

    asyncio.run(run())
    assert ledger.summary()[UNKNOWN] == 1
    assert responses[0]["error"] == "commit_outcome_unknown"


def test_cancelled_after_commit_suppresses_stale_response_but_preserves_ledger(catalog, ledger):
    responses = []

    async def run():
        gate_started = asyncio.Event()
        release_commit = asyncio.Event()

        async def commit_pos(order, key):
            gate_started.set()
            await release_commit.wait()
            return "POS-COMMITTED"

        async def send_resp(cid, name, content):
            responses.append((cid, json.loads(content)))

        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        await d.handle_event(make_call_req("c_late", {"order_intent_id": "o_late", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}))
        await gate_started.wait()
        await d.handle_event(SimpleNamespace(type="FunctionCallCancelled", functions=[SimpleNamespace(id="c_late", name="submit_order")]))
        release_commit.set()
        await d.drain()

    asyncio.run(run())
    assert ledger.summary()[COMMITTED] == 1
    assert responses == []


def test_parallel_duplicate_tool_calls_commit_once(catalog, ledger):
    commits, responses = [], []

    async def commit_pos(order, key):
        await asyncio.sleep(0.03)
        commits.append(key)
        return "POS-ONCE"

    async def send_resp(cid, name, content):
        responses.append((cid, json.loads(content)))

    args = {"order_intent_id": "car-par", "location_id": "sf-01", "items": [{"sku": "burger", "qty": 1}]}

    async def run():
        d = VoiceOrderDispatcher(session_id="s1", catalog=catalog, ledger=ledger, commit_pos=commit_pos, send_response=send_resp, pre_commit_delay_sec=0.0)
        for i in range(6):
            await d.handle_event(make_call_req(f"call_{i}", args))
        await d.drain()

    asyncio.run(run())
    assert commits == ["s1:car-par"]
    assert sum(1 for _, r in responses if r.get("ok")) == 1


def test_status_cli_exit_codes(catalog, ledger, tmp_path):
    def cli(path):
        r = subprocess.run([sys.executable, og.__file__, "status", str(path)], capture_output=True, text=True)
        return r.returncode, r.stdout.strip()

    assert cli(tmp_path / "missing.db")[0] == 2
    assert cli(ledger.db_path) == (0, "committed 0, unknown 0, pending 0, failed 0")

    ledger.claim("s1", "o1", "h1", 850, "c1")
    assert cli(ledger.db_path) == (1, "committed 0, unknown 0, pending 1, failed 0")
    ledger.mark_committed("s1:o1", "c1", "POS-1")
    assert cli(ledger.db_path) == (0, "committed 1, unknown 0, pending 0, failed 0")

    ledger.claim("s1", "o2", "h2", 850, "c2")
    ledger.mark_unknown("s1:o2", "c2", "timeout")
    assert cli(ledger.db_path) == (1, "committed 1, unknown 1, pending 0, failed 0")
