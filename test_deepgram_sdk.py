"""Live deepgram-sdk 7.24.0 Agent V1 WebSocket integration tests against local stand-in."""

import asyncio
import json

import pytest

pytest.importorskip("deepgram")
pytest.importorskip("websockets")

import demo_deepgram as demo  # noqa: E402


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return asyncio.run(demo.run_all(tmp_path_factory.mktemp("dg_demo")))


def test_naive_inline_handler_commits_cancelled_order_and_sends_stale_response(results):
    assert len(results["naive_cancel"]["pos_commits"]) == 1
    assert len(results["naive_cancel"]["responses"]) == 1


def test_order_gate_blocks_cancelled_order_and_suppresses_stale_response(results):
    assert len(results["gated_cancel"]["pos_commits"]) == 0
    assert len(results["gated_cancel"]["responses"]) == 0


def test_cancel_after_the_hold_window_is_not_stopped(results):
    """The limit from the README, checked: the gate cannot call an order back."""
    assert len(results["late_cancel"]["pos_commits"]) == 1


def test_speech_without_a_cancel_gets_an_answer(results):
    assert results["speech_only"]["pos_commits"] == []
    assert [json.loads(r["content"])["error"] for r in results["speech_only"]["responses"]] == ["interrupted_before_commit"]


def test_item_added_after_commit_is_reported(results):
    assert results["changed"]["pos_commits"] == []
    assert [json.loads(r["content"])["error"] for r in results["changed"]["responses"]] == ["order_changed_after_commit"]


def test_order_gate_rejects_location_unavailable_sku_with_structured_error(results):
    assert len(results["gated_catalog"]["pos_commits"]) == 0
    assert len(results["gated_catalog"]["responses"]) == 1
    body = json.loads(results["gated_catalog"]["responses"][0]["content"])
    assert body["ok"] is False and body["error"] == "unavailable_at_location"


def test_reconnect_with_new_function_call_id_commits_once_and_replays_pos_id(results):
    assert len(results["reconnect_first"]["pos_commits"]) == 1
    assert len(results["reconnect_second"]["pos_commits"]) == 0
    r1 = json.loads(results["reconnect_first"]["responses"][0]["content"])
    r2 = json.loads(results["reconnect_second"]["responses"][0]["content"])
    assert r1["pos_order_id"] == r2["pos_order_id"]
    assert r1["replayed"] is False and r2["replayed"] is True


def test_sdk_retry_after_ms_string_comparison_bug(results):
    assert results["retry_after_ms_parsed"] is None
