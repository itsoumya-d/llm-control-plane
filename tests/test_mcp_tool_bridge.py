"""Tests for llm_control_plane.mcp_tool_bridge."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from llm_control_plane.mcp_tool_bridge import McpBridgeError, McpToolBridge, McpToolSpec, evaluate_bridge


def _make_bridge() -> McpToolBridge:
    bridge = McpToolBridge(server_name="internal-tools-bridge", server_version="1.0.0")
    bridge.register(
        McpToolSpec(
            name="lookup_part",
            description="Look up an internal engineering part record.",
            required_params={"part_id": "str"},
            optional_params={"include_notes": "bool"},
            allowed_scopes=("parts:read",),
            timeout_seconds=0.2,
            max_result_bytes=512,
        ),
        lambda args: {
            "part_id": args["part_id"],
            "status": "approved",
            "api_key": "sk-secret-value",
            "include_notes": args.get("include_notes", False),
        },
    )
    bridge.register(
        McpToolSpec("admin_reset", "Restricted reset action.", {"target": "str"}, {}, ("admin:write",)),
        lambda args: {"reset": args["target"]},
    )
    return bridge


def _call(bridge: McpToolBridge, name: str, args: Any, scopes: tuple[str, ...] = ("parts:read",)) -> dict[str, Any]:
    return bridge.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}},
        caller_scopes=scopes,
    )


def test_normal_initialize_list_and_call_redacts_secrets() -> None:
    bridge = _make_bridge()
    init_resp = bridge.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"
    assert init_resp["result"]["serverInfo"]["name"] == "internal-tools-bridge"

    list_resp = bridge.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        caller_scopes=("parts:read",),
    )
    assert [t["name"] for t in list_resp["result"]["tools"]] == ["lookup_part"]

    call_resp = _call(bridge, "lookup_part", {"part_id": "P-104", "include_notes": True})
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload == {"api_key": "[REDACTED]", "include_notes": True, "part_id": "P-104", "status": "approved"}


def test_empty_input_returns_parse_or_invalid_request_error() -> None:
    bridge = _make_bridge()
    assert bridge.handle_request("")["error"]["code"] == -32700
    assert bridge.handle_request({})["error"]["code"] == -32600
    assert _call(bridge, "lookup_part", {})["error"]["code"] == -32602


def test_malformed_input_and_registration_errors() -> None:
    bridge = _make_bridge()
    assert bridge.handle_request("{not-json")["error"]["code"] == -32700
    assert bridge.handle_request(123)["error"]["code"] == -32600  # type: ignore[arg-type]
    assert _call(bridge, "lookup_part", {"part_id": 123})["error"]["code"] == -32602
    assert _call(bridge, "lookup_part", {"part_id": "P-1", "extra": "nope"})["error"]["code"] == -32602
    assert bridge.handle_request({"jsonrpc": "2.0", "id": 6, "method": "tools/delete"})["error"]["code"] == -32601

    with pytest.raises(McpBridgeError, match="already registered"):
        bridge.register(McpToolSpec("lookup_part", "dup", allowed_scopes=("parts:read",)), lambda _: {})
    with pytest.raises(McpBridgeError, match="timeout_seconds"):
        bridge.register(McpToolSpec("bad_t", "bad", timeout_seconds=0.0), lambda _: {})
    with pytest.raises(McpBridgeError, match="Unsupported parameter type"):
        bridge.register(McpToolSpec("bad_p", "bad", required_params={"x": "bytes"}), lambda _: {})


def test_boundary_payload_size_and_scope_authorization() -> None:
    bridge = _make_bridge()
    assert _call(bridge, "admin_reset", {"target": "db"})["error"]["code"] == -32001
    assert _call(bridge, "does_not_exist", {})["error"]["code"] == -32601
    assert _call(bridge, "lookup_part", {"part_id": "X" * 600})["error"]["code"] == -32003


def test_dependency_failure_and_timeout_produce_clear_errors() -> None:
    bridge = McpToolBridge()
    bridge.register(
        McpToolSpec("flaky", "Raises error.", allowed_scopes=("ops:read",)),
        lambda _: (_ for _ in ()).throw(RuntimeError("upstream unavailable")),
    )
    bridge.register(
        McpToolSpec("slow", "Times out.", allowed_scopes=("ops:read",), timeout_seconds=0.05),
        lambda _: (time.sleep(0.25), {"ok": True})[1],
    )
    err_resp = _call(bridge, "flaky", {}, scopes=("ops:read",))
    assert err_resp["error"]["code"] == -32002
    assert "upstream unavailable" in err_resp["error"]["message"]

    timeout_resp = _call(bridge, "slow", {}, scopes=("ops:read",))
    assert timeout_resp["error"]["code"] == -32002
    assert "timed out" in timeout_resp["error"]["message"].lower()


def test_property_all_responses_are_valid_jsonrpc_and_eval_improves_score() -> None:
    bridge = _make_bridge()
    samples: list[Any] = [
        "",
        "{bad",
        {"jsonrpc": "2.0", "id": "a", "method": "initialize"},
        {"jsonrpc": "2.0", "id": "b", "method": "tools/list"},
        {"jsonrpc": "2.0", "id": "c", "method": "tools/call", "params": {"name": "lookup_part", "arguments": {"part_id": "P-9"}}},  # noqa: E501
    ]
    for sample in samples:
        resp = bridge.handle_request(sample, caller_scopes=("parts:read",))
        assert resp.get("jsonrpc") == "2.0"
        assert ("result" in resp) ^ ("error" in resp)

    report = evaluate_bridge()
    assert report == {"total": 12, "naive_score": 2, "bridge_score": 12}
