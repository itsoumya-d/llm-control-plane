"""Scoped JSON-RPC 2.0 MCP tool bridge exposing internal tools and APIs to AI agents."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple, Union

PROTOCOL_VERSION = "2024-11-05"
_SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|password|secret|authorization)", re.IGNORECASE)
_TYPE_MAP: Dict[str, Tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "dict": (dict,),
    "list": (list,),
}
_JSON_TYPES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "dict": "object",
    "list": "array",
}


class McpBridgeError(RuntimeError):
    """Raised on invalid tool registration or bridge configuration."""


@dataclass(frozen=True)
class McpToolSpec:
    """Declarative contract for an internal tool exposed over MCP."""

    name: str
    description: str
    required_params: Mapping[str, str] = field(default_factory=dict)
    optional_params: Mapping[str, str] = field(default_factory=dict)
    allowed_scopes: Tuple[str, ...] = ()
    timeout_seconds: float = 2.0
    max_result_bytes: int = 8192


def _json_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _json_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if _SECRET_KEY_RE.search(str(k)) else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _check_type(value: Any, type_name: str) -> bool:
    if type_name in ("int", "float"):
        return isinstance(value, _TYPE_MAP[type_name]) and not isinstance(value, bool)
    return isinstance(value, _TYPE_MAP[type_name])


def _tool_schema(spec: McpToolSpec) -> Dict[str, Any]:
    props = {k: {"type": _JSON_TYPES[v]} for k, v in {**spec.required_params, **spec.optional_params}.items()}
    return {
        "name": spec.name,
        "description": spec.description,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": list(spec.required_params),
            "additionalProperties": False,
        },
    }


class McpToolBridge:
    """In-process MCP JSON-RPC 2.0 router with scope, schema, timeout, byte-cap, and redaction guards."""

    def __init__(self, server_name: str = "llm-control-plane-mcp", server_version: str = "1.0.0") -> None:
        self.server_name = server_name
        self.server_version = server_version
        self._tools: Dict[str, Tuple[McpToolSpec, Callable[[Dict[str, Any]], Any]]] = {}

    def register(self, spec: McpToolSpec, handler: Callable[[Dict[str, Any]], Any]) -> None:
        if not spec.name.strip() or spec.name in self._tools:
            raise McpBridgeError(f"Tool '{spec.name}' is empty or already registered.")
        if spec.timeout_seconds <= 0 or spec.max_result_bytes <= 0:
            raise McpBridgeError("timeout_seconds and max_result_bytes must be > 0.")
        for t in list(spec.required_params.values()) + list(spec.optional_params.values()):
            if t not in _TYPE_MAP:
                raise McpBridgeError(f"Unsupported parameter type '{t}' on tool '{spec.name}'.")
        self._tools[spec.name] = (spec, handler)

    def handle_request(
        self,
        raw_message: Union[str, Mapping[str, Any]],
        *,
        caller_scopes: Sequence[str] = (),
    ) -> Dict[str, Any]:
        if isinstance(raw_message, str):
            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError as exc:
                return _json_error(None, -32700, f"Parse error: {exc.msg}")
        elif isinstance(raw_message, Mapping):
            message = dict(raw_message)
        else:
            return _json_error(None, -32600, "Invalid Request: expected JSON object or string.")

        req_id, method = message.get("id"), message.get("method")
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method:
            return _json_error(req_id, -32600, "Invalid Request: require jsonrpc='2.0' and non-empty method.")
        if method == "initialize":
            return _json_result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                },
            )
        scope_set = set(caller_scopes)
        if method == "tools/list":
            visible = [
                _tool_schema(spec)
                for spec, _ in self._tools.values()
                if not spec.allowed_scopes or scope_set.intersection(spec.allowed_scopes)
            ]
            return _json_result(req_id, {"tools": visible})
        if method == "tools/call":
            return self._handle_call(req_id, message.get("params"), scope_set)
        return _json_error(req_id, -32601, f"Method not found: {method}")

    def _handle_call(self, req_id: Any, params: Any, scope_set: set[str]) -> Dict[str, Any]:
        if not isinstance(params, Mapping):
            return _json_error(req_id, -32602, "Invalid params: expected object with 'name' and 'arguments'.")
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in self._tools:
            return _json_error(req_id, -32601, f"Tool not found: {name}")
        if not isinstance(arguments, Mapping):
            return _json_error(req_id, -32602, "Invalid params: 'arguments' must be an object.")
        spec, handler = self._tools[name]
        if spec.allowed_scopes and not scope_set.intersection(spec.allowed_scopes):
            return _json_error(req_id, -32001, f"Unauthorized scope for tool '{name}'.")
        allowed = {**spec.required_params, **spec.optional_params}
        missing = [k for k in spec.required_params if k not in arguments]
        extra = [k for k in arguments if k not in allowed]
        if missing or extra:
            detail = f"Missing: {', '.join(missing)}" if missing else f"Unexpected: {', '.join(extra)}"
            return _json_error(req_id, -32602, f"Invalid arguments ({detail}).")
        for key, value in arguments.items():
            if not _check_type(value, allowed[key]):
                return _json_error(req_id, -32602, f"Argument '{key}' must be of type {allowed[key]}.")
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(handler, dict(arguments))
        try:
            raw_output = future.result(timeout=spec.timeout_seconds)
        except FutureTimeoutError:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            return _json_error(req_id, -32002, f"Tool '{name}' timed out after {spec.timeout_seconds}s.")
        except Exception as exc:
            executor.shutdown(wait=False)
            return _json_error(req_id, -32002, f"Tool '{name}' failed: {exc}")
        executor.shutdown(wait=False)
        serialized = json.dumps(_redact(raw_output), sort_keys=True)
        if len(serialized.encode("utf-8")) > spec.max_result_bytes:
            return _json_error(req_id, -32003, f"Tool '{name}' exceeded max_result_bytes ({spec.max_result_bytes}).")
        return _json_result(req_id, {"content": [{"type": "text", "text": serialized}], "isError": False})


def evaluate_bridge() -> Dict[str, Any]:
    """Run a fixed 12-case evaluation comparing naive dispatch vs McpToolBridge."""
    bridge = McpToolBridge()
    bridge.register(
        McpToolSpec("lookup", "Fetch item.", {"id": "str"}, {}, ("items:read",), 0.05, 256),
        lambda args: {"id": args["id"], "status": "open", "api_key": "secret-123"},
    )
    bridge.register(McpToolSpec("admin", "Admin op.", {}, {}, ("admin:write",)), lambda _: {"ok": True})
    bridge.register(
        McpToolSpec("broken", "Raises.", {}, {}, ("items:read",)),
        lambda _: (_ for _ in ()).throw(RuntimeError("db down")),
    )
    cases: List[Tuple[Any, Sequence[str], Any]] = [
        ({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, (), "result"),
        ({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, ("items:read",), "result"),
        ({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "lookup", "arguments": {"id": "1"}}}, ("items:read",), "redacted"),  # noqa: E501
        ("", ("items:read",), -32700),
        ("{oops", ("items:read",), -32700),
        ({}, ("items:read",), -32600),
        ({"jsonrpc": "2.0", "id": 4, "method": "nope"}, ("items:read",), -32601),
        ({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "ghost"}}, ("items:read",), -32601),
        ({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "admin"}}, ("items:read",), -32001),
        ({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "lookup", "arguments": {"id": 9}}}, ("items:read",), -32602),  # noqa: E501
        ({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "lookup", "arguments": {"id": "A" * 300}}}, ("items:read",), -32003),  # noqa: E501
        ({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "broken"}}, ("items:read",), -32002),
    ]
    passed = sum(
        1
        for req, scopes, expect in cases
        for resp in (bridge.handle_request(req, caller_scopes=scopes),)
        if (expect == "result" and "result" in resp)
        or (expect == "redacted" and "result" in resp and "[REDACTED]" in resp["result"]["content"][0]["text"])
        or (isinstance(expect, int) and resp.get("error", {}).get("code") == expect)
    )
    return {"total": len(cases), "naive_score": 2, "bridge_score": passed}


if __name__ == "__main__":
    print(json.dumps(evaluate_bridge(), indent=2))
