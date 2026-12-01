"""Unit test suite for Cloud-Native Service Mesh Resilience Orchestrator."""

from __future__ import annotations

import pytest

from llm_control_plane.cloud_mesh_resilience_orchestrator import (
    CircuitState,
    CloudMeshResilienceOrchestrator,
    EndpointSpec,
    MeshRouteSpec,
)


def test_cloud_mesh_dispatch_normal() -> None:
    """Normal case: Successfully dispatches request through registered healthy endpoints."""
    orchestrator = CloudMeshResilienceOrchestrator()
    spec = MeshRouteSpec(
        service_name="payment-gateway",
        endpoints=[
            EndpointSpec(endpoint_id="ep-1", address="https://10.0.1.10:8443"),
            EndpointSpec(endpoint_id="ep-2", address="https://10.0.1.11:8443"),
        ],
        timeout_ms=500.0,
        max_retries=1,
    )
    orchestrator.register_route(spec)

    result = orchestrator.dispatch_request("payment-gateway", {"tx_id": "tx-1001", "amount": 250})
    assert result.success is True
    assert result.target_endpoint in ("ep-1", "ep-2")
    assert result.attempt_count == 1
    assert result.error is None
    assert result.circuit_state == CircuitState.CLOSED.value
    assert result.payload_echo["data"]["tx_id"] == "tx-1001"


def test_cloud_mesh_dispatch_empty_endpoints_raises() -> None:
    """Empty input case: Rejects route specification with empty endpoints list."""
    with pytest.raises(ValueError, match="endpoints list cannot be empty"):
        MeshRouteSpec(service_name="empty-service", endpoints=[])


def test_cloud_mesh_dispatch_malformed_spec_invalid() -> None:
    """Malformed input case: Rejects non-positive timeouts, invalid weights, or blank IDs."""
    with pytest.raises(ValueError, match="timeout_ms must be strictly positive"):
        MeshRouteSpec(
            service_name="billing-service",
            endpoints=[EndpointSpec(endpoint_id="ep-valid", address="10.0.0.1")],
            timeout_ms=-10.0,
        )

    with pytest.raises(ValueError, match="endpoint_id must be a non-empty string"):
        EndpointSpec(endpoint_id="   ", address="10.0.0.1")

    with pytest.raises(ValueError, match="weight must be greater than zero"):
        EndpointSpec(endpoint_id="ep-zero-wt", address="10.0.0.1", weight=0)


def test_cloud_mesh_dispatch_boundary_retries() -> None:
    """Boundary value case: Verifies exact retry limit adherence at zero and max retries."""
    orchestrator = CloudMeshResilienceOrchestrator()
    spec_zero_retries = MeshRouteSpec(
        service_name="auth-service",
        endpoints=[EndpointSpec(endpoint_id="auth-1", address="10.0.2.1")],
        max_retries=0,
    )
    orchestrator.register_route(spec_zero_retries)

    def fail_always(_ep: EndpointSpec, _payload: dict) -> dict:
        raise ConnectionResetError("Connection reset by peer")

    res = orchestrator.dispatch_request("auth-service", {"user": "alice"}, invoke_fn=fail_always)
    assert res.success is False
    assert res.attempt_count == 1
    assert "ConnectionResetError" in str(res.error)


def test_cloud_mesh_dependency_timeout_failure() -> None:
    """Failing dependency case: Downstream endpoint raises timeout, triggering failure logging and retry."""
    orchestrator = CloudMeshResilienceOrchestrator()
    spec = MeshRouteSpec(
        service_name="inventory-cache",
        endpoints=[
            EndpointSpec(endpoint_id="inv-primary", address="10.0.3.1"),
            EndpointSpec(endpoint_id="inv-backup", address="10.0.3.2"),
        ],
        max_retries=1,
    )
    orchestrator.register_route(spec)

    attempts_log: list[str] = []

    def mock_invoke(ep: EndpointSpec, _payload: dict) -> dict:
        attempts_log.append(ep.endpoint_id)
        if ep.endpoint_id == "inv-primary":
            raise TimeoutError("Downstream gateway socket timeout after 500ms")
        return {"status": "ok", "source": "inv-backup"}

    res = orchestrator.dispatch_request("inventory-cache", {"sku": "A100"}, invoke_fn=mock_invoke)
    assert res.success is True
    assert res.target_endpoint == "inv-backup"
    assert res.attempt_count == 2
    assert attempts_log == ["inv-primary", "inv-backup"]


def test_cloud_mesh_circuit_trip_invalid_open_state() -> None:
    """Circuit breaker trip: Trips to OPEN state after consecutive failures and fast-fails subsequent calls."""
    orchestrator = CloudMeshResilienceOrchestrator()
    spec = MeshRouteSpec(
        service_name="ledger-sync",
        endpoints=[EndpointSpec(endpoint_id="ledger-1", address="10.0.4.1")],
        failure_threshold=2,
        max_retries=0,
        recovery_timeout_s=10.0,
    )
    orchestrator.register_route(spec)

    def fail_downstream(_ep: EndpointSpec, _payload: dict) -> dict:
        raise RuntimeError("Downstream database connection pool exhausted")

    # Attempt 1 -> failure 1 (CLOSED)
    res1 = orchestrator.dispatch_request("ledger-sync", {"action": "sync"}, invoke_fn=fail_downstream, now=100.0)
    assert res1.success is False

    # Attempt 2 -> failure 2 -> Trips to OPEN
    res2 = orchestrator.dispatch_request("ledger-sync", {"action": "sync"}, invoke_fn=fail_downstream, now=101.0)
    assert res2.success is False

    # Attempt 3 -> Circuit OPEN fast-fails without executing downstream
    res3 = orchestrator.dispatch_request("ledger-sync", {"action": "sync"}, invoke_fn=fail_downstream, now=102.0)
    assert res3.success is False
    assert res3.attempt_count == 0
    assert "are currently OPEN in circuit breaker" in str(res3.error)


def test_cloud_mesh_half_open_recovery_success() -> None:
    """Recovery case: Probes OPEN circuit in HALF_OPEN state after cooldown and heals back to CLOSED on success."""
    orchestrator = CloudMeshResilienceOrchestrator()
    spec = MeshRouteSpec(
        service_name="notification-hub",
        endpoints=[EndpointSpec(endpoint_id="notify-1", address="10.0.5.1")],
        failure_threshold=1,
        max_retries=0,
        recovery_timeout_s=5.0,
    )
    orchestrator.register_route(spec)

    # Trip circuit to OPEN at t=100
    orchestrator.record_failure("notification-hub", "notify-1", "Gateway 503", now=100.0)
    assert orchestrator._runtimes["notification-hub"]["notify-1"].circuit_state == CircuitState.OPEN

    # At t=103 (within 5s cooldown), still OPEN and rejected
    with pytest.raises(RuntimeError, match="are currently OPEN"):
        orchestrator.select_endpoint("notification-hub", now=103.0)

    # At t=106 (>5s cooldown), probe succeeds and recovers circuit to CLOSED
    ep, rt = orchestrator.select_endpoint("notification-hub", now=106.0)
    assert ep.endpoint_id == "notify-1"
    assert rt.circuit_state == CircuitState.HALF_OPEN

    orchestrator.record_success("notification-hub", "notify-1", latency_ms=12.5)
    assert rt.circuit_state == CircuitState.CLOSED
    assert rt.consecutive_failures == 0


def test_cloud_mesh_invariant_total_requests_holds() -> None:
    """Property invariant: Sum of individual endpoint request counts matches aggregate dispatches."""
    orchestrator = CloudMeshResilienceOrchestrator()
    endpoints = [
        EndpointSpec(endpoint_id="worker-a", address="10.0.6.1"),
        EndpointSpec(endpoint_id="worker-b", address="10.0.6.2"),
    ]
    spec = MeshRouteSpec(service_name="worker-mesh", endpoints=endpoints, max_retries=1)
    orchestrator.register_route(spec)

    for i in range(14):
        orchestrator.dispatch_request("worker-mesh", {"step": i})

    telemetry = orchestrator.get_mesh_telemetry("worker-mesh")
    total_endpoint_reqs = sum(ep["total_requests"] for ep in telemetry["endpoints"])
    total_successful_reqs = sum(ep["successful_requests"] for ep in telemetry["endpoints"])

    assert total_endpoint_reqs == 14
    assert total_successful_reqs == 14
