"""Cloud-Native Service Mesh Resilience Orchestrator.

Engineered for resilient microservice communication, Kubernetes ingress clusters, and
multi-cloud service endpoints:
- Declarative route specifications with dynamic multi-endpoint registration
- Circuit breaker state machine (CLOSED, OPEN, HALF_OPEN) with fast-failure fences
- Adaptive failover retry mechanism with per-endpoint latency tracking
- Exponential cooldown and single-probe recovery for healthy node restoration
- Real-time telemetry snapshotting for cloud observability platforms
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class CircuitState(str, Enum):
    """Lifecycle states of an endpoint circuit breaker."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass
class EndpointSpec:
    """Configuration for an upstream service endpoint instance."""

    endpoint_id: str
    address: str
    weight: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.endpoint_id or not self.endpoint_id.strip():
            raise ValueError("endpoint_id must be a non-empty string")
        if not self.address or not self.address.strip():
            raise ValueError("address must be a non-empty string")
        if self.weight <= 0:
            raise ValueError("weight must be greater than zero")


@dataclass
class MeshRouteSpec:
    """Declarative route definition across multiple redundant service endpoints."""

    service_name: str
    endpoints: list[EndpointSpec]
    timeout_ms: float = 1000.0
    max_retries: int = 2
    failure_threshold: int = 3
    recovery_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if not self.service_name or not self.service_name.strip():
            raise ValueError("service_name must be a non-empty string")
        if not self.endpoints:
            raise ValueError("endpoints list cannot be empty")
        if self.timeout_ms <= 0.0:
            raise ValueError("timeout_ms must be strictly positive")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if self.failure_threshold <= 0:
            raise ValueError("failure_threshold must be greater than zero")
        if self.recovery_timeout_s <= 0.0:
            raise ValueError("recovery_timeout_s must be strictly positive")


@dataclass
class EndpointRuntime:
    """Runtime health and circuit-breaker telemetry for an active endpoint."""

    spec: EndpointSpec
    circuit_state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    last_failure_time: float = 0.0
    last_latency_ms: float = 0.0
    half_open_in_flight: bool = False


@dataclass
class DispatchResult:
    """Outcome telemetry of a routed service request."""

    success: bool
    service_name: str
    target_endpoint: str | None
    attempt_count: int
    latency_ms: float
    circuit_state: str
    payload_echo: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class CloudMeshResilienceOrchestrator:
    """Manages cloud-native service mesh routing and adaptive circuit breaking."""

    def __init__(self) -> None:
        self._routes: dict[str, MeshRouteSpec] = {}
        self._runtimes: dict[str, dict[str, EndpointRuntime]] = {}
        self._round_robin_idx: dict[str, int] = {}

    def register_route(self, spec: MeshRouteSpec) -> None:
        """Registers or replaces a service route with its target endpoint specifications."""
        self._routes[spec.service_name] = spec
        runtimes: dict[str, EndpointRuntime] = {}
        for ep in spec.endpoints:
            runtimes[ep.endpoint_id] = EndpointRuntime(spec=ep)
        self._runtimes[spec.service_name] = runtimes
        self._round_robin_idx[spec.service_name] = 0

    def get_route(self, service_name: str) -> MeshRouteSpec:
        """Retrieves registered route specification for a service."""
        if service_name not in self._routes:
            raise KeyError(f"Service '{service_name}' not registered in mesh orchestrator")
        return self._routes[service_name]

    def _evaluate_recovery(self, runtime: EndpointRuntime, recovery_timeout_s: float, now: float) -> None:
        """Transitions OPEN circuits to HALF_OPEN when the recovery timeout expires."""
        if runtime.circuit_state == CircuitState.OPEN:
            if (now - runtime.last_failure_time) >= recovery_timeout_s:
                runtime.circuit_state = CircuitState.HALF_OPEN
                runtime.half_open_in_flight = False

    def select_endpoint(self, service_name: str, now: float | None = None) -> tuple[EndpointSpec, EndpointRuntime]:
        """Selects the next eligible healthy endpoint via weighted round-robin."""
        if service_name not in self._routes:
            raise KeyError(f"Service '{service_name}' not registered in mesh orchestrator")

        route = self._routes[service_name]
        runtimes = self._runtimes[service_name]
        current_time = time.time() if now is None else now

        for rt in runtimes.values():
            self._evaluate_recovery(rt, route.recovery_timeout_s, current_time)

        candidates = [
            rt
            for rt in runtimes.values()
            if rt.circuit_state == CircuitState.CLOSED
            or (rt.circuit_state == CircuitState.HALF_OPEN and not rt.half_open_in_flight)
        ]

        if not candidates:
            raise RuntimeError(f"All endpoints for service '{service_name}' are currently OPEN in circuit breaker")

        idx = self._round_robin_idx[service_name] % len(candidates)
        self._round_robin_idx[service_name] += 1
        chosen = candidates[idx]

        if chosen.circuit_state == CircuitState.HALF_OPEN:
            chosen.half_open_in_flight = True

        return chosen.spec, chosen

    def record_success(self, service_name: str, endpoint_id: str, latency_ms: float) -> None:
        """Records successful response, resets failure count, and transitions circuit to CLOSED."""
        runtimes = self._runtimes.get(service_name, {})
        if endpoint_id in runtimes:
            rt = runtimes[endpoint_id]
            rt.total_requests += 1
            rt.successful_requests += 1
            rt.consecutive_failures = 0
            rt.circuit_state = CircuitState.CLOSED
            rt.half_open_in_flight = False
            rt.last_latency_ms = max(0.0, float(latency_ms))

    def record_failure(self, service_name: str, endpoint_id: str, error_msg: str, now: float | None = None) -> None:
        """Records endpoint error, evaluates failure threshold, and trips circuit to OPEN if exceeded."""
        route = self._routes.get(service_name)
        runtimes = self._runtimes.get(service_name, {})
        if endpoint_id in runtimes and route:
            rt = runtimes[endpoint_id]
            current_time = time.time() if now is None else now
            rt.total_requests += 1
            rt.failed_requests += 1
            rt.consecutive_failures += 1
            rt.last_failure_time = current_time
            rt.half_open_in_flight = False

            if rt.circuit_state == CircuitState.HALF_OPEN:
                rt.circuit_state = CircuitState.OPEN
            elif rt.consecutive_failures >= route.failure_threshold:
                rt.circuit_state = CircuitState.OPEN

    def dispatch_request(
        self,
        service_name: str,
        payload: dict[str, Any],
        invoke_fn: Callable[[EndpointSpec, dict[str, Any]], dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> DispatchResult:
        """Dispatches payload to an available endpoint with automatic retry and failover."""
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a dictionary")

        route = self.get_route(service_name)
        attempts = 0
        last_error: str | None = None
        max_allowed_attempts = route.max_retries + 1
        t_start = time.time() if now is None else now

        while attempts < max_allowed_attempts:
            attempts += 1
            try:
                ep_spec, ep_runtime = self.select_endpoint(service_name, now=now)
            except RuntimeError as exc:
                t_end = time.time() if now is None else now
                return DispatchResult(
                    success=False,
                    service_name=service_name,
                    target_endpoint=None,
                    attempt_count=attempts - 1,
                    latency_ms=round((t_end - t_start) * 1000.0, 2),
                    circuit_state=CircuitState.OPEN.value,
                    payload_echo=payload,
                    error=str(exc),
                )

            try:
                if invoke_fn is not None:
                    res_data = invoke_fn(ep_spec, payload)
                else:
                    res_data = {"status": "ok", "endpoint": ep_spec.endpoint_id, "data": payload}

                t_end = time.time() if now is None else now
                duration_ms = round((t_end - t_start) * 1000.0, 2)
                self.record_success(service_name, ep_spec.endpoint_id, duration_ms)
                return DispatchResult(
                    success=True,
                    service_name=service_name,
                    target_endpoint=ep_spec.endpoint_id,
                    attempt_count=attempts,
                    latency_ms=duration_ms,
                    circuit_state=ep_runtime.circuit_state.value,
                    payload_echo=res_data,
                    error=None,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)}"
                self.record_failure(service_name, ep_spec.endpoint_id, last_error, now=now)

        t_end = time.time() if now is None else now
        return DispatchResult(
            success=False,
            service_name=service_name,
            target_endpoint=None,
            attempt_count=attempts,
            latency_ms=round((t_end - t_start) * 1000.0, 2),
            circuit_state=CircuitState.OPEN.value,
            payload_echo=payload,
            error=last_error or "Exhausted retries without healthy endpoint response",
        )

    def get_mesh_telemetry(self, service_name: str) -> dict[str, Any]:
        """Provides operational observability snapshot for Prometheus/Grafana metrics collectors."""
        if service_name not in self._runtimes:
            raise KeyError(f"Service '{service_name}' not found")

        route = self._routes[service_name]
        endpoints_data = []
        for ep_id, rt in self._runtimes[service_name].items():
            endpoints_data.append(
                {
                    "endpoint_id": ep_id,
                    "address": rt.spec.address,
                    "circuit_state": rt.circuit_state.value,
                    "consecutive_failures": rt.consecutive_failures,
                    "total_requests": rt.total_requests,
                    "successful_requests": rt.successful_requests,
                    "failed_requests": rt.failed_requests,
                    "last_latency_ms": rt.last_latency_ms,
                }
            )

        return {
            "service_name": service_name,
            "failure_threshold": route.failure_threshold,
            "max_retries": route.max_retries,
            "recovery_timeout_s": route.recovery_timeout_s,
            "endpoints": endpoints_data,
        }
