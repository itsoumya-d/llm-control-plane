import pytest

from llm_control_plane.kubernetes_agent_fleet_controller import (
    KubernetesAgentFleetController,
    KubernetesAgentSpec,
    SpecValidationError,
    UnsupportedCloudError,
)


def test_normal_case_valid_deployment_planning():
    """1. Normal case: verifies valid agent spec creates hardened Kubernetes deployment manifest."""
    controller = KubernetesAgentFleetController()
    spec = {
        "name": "eval-worker",
        "image": "ghcr.io/internal/agent-worker:v1.2.0",
        "namespace": "prod-agents",
        "replicas": 3,
        "cloud_provider": "aws",
        "cpu_request": "1000m",
        "cpu_limit": "2000m",
        "memory_request": "2Gi",
        "memory_limit": "4Gi",
        "gpu_limit": 1,
        "environment": {"LOG_LEVEL": "INFO", "WORKER_POOL": "evals"},
        "labels": {"team": "ai-infra"},
    }

    res = controller.validate_spec(spec)
    assert res.is_valid is True
    assert isinstance(res.spec, KubernetesAgentSpec)
    assert len(res.errors) == 0
    assert len(res.security_violations) == 0
    assert res.cloud_topology["cluster_type"] == "EKS"

    manifest = controller.plan_deployment(spec)
    assert manifest["apiVersion"] == "apps/v1"
    assert manifest["kind"] == "Deployment"
    assert manifest["metadata"]["name"] == "eval-worker"
    assert manifest["metadata"]["namespace"] == "prod-agents"
    assert manifest["spec"]["replicas"] == 3

    pod_spec = manifest["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] == 10001
    assert pod_spec["nodeSelector"]["eks.amazonaws.com/nodegroup"] == "agent-workers"

    container = pod_spec["containers"][0]
    assert container["image"] == "ghcr.io/internal/agent-worker:v1.2.0"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]


def test_empty_input_rejected():
    """2. Empty input: empty specification dictionary returns validation errors and raises error on plan."""
    controller = KubernetesAgentFleetController()
    res = controller.validate_spec({})
    assert res.is_valid is False
    assert any("empty" in e.lower() for e in res.errors)

    with pytest.raises(SpecValidationError) as exc:
        controller.plan_deployment({})
    assert "Cannot plan deployment" in str(exc.value)


def test_malformed_input_rejected():
    """3. Malformed input: invalid memory, CPU, or name characters are flagged."""
    controller = KubernetesAgentFleetController()
    malformed_spec = {
        "name": "Invalid_Agent_Name",  # uppercase not allowed in DNS label
        "image": "agent:latest",
        "cpu_request": "invalid-cpu",
        "memory_limit": "9999invalid",
    }
    res = controller.validate_spec(malformed_spec)
    assert res.is_valid is False
    err_str = " ".join(res.errors)
    assert "DNS label" in err_str
    assert "Invalid CPU request" in err_str
    assert "Invalid memory limit" in err_str


def test_boundary_replica_and_gpu_limits():
    """4. Boundary value: tests min and max boundaries for replicas and GPU allocations."""
    controller = KubernetesAgentFleetController(max_replicas=100, max_gpus=16)

    # Valid lower boundary
    spec_min = {
        "name": "min-agent",
        "image": "agent:v1",
        "replicas": 1,
        "gpu_limit": 0,
    }
    assert controller.validate_spec(spec_min).is_valid is True

    # Valid upper boundary
    spec_max = {
        "name": "max-agent",
        "image": "agent:v1",
        "replicas": 100,
        "gpu_limit": 16,
    }
    assert controller.validate_spec(spec_max).is_valid is True

    # Invalid upper boundary (replicas > 100)
    spec_over_replicas = {
        "name": "over-agent",
        "image": "agent:v1",
        "replicas": 101,
    }
    res_rep = controller.validate_spec(spec_over_replicas)
    assert res_rep.is_valid is False
    assert any("replicas must be an integer between 1 and 100" in e.lower() for e in res_rep.errors)

    # Invalid upper boundary (gpus > 16)
    spec_over_gpus = {
        "name": "over-gpu",
        "image": "agent:v1",
        "gpu_limit": 17,
    }
    res_gpu = controller.validate_spec(spec_over_gpus)
    assert res_gpu.is_valid is False
    assert any("gpu limit must be an integer between 0 and 16" in e.lower() for e in res_gpu.errors)


def test_dependency_failure_unsupported_cloud():
    """5. Dependency failure: requesting an unsupported cloud provider fails with UnsupportedCloudError."""
    controller = KubernetesAgentFleetController()
    spec = {
        "name": "test-agent",
        "image": "agent:v1",
        "cloud_provider": "unsupported_cloud_xyz",
    }
    with pytest.raises(UnsupportedCloudError) as exc:
        controller.plan_deployment(spec)
    assert "is not supported" in str(exc.value)
    assert "aws" in str(exc.value)


def test_invariant_security_context_non_root():
    """6. Property invariant: running as root or enabling privilege escalation is strictly forbidden."""
    controller = KubernetesAgentFleetController()

    # Invariant: run_as_user cannot be 0
    spec_root = {
        "name": "root-agent",
        "image": "agent:v1",
        "run_as_user": 0,
    }
    res_root = controller.validate_spec(spec_root)
    assert res_root.is_valid is False
    assert any("not run as root" in v.lower() for v in res_root.security_violations)

    # Invariant: allow_privilege_escalation cannot be True
    spec_priv = {
        "name": "priv-agent",
        "image": "agent:v1",
        "allow_privilege_escalation": True,
    }
    res_priv = controller.validate_spec(spec_priv)
    assert res_priv.is_valid is False
    assert any("privilege escalation is strictly forbidden" in v.lower() for v in res_priv.security_violations)

    # Invariant: read_only_root_filesystem must be True
    spec_mut = {
        "name": "mutable-agent",
        "image": "agent:v1",
        "read_only_root_filesystem": False,
    }
    res_mut = controller.validate_spec(spec_mut)
    assert res_mut.is_valid is False
    assert any("root filesystem must be read-only" in v.lower() for v in res_mut.security_violations)
