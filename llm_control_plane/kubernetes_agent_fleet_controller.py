"""Kubernetes-native GenAI & Agent Fleet Controller for Multi-Cloud Deployments."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


class UnsupportedCloudError(ValueError):
    """Raised when an unsupported cloud provider is requested."""


class SpecValidationError(ValueError):
    """Raised when an agent pod deployment specification is malformed or invalid."""


@dataclass
class KubernetesAgentSpec:
    name: str
    image: str
    namespace: str = "ai-agents"
    replicas: int = 1
    cloud_provider: str = "aws"
    cpu_request: str = "1000m"
    cpu_limit: str = "2000m"
    memory_request: str = "2Gi"
    memory_limit: str = "4Gi"
    gpu_limit: int = 0
    run_as_user: int = 10001
    allow_privilege_escalation: bool = False
    read_only_root_filesystem: bool = True
    environment: Dict[str, str] = field(default_factory=dict)
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class DeploymentValidationResult:
    is_valid: bool
    spec: Optional[KubernetesAgentSpec] = None
    cloud_topology: Dict[str, Any] = field(default_factory=dict)
    security_violations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class KubernetesAgentFleetController:
    """Manages validation, security hardening, and multi-cloud topology planning for AI agent pods."""

    SUPPORTED_CLOUDS: Set[str] = {"aws", "gcp", "azure"}
    CPU_REGEX = re.compile(r"^(\d+m|\d+(\.\d+)?)$")
    MEM_REGEX = re.compile(r"^\d+(Mi|Gi|Ti|M|G|T)$")

    def __init__(
        self,
        default_namespace: str = "ai-agents",
        allowed_clouds: Optional[Set[str]] = None,
        max_replicas: int = 100,
        max_gpus: int = 16,
    ):
        self.default_namespace = default_namespace
        self.allowed_clouds = set(allowed_clouds) if allowed_clouds else set(self.SUPPORTED_CLOUDS)
        self.max_replicas = max_replicas
        self.max_gpus = max_gpus

    def validate_spec(self, raw_spec: Any) -> DeploymentValidationResult:
        """Validates a deployment specification against schema, bounds, and security invariants."""
        if not isinstance(raw_spec, (dict, KubernetesAgentSpec)):
            return DeploymentValidationResult(
                is_valid=False,
                errors=["Specification must be a non-empty dictionary or KubernetesAgentSpec instance."],
            )

        if isinstance(raw_spec, dict):
            if not raw_spec:
                return DeploymentValidationResult(
                    is_valid=False,
                    errors=["Specification dictionary cannot be empty."],
                )
            name = str(raw_spec.get("name", "")).strip()
            image = str(raw_spec.get("image", "")).strip()
            namespace = str(raw_spec.get("namespace", self.default_namespace)).strip()
            replicas = raw_spec.get("replicas", 1)
            cloud = str(raw_spec.get("cloud_provider", "aws")).lower().strip()
            cpu_req = str(raw_spec.get("cpu_request", "1000m")).strip()
            cpu_lim = str(raw_spec.get("cpu_limit", "2000m")).strip()
            mem_req = str(raw_spec.get("memory_request", "2Gi")).strip()
            mem_lim = str(raw_spec.get("memory_limit", "4Gi")).strip()
            gpu_limit = raw_spec.get("gpu_limit", 0)
            run_as_user = raw_spec.get("run_as_user", 10001)
            allow_priv_esc = bool(raw_spec.get("allow_privilege_escalation", False))
            read_only_root = bool(raw_spec.get("read_only_root_filesystem", True))
            env = raw_spec.get("environment", {})
            labels = raw_spec.get("labels", {})
        else:
            name = raw_spec.name.strip()
            image = raw_spec.image.strip()
            namespace = raw_spec.namespace.strip()
            replicas = raw_spec.replicas
            cloud = raw_spec.cloud_provider.lower().strip()
            cpu_req = raw_spec.cpu_request.strip()
            cpu_lim = raw_spec.cpu_limit.strip()
            mem_req = raw_spec.memory_request.strip()
            mem_lim = raw_spec.memory_limit.strip()
            gpu_limit = raw_spec.gpu_limit
            run_as_user = raw_spec.run_as_user
            allow_priv_esc = raw_spec.allow_privilege_escalation
            read_only_root = raw_spec.read_only_root_filesystem
            env = raw_spec.environment
            labels = raw_spec.labels

        errors: List[str] = []
        security_violations: List[str] = []

        if not name:
            errors.append("Agent name is required and cannot be blank.")
        elif not re.match(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$", name):
            errors.append(f"Agent name '{name}' is invalid; must follow RFC 1123 DNS label format.")

        if not image:
            errors.append("Container image is required and cannot be blank.")

        if cloud not in self.allowed_clouds:
            errors.append(
                f"Unsupported cloud provider: '{cloud}'. Allowed providers: {sorted(list(self.allowed_clouds))}"
            )

        if not isinstance(replicas, int) or replicas < 1 or replicas > self.max_replicas:
            errors.append(f"Replicas must be an integer between 1 and {self.max_replicas} (got {replicas}).")

        if not isinstance(gpu_limit, int) or gpu_limit < 0 or gpu_limit > self.max_gpus:
            errors.append(f"GPU limit must be an integer between 0 and {self.max_gpus} (got {gpu_limit}).")

        if not self.CPU_REGEX.match(cpu_req):
            errors.append(f"Invalid CPU request format: '{cpu_req}'. Expected e.g. '500m' or '2'.")
        if not self.CPU_REGEX.match(cpu_lim):
            errors.append(f"Invalid CPU limit format: '{cpu_lim}'. Expected e.g. '1000m' or '4'.")

        if not self.MEM_REGEX.match(mem_req):
            errors.append(f"Invalid memory request format: '{mem_req}'. Expected e.g. '512Mi' or '4Gi'.")
        if not self.MEM_REGEX.match(mem_lim):
            errors.append(f"Invalid memory limit format: '{mem_lim}'. Expected e.g. '1Gi' or '8Gi'.")

        # Security Invariants Enforcement
        if run_as_user == 0:
            security_violations.append("Containers must not run as root user (run_as_user cannot be 0).")
        if allow_priv_esc:
            security_violations.append("Privilege escalation is strictly forbidden (allow_privilege_escalation=True).")
        if not read_only_root:
            security_violations.append("Container root filesystem must be read-only for immutability.")

        is_valid = len(errors) == 0 and len(security_violations) == 0

        spec_obj = None
        topology: Dict[str, Any] = {}
        if is_valid:
            spec_obj = KubernetesAgentSpec(
                name=name,
                image=image,
                namespace=namespace,
                replicas=replicas,
                cloud_provider=cloud,
                cpu_request=cpu_req,
                cpu_limit=cpu_lim,
                memory_request=mem_req,
                memory_limit=mem_lim,
                gpu_limit=gpu_limit,
                run_as_user=run_as_user,
                allow_privilege_escalation=allow_priv_esc,
                read_only_root_filesystem=read_only_root,
                environment=env,
                labels=labels,
            )
            topology = self._resolve_cloud_topology(cloud, gpu_limit)

        return DeploymentValidationResult(
            is_valid=is_valid,
            spec=spec_obj,
            cloud_topology=topology,
            security_violations=security_violations,
            errors=errors,
        )

    def plan_deployment(self, raw_spec: Any) -> Dict[str, Any]:
        """Plans a complete, hardened Kubernetes Deployment manifest with cloud topology affinities."""
        if (
            isinstance(raw_spec, dict)
            and raw_spec.get("cloud_provider")
            and raw_spec.get("cloud_provider") not in self.allowed_clouds
        ):
            cloud = raw_spec.get("cloud_provider")
            allowed = sorted(list(self.allowed_clouds))
            raise UnsupportedCloudError(f"Cloud '{cloud}' is not supported. Choose from {allowed}.")

        res = self.validate_spec(raw_spec)
        if not res.is_valid or res.spec is None:
            all_errs = res.errors + res.security_violations
            raise SpecValidationError(f"Cannot plan deployment: {'; '.join(all_errs)}")

        spec = res.spec
        resources: Dict[str, Any] = {
            "requests": {
                "cpu": spec.cpu_request,
                "memory": spec.memory_request,
            },
            "limits": {
                "cpu": spec.cpu_limit,
                "memory": spec.memory_limit,
            },
        }

        if spec.gpu_limit > 0:
            gpu_res_key = res.cloud_topology.get("gpu_resource_key", "nvidia.com/gpu")
            resources["limits"][gpu_res_key] = str(spec.gpu_limit)
            resources["requests"][gpu_res_key] = str(spec.gpu_limit)

        env_list = [{"name": k, "value": str(v)} for k, v in sorted(spec.environment.items())]

        manifest = {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": spec.name,
                "namespace": spec.namespace,
                "labels": {
                    "app.kubernetes.io/name": spec.name,
                    "app.kubernetes.io/component": "agent-worker",
                    "topology.cloud.provider": spec.cloud_provider,
                    **spec.labels,
                },
            },
            "spec": {
                "replicas": spec.replicas,
                "selector": {
                    "matchLabels": {
                        "app.kubernetes.io/name": spec.name,
                    }
                },
                "template": {
                    "metadata": {
                        "labels": {
                            "app.kubernetes.io/name": spec.name,
                            "topology.cloud.provider": spec.cloud_provider,
                            **spec.labels,
                        }
                    },
                    "spec": {
                        "securityContext": {
                            "runAsNonRoot": True,
                            "runAsUser": spec.run_as_user,
                            "fsGroup": spec.run_as_user,
                        },
                        "nodeSelector": res.cloud_topology.get("node_selector", {}),
                        "tolerations": res.cloud_topology.get("tolerations", []),
                        "containers": [
                            {
                                "name": spec.name,
                                "image": spec.image,
                                "securityContext": {
                                    "allowPrivilegeEscalation": spec.allow_privilege_escalation,
                                    "readOnlyRootFilesystem": spec.read_only_root_filesystem,
                                    "capabilities": {
                                        "drop": ["ALL"],
                                    },
                                },
                                "resources": resources,
                                "env": env_list,
                            }
                        ],
                    },
                },
            },
        }
        return manifest

    def _resolve_cloud_topology(self, cloud: str, gpu_limit: int) -> Dict[str, Any]:
        """Resolves node selectors, tolerations, and resource keys for targeted cloud provider."""
        if cloud == "aws":
            node_selector = {"eks.amazonaws.com/nodegroup": "agent-workers"}
            tolerations = []
            if gpu_limit > 0:
                node_selector["node.kubernetes.io/instance-type"] = "g5.xlarge"
                tolerations.append(
                    {
                        "key": "nvidia.com/gpu",
                        "operator": "Exists",
                        "effect": "NoSchedule",
                    }
                )
            return {
                "provider": "aws",
                "cluster_type": "EKS",
                "gpu_resource_key": "nvidia.com/gpu",
                "node_selector": node_selector,
                "tolerations": tolerations,
            }

        if cloud == "gcp":
            node_selector = {"cloud.google.com/gke-nodepool": "agent-pool"}
            tolerations = []
            if gpu_limit > 0:
                node_selector["cloud.google.com/gke-accelerator"] = "nvidia-tesla-t4"
                tolerations.append(
                    {
                        "key": "nvidia.com/gpu",
                        "operator": "Exists",
                        "effect": "NoSchedule",
                    }
                )
            return {
                "provider": "gcp",
                "cluster_type": "GKE",
                "gpu_resource_key": "nvidia.com/gpu",
                "node_selector": node_selector,
                "tolerations": tolerations,
            }

        if cloud == "azure":
            node_selector = {"agentpool": "aiworkers"}
            tolerations = []
            if gpu_limit > 0:
                node_selector["accelerator"] = "nvidia"
                tolerations.append(
                    {
                        "key": "sku",
                        "operator": "Equal",
                        "value": "gpu",
                        "effect": "NoSchedule",
                    }
                )
            return {
                "provider": "azure",
                "cluster_type": "AKS",
                "gpu_resource_key": "nvidia.com/gpu",
                "node_selector": node_selector,
                "tolerations": tolerations,
            }

        return {}
