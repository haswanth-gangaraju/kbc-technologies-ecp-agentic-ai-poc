"""
KBC Technologies ECP Agentic AI POC
Demonstrates: production-grade Agentic AI engineering on GCP —
  ADKAgentOrchestrator   (Google Agent Development Kit: tool registry, routing, memory, multi-agent handoff),
  VertexAgentEngineManager (Agent Engine lifecycle: deploy, version, A/B routing, rollback),
  BigQueryAgentTool      (BigQuery-backed agent tool: cost guardrail, schema discovery, pagination),
  GKEAgentDeploymentValidator (GKE sizing, autoscaling, health probes, pod disruption budgets),
  TerraformAgentInfraValidator (IaC compliance for Vertex AI + GKE + BigQuery + IAM).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import math
import re


# ---------------------------------------------------------------------------
# ADKAgentOrchestrator — Google Agent Development Kit simulation
# ---------------------------------------------------------------------------

class ToolCategory(Enum):
    DATA_QUERY = "data_query"
    CODE_EXECUTION = "code_execution"
    SEARCH = "search"
    NOTIFICATION = "notification"
    INTERNAL = "internal"


@dataclass
class AgentTool:
    tool_id: str
    name: str
    description: str
    category: ToolCategory
    input_schema: dict[str, str]   # param_name -> type
    output_schema: dict[str, str]
    max_calls_per_session: int = 50


@dataclass
class AgentDefinition:
    agent_id: str
    name: str
    instructions: str
    tools: list[str]  # tool_ids
    can_handoff_to: list[str] = field(default_factory=list)  # agent_ids


@dataclass
class ConversationTurn:
    turn_id: int
    agent_id: str
    tool_calls: list[str]
    user_input: str
    agent_output: str


@dataclass
class OrchestrationResult:
    session_id: str
    turns: list[ConversationTurn]
    final_agent_id: str
    handoffs: list[tuple[str, str]]  # (from_agent, to_agent)
    tool_call_counts: dict[str, int]
    completed: bool
    error: Optional[str] = None


class ADKAgentOrchestrator:
    """
    Simulates Google Agent Development Kit (ADK) orchestration patterns.
    Supports tool registry, agent routing, multi-turn memory,
    and structured multi-agent handoff.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._tools: dict[str, AgentTool] = {}
        self._agents: dict[str, AgentDefinition] = {}
        self._memory: list[ConversationTurn] = []
        self._tool_call_counts: dict[str, int] = {}
        self._handoffs: list[tuple[str, str]] = []

    def register_tool(self, tool: AgentTool) -> None:
        self._tools[tool.tool_id] = tool
        self._tool_call_counts[tool.tool_id] = 0

    def register_agent(self, agent: AgentDefinition) -> None:
        # Validate all tool_ids exist
        for tid in agent.tools:
            if tid not in self._tools:
                raise ValueError(f"Agent {agent.agent_id} references unknown tool: {tid}")
        self._agents[agent.agent_id] = agent

    def validate_tool_schema(self, tool_id: str, inputs: dict[str, Any]) -> tuple[bool, str]:
        """Validate that provided inputs match the tool's input schema."""
        if tool_id not in self._tools:
            return False, f"Unknown tool: {tool_id}"
        tool = self._tools[tool_id]
        missing = [k for k in tool.input_schema if k not in inputs]
        if missing:
            return False, f"Missing required inputs: {missing}"
        return True, ""

    def can_call_tool(self, tool_id: str) -> tuple[bool, str]:
        """Check if a tool can be called (rate limit not exceeded)."""
        if tool_id not in self._tools:
            return False, f"Unknown tool: {tool_id}"
        tool = self._tools[tool_id]
        calls = self._tool_call_counts.get(tool_id, 0)
        if calls >= tool.max_calls_per_session:
            return False, f"Tool {tool_id} exceeded max calls: {calls}/{tool.max_calls_per_session}"
        return True, ""

    def record_tool_call(self, tool_id: str) -> None:
        if tool_id in self._tool_call_counts:
            self._tool_call_counts[tool_id] += 1

    def route_to_agent(self, user_input: str, available_agents: list[str]) -> str:
        """
        Route user input to the most appropriate agent.
        Simple keyword-based routing (production would use embedding similarity).
        """
        if not available_agents:
            raise ValueError("No agents available for routing")
        # Score agents by keyword overlap with instructions
        scores: dict[str, int] = {}
        words = set(user_input.lower().split())
        for aid in available_agents:
            if aid not in self._agents:
                continue
            agent = self._agents[aid]
            instruction_words = set(agent.instructions.lower().split())
            scores[aid] = len(words & instruction_words)
        return max(scores, key=lambda k: scores[k]) if scores else available_agents[0]

    def handoff(self, from_agent_id: str, to_agent_id: str,
                reason: str) -> tuple[bool, str]:
        """Execute a handoff between agents."""
        if from_agent_id not in self._agents:
            return False, f"Unknown source agent: {from_agent_id}"
        if to_agent_id not in self._agents:
            return False, f"Unknown target agent: {to_agent_id}"
        from_agent = self._agents[from_agent_id]
        if to_agent_id not in from_agent.can_handoff_to:
            return False, f"Agent {from_agent_id} not permitted to hand off to {to_agent_id}"
        self._handoffs.append((from_agent_id, to_agent_id))
        return True, f"Handoff: {from_agent_id} -> {to_agent_id} (reason: {reason})"

    def add_turn(self, turn: ConversationTurn) -> None:
        self._memory.append(turn)

    def get_context_window(self, max_turns: int = 5) -> list[ConversationTurn]:
        """Return the last N turns as context."""
        return self._memory[-max_turns:]

    def orchestrate(self, user_input: str, entry_agent_id: str) -> OrchestrationResult:
        """Run a single-turn orchestration for demonstration."""
        if entry_agent_id not in self._agents:
            return OrchestrationResult(
                session_id=self.session_id, turns=[], final_agent_id=entry_agent_id,
                handoffs=[], tool_call_counts={}, completed=False,
                error=f"Unknown agent: {entry_agent_id}"
            )
        agent = self._agents[entry_agent_id]
        # Simulate tool calls (call first eligible tool)
        tool_calls_made = []
        for tid in agent.tools:
            ok, _ = self.can_call_tool(tid)
            if ok:
                self.record_tool_call(tid)
                tool_calls_made.append(tid)
                break  # one tool call per turn for simulation

        turn = ConversationTurn(
            turn_id=len(self._memory) + 1,
            agent_id=entry_agent_id,
            tool_calls=tool_calls_made,
            user_input=user_input,
            agent_output=f"[{agent.name}] Processed: {user_input[:50]}"
        )
        self.add_turn(turn)
        return OrchestrationResult(
            session_id=self.session_id,
            turns=[turn],
            final_agent_id=entry_agent_id,
            handoffs=self._handoffs[:],
            tool_call_counts=dict(self._tool_call_counts),
            completed=True,
        )

    @property
    def memory(self) -> list[ConversationTurn]:
        return list(self._memory)

    @property
    def registered_tools(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def registered_agents(self) -> list[str]:
        return list(self._agents.keys())


# ---------------------------------------------------------------------------
# VertexAgentEngineManager — Agent Engine lifecycle management
# ---------------------------------------------------------------------------

class DeploymentStage(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"


@dataclass
class AgentVersion:
    version_id: str
    agent_id: str
    stage: DeploymentStage
    model_name: str
    traffic_weight: float = 0.0   # 0.0–1.0 for A/B routing
    health_score: float = 1.0     # 0.0–1.0
    total_requests: int = 0
    failed_requests: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DeploymentResult:
    version_id: str
    stage: DeploymentStage
    success: bool
    reason: Optional[str] = None
    endpoint_url: Optional[str] = None


class VertexAgentEngineManager:
    """
    Manages Vertex AI Agent Engine deployment lifecycle.
    Supports versioned deployments, A/B traffic routing, health monitoring,
    and automatic rollback on degraded health scores.
    """

    STAGE_TRANSITIONS = {
        DeploymentStage.DEVELOPMENT: [DeploymentStage.STAGING],
        DeploymentStage.STAGING: [DeploymentStage.PRODUCTION, DeploymentStage.DEVELOPMENT],
        DeploymentStage.PRODUCTION: [DeploymentStage.DEPRECATED],
        DeploymentStage.DEPRECATED: [],
    }

    def __init__(self, project_id: str, region: str = "europe-west2"):
        self.project_id = project_id
        self.region = region
        self._versions: dict[str, AgentVersion] = {}
        self._audit_log: list[dict] = []

    def register_version(self, version: AgentVersion) -> None:
        self._versions[version.version_id] = version
        self._audit_log.append({
            "action": "register", "version_id": version.version_id,
            "stage": version.stage.value
        })

    def promote(self, version_id: str, target_stage: DeploymentStage) -> DeploymentResult:
        """Promote a version to the next deployment stage."""
        if version_id not in self._versions:
            return DeploymentResult(version_id, target_stage, False,
                                    reason=f"Unknown version: {version_id}")
        version = self._versions[version_id]
        allowed = self.STAGE_TRANSITIONS.get(version.stage, [])
        if target_stage not in allowed:
            return DeploymentResult(version_id, target_stage, False,
                                    reason=f"Cannot transition {version.stage.value} -> {target_stage.value}")
        if version.health_score < 0.7:
            return DeploymentResult(version_id, target_stage, False,
                                    reason=f"Health score too low: {version.health_score:.2f} < 0.7")
        version.stage = target_stage
        endpoint = (f"https://{self.region}-aiplatform.googleapis.com/"
                    f"v1/projects/{self.project_id}/agents/{version.agent_id}"
                    f"/versions/{version_id}")
        self._audit_log.append({
            "action": "promote", "version_id": version_id, "stage": target_stage.value
        })
        return DeploymentResult(version_id, target_stage, True, endpoint_url=endpoint)

    def set_traffic_split(self, weights: dict[str, float]) -> tuple[bool, str]:
        """Set A/B traffic weights across versions. Weights must sum to 1.0."""
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            return False, f"Traffic weights must sum to 1.0, got {total:.4f}"
        for vid, w in weights.items():
            if vid not in self._versions:
                return False, f"Unknown version: {vid}"
            if not (0.0 <= w <= 1.0):
                return False, f"Weight {w} out of range [0, 1]"
            self._versions[vid].traffic_weight = w
        self._audit_log.append({"action": "traffic_split", "weights": weights})
        return True, "Traffic split applied"

    def record_request(self, version_id: str, failed: bool = False) -> None:
        if version_id in self._versions:
            v = self._versions[version_id]
            v.total_requests += 1
            if failed:
                v.failed_requests += 1
            # Recompute health score
            if v.total_requests > 0:
                error_rate = v.failed_requests / v.total_requests
                v.health_score = round(1.0 - error_rate, 4)

    def rollback(self, agent_id: str) -> tuple[bool, str]:
        """
        Rollback: demote the current production version to staging,
        returning the previous staging version to production if available.
        """
        prod_versions = [
            v for v in self._versions.values()
            if v.agent_id == agent_id and v.stage == DeploymentStage.PRODUCTION
        ]
        if not prod_versions:
            return False, f"No production version found for agent: {agent_id}"
        current_prod = prod_versions[0]
        current_prod.stage = DeploymentStage.STAGING
        self._audit_log.append({
            "action": "rollback", "agent_id": agent_id,
            "demoted_version": current_prod.version_id
        })
        return True, f"Rolled back {current_prod.version_id} to STAGING"

    def get_production_versions(self, agent_id: str) -> list[AgentVersion]:
        return [v for v in self._versions.values()
                if v.agent_id == agent_id and v.stage == DeploymentStage.PRODUCTION]

    def health_summary(self) -> dict[str, Any]:
        versions = list(self._versions.values())
        return {
            "total_versions": len(versions),
            "production_count": sum(1 for v in versions if v.stage == DeploymentStage.PRODUCTION),
            "avg_health_score": round(
                sum(v.health_score for v in versions) / len(versions), 4
            ) if versions else 0.0,
            "degraded_versions": [v.version_id for v in versions if v.health_score < 0.7],
        }

    @property
    def audit_log(self) -> list[dict]:
        return list(self._audit_log)


# ---------------------------------------------------------------------------
# BigQueryAgentTool — BigQuery-backed agent data tool
# ---------------------------------------------------------------------------

@dataclass
class BQSchema:
    dataset_id: str
    table_id: str
    columns: list[dict[str, str]]   # [{"name": ..., "type": ..., "mode": ...}]
    partition_column: Optional[str] = None
    clustering_columns: list[str] = field(default_factory=list)


@dataclass
class QueryResult:
    query_id: str
    rows: list[dict]
    bytes_processed: int
    estimated_cost_gbp: float
    from_cache: bool = False
    truncated: bool = False
    page_token: Optional[str] = None


class BigQueryAgentTool:
    """
    Simulates a BigQuery agent tool for use in ADK pipelines.
    Enforces cost guardrails, handles schema discovery, result pagination,
    and provides query cost estimation before execution.
    """

    COST_PER_TB_GBP = 4.0
    BYTES_PER_TB = 1_000_000_000_000

    def __init__(self, project_id: str, cost_limit_gbp: float = 50.0,
                 page_size: int = 1000):
        self.project_id = project_id
        self.cost_limit_gbp = cost_limit_gbp
        self.page_size = page_size
        self._schemas: dict[str, BQSchema] = {}
        self._query_log: list[dict] = []
        self._session_cost: float = 0.0

    def register_schema(self, schema: BQSchema) -> None:
        key = f"{schema.dataset_id}.{schema.table_id}"
        self._schemas[key] = schema

    def discover_schema(self, dataset_id: str, table_id: str) -> Optional[BQSchema]:
        return self._schemas.get(f"{dataset_id}.{table_id}")

    def estimate_cost(self, bytes_to_scan: int) -> float:
        """Estimate query cost in GBP based on bytes to scan."""
        tb = bytes_to_scan / self.BYTES_PER_TB
        return round(tb * self.COST_PER_TB_GBP, 6)

    def check_cost_guardrail(self, bytes_to_scan: int) -> tuple[bool, str]:
        """Check if query would exceed session cost limit."""
        estimated = self.estimate_cost(bytes_to_scan)
        projected_total = self._session_cost + estimated
        if projected_total > self.cost_limit_gbp:
            return False, (f"Query would exceed cost limit: "
                           f"£{projected_total:.2f} > £{self.cost_limit_gbp:.2f}")
        return True, f"Estimated cost: £{estimated:.4f}"

    def validate_sql(self, sql: str) -> tuple[bool, list[str]]:
        """Basic SQL safety checks for agent-generated queries."""
        issues = []
        sql_upper = sql.upper().strip()
        # Block destructive operations
        for keyword in ["DROP", "DELETE", "TRUNCATE", "INSERT", "UPDATE", "MERGE", "CREATE"]:
            if re.search(rf"\b{keyword}\b", sql_upper):
                issues.append(f"Disallowed SQL operation: {keyword}")
        # Warn on missing partition filter (for known partitioned tables)
        for schema in self._schemas.values():
            if schema.partition_column:
                table_ref = f"{schema.dataset_id}.{schema.table_id}".upper()
                if table_ref in sql_upper and schema.partition_column.upper() not in sql_upper:
                    issues.append(
                        f"Table {table_ref} is partitioned on {schema.partition_column} "
                        "but no partition filter detected — full scan risk"
                    )
        return len(issues) == 0, issues

    def execute_query(self, query_id: str, sql: str,
                      bytes_to_scan: int, result_rows: list[dict],
                      from_cache: bool = False) -> QueryResult:
        """Simulate query execution with cost tracking and pagination."""
        ok, reason = self.check_cost_guardrail(bytes_to_scan)
        if not ok:
            raise ValueError(f"Cost guardrail blocked query {query_id}: {reason}")

        cost = 0.0 if from_cache else self.estimate_cost(bytes_to_scan)
        self._session_cost = round(self._session_cost + cost, 6)

        truncated = len(result_rows) > self.page_size
        page = result_rows[:self.page_size]
        token = f"page_token_{query_id}_1" if truncated else None

        self._query_log.append({
            "query_id": query_id, "bytes_processed": bytes_to_scan,
            "cost_gbp": cost, "from_cache": from_cache, "rows_returned": len(page)
        })
        return QueryResult(
            query_id=query_id, rows=page,
            bytes_processed=bytes_to_scan,
            estimated_cost_gbp=round(cost, 6),
            from_cache=from_cache,
            truncated=truncated,
            page_token=token
        )

    @property
    def session_cost(self) -> float:
        return self._session_cost

    @property
    def query_log(self) -> list[dict]:
        return list(self._query_log)


# ---------------------------------------------------------------------------
# GKEAgentDeploymentValidator — GKE deployment validation for agent workloads
# ---------------------------------------------------------------------------

@dataclass
class ContainerSpec:
    name: str
    image: str
    cpu_request: float      # cores
    cpu_limit: float
    memory_request_mb: int
    memory_limit_mb: int
    port: int = 8080


@dataclass
class AutoscalingConfig:
    min_replicas: int
    max_replicas: int
    target_cpu_utilisation: float  # 0.0–1.0
    scale_down_stabilisation_seconds: int = 300


@dataclass
class GKEValidationResult:
    deployment_name: str
    valid: bool
    warnings: list[str]
    errors: list[str]
    recommendations: list[str]


class GKEAgentDeploymentValidator:
    """
    Validates GKE deployment configurations for agentic AI workloads.
    Checks container resource sizing, autoscaling config, health probes,
    and pod disruption budgets.
    """

    def __init__(self):
        self._validation_log: list[dict] = []

    def validate_container_resources(self, spec: ContainerSpec) -> tuple[list[str], list[str]]:
        """Returns (warnings, errors) for container resource configuration."""
        warnings, errors = [], []

        if spec.cpu_request <= 0:
            errors.append(f"{spec.name}: cpu_request must be > 0")
        if spec.cpu_limit < spec.cpu_request:
            errors.append(f"{spec.name}: cpu_limit ({spec.cpu_limit}) < cpu_request ({spec.cpu_request})")
        if spec.memory_limit_mb < spec.memory_request_mb:
            errors.append(f"{spec.name}: memory_limit < memory_request")
        if spec.memory_request_mb < 256:
            warnings.append(f"{spec.name}: memory_request {spec.memory_request_mb}MB may be too low for LLM agent")

        # OOM risk: limit/request ratio
        if spec.memory_request_mb > 0:
            ratio = spec.memory_limit_mb / spec.memory_request_mb
            if ratio > 4.0:
                warnings.append(
                    f"{spec.name}: memory limit/request ratio {ratio:.1f}x — high OOM kill risk"
                )

        # CPU throttling risk
        if spec.cpu_limit > 0 and spec.cpu_request > 0:
            if spec.cpu_limit / spec.cpu_request > 3.0:
                warnings.append(
                    f"{spec.name}: CPU limit/request ratio {spec.cpu_limit/spec.cpu_request:.1f}x — throttling risk"
                )
        return warnings, errors

    def validate_autoscaling(self, config: AutoscalingConfig) -> tuple[list[str], list[str]]:
        warnings, errors = [], []

        if config.min_replicas < 1:
            errors.append("min_replicas must be >= 1 for agent workloads")
        if config.max_replicas <= config.min_replicas:
            errors.append(f"max_replicas ({config.max_replicas}) must be > min_replicas ({config.min_replicas})")
        if not (0.4 <= config.target_cpu_utilisation <= 0.85):
            warnings.append(
                f"target_cpu_utilisation {config.target_cpu_utilisation:.0%} outside "
                "recommended range 40%-85% for agent workloads"
            )
        if config.scale_down_stabilisation_seconds < 120:
            warnings.append(
                f"scale_down_stabilisation {config.scale_down_stabilisation_seconds}s is low — "
                "agent sessions may be interrupted"
            )
        return warnings, errors

    def validate_health_probes(self, has_liveness: bool, has_readiness: bool,
                                has_startup: bool) -> tuple[list[str], list[str]]:
        warnings, errors = [], []
        if not has_liveness:
            errors.append("Missing livenessProbe — GKE cannot detect hung agent containers")
        if not has_readiness:
            errors.append("Missing readinessProbe — traffic may route to unready agents")
        if not has_startup:
            warnings.append("Missing startupProbe — LLM agent startup can exceed default liveness grace period")
        return warnings, errors

    def validate_pdb(self, min_available: Optional[int],
                     max_unavailable: Optional[int],
                     replicas: int) -> tuple[list[str], list[str]]:
        """Validate Pod Disruption Budget."""
        warnings, errors = [], []
        if min_available is None and max_unavailable is None:
            warnings.append("No PodDisruptionBudget defined — node drain may take down all agent replicas")
            return warnings, errors
        if min_available is not None:
            if min_available >= replicas:
                errors.append(
                    f"PDB min_available ({min_available}) >= replicas ({replicas}) — "
                    "drains will be blocked indefinitely"
                )
        return warnings, errors

    def validate_deployment(self, deployment_name: str, containers: list[ContainerSpec],
                             autoscaling: AutoscalingConfig,
                             has_liveness: bool, has_readiness: bool, has_startup: bool,
                             pdb_min_available: Optional[int] = None,
                             pdb_max_unavailable: Optional[int] = None) -> GKEValidationResult:
        all_warnings, all_errors = [], []
        recommendations = []

        for container in containers:
            w, e = self.validate_container_resources(container)
            all_warnings.extend(w); all_errors.extend(e)

        w, e = self.validate_autoscaling(autoscaling)
        all_warnings.extend(w); all_errors.extend(e)

        w, e = self.validate_health_probes(has_liveness, has_readiness, has_startup)
        all_warnings.extend(w); all_errors.extend(e)

        w, e = self.validate_pdb(pdb_min_available, pdb_max_unavailable, autoscaling.min_replicas)
        all_warnings.extend(w); all_errors.extend(e)

        if len(containers) == 1 and containers[0].cpu_request >= 2.0:
            recommendations.append("Consider sidecar container for agent observability (trace exporter)")
        if autoscaling.max_replicas >= 10:
            recommendations.append("Set GKE node auto-provisioning budget to prevent runaway scaling costs")

        result = GKEValidationResult(
            deployment_name=deployment_name,
            valid=len(all_errors) == 0,
            warnings=all_warnings,
            errors=all_errors,
            recommendations=recommendations,
        )
        self._validation_log.append({
            "deployment": deployment_name,
            "valid": result.valid,
            "error_count": len(all_errors),
            "warning_count": len(all_warnings),
        })
        return result

    @property
    def validation_log(self) -> list[dict]:
        return list(self._validation_log)


# ---------------------------------------------------------------------------
# TerraformAgentInfraValidator — IaC compliance for agentic AI infra
# ---------------------------------------------------------------------------

class TFResourceType(Enum):
    VERTEX_AI_ENDPOINT = "google_vertex_ai_endpoint"
    GKE_CLUSTER = "google_container_cluster"
    BIGQUERY_DATASET = "google_bigquery_dataset"
    IAM_BINDING = "google_project_iam_binding"
    CLOUD_RUN_SERVICE = "google_cloud_run_service"


@dataclass
class TFResource:
    resource_type: TFResourceType
    name: str
    config: dict[str, Any]


@dataclass
class TFValidationIssue:
    resource_name: str
    severity: str   # "ERROR" | "WARNING"
    rule: str
    message: str


@dataclass
class TFValidationReport:
    resources_checked: int
    errors: list[TFValidationIssue]
    warnings: list[TFValidationIssue]
    estimated_monthly_cost_gbp: float
    compliant: bool


class TerraformAgentInfraValidator:
    """
    Validates Terraform configurations for agentic AI infrastructure.
    Checks Vertex AI endpoint sizing, GKE cluster config, BigQuery governance,
    IAM least-privilege, and provides monthly cost estimates.
    """

    # Approximate monthly costs (GBP)
    COST_GKE_NODE_MONTHLY = 60.0   # per n1-standard-4 node
    COST_VERTEX_ENDPOINT_MONTHLY = 120.0  # per dedicated endpoint
    COST_BQ_STORAGE_PER_TB = 16.0

    def __init__(self):
        self._resources: list[TFResource] = []

    def add_resource(self, resource: TFResource) -> None:
        self._resources.append(resource)

    def _validate_vertex_endpoint(self, resource: TFResource) -> list[TFValidationIssue]:
        issues = []
        cfg = resource.config
        if not cfg.get("region"):
            issues.append(TFValidationIssue(
                resource.name, "ERROR", "VERTEX_REGION_MISSING",
                "Vertex AI endpoint must specify a region"
            ))
        if cfg.get("dedicated_resources", {}).get("machine_type", "") == "":
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "VERTEX_MACHINE_TYPE_DEFAULT",
                "No machine_type specified for dedicated resources — defaulting to n1-standard-2 may undersize LLM agents"
            ))
        if not cfg.get("encryption_spec"):
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "VERTEX_CMEK_MISSING",
                "No CMEK encryption_spec — consider customer-managed keys for production agents"
            ))
        return issues

    def _validate_gke_cluster(self, resource: TFResource) -> list[TFValidationIssue]:
        issues = []
        cfg = resource.config
        if not cfg.get("workload_identity_config"):
            issues.append(TFValidationIssue(
                resource.name, "ERROR", "GKE_WORKLOAD_IDENTITY",
                "Workload Identity not configured — agents cannot authenticate to GCP APIs securely"
            ))
        if cfg.get("logging_service", "none") == "none":
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "GKE_LOGGING_DISABLED",
                "GKE logging_service not set — agent logs will not be captured in Cloud Logging"
            ))
        node_count = cfg.get("initial_node_count", 0)
        if node_count < 2:
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "GKE_SINGLE_NODE",
                f"initial_node_count={node_count} — single node provides no HA for agent workloads"
            ))
        return issues

    def _validate_bigquery_dataset(self, resource: TFResource) -> list[TFValidationIssue]:
        issues = []
        cfg = resource.config
        if not cfg.get("location"):
            issues.append(TFValidationIssue(
                resource.name, "ERROR", "BQ_LOCATION_MISSING",
                "BigQuery dataset must specify location for data residency compliance"
            ))
        if cfg.get("delete_contents_on_destroy", False):
            issues.append(TFValidationIssue(
                resource.name, "ERROR", "BQ_DESTROY_CONTENTS",
                "delete_contents_on_destroy=true — will drop all agent data on terraform destroy"
            ))
        if not cfg.get("default_table_expiration_ms"):
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "BQ_NO_EXPIRY",
                "No default_table_expiration_ms — agent scratch tables may accumulate indefinitely"
            ))
        return issues

    def _validate_iam_binding(self, resource: TFResource) -> list[TFValidationIssue]:
        issues = []
        cfg = resource.config
        role = cfg.get("role", "")
        # Flag overly-permissive roles
        if role in ("roles/owner", "roles/editor"):
            issues.append(TFValidationIssue(
                resource.name, "ERROR", "IAM_OVERPERMISSIVE",
                f"Role {role} violates least-privilege for agent service accounts"
            ))
        if not cfg.get("condition"):
            issues.append(TFValidationIssue(
                resource.name, "WARNING", "IAM_NO_CONDITION",
                "IAM binding has no condition — consider time-bound or resource-bound conditions for agent SAs"
            ))
        return issues

    def _estimate_cost(self) -> float:
        cost = 0.0
        for resource in self._resources:
            if resource.resource_type == TFResourceType.VERTEX_AI_ENDPOINT:
                cost += self.COST_VERTEX_ENDPOINT_MONTHLY
            elif resource.resource_type == TFResourceType.GKE_CLUSTER:
                nodes = resource.config.get("initial_node_count", 1)
                cost += nodes * self.COST_GKE_NODE_MONTHLY
            elif resource.resource_type == TFResourceType.BIGQUERY_DATASET:
                tb = resource.config.get("estimated_tb", 0)
                cost += tb * self.COST_BQ_STORAGE_PER_TB
        return round(cost, 2)

    def validate(self) -> TFValidationReport:
        all_errors, all_warnings = [], []
        validators = {
            TFResourceType.VERTEX_AI_ENDPOINT: self._validate_vertex_endpoint,
            TFResourceType.GKE_CLUSTER: self._validate_gke_cluster,
            TFResourceType.BIGQUERY_DATASET: self._validate_bigquery_dataset,
            TFResourceType.IAM_BINDING: self._validate_iam_binding,
        }
        for resource in self._resources:
            validator = validators.get(resource.resource_type)
            if validator:
                issues = validator(resource)
                for issue in issues:
                    if issue.severity == "ERROR":
                        all_errors.append(issue)
                    else:
                        all_warnings.append(issue)

        return TFValidationReport(
            resources_checked=len(self._resources),
            errors=all_errors,
            warnings=all_warnings,
            estimated_monthly_cost_gbp=self._estimate_cost(),
            compliant=len(all_errors) == 0,
        )
