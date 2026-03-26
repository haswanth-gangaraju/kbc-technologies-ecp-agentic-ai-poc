"""
Tests for kbc-technologies-ecp-agentic-ai-poc
Covers: ADKAgentOrchestrator, VertexAgentEngineManager, BigQueryAgentTool,
        GKEAgentDeploymentValidator, TerraformAgentInfraValidator
"""
import pytest

from src.ecp_agentic_ai import (
    ToolCategory, AgentTool, AgentDefinition, ConversationTurn, ADKAgentOrchestrator,
    DeploymentStage, AgentVersion, VertexAgentEngineManager,
    BQSchema, BigQueryAgentTool,
    ContainerSpec, AutoscalingConfig, GKEAgentDeploymentValidator,
    TFResourceType, TFResource, TerraformAgentInfraValidator,
)


# ===========================================================================
# ADKAgentOrchestrator tests
# ===========================================================================

class TestADKAgentOrchestrator:

    def _tool(self, tid="bq_query"):
        return AgentTool(
            tool_id=tid, name="BQ Query", description="Query BigQuery data",
            category=ToolCategory.DATA_QUERY,
            input_schema={"sql": "str", "project": "str"},
            output_schema={"rows": "list"},
            max_calls_per_session=5,
        )

    def _agent(self, aid="data_agent", tools=None, handoff_to=None):
        return AgentDefinition(
            agent_id=aid, name="Data Agent",
            instructions="answer data analytics query bigquery",
            tools=tools or ["bq_query"],
            can_handoff_to=handoff_to or [],
        )

    def test_register_tool(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        assert "bq_query" in orc.registered_tools

    def test_register_agent(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent())
        assert "data_agent" in orc.registered_agents

    def test_register_agent_unknown_tool_raises(self):
        orc = ADKAgentOrchestrator("s1")
        with pytest.raises(ValueError, match="unknown tool"):
            orc.register_agent(self._agent(tools=["nonexistent_tool"]))

    def test_validate_tool_schema_pass(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        ok, msg = orc.validate_tool_schema("bq_query", {"sql": "SELECT 1", "project": "p1"})
        assert ok

    def test_validate_tool_schema_missing_param(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        ok, msg = orc.validate_tool_schema("bq_query", {"sql": "SELECT 1"})
        assert not ok
        assert "project" in msg

    def test_validate_tool_schema_unknown_tool(self):
        orc = ADKAgentOrchestrator("s1")
        ok, msg = orc.validate_tool_schema("ghost_tool", {})
        assert not ok

    def test_can_call_tool_within_limit(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        ok, _ = orc.can_call_tool("bq_query")
        assert ok

    def test_can_call_tool_exceeded_limit(self):
        orc = ADKAgentOrchestrator("s1")
        tool = self._tool()
        tool.max_calls_per_session = 2
        orc.register_tool(tool)
        orc.record_tool_call("bq_query")
        orc.record_tool_call("bq_query")
        ok, msg = orc.can_call_tool("bq_query")
        assert not ok
        assert "max calls" in msg

    def test_route_to_agent_by_keyword(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool("t1"))
        orc.register_tool(self._tool("t2"))
        orc.register_agent(AgentDefinition("code_agent", "Code Agent",
                                            "execute python code programming script",
                                            ["t1"]))
        orc.register_agent(AgentDefinition("data_agent", "Data Agent",
                                            "query bigquery data analytics sql",
                                            ["t2"]))
        result = orc.route_to_agent("bigquery analytics query", ["code_agent", "data_agent"])
        assert result == "data_agent"

    def test_handoff_valid(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent("a1", handoff_to=["a2"]))
        orc.register_agent(self._agent("a2"))
        ok, msg = orc.handoff("a1", "a2", "task requires specialised agent")
        assert ok
        assert "a1" in msg and "a2" in msg

    def test_handoff_not_permitted(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent("a1", handoff_to=[]))
        orc.register_agent(self._agent("a2"))
        ok, msg = orc.handoff("a1", "a2", "reason")
        assert not ok

    def test_handoff_unknown_target(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent("a1", handoff_to=["ghost"]))
        ok, msg = orc.handoff("a1", "ghost", "reason")
        assert not ok

    def test_orchestrate_completes(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent())
        result = orc.orchestrate("get sales data", "data_agent")
        assert result.completed
        assert result.session_id == "s1"
        assert len(result.turns) == 1

    def test_orchestrate_unknown_agent(self):
        orc = ADKAgentOrchestrator("s1")
        result = orc.orchestrate("query", "ghost_agent")
        assert not result.completed
        assert result.error is not None

    def test_memory_persists_across_turns(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent())
        orc.orchestrate("first query", "data_agent")
        orc.orchestrate("second query", "data_agent")
        assert len(orc.memory) == 2

    def test_context_window_limits_turns(self):
        orc = ADKAgentOrchestrator("s1")
        orc.register_tool(self._tool())
        orc.register_agent(self._agent())
        for i in range(10):
            orc.orchestrate(f"query {i}", "data_agent")
        ctx = orc.get_context_window(max_turns=3)
        assert len(ctx) == 3


# ===========================================================================
# VertexAgentEngineManager tests
# ===========================================================================

class TestVertexAgentEngineManager:

    def _version(self, vid="v1", agent_id="agent1",
                 stage=DeploymentStage.DEVELOPMENT, health=1.0):
        return AgentVersion(
            version_id=vid, agent_id=agent_id, stage=stage,
            model_name="gemini-1.5-pro", health_score=health, traffic_weight=0.0
        )

    def test_register_version(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version())
        assert len(mgr.audit_log) == 1

    def test_promote_dev_to_staging(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version())
        result = mgr.promote("v1", DeploymentStage.STAGING)
        assert result.success
        assert result.stage == DeploymentStage.STAGING

    def test_promote_invalid_transition(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version())
        result = mgr.promote("v1", DeploymentStage.PRODUCTION)
        assert not result.success
        assert "Cannot transition" in result.reason

    def test_promote_low_health_blocked(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version(health=0.5))
        result = mgr.promote("v1", DeploymentStage.STAGING)
        assert not result.success
        assert "Health score too low" in result.reason

    def test_promote_unknown_version(self):
        mgr = VertexAgentEngineManager("my-project")
        result = mgr.promote("ghost", DeploymentStage.STAGING)
        assert not result.success

    def test_promote_generates_endpoint_url(self):
        mgr = VertexAgentEngineManager("my-project", region="europe-west2")
        mgr.register_version(self._version())
        result = mgr.promote("v1", DeploymentStage.STAGING)
        assert result.endpoint_url is not None
        assert "europe-west2" in result.endpoint_url

    def test_set_traffic_split_valid(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version("v1"))
        mgr.register_version(self._version("v2"))
        ok, msg = mgr.set_traffic_split({"v1": 0.8, "v2": 0.2})
        assert ok

    def test_set_traffic_split_not_sum_to_one(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version("v1"))
        mgr.register_version(self._version("v2"))
        ok, msg = mgr.set_traffic_split({"v1": 0.6, "v2": 0.6})
        assert not ok
        assert "sum to 1.0" in msg

    def test_record_request_updates_health(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version())
        mgr.record_request("v1", failed=False)
        mgr.record_request("v1", failed=True)
        v = mgr._versions["v1"]
        assert v.health_score == pytest.approx(0.5)

    def test_rollback_demotes_production_version(self):
        mgr = VertexAgentEngineManager("my-project")
        v = self._version(stage=DeploymentStage.PRODUCTION)
        mgr.register_version(v)
        ok, msg = mgr.rollback("agent1")
        assert ok
        assert mgr._versions["v1"].stage == DeploymentStage.STAGING

    def test_rollback_no_production_version(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version())  # DEVELOPMENT stage
        ok, msg = mgr.rollback("agent1")
        assert not ok

    def test_health_summary(self):
        mgr = VertexAgentEngineManager("my-project")
        mgr.register_version(self._version("v1", stage=DeploymentStage.PRODUCTION))
        mgr.register_version(self._version("v2", health=0.5))
        summary = mgr.health_summary()
        assert summary["production_count"] == 1
        assert "v2" in summary["degraded_versions"]


# ===========================================================================
# BigQueryAgentTool tests
# ===========================================================================

class TestBigQueryAgentTool:

    def _schema(self):
        return BQSchema(
            dataset_id="sales", table_id="orders",
            columns=[{"name": "order_id", "type": "STRING", "mode": "REQUIRED"},
                     {"name": "amount", "type": "FLOAT", "mode": "NULLABLE"}],
            partition_column="created_date"
        )

    def test_register_schema(self):
        tool = BigQueryAgentTool("my-project")
        tool.register_schema(self._schema())
        schema = tool.discover_schema("sales", "orders")
        assert schema is not None
        assert schema.partition_column == "created_date"

    def test_discover_unknown_schema_returns_none(self):
        tool = BigQueryAgentTool("my-project")
        assert tool.discover_schema("ghost", "table") is None

    def test_estimate_cost(self):
        tool = BigQueryAgentTool("my-project")
        cost = tool.estimate_cost(1_000_000_000_000)  # 1 TB
        assert cost == pytest.approx(4.0)

    def test_cost_guardrail_pass(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0)
        ok, msg = tool.check_cost_guardrail(1_000_000_000)  # 1 GB
        assert ok

    def test_cost_guardrail_block(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=0.001)
        ok, msg = tool.check_cost_guardrail(1_000_000_000_000)  # 1 TB = £4
        assert not ok
        assert "exceed cost limit" in msg

    def test_session_cost_accumulates(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0, page_size=10)
        tool.execute_query("q1", "SELECT 1", bytes_to_scan=1_000_000_000_000,
                           result_rows=[{"x": i} for i in range(5)])
        assert tool.session_cost > 0.0

    def test_validate_sql_clean_query(self):
        tool = BigQueryAgentTool("my-project")
        ok, issues = tool.validate_sql("SELECT order_id FROM sales.orders WHERE created_date > '2024-01-01'")
        assert ok
        assert len(issues) == 0

    def test_validate_sql_blocks_drop(self):
        tool = BigQueryAgentTool("my-project")
        ok, issues = tool.validate_sql("DROP TABLE sales.orders")
        assert not ok
        assert any("DROP" in i for i in issues)

    def test_validate_sql_blocks_delete(self):
        tool = BigQueryAgentTool("my-project")
        ok, issues = tool.validate_sql("DELETE FROM sales.orders WHERE 1=1")
        assert not ok

    def test_validate_sql_warns_missing_partition_filter(self):
        tool = BigQueryAgentTool("my-project")
        tool.register_schema(self._schema())
        ok, issues = tool.validate_sql("SELECT * FROM sales.orders")
        # Should warn about missing partition filter
        assert any("partition" in i.lower() for i in issues)

    def test_execute_query_returns_result(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0)
        rows = [{"id": i} for i in range(5)]
        result = tool.execute_query("q1", "SELECT 1", bytes_to_scan=1000, result_rows=rows)
        assert result.query_id == "q1"
        assert len(result.rows) == 5

    def test_execute_query_pagination(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0, page_size=3)
        rows = [{"id": i} for i in range(10)]
        result = tool.execute_query("q2", "SELECT 1", bytes_to_scan=1000, result_rows=rows)
        assert result.truncated
        assert len(result.rows) == 3
        assert result.page_token is not None

    def test_execute_query_from_cache_no_cost(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0)
        tool.execute_query("q1", "SELECT 1", bytes_to_scan=1_000_000_000_000,
                           result_rows=[{"x": 1}], from_cache=True)
        assert tool.session_cost == 0.0

    def test_execute_query_blocked_by_guardrail(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=0.001)
        with pytest.raises(ValueError, match="Cost guardrail"):
            tool.execute_query("q1", "SELECT 1", bytes_to_scan=1_000_000_000_000,
                               result_rows=[])

    def test_query_log_populated(self):
        tool = BigQueryAgentTool("my-project", cost_limit_gbp=100.0)
        tool.execute_query("q1", "SELECT 1", bytes_to_scan=1000, result_rows=[])
        assert len(tool.query_log) == 1


# ===========================================================================
# GKEAgentDeploymentValidator tests
# ===========================================================================

class TestGKEAgentDeploymentValidator:

    def _container(self, name="agent", cpu_req=0.5, cpu_lim=2.0,
                   mem_req=512, mem_lim=1024):
        return ContainerSpec(
            name=name, image="gcr.io/my-project/agent:latest",
            cpu_request=cpu_req, cpu_limit=cpu_lim,
            memory_request_mb=mem_req, memory_limit_mb=mem_lim,
        )

    def _autoscaling(self, min_r=2, max_r=10, target_cpu=0.6):
        return AutoscalingConfig(
            min_replicas=min_r, max_replicas=max_r,
            target_cpu_utilisation=target_cpu,
            scale_down_stabilisation_seconds=300
        )

    def test_valid_deployment(self):
        v = GKEAgentDeploymentValidator()
        result = v.validate_deployment(
            "agent-deploy", [self._container()], self._autoscaling(),
            has_liveness=True, has_readiness=True, has_startup=True,
            pdb_min_available=1
        )
        assert result.valid
        assert len(result.errors) == 0

    def test_missing_liveness_probe_error(self):
        v = GKEAgentDeploymentValidator()
        result = v.validate_deployment(
            "agent-deploy", [self._container()], self._autoscaling(),
            has_liveness=False, has_readiness=True, has_startup=True
        )
        assert not result.valid
        assert any("liveness" in e.lower() for e in result.errors)

    def test_missing_readiness_probe_error(self):
        v = GKEAgentDeploymentValidator()
        result = v.validate_deployment(
            "agent-deploy", [self._container()], self._autoscaling(),
            has_liveness=True, has_readiness=False, has_startup=True
        )
        assert not result.valid

    def test_missing_startup_probe_warning_only(self):
        v = GKEAgentDeploymentValidator()
        result = v.validate_deployment(
            "agent-deploy", [self._container()], self._autoscaling(),
            has_liveness=True, has_readiness=True, has_startup=False
        )
        assert result.valid  # startup is warning not error
        assert any("startup" in w.lower() for w in result.warnings)

    def test_cpu_limit_less_than_request_error(self):
        v = GKEAgentDeploymentValidator()
        container = self._container(cpu_req=2.0, cpu_lim=1.0)
        w, e = v.validate_container_resources(container)
        assert any("cpu_limit" in err.lower() for err in e)

    def test_memory_limit_less_than_request_error(self):
        v = GKEAgentDeploymentValidator()
        container = self._container(mem_req=1024, mem_lim=512)
        w, e = v.validate_container_resources(container)
        assert any("memory_limit" in err.lower() for err in e)

    def test_high_memory_ratio_warning(self):
        v = GKEAgentDeploymentValidator()
        container = self._container(mem_req=256, mem_lim=2048)  # ratio = 8x
        w, e = v.validate_container_resources(container)
        assert any("OOM" in warn for warn in w)

    def test_autoscaling_min_replicas_zero_error(self):
        v = GKEAgentDeploymentValidator()
        w, e = v.validate_autoscaling(AutoscalingConfig(0, 5, 0.6))
        assert any("min_replicas" in err for err in e)

    def test_autoscaling_max_less_than_min_error(self):
        v = GKEAgentDeploymentValidator()
        w, e = v.validate_autoscaling(AutoscalingConfig(5, 3, 0.6))
        assert any("max_replicas" in err for err in e)

    def test_cpu_utilisation_out_of_range_warning(self):
        v = GKEAgentDeploymentValidator()
        w, e = v.validate_autoscaling(AutoscalingConfig(2, 10, 0.95))
        assert any("utilisation" in warn.lower() for warn in w)

    def test_no_pdb_warning(self):
        v = GKEAgentDeploymentValidator()
        w, e = v.validate_pdb(None, None, replicas=3)
        assert any("PodDisruptionBudget" in warn for warn in w)

    def test_pdb_min_available_equals_replicas_error(self):
        v = GKEAgentDeploymentValidator()
        w, e = v.validate_pdb(min_available=3, max_unavailable=None, replicas=3)
        assert any("indefinitely" in err for err in e)

    def test_validation_log_populated(self):
        v = GKEAgentDeploymentValidator()
        v.validate_deployment(
            "d1", [self._container()], self._autoscaling(),
            has_liveness=True, has_readiness=True, has_startup=True
        )
        assert len(v.validation_log) == 1

    def test_recommendations_generated_for_large_scale(self):
        v = GKEAgentDeploymentValidator()
        result = v.validate_deployment(
            "d1", [self._container()],
            AutoscalingConfig(2, 15, 0.6),
            has_liveness=True, has_readiness=True, has_startup=True
        )
        assert any("auto-provisioning" in r.lower() for r in result.recommendations)


# ===========================================================================
# TerraformAgentInfraValidator tests
# ===========================================================================

class TestTerraformAgentInfraValidator:

    def _vertex_resource(self, name="vertex_endpoint", region="europe-west2",
                          machine_type="n1-standard-4", encryption=True):
        return TFResource(
            TFResourceType.VERTEX_AI_ENDPOINT, name,
            {"region": region,
             "dedicated_resources": {"machine_type": machine_type},
             "encryption_spec": {"kms_key_name": "projects/p/locations/l/keyRings/k/cryptoKeys/k"} if encryption else {}}
        )

    def _gke_resource(self, name="gke_cluster", node_count=3,
                       workload_identity=True, logging="logging.googleapis.com/kubernetes"):
        return TFResource(
            TFResourceType.GKE_CLUSTER, name,
            {"initial_node_count": node_count,
             "workload_identity_config": {"workload_pool": "p.svc.id.goog"} if workload_identity else None,
             "logging_service": logging}
        )

    def _bq_resource(self, name="bq_dataset", location="EU",
                      delete_on_destroy=False, expiry=True):
        return TFResource(
            TFResourceType.BIGQUERY_DATASET, name,
            {"location": location,
             "delete_contents_on_destroy": delete_on_destroy,
             "default_table_expiration_ms": 2592000000 if expiry else None}
        )

    def _iam_resource(self, name="iam_binding", role="roles/bigquery.dataViewer",
                       condition=True):
        return TFResource(
            TFResourceType.IAM_BINDING, name,
            {"role": role,
             "condition": {"title": "expires_2025"} if condition else None}
        )

    def test_compliant_config(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._vertex_resource())
        v.add_resource(self._gke_resource())
        v.add_resource(self._bq_resource())
        v.add_resource(self._iam_resource())
        report = v.validate()
        assert report.compliant
        assert len(report.errors) == 0

    def test_vertex_missing_region_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(TFResource(TFResourceType.VERTEX_AI_ENDPOINT, "ep",
                                   {"dedicated_resources": {"machine_type": "n1-standard-4"}}))
        report = v.validate()
        assert not report.compliant
        assert any("region" in e.message.lower() for e in report.errors)

    def test_vertex_no_machine_type_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(TFResource(TFResourceType.VERTEX_AI_ENDPOINT, "ep",
                                   {"region": "europe-west2",
                                    "dedicated_resources": {"machine_type": ""}}))
        report = v.validate()
        assert any("machine_type" in w.message.lower() for w in report.warnings)

    def test_vertex_no_cmek_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._vertex_resource(encryption=False))
        report = v.validate()
        assert any("CMEK" in w.message for w in report.warnings)

    def test_gke_no_workload_identity_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._gke_resource(workload_identity=False))
        report = v.validate()
        assert not report.compliant
        assert any("Workload Identity" in e.message for e in report.errors)

    def test_gke_no_logging_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._gke_resource(logging="none"))
        report = v.validate()
        assert any("logging" in w.message.lower() for w in report.warnings)

    def test_gke_single_node_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._gke_resource(node_count=1))
        report = v.validate()
        assert any("single node" in w.message.lower() for w in report.warnings)

    def test_bq_missing_location_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(TFResource(TFResourceType.BIGQUERY_DATASET, "ds", {}))
        report = v.validate()
        assert not report.compliant
        assert any("location" in e.message.lower() for e in report.errors)

    def test_bq_delete_contents_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._bq_resource(delete_on_destroy=True))
        report = v.validate()
        assert not report.compliant
        assert any("destroy" in e.message.lower() for e in report.errors)

    def test_bq_no_expiry_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._bq_resource(expiry=False))
        report = v.validate()
        assert any("expiration" in w.message.lower() for w in report.warnings)

    def test_iam_owner_role_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._iam_resource(role="roles/owner"))
        report = v.validate()
        assert not report.compliant
        assert any("owner" in e.message.lower() for e in report.errors)

    def test_iam_editor_role_error(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._iam_resource(role="roles/editor"))
        report = v.validate()
        assert not report.compliant

    def test_iam_no_condition_warning(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._iam_resource(condition=False))
        report = v.validate()
        assert any("condition" in w.message.lower() for w in report.warnings)

    def test_cost_estimate_includes_gke_and_vertex(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._vertex_resource())
        v.add_resource(self._gke_resource(node_count=3))
        report = v.validate()
        # 3 GKE nodes * £60 + 1 Vertex endpoint * £120 = £300
        assert report.estimated_monthly_cost_gbp == pytest.approx(300.0)

    def test_resources_checked_count(self):
        v = TerraformAgentInfraValidator()
        v.add_resource(self._vertex_resource())
        v.add_resource(self._gke_resource())
        report = v.validate()
        assert report.resources_checked == 2
