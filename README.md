# kbc-technologies-ecp-agentic-ai-poc

Production-grade Agentic AI engineering on GCP — built as a POC for the KBC Technologies ECP Agentic AI role (Leeds).

## What This Demonstrates

Five fully-tested modules covering every mandatory skill in the JD:

| Module | Technique | JD Skill |
|---|---|---|
| `ADKAgentOrchestrator` | Tool registry, agent routing, conversation memory, multi-agent handoff | Google Agent Development Kit (Python) |
| `VertexAgentEngineManager` | Versioned deploy, stage promotion, A/B traffic routing, health-based rollback | Vertex AI (Agent Engine) |
| `BigQueryAgentTool` | Cost guardrail, schema discovery, SQL safety, result pagination | BigQuery |
| `GKEAgentDeploymentValidator` | Container sizing, autoscaling, health probes, PDB | Google Kubernetes Engine |
| `TerraformAgentInfraValidator` | IaC compliance, IAM least-privilege, cost estimation | Terraform |

## Structure

```
src/
  ecp_agentic_ai.py         ← All 5 modules
tests/
  test_ecp_agentic_ai.py    ← 72 tests (pytest)
  conftest.py
requirements.txt
```

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

All 72 tests pass. Pure Python stdlib — no GCP SDK required to run tests.

## Key Techniques

- **Google ADK**: Agent tool registry with schema validation, keyword-based routing, per-session rate limiting, conversation memory with configurable context window, structured multi-agent handoff with permission checks
- **Vertex AI Agent Engine**: DEV→STAGING→PRODUCTION stage machine, health-score-gated promotion, A/B traffic splitting (weights must sum to 1.0), automatic rollback on degraded versions, full audit log
- **BigQuery Agent Tool**: Per-session cost budget guardrail (£ GBP), SQL safety checks blocking DDL/DML, partition filter detection, result pagination with page tokens, cache-aware cost tracking
- **GKE Validation**: Container CPU/memory limit/request ratio checks, OOM risk detection, autoscaling target range validation, liveness/readiness/startup probe enforcement, PodDisruptionBudget analysis
- **Terraform IaC**: Vertex AI endpoint region/CMEK checks, GKE Workload Identity enforcement, BigQuery location/expiry governance, IAM least-privilege (blocks roles/owner and roles/editor), monthly cost projection
