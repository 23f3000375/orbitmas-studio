"""Typed Pydantic v2 state, budget configuration, node spans, and run trace models."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


NodeStatus = Literal["pending", "running", "passed", "retrying", "halted", "failed"]
RunStatus = Literal["running", "completed", "halted_budget", "halted_loop", "failed"]
ScenarioMode = Literal["clean", "critic_heal", "runaway_loop"]


class BudgetConfig(BaseModel):
    """Hard execution ceilings enforced per multi-agent workflow run."""

    max_total_tokens: int = Field(default=6000, ge=250, le=200000)
    max_cost_usd: float = Field(default=0.015, ge=0.0005, le=50.0)
    max_steps: int = Field(default=8, ge=2, le=50)
    max_critic_retries: int = Field(default=2, ge=0, le=5)
    cost_per_1m_tokens_usd: float = Field(default=0.60, ge=0.01)


class NodeSpan(BaseModel):
    """Telemetry span captured for each node execution inside the DAG."""

    span_id: str
    step_index: int
    node_id: Literal["planner", "retriever", "executor", "critic", "synthesizer"]
    agent_role: str
    attempt: int = 1
    status: NodeStatus
    start_ms: float
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cumulative_tokens: int
    cost_usd: float
    action_hash: str
    summary: str
    output_payload: dict[str, Any] = Field(default_factory=dict)


class WorkflowState(BaseModel):
    """Shared typed state passed and checkpointed across DAG nodes."""

    task: str
    scenario_mode: ScenarioMode = "critic_heal"
    plan_steps: list[str] = Field(default_factory=list)
    retrieved_facts: list[str] = Field(default_factory=list)
    draft_artifact: dict[str, Any] = Field(default_factory=dict)
    critic_passed: bool = False
    critic_feedback: list[str] = Field(default_factory=list)
    critic_attempts: int = 0
    final_response: Optional[str] = None


class RunRecord(BaseModel):
    """Complete persisted workflow run record with checkpoints and spans."""

    run_id: str
    parent_run_id: Optional[str] = None
    replayed_from_node: Optional[str] = None
    created_at: str
    provider_mode: Literal["deterministic_sim", "live_llm"]
    model_name: str
    status: RunStatus
    halt_reason: Optional[str] = None
    budget: BudgetConfig
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    total_steps: int = 0
    state: WorkflowState
    spans: list[NodeSpan] = Field(default_factory=list)
    checkpoints: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CreateRunRequest(BaseModel):
    task: str = Field(
        default="Audit multi-tenant billing webhook handler for idempotency gaps and generate patched SLA policy.",
        min_length=5,
    )
    scenario_mode: ScenarioMode = "critic_heal"
    use_live_llm: bool = False
    budget: BudgetConfig = Field(default_factory=BudgetConfig)


class ReplayRunRequest(BaseModel):
    from_node: Literal["executor", "critic", "synthesizer"] = "executor"
    override_scenario_mode: Optional[ScenarioMode] = "clean"
    budget_override: Optional[BudgetConfig] = None
