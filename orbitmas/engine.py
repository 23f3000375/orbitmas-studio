"""Stateful Multi-Agent DAG Orchestrator with Critic self-correction, budget circuit breakers, and replay."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Optional
import uuid

from orbitmas.guardrails import (
    BudgetExceededError,
    ExecutionGuardrails,
    LoopDetectedError,
    evaluate_draft_rubric,
)
from orbitmas.models import (
    BudgetConfig,
    NodeSpan,
    RunRecord,
    ScenarioMode,
    WorkflowState,
)
from orbitmas.providers import AgentProvider
from orbitmas.store import TraceStore

EventCallback = Callable[[str, dict[str, Any]], None]

NODE_ROLES = {
    "planner": "Task Architect",
    "retriever": "Evidence Retriever",
    "executor": "Solution Engineer",
    "critic": "Deterministic Rubric Critic",
    "synthesizer": "Release Synthesizer",
}

DAG_ORDER = ["planner", "retriever", "executor", "critic", "synthesizer"]


class OrbitMASEngine:
    """Executes typed multi-agent DAG workflows with checkpointing, SSE event hooks, and replay."""

    def __init__(self, store: Optional[TraceStore] = None) -> None:
        self.store = store or TraceStore()

    def execute_workflow(
        self,
        task: str,
        scenario_mode: ScenarioMode = "critic_heal",
        budget: Optional[BudgetConfig] = None,
        use_live_llm: bool = False,
        on_event: Optional[EventCallback] = None,
        parent_run_id: Optional[str] = None,
        replayed_from_node: Optional[str] = None,
        initial_state: Optional[WorkflowState] = None,
    ) -> RunRecord:
        budget_cfg = budget or BudgetConfig()
        provider = AgentProvider(use_live_llm=use_live_llm)
        guard = ExecutionGuardrails(budget_cfg)

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        state = (
            initial_state.model_copy(deep=True)
            if initial_state is not None
            else WorkflowState(task=task, scenario_mode=scenario_mode)
        )

        record = RunRecord(
            run_id=run_id,
            parent_run_id=parent_run_id,
            replayed_from_node=replayed_from_node,
            created_at=datetime.now(timezone.utc).isoformat(),
            provider_mode=provider.mode_label,  # type: ignore[arg-type]
            model_name=provider.active_model_label,
            status="running",
            budget=budget_cfg,
            state=state,
        )

        def emit(event_type: str, data: dict[str, Any]) -> None:
            if on_event is not None:
                on_event(event_type, data)

        emit(
            "run_started",
            {
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "replayed_from_node": replayed_from_node,
                "budget": budget_cfg.model_dump(),
                "provider_mode": record.provider_mode,
            },
        )

        start_idx = DAG_ORDER.index(replayed_from_node) if replayed_from_node in DAG_ORDER else 0
        timeline_cursor_ms = 0.0

        try:
            # 1. Planner Node
            if start_idx <= 0:
                timeline_cursor_ms = self._run_llm_step(
                    "planner", 1, state, provider, guard, record, timeline_cursor_ms, emit
                )
                record.checkpoints["planner"] = state.model_dump(mode="json")

            # 2. Retriever Node
            if start_idx <= 1:
                timeline_cursor_ms = self._run_llm_step(
                    "retriever", 1, state, provider, guard, record, timeline_cursor_ms, emit
                )
                record.checkpoints["retriever"] = state.model_dump(mode="json")

            # 3 & 4. Bounded Executor <-> Deterministic Critic Self-Correction Loop
            if start_idx <= 3:
                attempt = 1
                if start_idx == 3:
                    # Replay starting directly at Critic evaluates existing checkpointed draft first
                    attempt = max(state.critic_attempts, 1)

                while True:
                    if not (start_idx == 3 and attempt == max(state.critic_attempts, 1) and state.draft_artifact):
                        timeline_cursor_ms = self._run_llm_step(
                            "executor", attempt, state, provider, guard, record, timeline_cursor_ms, emit
                        )
                        record.checkpoints["executor"] = state.model_dump(mode="json")

                    # Deterministic Critic Node (0 LLM tokens, strict schema/policy verification)
                    emit("node_started", {"node_id": "critic", "attempt": attempt, "role": NODE_ROLES["critic"]})
                    passed, issues = evaluate_draft_rubric(state.draft_artifact)
                    state.critic_passed = passed
                    state.critic_feedback = issues
                    state.critic_attempts = attempt

                    critic_dur_ms = 18.5
                    critic_payload = {"passed": passed, "issues": issues, "attempt": attempt}
                    cost_usd, fp = guard.record_and_check("critic", 0, critic_payload)

                    critic_span = NodeSpan(
                        span_id=f"sp_{uuid.uuid4().hex[:8]}",
                        step_index=guard.step_count,
                        node_id="critic",
                        agent_role=NODE_ROLES["critic"],
                        attempt=attempt,
                        status="passed" if passed else "retrying",
                        start_ms=round(timeline_cursor_ms, 2),
                        duration_ms=critic_dur_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        cumulative_tokens=guard.cumulative_tokens,
                        cost_usd=cost_usd,
                        action_hash=fp,
                        summary=(
                            "All 5 rubric gates passed (idempotency + citations verified)"
                            if passed
                            else f"Rubric rejected draft ({', '.join(issues)}) -> routing back to Executor"
                        ),
                        output_payload=critic_payload,
                    )
                    timeline_cursor_ms += critic_dur_ms
                    record.spans.append(critic_span)
                    record.checkpoints["critic"] = state.model_dump(mode="json")
                    emit("node_completed", critic_span.model_dump(mode="json"))

                    if passed:
                        break

                    if attempt > budget_cfg.max_critic_retries:
                        raise BudgetExceededError(
                            f"Critic rejected draft after max_critic_retries={budget_cfg.max_critic_retries}: {issues}"
                        )
                    attempt += 1

            # 5. Synthesizer Node
            if start_idx <= 4:
                timeline_cursor_ms = self._run_llm_step(
                    "synthesizer", 1, state, provider, guard, record, timeline_cursor_ms, emit
                )
                record.checkpoints["synthesizer"] = state.model_dump(mode="json")

            record.status = "completed"

        except LoopDetectedError as exc:
            record.status = "halted_loop"
            record.halt_reason = str(exc)
            emit("guardrail_tripped", {"type": "halted_loop", "reason": record.halt_reason})

        except BudgetExceededError as exc:
            record.status = "halted_budget"
            record.halt_reason = str(exc)
            emit("guardrail_tripped", {"type": "halted_budget", "reason": record.halt_reason})

        except Exception as exc:  # pragma: no cover - defensive runtime capture
            record.status = "failed"
            record.halt_reason = f"{type(exc).__name__}: {exc}"
            emit("guardrail_tripped", {"type": "failed", "reason": record.halt_reason})

        record.total_tokens = guard.cumulative_tokens
        record.total_cost_usd = round(guard.cumulative_cost_usd, 6)
        record.total_duration_ms = round(timeline_cursor_ms, 2)
        record.total_steps = guard.step_count
        record.state = state

        self.store.save_run(record)
        emit(
            "run_completed",
            {
                "run_id": record.run_id,
                "status": record.status,
                "halt_reason": record.halt_reason,
                "total_tokens": record.total_tokens,
                "total_cost_usd": record.total_cost_usd,
                "total_duration_ms": record.total_duration_ms,
            },
        )
        return record

    def replay_from_checkpoint(
        self,
        source_run_id: str,
        from_node: str = "executor",
        override_scenario_mode: Optional[ScenarioMode] = "clean",
        budget_override: Optional[BudgetConfig] = None,
        on_event: Optional[EventCallback] = None,
    ) -> RunRecord:
        """Fork a persisted SQLite run at an intermediate node checkpoint without re-running upstream nodes."""
        source = self.store.get_run(source_run_id)
        if source is None:
            raise KeyError(f"Run '{source_run_id}' not found in TraceStore")

        idx = DAG_ORDER.index(from_node)
        upstream_checkpoint_data: dict[str, Any] = {}
        if idx > 0:
            prev_node = DAG_ORDER[idx - 1]
            upstream_checkpoint_data = source.checkpoints.get(prev_node) or source.state.model_dump(mode="json")
        else:
            upstream_checkpoint_data = {"task": source.state.task, "scenario_mode": source.state.scenario_mode}

        restored_state = WorkflowState.model_validate(upstream_checkpoint_data)
        if override_scenario_mode is not None:
            restored_state.scenario_mode = override_scenario_mode

        return self.execute_workflow(
            task=restored_state.task,
            scenario_mode=restored_state.scenario_mode,
            budget=budget_override or source.budget,
            use_live_llm=(source.provider_mode == "live_llm"),
            on_event=on_event,
            parent_run_id=source.run_id,
            replayed_from_node=from_node,
            initial_state=restored_state,
        )

    def _run_llm_step(
        self,
        node_id: str,
        attempt: int,
        state: WorkflowState,
        provider: AgentProvider,
        guard: ExecutionGuardrails,
        record: RunRecord,
        cursor_ms: float,
        emit: EventCallback,
    ) -> float:
        emit("node_started", {"node_id": node_id, "attempt": attempt, "role": NODE_ROLES[node_id]})
        payload, p_tok, c_tok, dur_ms = provider.run_node(node_id, state, attempt=attempt)
        total_tok = p_tok + c_tok
        cost_usd, fp = guard.record_and_check(node_id, total_tok, payload)

        if node_id == "planner":
            state.plan_steps = payload.get("plan_steps", [])
            summary = f"Generated {len(state.plan_steps)}-step verification DAG plan"
        elif node_id == "retriever":
            state.retrieved_facts = payload.get("retrieved_facts", [])
            summary = f"Retrieved {len(state.retrieved_facts)} grounded architecture references"
        elif node_id == "executor":
            state.draft_artifact = payload
            summary = (
                f"Drafted remediation (attempt #{attempt}, "
                f"idempotency_guard={payload.get('has_idempotency_key_check')})"
            )
        elif node_id == "synthesizer":
            state.final_response = payload.get("final_response", "")
            summary = "Compiled verified executive deployment brief"
        else:
            summary = f"Completed {node_id}"

        span = NodeSpan(
            span_id=f"sp_{uuid.uuid4().hex[:8]}",
            step_index=guard.step_count,
            node_id=node_id,  # type: ignore[arg-type]
            agent_role=NODE_ROLES[node_id],
            attempt=attempt,
            status="passed",
            start_ms=round(cursor_ms, 2),
            duration_ms=dur_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=total_tok,
            cumulative_tokens=guard.cumulative_tokens,
            cost_usd=cost_usd,
            action_hash=fp,
            summary=summary,
            output_payload=payload,
        )
        record.spans.append(span)
        emit("node_completed", span.model_dump(mode="json"))
        return cursor_ms + dur_ms
