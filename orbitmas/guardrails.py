"""Deterministic execution guardrails: token/cost circuit breaker, cycle hash detector, and rubric critic."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from orbitmas.models import BudgetConfig


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds its configured token, USD cost, or step ceiling."""


class LoopDetectedError(RuntimeError):
    """Raised when an agent emits an identical normalized action payload repeatedly."""


def compute_action_fingerprint(node_id: str, payload: dict[str, Any]) -> str:
    """Stable SHA-256 prefix over normalized node action output to catch infinite agent loops."""
    canonical = json.dumps({"node": node_id, "payload": payload}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class ExecutionGuardrails:
    """Stateful per-run guardrail monitor enforcing hard resource budgets and cycle detection."""

    def __init__(self, budget: BudgetConfig) -> None:
        self.budget = budget
        self.cumulative_tokens = 0
        self.cumulative_cost_usd = 0.0
        self.step_count = 0
        self._seen_fingerprints: dict[str, int] = {}

    def record_and_check(self, node_id: str, tokens: int, payload: dict[str, Any]) -> tuple[float, str]:
        """Account for step resources and raise immediately if any guardrail trips."""
        self.step_count += 1
        self.cumulative_tokens += tokens
        step_cost = (tokens / 1_000_000.0) * self.budget.cost_per_1m_tokens_usd
        self.cumulative_cost_usd += step_cost

        fingerprint = compute_action_fingerprint(node_id, payload)
        self._seen_fingerprints[fingerprint] = self._seen_fingerprints.get(fingerprint, 0) + 1

        if self._seen_fingerprints[fingerprint] >= 2:
            raise LoopDetectedError(
                f"Cycle breaker tripped on node '{node_id}': duplicate action fingerprint {fingerprint}"
            )

        if self.step_count > self.budget.max_steps:
            raise BudgetExceededError(
                f"Step ceiling exceeded ({self.step_count} > max_steps={self.budget.max_steps})"
            )

        if self.cumulative_tokens > self.budget.max_total_tokens:
            raise BudgetExceededError(
                f"Token budget exceeded ({self.cumulative_tokens} > max_total_tokens={self.budget.max_total_tokens})"
            )

        if self.cumulative_cost_usd > self.budget.max_cost_usd:
            raise BudgetExceededError(
                f"USD cost ceiling exceeded (${self.cumulative_cost_usd:.5f} > ${self.budget.max_cost_usd:.5f})"
            )

        return round(step_cost, 6), fingerprint


def evaluate_draft_rubric(draft: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Deterministic schema & policy rubric applied by the Critic node.
    Verifies required sections, idempotency safeguard presence, and grounded citations.
    """
    issues: list[str] = []

    if not draft.get("root_cause") or len(str(draft.get("root_cause", ""))) < 15:
        issues.append("missing_or_shallow_root_cause")

    remediation = draft.get("remediation_steps")
    if not isinstance(remediation, list) or len(remediation) < 2:
        issues.append("insufficient_remediation_steps")

    if draft.get("has_idempotency_key_check") is not True:
        issues.append("missing_idempotency_guard")

    citations = draft.get("evidence_refs")
    if not isinstance(citations, list) or len(citations) < 2:
        issues.append("ungrounded_missing_evidence_refs")

    risk_level = draft.get("risk_level")
    if risk_level not in ("low", "medium", "high", "critical"):
        issues.append("invalid_risk_classification")

    return len(issues) == 0, issues
