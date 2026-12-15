"""Dual provider backend: live Groq/OpenAI-compatible LLM calls + deterministic fault-injection simulator."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from orbitmas.models import ScenarioMode, WorkflowState


class AgentProvider:
    """Executes agent node prompts against live OpenAI/Groq endpoints or deterministic simulation."""

    def __init__(self, use_live_llm: bool = False) -> None:
        self.api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.model_name = os.getenv("ORBITMAS_MODEL", "llama-3.3-70b-versatile")
        self.use_live_llm = bool(use_live_llm and self.api_key)

    @property
    def mode_label(self) -> str:
        return "live_llm" if self.use_live_llm else "deterministic_sim"

    @property
    def active_model_label(self) -> str:
        return self.model_name if self.use_live_llm else "orbitmas-sim-v1 (deterministic)"

    def run_node(
        self,
        node_id: str,
        state: WorkflowState,
        attempt: int = 1,
    ) -> tuple[dict[str, Any], int, int, float]:
        """Return (output_payload, prompt_tokens, completion_tokens, duration_ms)."""
        if self.use_live_llm:
            return self._call_live_endpoint(node_id, state, attempt)
        return self._run_deterministic_node(node_id, state, attempt)

    def _call_live_endpoint(
        self,
        node_id: str,
        state: WorkflowState,
        attempt: int,
    ) -> tuple[dict[str, Any], int, int, float]:
        prompts = {
            "planner": (
                "Break the engineering task into 3 concise verification steps. "
                'Return JSON: {"plan_steps": ["...", "...", "..."]}'
            ),
            "retriever": (
                "Extract 3 technical evidence items with reference tags [REF-1], [REF-2], [REF-3]. "
                'Return JSON: {"retrieved_facts": ["...", "...", "..."]}'
            ),
            "executor": (
                "Produce a structured remediation artifact honoring any critic feedback: "
                f"{state.critic_feedback}. "
                'Return JSON with keys: "root_cause" (str), "remediation_steps" (list[str]), '
                '"has_idempotency_key_check" (bool), "evidence_refs" (list[str]), "risk_level" ("high"|"medium"|"low").'
            ),
            "synthesizer": (
                "Summarize the verified draft into a concise 3-bullet executive deployment brief. "
                'Return JSON: {"final_response": "..."}'
            ),
        }
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": prompts[node_id]},
                    {"role": "user", "content": f"Task: {state.task}\nState: {state.model_dump_json()}"},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        body = resp.json()
        raw = body["choices"][0]["message"]["content"]
        payload = json.loads(raw)
        usage = body.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", 340))
        c_tok = int(usage.get("completion_tokens", 190))
        return payload, p_tok, c_tok, elapsed_ms

    def _run_deterministic_node(
        self,
        node_id: str,
        state: WorkflowState,
        attempt: int,
    ) -> tuple[dict[str, Any], int, int, float]:
        """Reproducible simulation supporting clean, critic self-healing, and runaway-loop fault modes."""
        t0 = time.perf_counter()
        mode: ScenarioMode = state.scenario_mode

        if node_id == "planner":
            time.sleep(0.012)
            payload = {
                "plan_steps": [
                    "1. Inspect webhook ingestion path for replay & duplicate-delivery race conditions",
                    "2. Cross-check retry semantics against SLA & idempotency store invariants",
                    "3. Synthesize patched handler policy with deterministic rollback checks",
                ]
            }
            p_tok, c_tok, sim_ms = 290, 145, 84.0

        elif node_id == "retriever":
            time.sleep(0.014)
            payload = {
                "retrieved_facts": [
                    "[REF-101] Stripe/Razorpay webhook retries fire up to 72h on non-2xx responses without mutex lock.",
                    "[REF-204] Postgres unique constraint on (tenant_id, event_id) prevents double ledger credit.",
                    "[REF-309] SLA policy requires p99 ack < 250ms via async queue handoff before worker settlement.",
                ]
            }
            p_tok, c_tok, sim_ms = 360, 175, 112.0

        elif node_id == "executor":
            time.sleep(0.016)
            if mode == "runaway_loop":
                # Intentionally emits the exact same incomplete draft on every retry to trigger cycle/budget breaker
                payload = {
                    "root_cause": "Webhook handler processes events synchronously without deduplication.",
                    "remediation_steps": ["Add retry logging"],
                    "has_idempotency_key_check": False,
                    "evidence_refs": ["[REF-101]"],
                    "risk_level": "high",
                }
                p_tok, c_tok, sim_ms = 510, 260, 148.0
            elif mode == "critic_heal" and attempt == 1:
                # Attempt 1 omits idempotency guard & second citation so Critic triggers self-correction
                payload = {
                    "root_cause": "Concurrent webhook retries bypass ledger deduplication under burst load.",
                    "remediation_steps": [
                        "Move payload parsing ahead of queue enqueue",
                        "Return HTTP 202 immediately after signature validation",
                    ],
                    "has_idempotency_key_check": False,
                    "evidence_refs": ["[REF-101]"],
                    "risk_level": "high",
                }
                p_tok, c_tok, sim_ms = 480, 235, 142.0
            else:
                # Clean pass (or Attempt 2 self-healed after incorporating Critic rubric feedback)
                payload = {
                    "root_cause": (
                        "Concurrent webhook retries bypass ledger deduplication when worker settlement exceeds 250ms."
                    ),
                    "remediation_steps": [
                        "Enforce atomic UPSERT on (tenant_id, event_id) idempotency key before queue publish",
                        "Acknowledge verified signatures within 80ms via HTTP 202 + dead-letter replay queue",
                        "Emit structured audit span on duplicate event suppression",
                    ],
                    "has_idempotency_key_check": True,
                    "evidence_refs": ["[REF-101]", "[REF-204]", "[REF-309]"],
                    "risk_level": "high",
                }
                p_tok, c_tok, sim_ms = 540, 275, 156.0

        elif node_id == "synthesizer":
            time.sleep(0.012)
            draft = state.draft_artifact
            steps_md = "\n".join(f"- {s}" for s in draft.get("remediation_steps", []))
            refs = ", ".join(draft.get("evidence_refs", []))
            payload = {
                "final_response": (
                    f"Verified Remediation Brief (Risk: {str(draft.get('risk_level', 'high')).upper()})\n"
                    f"Root Cause: {draft.get('root_cause')}\n"
                    f"Action Plan:\n{steps_md}\n"
                    f"Grounded Citations: {refs}"
                )
            }
            p_tok, c_tok, sim_ms = 460, 195, 96.0

        else:
            raise ValueError(f"Unsupported provider node_id: {node_id}")

        measured_ms = (time.perf_counter() - t0) * 1000.0
        return payload, p_tok, c_tok, round(max(sim_ms, measured_ms), 2)
