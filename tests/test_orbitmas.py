"""Unit and integration tests for OrbitMAS Studio engine, guardrails, SQLite replay, and FastAPI SSE endpoints."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from orbitmas.engine import OrbitMASEngine
from orbitmas.guardrails import evaluate_draft_rubric
from orbitmas.models import BudgetConfig
from orbitmas.store import TraceStore


class TestOrbitMASStudio(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_traces.db"
        self.store = TraceStore(self.db_path)
        self.engine = OrbitMASEngine(store=self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_clean_workflow_passes_in_single_attempt(self) -> None:
        rec = self.engine.execute_workflow(
            task="Verify clean webhook policy",
            scenario_mode="clean",
        )
        self.assertEqual(rec.status, "completed")
        self.assertEqual(rec.state.critic_attempts, 1)
        self.assertTrue(rec.state.critic_passed)
        self.assertEqual(len(rec.spans), 5)

    def test_02_critic_self_heals_omitted_idempotency_guard(self) -> None:
        rec = self.engine.execute_workflow(
            task="Audit webhook retry race condition",
            scenario_mode="critic_heal",
        )
        self.assertEqual(rec.status, "completed")
        self.assertEqual(rec.state.critic_attempts, 2)
        self.assertTrue(rec.state.critic_passed)
        self.assertEqual(len(rec.spans), 7)
        self.assertEqual(rec.spans[3].status, "retrying")
        self.assertTrue(evaluate_draft_rubric(rec.state.draft_artifact)[0])

    def test_03_duplicate_action_fingerprint_halts_runaway_loop(self) -> None:
        rec = self.engine.execute_workflow(
            task="Trigger cyclic loop fault",
            scenario_mode="runaway_loop",
        )
        self.assertEqual(rec.status, "halted_loop")
        self.assertIn("duplicate action fingerprint", rec.halt_reason or "")
        self.assertLess(rec.total_tokens, 3500)

    def test_04_strict_token_budget_circuit_breaker_trips(self) -> None:
        tight_budget = BudgetConfig(max_total_tokens=800, max_steps=8, max_critic_retries=2)
        rec = self.engine.execute_workflow(
            task="Run under tight 800-token ceiling",
            scenario_mode="clean",
            budget=tight_budget,
        )
        self.assertEqual(rec.status, "halted_budget")
        self.assertIn("Token budget exceeded", rec.halt_reason or "")

    def test_05_sqlite_persistence_and_checkpoint_time_travel_replay(self) -> None:
        halted = self.engine.execute_workflow(
            task="Recover halted run from executor checkpoint",
            scenario_mode="runaway_loop",
        )
        self.assertEqual(halted.status, "halted_loop")

        replayed = self.engine.replay_from_checkpoint(
            source_run_id=halted.run_id,
            from_node="executor",
            override_scenario_mode="clean",
        )
        self.assertEqual(replayed.status, "completed")
        self.assertEqual(replayed.parent_run_id, halted.run_id)
        self.assertEqual(replayed.replayed_from_node, "executor")
        # Replay skipped planner & retriever, running only executor -> critic -> synthesizer (3 spans)
        self.assertEqual(len(replayed.spans), 3)
        # Upstream retrieved facts from original run were preserved across checkpoint fork
        self.assertEqual(len(replayed.state.retrieved_facts), 3)

    def test_06_fastapi_health_rest_and_sse_stream(self) -> None:
        os.environ["ORBITMAS_DB_PATH"] = str(self.db_path)
        from orbitmas.api import app

        client = TestClient(app)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        sse = client.post(
            "/api/runs/stream",
            json={"task": "SSE smoke test", "scenario_mode": "critic_heal"},
        )
        self.assertEqual(sse.status_code, 200)
        self.assertIn("event: node_completed", sse.text)
        self.assertIn("event: final_record", sse.text)

        runs_resp = client.get("/api/runs")
        self.assertEqual(runs_resp.status_code, 200)
        self.assertGreaterEqual(len(runs_resp.json()["runs"]), 1)


if __name__ == "__main__":
    unittest.main()
