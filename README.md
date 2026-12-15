# OrbitMAS Studio — Stateful Multi-Agent Orchestrator & Trace Replay

![Tests Passing](https://img.shields.io/badge/Tests-6%2F6%20Passing-10B981)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI + SSE](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)
![SQLite WAL Replay](https://img.shields.io/badge/SQLite%20WAL-Checkpoint%20Replay-2563EB)
![License: MIT](https://img.shields.io/badge/License-MIT-slate)

Production-oriented **stateful multi-agent DAG orchestration engine and observability workbench** built with FastAPI, Pydantic v2, Server-Sent Events (SSE), and SQLite WAL persistence. Replaces fragile unbounded agent loops with **typed state checkpoints, zero-token deterministic Critic verification, SHA-256 action-fingerprint cycle breakers, hard token/USD budget ceilings, and time-travel checkpoint replay**.

![OrbitMAS Studio Workbench](results/studio_ui_preview.png)

## Why OrbitMAS Studio Exists

Naive multi-agent loops fail in production along two predictable axes:
1. **Silent Schema & Policy Omissions**: Single-pass pipelines accept plausible-sounding agent drafts that omit critical invariants (e.g., missing idempotency guards or ungrounded citations).
2. **Runaway Token Burn on Cyclic Loops**: When an agent hits an ambiguous error, unbounded retry loops emit near-identical actions until context windows or API budgets blow up.

OrbitMAS Studio resolves both failure modes without external heavy framework lock-in:

- **Bounded Critic Self-Correction (`orbitmas/engine.py`)**: A zero-token deterministic rubric Critic (`evaluate_draft_rubric`) audits every Executor draft across 5 structural and policy gates, routing structured error codes back to the Executor for bounded self-healing.
- **Hard Resource & Cycle Guardrails (`orbitmas/guardrails.py`)**: Enforces per-run `max_total_tokens`, `max_cost_usd`, and `max_steps` ceilings alongside a normalized **SHA-256 action-fingerprint detector** that arrests duplicate agent loops on the second identical action.
- **SQLite WAL Checkpointing & Time-Travel Fork (`orbitmas/store.py`)**: Snapshots `WorkflowState` after every node so halted or failed runs can be forked and replayed directly from an intermediate node (`POST /api/runs/{run_id}/replay`) without re-running upstream Planner or Retriever steps.
- **Live SSE Telemetry Workbench (`orbitmas/api.py`, `orbitmas/static/`)**: Streams `node_started`, `node_completed`, and `guardrail_tripped` events in real time to a zero-build vanilla ES6 + CSS custom-property Studio frontend.

## System Architecture

```mermaid
flowchart LR
    A["Task + BudgetConfig"] --> B["01 Planner Node"]
    B --> C["02 Retriever Node"]
    C --> D["03 Executor Node"]
    D --> E{"04 Deterministic Critic"}
    E -->|"Pass (5/5 Gates)"| F["05 Synthesizer Node"]
    E -->|"Fail (<= Max Retries)"| D
    B -.-> G[("SQLite WAL Checkpoints")]
    C -.-> G
    D -.-> G
    F -.-> G
    H["Guardrails: Token Cap + SHA-256 Cycle Breaker"] --- D
```

## Measured Execution Proofs

### 1. Recorded SQLite Run Trace Waterfall & Budget Burn (`run_91737e69ed`)

Captured directly from a persisted `critic_heal` run (`results/sample_run_trace.json`): Attempt 1 of the Executor omits `has_idempotency_key_check` and sufficient evidence citations; Step 4 (`Critic`) rejects the draft in `18.5 ms` at `0` LLM token cost; Step 5 (`Executor` try 2) self-heals the draft; Step 6 verifies compliance, completing well below the `6,000`-token hard ceiling (`3,155` cumulative tokens, `$0.00189` blended cost, `627.0 ms` total timeline).

![Recorded SQLite Run Trace Waterfall](results/trace_waterfall.png)

### 2. 45-Task Fault-Injection Ablation Benchmark

Reproducible offline evaluation (`python eval/run_benchmark.py`) across 45 multi-agent tasks (**15 clean tasks**, **18 omission/schema-drift tasks**, and **12 cyclic-loop fault tasks**):

![45-Task Fault-Injection Ablation Benchmark](results/ablation_benchmark.png)

| Orchestration Topology | Solvable Tasks Pass % (n=33) | Full Suite Pass % incl. Hard Faults (n=45) | Cyclic Loop Arrest % (n=12) | Avg Tokens on Cyclic Faults |
| :--- | ---: | ---: | ---: | ---: |
| **Unbounded ReAct Loop** | 45.5% | 33.3% | 0.0% | 11,750 tok |
| **Linear 1-Pass Chain** | 45.5% | 33.3% | 100.0% | 1,740 tok |
| **OrbitMAS Stateful DAG** | **100.0%** | **73.3%** | **100.0%** | **2,510 tok (4.7x lower vs. unbounded)** |

Re-run `python eval/run_benchmark.py` at any time to regenerate `results/benchmark_summary.json`, `results/sample_run_trace.json`, `results/ablation_benchmark.png`, and `results/trace_waterfall.png`.

## Repository Structure

```text
orbitmas-studio/
├── orbitmas/
│   ├── api.py                       # FastAPI REST + Server-Sent Events (SSE) endpoints
│   ├── engine.py                    # Stateful DAG orchestrator & checkpoint time-travel replay
│   ├── guardrails.py                # Token/USD/step ceilings, SHA-256 cycle breaker & rubric critic
│   ├── models.py                    # Strict Pydantic v2 state, span, budget & request schemas
│   ├── providers.py                 # Live Groq/OpenAI client + deterministic fault-injection simulator
│   ├── store.py                     # SQLite WAL run trace & node checkpoint persistence
│   └── static/                      # Zero-build Studio UI (index.html, styles.css, app.js)
├── eval/
│   └── run_benchmark.py             # 45-task ablation runner & matplotlib proof chart generator
├── results/
│   ├── studio_ui_preview.png        # Rendered OrbitMAS Studio workbench snapshot
│   ├── trace_waterfall.png          # Recorded SQLite run span waterfall & token burn curve
│   ├── ablation_benchmark.png       # 45-task topology comparison & fault token burn chart
│   ├── benchmark_summary.json       # Structured ablation metrics
│   └── sample_run_trace.json        # Full persisted RunRecord with spans & checkpoints
├── tests/
│   └── test_orbitmas.py             # 6 unit & FastAPI SSE integration tests (unittest / pytest)
├── Dockerfile                       # Container deployment (port 7860 / Hugging Face Spaces ready)
├── .env.example                     # Optional Groq / OpenAI-compatible endpoint config
└── requirements.txt                 # Runtime & benchmark dependencies
```

## Quick Start

### 1. Install & Configure

```bash
git clone https://github.com/23f3000375/orbitmas-studio.git
cd orbitmas-studio
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Automated Tests & Regenerate Proof Charts ($0 API Spend)

```bash
python -m unittest discover -s tests -v
python eval/run_benchmark.py
```

### 3. Launch OrbitMAS Studio Workbench

```bash
uvicorn orbitmas.api:app --reload --port 7860
```

Open `http://localhost:7860` to stream live DAG runs, trip the `Fault: Runaway Loop Arrest` circuit breaker, or fork a halted SQLite run from the `Executor` checkpoint. To run against live Groq or OpenAI models instead of the deterministic simulator, set `GROQ_API_KEY` (or `OPENAI_API_KEY`) in `.env` and enable **Use Live Groq / OpenAI Key** in the UI.

## REST & SSE API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | OrbitMAS Studio interactive web workbench |
| `GET` | `/health` | Service health, SQLite WAL path, and live LLM key status |
| `POST` | `/api/runs` | Execute a synchronous multi-agent DAG run and persist to SQLite |
| `POST` | `/api/runs/stream` | Stream real-time `node_started`, `node_completed`, `guardrail_tripped`, and `final_record` SSE events |
| `GET` | `/api/runs` | List recent persisted SQLite runs with token, cost, and latency totals |
| `GET` | `/api/runs/{run_id}` | Fetch full `RunRecord` including per-node spans and checkpoints |
| `POST` | `/api/runs/{run_id}/replay` | Fork a persisted run from `executor`, `critic`, or `synthesizer` checkpoint without re-running upstream nodes |

## License

Released under the [MIT License](LICENSE).
