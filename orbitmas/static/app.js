let activeMode = "critic_heal";
let currentRunId = null;

const chips = document.querySelectorAll(".chip");
const runBtn = document.getElementById("runBtn");
const replayBtn = document.getElementById("replayBtn");
const spanList = document.getElementById("spanList");
const finalOutput = document.getElementById("finalOutput");
const haltAlert = document.getElementById("haltAlert");
const runStatusBadge = document.getElementById("runStatusBadge");

chips.forEach((chip) => {
  chip.addEventListener("click", () => {
    chips.forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    activeMode = chip.dataset.mode;
  });
});

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const pill = document.getElementById("healthPill");
    pill.textContent = data.live_llm_configured
      ? "Runtime OK • Live LLM Ready"
      : "Runtime OK • Deterministic Sim Active";
  } catch (_) {}
}

function resetDagUI() {
  document.querySelectorAll(".dag-node").forEach((el) => {
    el.classList.remove("passed", "retrying", "halted");
  });
  spanList.innerHTML = "";
  haltAlert.classList.add("hidden");
  haltAlert.textContent = "";
}

function renderRecord(record) {
  currentRunId = record.run_id;
  replayBtn.disabled = false;

  resetDagUI();
  record.spans.forEach((sp) => {
    const nodeEl = document.querySelector(`.dag-node[data-node="${sp.node_id}"]`);
    if (nodeEl) {
      nodeEl.classList.remove("passed", "retrying");
      nodeEl.classList.add(sp.status === "retrying" ? "retrying" : "passed");
    }

    const div = document.createElement("div");
    div.className = `span-item ${sp.status === "retrying" ? "retrying" : ""}`;
    div.innerHTML = `
      <div><strong>#${sp.step_index} ${sp.node_id.toUpperCase()}</strong> (attempt ${sp.attempt}) &mdash; ${sp.summary}</div>
      <div class="span-meta">
        <span>+${sp.duration_ms}ms | ${sp.total_tokens} tok</span>
        <span>hash:${sp.action_hash}</span>
      </div>
    `;
    spanList.appendChild(div);
  });

  const maxTok = record.budget.max_total_tokens;
  document.getElementById("kpiTokens").textContent = `${record.total_tokens.toLocaleString()} / ${maxTok.toLocaleString()}`;
  const pct = Math.min(100, Math.round((record.total_tokens / maxTok) * 100));
  document.getElementById("tokenMeter").style.width = `${pct}%`;
  document.getElementById("kpiCost").textContent = `$${record.total_cost_usd.toFixed(5)}`;
  document.getElementById("kpiLatency").textContent = `${record.total_duration_ms} ms`;

  runStatusBadge.textContent = record.status.toUpperCase();
  runStatusBadge.className = `status-badge ${record.status === "completed" ? "status-completed" : "status-halted"}`;

  if (record.halt_reason) {
    haltAlert.textContent = `Guardrail Tripped (${record.status}): ${record.halt_reason}`;
    haltAlert.classList.remove("hidden");
    const execEl = document.querySelector('.dag-node[data-node="executor"]');
    if (execEl) execEl.classList.add("halted");
  }

  finalOutput.textContent =
    record.state.final_response ||
    JSON.stringify(record.state.draft_artifact, null, 2) ||
    "Run halted before final synthesis.";
}

async function refreshHistory() {
  const res = await fetch("/api/runs?limit=8");
  const body = await res.json();
  const list = document.getElementById("historyList");
  list.innerHTML = "";
  body.runs.forEach((r) => {
    const row = document.createElement("div");
    row.className = "history-row";
    row.innerHTML = `
      <span><strong>${r.run_id}</strong> &bull; ${r.status}</span>
      <span>${r.total_tokens} tok &bull; ${r.total_duration_ms}ms</span>
    `;
    row.addEventListener("click", async () => {
      const detail = await (await fetch(`/api/runs/${r.run_id}`)).json();
      renderRecord(detail);
    });
    list.appendChild(row);
  });
}

runBtn.addEventListener("click", async () => {
  runBtn.disabled = true;
  resetDagUI();
  runStatusBadge.textContent = "STREAMING...";

  const payload = {
    task: document.getElementById("taskInput").value,
    scenario_mode: activeMode,
    use_live_llm: document.getElementById("liveLlmToggle").checked,
    budget: {
      max_total_tokens: Number(document.getElementById("maxTokens").value),
      max_steps: Number(document.getElementById("maxSteps").value),
      max_critic_retries: Number(document.getElementById("maxRetries").value),
    },
  };

  try {
    const resp = await fetch("/api/runs/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const rawText = await resp.text();
    const blocks = rawText.trim().split("\n\n");
    for (const blk of blocks) {
      if (blk.startsWith("event: final_record")) {
        const jsonLine = blk.split("\ndata: ")[1];
        renderRecord(JSON.parse(jsonLine));
      }
    }
    await refreshHistory();
  } finally {
    runBtn.disabled = false;
  }
});

replayBtn.addEventListener("click", async () => {
  if (!currentRunId) return;
  replayBtn.disabled = true;
  const resp = await fetch(`/api/runs/${currentRunId}/replay`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ from_node: "executor", override_scenario_mode: "clean" }),
  });
  const replayed = await resp.json();
  renderRecord(replayed);
  await refreshHistory();
});

checkHealth();
refreshHistory();
