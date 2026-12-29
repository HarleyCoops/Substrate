#!/usr/bin/env python3
"""Phase 4 Live GPU-to-Pi Weight-Editing Workbench (`workbench.py`).

Zero-dependency HTTP web server + JSON API driving the freestanding zero-libc ARM64
`intellect4-pi5 --pipe` 284B engine on Raspberry Pi 5 (`wa-pi5`), providing:
  - Interactive 3rd-Surface Null-Space Eigenspectrum explorer (`L42` / `L41` background covariance
    $C_0$ eigenvalues vs orthogonal `range(P)` capacity).
  - Real-time `.subp` Weight-Commit Deck: inspect, toggle, stack, clear (`0.000e+00` rollback),
    or merge multiple `SUBPATCH1` overlays bound to the 67.91 GB `SUBI4ST` store manifest SHA-256.
  - Live Pi 5 284B Execution & Side-by-Side Unpatched vs Patched A/B Comparison using pre-warmed
    Layer-42 `SUBI4KV` prefix snapshots (~10-25s live 284B hardware execution per toggle) or
    custom tokenized prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from tokenizers import Tokenizer

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for _p in (HERE, STORE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import patch as subp  # noqa: E402
from pi5_verify_edits import Pi5PipeEngine, kl_and_maxdiff, load_tokenizer, logit_metrics  # noqa: E402


WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Substrate SUBPATCH1 Weight-Editing Workbench (284B INTELLECT-4 on Pi 5)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-alt: #171e2c;
    --border: #263044;
    --text: #e6edf3;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --accent-2: #a78bfa;
    --good: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
    --mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  header {
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: #0e131d;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  header h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }
  .badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    font-family: var(--mono);
    font-size: 12px;
  }
  .badge {
    padding: 4px 10px;
    border-radius: 4px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .badge strong { color: var(--text); }
  main {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 40px;
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 20px;
  }
  @media (max-width: 1080px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 20px;
  }
  .card h2 {
    margin: 0 0 10px;
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--accent);
  }
  .sub {
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .patch-item {
    border: 1px solid var(--border);
    background: var(--panel-alt);
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 8px;
    display: flex;
    gap: 10px;
    align-items: flex-start;
  }
  .patch-item input[type="checkbox"] {
    margin-top: 3px;
    transform: scale(1.15);
    accent-color: var(--accent);
  }
  .patch-meta {
    flex: 1;
    min-width: 0;
  }
  .patch-name {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    word-break: break-all;
  }
  .patch-detail {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 3px;
  }
  .btn-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }
  button {
    background: #1d283a;
    color: var(--text);
    border: 1px solid #334463;
    border-radius: 5px;
    padding: 8px 13px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover { background: #26354d; border-color: var(--accent); }
  button.primary {
    background: #0284c7;
    border-color: #38bdf8;
    color: #fff;
  }
  button.primary:hover { background: #0369a1; }
  button:disabled { opacity: 0.5; cursor: wait; }
  select, textarea, input[type="text"], input[type="number"] {
    width: 100%;
    background: #0d121b;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 12.5px;
  }
  label {
    display: block;
    font-size: 12px;
    color: var(--muted);
    margin: 10px 0 4px;
  }
  canvas {
    width: 100%;
    height: 210px;
    background: #0c1018;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
  }
  .ab-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 14px;
  }
  @media (max-width: 720px) {
    .ab-grid { grid-template-columns: 1fr; }
  }
  .out-box {
    background: #0c1018;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    font-family: var(--mono);
    font-size: 12.5px;
  }
  .out-box h3 {
    margin: 0 0 8px;
    font-size: 12px;
    text-transform: uppercase;
    color: var(--muted);
  }
  .gen-tok {
    font-size: 15px;
    font-weight: 600;
    color: var(--good);
    padding: 8px;
    background: #111927;
    border-radius: 4px;
    margin-bottom: 10px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .gen-tok.base { color: var(--warn); }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  th, td {
    text-align: left;
    padding: 5px 6px;
    border-bottom: 1px solid #1d2636;
  }
  th { color: var(--muted); font-weight: 500; }
  .stat-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .stat-tile {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 9px 11px;
    font-family: var(--mono);
  }
  .stat-tile .k { font-size: 11px; color: var(--muted); }
  .stat-tile .v { font-size: 14px; font-weight: 600; color: var(--text); margin-top: 2px; }
  #statusBanner {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--accent);
    margin-top: 10px;
  }
</style>
</head>
<body>
<header>
  <h1>Substrate GPU-to-Pi Weight-Editing Workbench (SUBPATCH1 / 284B INTELLECT-4)</h1>
  <div class="badge-row">
    <div class="badge">Store: <strong>67.91 GB SUBI4ST</strong></div>
    <div class="badge">SHA-256 Lock: <strong id="hdrSha">loading...</strong></div>
    <div class="badge">Engine: <strong>Zero-libc ARMv8.2-A</strong></div>
    <div class="badge">Active Records: <strong id="hdrRecs">0</strong></div>
    <div class="badge">Patch Hits: <strong id="hdrHits">0</strong></div>
  </div>
</header>

<main>
  <div>
    <div class="card">
      <h2>1. Weight-Commit Deck (.subp Overlays)</h2>
      <div class="sub">
        Toggle one or more orthogonal 3rd-surface <code>.subp</code> adapters. The 67.91 GB base
        store remains untouched (<code>O_RDONLY</code>); active overlays stack linearly in RAM
        (<code>W_base + sum alpha_k U_k^T V_k</code>).
      </div>
      <div id="patchList">Loading patches...</div>
      <div class="btn-row">
        <button onclick="selectRecommendedStack()">Select 3-Domain Stack</button>
        <button onclick="clearAllSelection()">Clear All (0.000e+00 Base)</button>
        <button onclick="mergeSelectedPatches()">Merge Selected into 1 .subp</button>
      </div>
    </div>

    <div class="card">
      <h2>2. 3rd-Surface Null-Space Eigenspectrum (L42)</h2>
      <div class="sub" id="specSummary">
        Loading background covariance spectrum C0 = (1/N) K0 K0^T in R^(2048x2048)...
      </div>
      <canvas id="specCanvas" width="400" height="210"></canvas>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>3. Live Raspberry Pi 5 284B Execution &amp; A/B Verification</h2>
      <div class="sub">
        Select a pre-warmed Layer-42 <code>SUBI4KV</code> prefix snapshot (~10-25s live 284B
        execution on Cortex-A76) or run a custom prompt against the selected <code>.subp</code> stack.
      </div>

      <label for="presetSelect">Pre-Warmed 284B Verification Session (Instant KV Prefix)</label>
      <select id="presetSelect" onchange="onPresetChange()"></select>

      <label for="promptBox">Prompt Text</label>
      <textarea id="promptBox" rows="3"></textarea>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
        <div>
          <label for="maxNewInput">Tokens to Generate</label>
          <input type="number" id="maxNewInput" value="6" min="1" max="32">
        </div>
        <div style="display:flex;align-items:flex-end;gap:8px;">
          <button class="primary" id="btnCompare" onclick="runLiveCompare()">Run Live Unpatched vs Patched A/B</button>
          <button id="btnRunPatched" onclick="runSingleMode()">Run Selected Stack Only</button>
        </div>
      </div>

      <div id="statusBanner">Ready.</div>

      <div class="stat-strip" id="telemetryStrip" style="display:none;">
        <div class="stat-tile"><div class="k">First-Step KL(base || edit)</div><div class="v" id="stKl">-</div></div>
        <div class="stat-tile"><div class="k">Max Abs Logit Diff</div><div class="v" id="stMaxd">-</div></div>
        <div class="stat-tile"><div class="k">ARM64 Patch Hits Delta</div><div class="v" id="stPhits">-</div></div>
        <div class="stat-tile"><div class="k">Pi 5 Wall Time</div><div class="v" id="stTime">-</div></div>
      </div>

      <div class="ab-grid">
        <div class="out-box">
          <h3>Unpatched 284B Baseline (CLEAR_PATCHES)</h3>
          <div class="gen-tok base" id="baseGenText">-</div>
          <table>
            <thead><tr><th>Top-5 Next Token</th><th>ID</th><th>Logit</th><th>Prob</th></tr></thead>
            <tbody id="baseTopTable"></tbody>
          </table>
        </div>
        <div class="out-box">
          <h3>Edited 284B Output (Selected .subp Stack)</h3>
          <div class="gen-tok" id="editGenText">-</div>
          <table>
            <thead><tr><th>Top-5 Next Token</th><th>ID</th><th>Logit</th><th>Prob</th></tr></thead>
            <tbody id="editTopTable"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>4. Verified H200 + Pi 5 Hardware Results Ledger</h2>
      <div class="sub">Pre-recorded hardware parity ledger from this appliance's verification suite.</div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Case</th>
              <th>Patch Stack</th>
              <th>Unpatched Pi 5</th>
              <th>Patched Pi 5</th>
              <th>GPU Match</th>
              <th>KL (nats)</th>
            </tr>
          </thead>
          <tbody id="ledgerBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</main>

<script>
let STATE = { patches: [], presets: [], spectrum: null };

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}

async function apiPost(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}

function getSelectedPatches() {
  return Array.from(document.querySelectorAll(".patch-cb:checked")).map(cb => cb.value);
}

function renderPatches() {
  const box = document.getElementById("patchList");
  box.innerHTML = "";
  for (const p of STATE.patches) {
    if (p.name.startsWith("unity_")) continue;
    const div = document.createElement("div");
    div.className = "patch-item";
    const checked = ["wow_peak_u_shared.subp", "dakota_duha.subp", "enterprise_10.subp"].includes(p.name) ? "checked" : "";
    const siteDesc = p.records.map(r => `${r.site_name} L${r.layer}${r.expert >= 0 ? ':E'+r.expert : ''} (r=${r.rank})`).join(", ");
    div.innerHTML = `
      <input type="checkbox" class="patch-cb" value="${p.name}" ${checked}>
      <div class="patch-meta">
        <div class="patch-name">${p.name} <span style="color:var(--accent);font-weight:400;">(${(p.size_bytes/1024).toFixed(1)} KiB)</span></div>
        <div class="patch-detail">${siteDesc} | sha256:${p.sha256.slice(0, 12)}</div>
      </div>
    `;
    box.appendChild(div);
  }
}

function selectRecommendedStack() {
  const rec = new Set(["wow_peak_u_shared.subp", "dakota_duha.subp", "enterprise_10.subp"]);
  document.querySelectorAll(".patch-cb").forEach(cb => { cb.checked = rec.has(cb.value); });
}

function clearAllSelection() {
  document.querySelectorAll(".patch-cb").forEach(cb => { cb.checked = false; });
}

function onPresetChange() {
  const sel = document.getElementById("presetSelect").value;
  const p = STATE.presets.find(x => x.name === sel);
  if (p) {
    document.getElementById("promptBox").value = p.prompt;
    document.getElementById("maxNewInput").value = p.max_new;
  }
}

function drawSpectrum(spec) {
  const c = document.getElementById("specCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!spec || !spec.eigvals_l42 || !spec.eigvals_l42.length) return;

  const ev = spec.eigvals_l42;
  const N = ev.length;
  const nullStart = N - (spec.null_surface_dim || 896);
  const logs = ev.map(v => Math.log10(Math.max(v, 1e-9)));
  const maxL = Math.max(...logs), minL = Math.min(...logs);
  const padL = 42, padR = 14, padT = 18, padB = 28;
  const pw = W - padL - padR, ph = H - padT - padB;

  const xNull = padL + (nullStart / (N - 1)) * pw;
  ctx.fillStyle = "rgba(52, 211, 153, 0.10)";
  ctx.fillRect(xNull, padT, padL + pw - xNull, ph);

  ctx.strokeStyle = "#263044";
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + ph);
  ctx.lineTo(padL + pw, padT + ph);
  ctx.stroke();

  ctx.strokeStyle = "#34d399";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xNull, padT);
  ctx.lineTo(xNull, padT + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const x = padL + (i / (N - 1)) * pw;
    const y = padT + (1 - (logs[i] - minL) / Math.max(maxL - minL, 1e-6)) * ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = "#8b9bb4";
  ctx.font = "11px monospace";
  ctx.fillText("log10(lambda)", 6, 13);
  ctx.fillText("dim 0 (preserved knowledge)", padL + 6, padT + ph + 18);
  ctx.fillStyle = "#34d399";
  ctx.fillText(`3rd Surface (${spec.null_surface_dim} null axes)`, Math.min(xNull + 4, W - 175), padT + 14);
}

function fillTopTable(tbodyId, top5) {
  const tb = document.getElementById(tbodyId);
  tb.innerHTML = "";
  for (const r of (top5 || [])) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${JSON.stringify(r.token)}</td><td>${r.id}</td><td>${r.logit.toFixed(3)}</td><td>${(r.prob*100).toFixed(2)}%</td>`;
    tb.appendChild(tr);
  }
}

async function refreshHealth() {
  const h = await apiGet("/api/health");
  document.getElementById("hdrSha").textContent = h.store_manifest_sha256.slice(0, 16) + "...";
  document.getElementById("hdrRecs").textContent = h.engine_stats.patches;
  document.getElementById("hdrHits").textContent = h.engine_stats.patch_hits;
}

async function runLiveCompare() {
  const btn = document.getElementById("btnCompare");
  btn.disabled = true;
  const preset = document.getElementById("presetSelect").value;
  const prompt = document.getElementById("promptBox").value;
  const max_new = parseInt(document.getElementById("maxNewInput").value || "6", 10);
  const patches = getSelectedPatches();
  document.getElementById("statusBanner").textContent = `Running live 284B A/B on Pi 5 (${patches.length} .subp file(s))...`;
  try {
    const res = await apiPost("/api/compare", { preset, prompt, max_new, patches });
    document.getElementById("baseGenText").textContent = JSON.stringify(res.baseline.generated_text);
    document.getElementById("editGenText").textContent = JSON.stringify(res.patched.generated_text);
    fillTopTable("baseTopTable", res.baseline.top5);
    fillTopTable("editTopTable", res.patched.top5);
    document.getElementById("telemetryStrip").style.display = "grid";
    document.getElementById("stKl").textContent = res.kl_nats.toFixed(5) + " nats";
    document.getElementById("stMaxd").textContent = res.max_abs_logit_diff.toExponential(3);
    document.getElementById("stPhits").textContent = "+" + res.patched.patch_hits_delta;
    document.getElementById("stTime").textContent = res.total_seconds.toFixed(2) + " s";
    document.getElementById("statusBanner").textContent = `Completed live Pi 5 284B A/B (${res.used_kv_snapshot ? 'instant SUBI4KV prefix' : 'cold prefill'}).`;
    await refreshHealth();
  } catch (e) {
    document.getElementById("statusBanner").textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function runSingleMode() {
  const btn = document.getElementById("btnRunPatched");
  btn.disabled = true;
  const preset = document.getElementById("presetSelect").value;
  const prompt = document.getElementById("promptBox").value;
  const max_new = parseInt(document.getElementById("maxNewInput").value || "6", 10);
  const patches = getSelectedPatches();
  document.getElementById("statusBanner").textContent = `Executing 284B on Pi 5 with ${patches.length} active patch(es)...`;
  try {
    const res = await apiPost("/api/run", { preset, prompt, max_new, patches });
    document.getElementById("editGenText").textContent = JSON.stringify(res.generated_text);
    fillTopTable("editTopTable", res.top5);
    document.getElementById("statusBanner").textContent = `Done in ${res.seconds.toFixed(2)}s (patch_hits +${res.patch_hits_delta}).`;
    await refreshHealth();
  } catch (e) {
    document.getElementById("statusBanner").textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function mergeSelectedPatches() {
  const patches = getSelectedPatches();
  if (patches.length < 2) {
    alert("Select at least 2 .subp patches to merge.");
    return;
  }
  const out_name = "merged_custom_stack.subp";
  const res = await apiPost("/api/merge", { patches, out_name });
  document.getElementById("statusBanner").textContent = `Merged ${patches.length} files -> ${res.out_name} (${(res.file_size/1024).toFixed(1)} KiB, ${res.n_records} records).`;
  const pResp = await apiGet("/api/patches");
  STATE.patches = pResp.patches;
  renderPatches();
}

async function init() {
  await refreshHealth();
  const [pResp, prResp, spResp] = await Promise.all([
    apiGet("/api/patches"),
    apiGet("/api/presets"),
    apiGet("/api/spectrum"),
  ]);
  STATE.patches = pResp.patches;
  STATE.presets = prResp.presets;
  STATE.spectrum = spResp;
  renderPatches();

  const sel = document.getElementById("presetSelect");
  sel.innerHTML = "";
  for (const pr of STATE.presets) {
    const opt = document.createElement("option");
    opt.value = pr.name;
    opt.textContent = `${pr.name} — ${pr.prompt.slice(0, 72)}${pr.prompt.length > 72 ? '...' : ''}`;
    sel.appendChild(opt);
  }
  const customOpt = document.createElement("option");
  customOpt.value = "__custom__";
  customOpt.textContent = "[Custom Prompt — Full Cold Prefill on Pi 5]";
  sel.appendChild(customOpt);
  if (STATE.presets.length) onPresetChange();

  if (spResp.summary) {
    const s = spResp.summary;
    document.getElementById("specSummary").textContent =
      `L42 Shared FFN (${s.n_samples} bg tokens): 95% background energy lives in top ${s.dim_95pct_energy}/2048 axes; ` +
      `${s.null_surface_dim}-dim 3rd surface blocks ${(s.background_energy_blocked_ratio*100).toFixed(2)}% of background interference.`;
    drawSpectrum(spResp);
  }

  const lb = document.getElementById("ledgerBody");
  lb.innerHTML = "";
  for (const row of (prResp.verified_ledger || [])) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.name}</td>
      <td>${row.patches_loaded.join(" + ")}</td>
      <td>${JSON.stringify(row.pi5_base_text)}</td>
      <td style="color:var(--good);font-weight:600;">${JSON.stringify(row.pi5_patched_text)}</td>
      <td>${row.pi5_vs_gpu_full_seq_match ? 'EXACT' : (row.pi5_vs_gpu_first_token_match ? 'TOP-1' : 'DIFF')}</td>
      <td>${row.first_step_kl_nats.toFixed(5)}</td>
    `;
    lb.appendChild(tr);
  }
}

init();
</script>
</body>
</html>
"""


class WorkbenchState:
    def __init__(
        self,
        *,
        engine_bin: Path,
        store_path: Path,
        tokenizer_path: Path,
        edit_dir: Path,
        cache_mib: int = 2048,
        prefill_batch: int = 64,
    ) -> None:
        self.store_path = store_path
        self.edit_dir = edit_dir
        self.patches_dir = edit_dir / "patches"
        self.kv_dir = edit_dir / "kv_cache"
        self.tmp_dir = edit_dir / "wb_tmp"
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        self.kv_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.tok = load_tokenizer(tokenizer_path)
        self.bind = subp.read_store_binding(store_path)
        self.lock = threading.Lock()
        self.engine = Pi5PipeEngine(
            engine_bin,
            store_path,
            cache_mib=cache_mib,
            prefill_batch=prefill_batch,
            max_seq=256,
            kv_f32=True,
        )

    def list_patches(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        site_names = {
            subp.SITE_SHARED_DOWN: "SITE_SHARED_DOWN",
            subp.SITE_ROUTED_DOWN: "SITE_ROUTED_DOWN",
            subp.SITE_ROUTER_BIAS: "SITE_ROUTER_BIAS",
        }
        for pf in sorted(self.patches_dir.glob("*.subp")):
            raw = pf.read_bytes()
            hdr, recs, meta = subp.load_subpatch(pf, store_path=self.store_path)
            items.append(
                {
                    "name": pf.name,
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "metadata": meta,
                    "records": [
                        {
                            "site_type": int(r.site_type),
                            "site_name": site_names.get(int(r.site_type), str(r.site_type)),
                            "layer": int(r.layer),
                            "expert": int(r.expert),
                            "rank": int(r.rank),
                            "alpha": float(r.alpha),
                        }
                        for r in recs
                    ],
                }
            )
        return items

    def get_presets_and_ledger(self) -> dict[str, Any]:
        h200_p = self.edit_dir / "alphaedit_h200_results.json"
        pi5_p = self.edit_dir / "pi5_284b_edit_verification.json"
        presets: list[dict[str, Any]] = []
        if h200_p.exists():
            hd = json.loads(h200_p.read_text(encoding="utf-8"))
            for c in hd.get("pi5_verification_cases", []):
                kv_f = self.kv_dir / f"{c['name']}.kv"
                presets.append(
                    {
                        "name": c["name"],
                        "prompt": c["prompt"],
                        "prompt_ids": c["prompt_ids"],
                        "max_new": c["max_new"],
                        "recommended_patch": c["patch"],
                        "has_kv_snapshot": kv_f.exists(),
                    }
                )
        ledger = []
        if pi5_p.exists():
            pd = json.loads(pi5_p.read_text(encoding="utf-8"))
            ledger = pd.get("cases", [])
        return {"presets": presets, "verified_ledger": ledger}

    def get_spectrum(self) -> dict[str, Any]:
        npz_p = self.edit_dir / "l42_third_surface_spectrum.npz"
        h200_p = self.edit_dir / "alphaedit_h200_results.json"
        summary = None
        null_dim = 896
        if h200_p.exists():
            hd = json.loads(h200_p.read_text(encoding="utf-8"))
            summary = hd.get("suite1_third_surface", {}).get("layer42_shared")
            if summary:
                null_dim = int(summary.get("null_surface_dim", 896))
        eig42: list[float] = []
        if npz_p.exists():
            z = np.load(npz_p)
            eig42 = [float(x) for x in z["eigvals_l42"]]
        return {"summary": summary, "null_surface_dim": null_dim, "eigvals_l42": eig42}

    def _resolve_prompt(self, preset_name: str, prompt_text: str) -> tuple[list[int], Path | None]:
        pr_map = {p["name"]: p for p in self.get_presets_and_ledger()["presets"]}
        if preset_name in pr_map and pr_map[preset_name]["prompt"] == prompt_text:
            pids = [int(x) for x in pr_map[preset_name]["prompt_ids"]]
            kv_p = self.kv_dir / f"{preset_name}.kv"
            if kv_p.exists():
                return pids, kv_p
        ids = [0] + [int(x) for x in self.tok.encode(prompt_text, add_special_tokens=False).ids]
        return ids, None

    def _exec_single_locked(
        self,
        pids: list[int],
        kv_path: Path | None,
        max_new: int,
        patch_names: list[str],
        tag: str,
    ) -> tuple[dict[str, Any], np.ndarray]:
        t0 = time.time()
        self.engine.clear_patches()
        st0 = self.engine.stats()
        active_recs = 0
        for pname in patch_names:
            pf = (self.patches_dir / Path(pname).name).resolve()
            if not pf.exists():
                raise FileNotFoundError(f"Unknown patch {pname}")
            _, active_recs, _ = self.engine.load_patch(pf)

        lg_file = self.tmp_dir / f"{tag}_logits.f32"
        if kv_path is not None and len(pids) >= 2:
            last_tok = pids[-1]
            self.engine.load_kv(kv_path)
            self.engine.cmd(f"GEN 1 {last_tok}")
            logits = self.engine.dump_logits(lg_file)
            gen_ids, _ = self.engine.gen_from_kv(kv_path, last_tok, max_new)
        else:
            # Cold run: prefill pids[:-1] into temp KV snapshot so we get both first-step logits and max_new tokens
            tmp_kv = self.tmp_dir / "custom_live.kv"
            self.engine.reset()
            if len(pids) > 1:
                self.engine.prefill_only(pids[:-1])
            self.engine.save_kv(tmp_kv)
            last_tok = pids[-1]
            self.engine.cmd(f"GEN 1 {last_tok}")
            logits = self.engine.dump_logits(lg_file)
            gen_ids, _ = self.engine.gen_from_kv(tmp_kv, last_tok, max_new)

        st1 = self.engine.stats()
        dt = time.time() - t0
        return (
            {
                "patches": patch_names,
                "active_records": active_recs,
                "generated_ids": gen_ids,
                "generated_text": self.tok.decode(gen_ids),
                "top5": logit_metrics(logits, self.tok)["top5"],
                "patch_hits_delta": int(st1["patch_hits"] - st0["patch_hits"]),
                "seconds": round(dt, 3),
            },
            logits,
        )

    def run_once(self, preset: str, prompt: str, max_new: int, patches: list[str]) -> dict[str, Any]:
        pids, kv_p = self._resolve_prompt(preset, prompt)
        with self.lock:
            res, _ = self._exec_single_locked(pids, kv_p, max_new, patches, "single")
            res["used_kv_snapshot"] = kv_p is not None
            return res

    def run_compare(self, preset: str, prompt: str, max_new: int, patches: list[str]) -> dict[str, Any]:
        t0 = time.time()
        pids, kv_p = self._resolve_prompt(preset, prompt)
        with self.lock:
            # If custom prompt without cached KV, prefill pids[:-1] once unpatched and reuse for both A and B!
            ephemeral_kv = kv_p
            if ephemeral_kv is None and len(pids) >= 2:
                ephemeral_kv = self.tmp_dir / "compare_custom.kv"
                self.engine.clear_patches()
                self.engine.reset()
                self.engine.prefill_only(pids[:-1])
                self.engine.save_kv(ephemeral_kv)

            base_res, base_lg = self._exec_single_locked(pids, ephemeral_kv, max_new, [], "cmp_base")
            edit_res, edit_lg = self._exec_single_locked(pids, ephemeral_kv, max_new, patches, "cmp_edit")
            kl_val, maxd_val = kl_and_maxdiff(base_lg, edit_lg)
            return {
                "used_kv_snapshot": kv_p is not None,
                "baseline": base_res,
                "patched": edit_res,
                "kl_nats": kl_val,
                "max_abs_logit_diff": maxd_val,
                "total_seconds": round(time.time() - t0, 3),
            }

    def merge_patches(self, patch_names: list[str], out_name: str) -> dict[str, Any]:
        safe_out = Path(out_name).name
        if not safe_out.endswith(".subp"):
            safe_out += ".subp"
        all_recs: list[subp.PatchRecord] = []
        for pname in patch_names:
            pf = self.patches_dir / Path(pname).name
            _, recs, _ = subp.load_subpatch(pf, store_path=self.store_path)
            all_recs.extend(recs)
        out_p = self.patches_dir / safe_out
        res = subp.pack_subpatch(
            out_p,
            all_recs,
            store_path=self.store_path,
            metadata={"merged_from": patch_names},
        )
        res["out_name"] = safe_out
        return res


def make_handler(state: WorkbenchState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    raw = WORKBENCH_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif path == "/api/health":
                    with state.lock:
                        st = state.engine.stats()
                    self._send_json(
                        {
                            "ok": True,
                            "store_path": str(state.store_path),
                            "store_manifest_sha256": state.bind["manifest_sha256_hex"],
                            "engine_stats": st,
                        }
                    )
                elif path == "/api/patches":
                    self._send_json({"patches": state.list_patches()})
                elif path == "/api/presets":
                    self._send_json(state.get_presets_and_ledger())
                elif path == "/api/spectrum":
                    self._send_json(state.get_spectrum())
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if path == "/api/run":
                    out = state.run_once(
                        preset=str(payload.get("preset", "")),
                        prompt=str(payload.get("prompt", "")),
                        max_new=max(1, min(32, int(payload.get("max_new", 6)))),
                        patches=list(payload.get("patches", [])),
                    )
                    self._send_json(out)
                elif path == "/api/compare":
                    out = state.run_compare(
                        preset=str(payload.get("preset", "")),
                        prompt=str(payload.get("prompt", "")),
                        max_new=max(1, min(32, int(payload.get("max_new", 6)))),
                        patches=list(payload.get("patches", [])),
                    )
                    self._send_json(out)
                elif path == "/api/merge":
                    out = state.merge_patches(
                        patch_names=list(payload.get("patches", [])),
                        out_name=str(payload.get("out_name", "merged_stack.subp")),
                    )
                    self._send_json(out)
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Substrate Live GPU-to-Pi Weight-Editing Workbench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--engine", type=Path, default=ROOT / "build" / "intellect4-pi5")
    ap.add_argument(
        "--store",
        type=Path,
        default=Path("/home/christian/substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store"),
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/home/christian/substrate-pi5-v2/intellect4/tokenizer/tokenizer.json"),
    )
    ap.add_argument("--edit-dir", type=Path, default=ROOT / "edit_out")
    ap.add_argument("--cache-mib", type=int, default=2048)
    ap.add_argument("--prefill-batch", type=int, default=64)
    args = ap.parse_args()

    state = WorkbenchState(
        engine_bin=args.engine,
        store_path=args.store,
        tokenizer_path=args.tokenizer,
        edit_dir=args.edit_dir,
        cache_mib=args.cache_mib,
        prefill_batch=args.prefill_batch,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[Workbench] Listening on http://{args.host}:{args.port} (store SHA-256 {state.bind['manifest_sha256_hex'][:16]}...)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        state.engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
