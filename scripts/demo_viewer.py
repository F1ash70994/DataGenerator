#!/usr/bin/env python3
"""Lightweight, high-speed web inspector for Full-Duplex datasets AND reference Voice Banks.

Performance optimizations for remote servers / SSH port forwarding:
  - Automatic on-the-fly MP3 compression (ffmpeg libmp3lame with `-joint_stereo 0` for strict
    L/R separation, or soundfile native MP3 fallback) shrinking transfer size by ~8x-10x,
    with a one-click UI toggle back to lossless WAV.
  - Thread-safe in-memory LRU audio cache + background pre-warming for Voice Bank clips.
  - Full RFC 7233 HTTP Range (206) + ETag + Cache-Control support for instant seeking & browser caching.
  - Cached JSONL / voice bank metadata (avoids repeated NFS directory/WAV scans) + GZip for JSON APIs.

Run on the server:
  # 1) 试听参考音色库
  ./envs/datagen/bin/python scripts/demo_viewer.py --voices configs/voices.local.jsonl --port 17860

  # 2) 试听全双工数据集（若有 configs/voices.local.jsonl 会自动附带音色库页签）
  ./envs/datagen/bin/python scripts/demo_viewer.py --dir outputs/trial10 --port 17860

Then forward the port from your local Mac:
  ssh -L 17860:127.0.0.1:17860 <user>@<SERVER_IP>
and open http://127.0.0.1:17860 in your local browser.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import threading
import time
import wave
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DataGenerator · Full-Duplex & Voice Bank Inspector</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --user: #38bdf8; --asst: #a78bfa;
    --noise: #f59e0b; --danger: #f43f5e; --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
  header { padding: 12px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 16px; background: var(--panel-2); flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .header-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .tabs { display: flex; gap: 6px; background: var(--bg); padding: 4px; border-radius: 8px; border: 1px solid var(--border); }
  .tab-btn { padding: 6px 12px; border-radius: 6px; border: none; background: transparent; color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer; display: flex; align-items: center; gap: 6px; }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { background: rgba(56,189,248,0.18); color: #7dd3fc; }
  .tab-count { font-size: 11px; padding: 1px 6px; border-radius: 999px; background: rgba(148,163,184,0.18); }
  .sub { color: var(--muted); font-size: 12px; }
  .view-panel { display: none; flex: 1; min-height: 0; }
  .view-panel.active { display: flex; }
  .layout { display: grid; grid-template-columns: 320px 1fr; flex: 1; min-height: 0; width: 100%; }
  .sidebar { border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; background: var(--panel-2); }
  .filters { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  .filter-row { display: flex; gap: 6px; align-items: center; }
  .filter-summary { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); }
  .pattern-desc { font-size: 11px; line-height: 1.45; color: #cbd5e1; background: rgba(30,41,59,0.8); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; display: none; }
  .pattern-desc strong { color: #7dd3fc; }
  .filters select, .filters input, .voice-toolbar select, .voice-toolbar input, .header-select { padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; }
  .filters select, .filters input, .voice-toolbar select, .voice-toolbar input { width: 100%; }
  .sample-list { overflow-y: auto; flex: 1; padding: 6px; }
  .sample-item { padding: 10px; border-radius: 8px; cursor: pointer; margin-bottom: 6px; border: 1px solid transparent; background: rgba(30,41,59,0.55); }
  .sample-item:hover { border-color: var(--border); }
  .sample-item.active { border-color: var(--user); background: rgba(56,189,248,0.12); }
  .sample-item .top { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }
  .sample-item .meta { margin-top: 4px; font-size: 11px; color: var(--muted); display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 11px; background: #334155; color: #e2e8f0; }
  .badge.ok { background: rgba(16,185,129,0.2); color: #34d399; }
  .badge.warn { background: rgba(244,63,94,0.2); color: #fb7185; }
  .badge.user { background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .badge.assistant { background: rgba(167,139,250,0.22); color: #c4b5fd; }
  .main { overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #f8fafc; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .meta-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; font-size: 12px; }
  .kv { background: var(--panel-2); padding: 8px 10px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { margin-top: 2px; font-weight: 600; word-break: break-all; }
  .players { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .player-box { background: var(--panel-2); padding: 10px 12px; border-radius: 8px; }
  .player-box label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  audio { width: 100%; height: 36px; }
  .channel-btns { display: flex; gap: 6px; margin-top: 8px; }
  .btn { padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; cursor: pointer; }
  .btn:hover { border-color: #64748b; }
  .btn.active { border-color: var(--user); background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .timeline-wrap { position: relative; background: var(--panel-2); border-radius: 8px; padding: 12px; border: 1px solid var(--border); }
  .lane { display: grid; grid-template-columns: 88px 1fr; align-items: center; gap: 10px; margin-bottom: 10px; }
  .lane:last-child { margin-bottom: 0; }
  .lane-label { font-size: 12px; font-weight: 600; color: var(--muted); }
  .lane-track { position: relative; height: 34px; background: rgba(51,65,85,0.35); border-radius: 6px; overflow: hidden; }
  .ev-block { position: absolute; top: 4px; height: 26px; border-radius: 4px; font-size: 11px; line-height: 26px; padding: 0 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; color: #0f172a; font-weight: 600; }
  .ev-block.user { background: var(--user); }
  .ev-block.assistant { background: var(--asst); }
  .ev-block.noise { background: var(--noise); }
  .ev-block.bystander { background: #2dd4bf; }
  .ev-block.interrupted { border-right: 3px solid var(--danger); opacity: 0.92; }
  .ev-block.hold { background: repeating-linear-gradient(45deg, rgba(148,163,184,0.25), rgba(148,163,184,0.25) 6px, transparent 6px, transparent 12px); color: var(--text); border: 1px dashed #64748b; }
  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: #fb7185; pointer-events: none; z-index: 10; display: none; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .cut-tail { color: #fb7185; text-decoration: line-through; opacity: 0.75; }
  pre { margin: 0; background: var(--panel-2); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 11px; max-height: 360px; }

  /* Voice Bank View */
  .voices-wrap { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; width: 100%; }
  .voice-toolbar { display: grid; grid-template-columns: 160px 160px 160px 1fr; gap: 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .voice-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }
  .voice-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; }
  .voice-card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .voice-id { font-size: 15px; font-weight: 700; color: #f8fafc; }
  .voice-badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .voice-field { background: var(--panel-2); border-radius: 6px; padding: 8px 10px; font-size: 12px; line-height: 1.5; }
  .voice-field .k { color: var(--muted); font-size: 11px; margin-bottom: 2px; }
  .voice-path { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted); word-break: break-all; }

  @media (max-width: 900px) {
    .layout { grid-template-columns: 1fr; }
    .players { grid-template-columns: 1fr; }
    .voice-toolbar { grid-template-columns: 1fr 1fr; }
    .voice-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>DataGenerator · Full-Duplex & Voice Bank Inspector</h1>
    <div class="sub" id="summaryBar">Loading...</div>
  </div>
  <div class="header-right">
    <select id="audioFormatSelect" class="header-select" onchange="onAudioFormatChange()" title="切换音频传输模式">
      <option value="fast">极速模式 (MP3 · 省 ~10x 流量)</option>
      <option value="wav">无损模式 (原始 WAV)</option>
    </select>
    <div class="tabs">
      <button class="tab-btn active" id="tabDataset" onclick="switchTab('dataset')">
        样本检视 <span class="tab-count" id="datasetCount">0</span>
      </button>
      <button class="tab-btn" id="tabVoices" onclick="switchTab('voices')">
        音色库试听 <span class="tab-count" id="voicesCount">0</span>
      </button>
    </div>
    <button class="btn" onclick="reloadAll(true)">刷新</button>
  </div>
</header>

<div class="view-panel active" id="viewDataset">
  <div class="layout">
    <aside class="sidebar">
      <div class="filters">
        <select id="categoryFilter" onchange="onCategoryChange()">
          <option value="">全部大类 (5大类 · 10类)</option>
        </select>
        <select id="patternFilter" onchange="onPatternChange()">
          <option value="">全部类型 (10类)</option>
        </select>
        <div class="filter-row">
          <select id="langFilter" onchange="renderList(true)">
            <option value="">全部语言 (ZH + EN)</option>
            <option value="zh">中文 (zh)</option>
            <option value="en">英文 (en)</option>
          </select>
          <button class="btn" onclick="resetDatasetFilters()" title="重置全部筛选条件" style="white-space:nowrap">重置</button>
        </div>
        <input id="searchBox" placeholder="搜索 sample_id / 文本..." oninput="renderList(false)" />
        <div class="pattern-desc" id="patternDescBox"></div>
        <div class="filter-summary">
          <span id="filteredCountText">显示 0 / 0 条</span>
        </div>
      </div>
      <div class="sample-list" id="sampleList"></div>
    </aside>

    <main class="main" id="detailArea">
      <div class="card">左侧选择一条样本开始查看时间轴与试听。</div>
    </main>
  </div>
</div>

<div class="view-panel" id="viewVoices">
  <div class="voices-wrap">
    <div class="voice-toolbar">
      <select id="vLangFilter" onchange="renderVoices()">
        <option value="">全部语言 (ZH + EN)</option>
        <option value="zh">中文 (zh)</option>
        <option value="en">英文 (en)</option>
      </select>
      <select id="vRoleFilter" onchange="renderVoices()">
        <option value="">全部角色</option>
        <option value="assistant">助手 (assistant)</option>
        <option value="user">用户 (user)</option>
      </select>
      <select id="vGenderFilter" onchange="renderVoices()">
        <option value="">全部性别</option>
        <option value="female">女声 (female)</option>
        <option value="male">男声 (male)</option>
      </select>
      <input id="vSearchBox" placeholder="搜索 voice_id / 文本 / 风格描述..." oninput="renderVoices()" />
    </div>
    <div id="voicesSummary" class="sub"></div>
    <div class="voice-grid" id="voiceGrid"></div>
  </div>
</div>

<script>
const PATTERN_CATEGORIES = [
  {
    id: "turn_taking",
    label: "正常低延迟轮转",
    patterns: [
      {
        key: "low_latency_turn",
        label: "正常低延迟轮转",
        ratio: "11%",
        desc: "用户与助手自然交替，极低轮转间隔（150~400ms），作为基线对话。",
      },
    ],
  },
  {
    id: "barge_in",
    label: "有效打断 (Barge-in)",
    patterns: [
      {
        key: "barge_in_correction",
        label: "纠错打断",
        ratio: "11%",
        desc: "助手说到一半，用户中途插话纠正/改口，助手经真实反应延迟（150~350ms）后平滑淡出截断，立刻按新信息回应。",
      },
      {
        key: "barge_in_pivot",
        label: "追问/切题打断",
        ratio: "9%",
        desc: "助手长段介绍中途，用户插话追问细节或直接切换话题，助手截断并顺着新问题回答。",
      },
      {
        key: "barge_in_stop",
        label: "叫停打断",
        ratio: "5%",
        desc: "助手播报/解释中途，用户直接喊停（如“停一下不用念了”），助手立刻截断并极简确认停止。",
      },
    ],
  },
  {
    id: "anti_false_interrupt",
    label: "防抢话 / 抗误打断",
    patterns: [
      {
        key: "user_hesitation_hold",
        label: "用户句中犹豫 (Hold)",
        ratio: "13%",
        desc: "用户说到一半停顿思考 650~1450ms 再继续说完，助手在停顿期间保持静音不抢话。",
      },
      {
        key: "user_backchannel",
        label: "用户倾听附和",
        ratio: "10%",
        desc: "助手完整回复中途，用户轨道叠加“嗯 / 明白 / uh-huh”等短反馈，助手不被打断、继续说完。",
      },
      {
        key: "noise_interference",
        label: "非人声噪声抗误打断",
        ratio: "6%",
        desc: "助手说话中途，用户麦克风轨道叠加 250~650ms 瞬态环境噪声，助手不受干扰继续说完。",
      },
      {
        key: "bystander_during_assistant",
        label: "背景人声抗误打断",
        ratio: "7%",
        desc: "助手说话中途，用户麦克风混入 1~2 名旁人无关交谈，助手不误停止、完整说完。",
      },
    ],
  },
  {
    id: "target_speaker",
    label: "专注用户语音 (Target Speaker)",
    patterns: [
      {
        key: "bystander_during_user",
        label: "用户说话时背景人声干扰",
        ratio: "7%",
        desc: "用户提问时，用户麦克风混入 1~2 名旁人无关交谈，助手精准聚焦目标用户并仅回答用户问题。",
      },
    ],
  },
  {
    id: "active_listening",
    label: "主动倾听与礼让",
    patterns: [
      {
        key: "assistant_backchannel",
        label: "助手主动附和",
        ratio: "5%",
        desc: "用户较长叙述中途，助手主动插入“嗯嗯 / mm-hmm”等低音量倾听反馈，等用户说完再正式回复。",
      },
      {
        key: "double_start",
        label: "同时开口礼让",
        ratio: "3%",
        desc: "助手与用户几乎同时开口（错开 20~180ms），助手在 250~550ms 内主动淡出礼让，听完用户再答复。",
      },
    ],
  },
  {
    id: "mixed_long",
    label: "复合长对话",
    patterns: [
      {
        key: "multi_turn_mixed",
        label: "多轮混合全双工",
        ratio: "13%",
        desc: "单段 6 轮对话内同时串联多种现象（如先 user_hesitation → 再 user_backchannel → 再 barge_in_pivot）。",
      },
    ],
  },
];

const PATTERN_META = {};
for (const cat of PATTERN_CATEGORIES) {
  for (const p of cat.patterns) {
    PATTERN_META[p.key] = { ...p, categoryId: cat.id, categoryLabel: cat.label };
  }
}

function getPatternInfo(key) {
  return PATTERN_META[key] || { key, label: key, ratio: "-", desc: "", categoryId: "other", categoryLabel: "其他" };
}

function rebuildPatternFilters() {
  const counts = {};
  for (const s of ALL_SAMPLES) {
    counts[s.pattern] = (counts[s.pattern] || 0) + 1;
  }

  const cSel = document.getElementById("categoryFilter");
  const prevCat = cSel.value;
  const catOptions = [`<option value="">全部大类 (5大类 · 10类 · 共 ${ALL_SAMPLES.length} 条)</option>`];
  for (const cat of PATTERN_CATEGORIES) {
    const catCount = cat.patterns.reduce((acc, p) => acc + (counts[p.key] || 0), 0);
    catOptions.push(`<option value="${cat.id}">${cat.label} (${catCount})</option>`);
  }
  const extraKeys = Object.keys(counts).filter(k => !PATTERN_META[k]).sort();
  if (extraKeys.length > 0) {
    const extraCount = extraKeys.reduce((acc, k) => acc + counts[k], 0);
    catOptions.push(`<option value="other">其他 (${extraCount})</option>`);
  }
  cSel.innerHTML = catOptions.join("");
  cSel.value = [...cSel.options].some(o => o.value === prevCat) ? prevCat : "";

  populatePatternOptions();
}

function populatePatternOptions() {
  const counts = {};
  for (const s of ALL_SAMPLES) {
    counts[s.pattern] = (counts[s.pattern] || 0) + 1;
  }
  const cf = document.getElementById("categoryFilter").value;
  const pSel = document.getElementById("patternFilter");
  const prevPat = pSel.value;

  const groups = cf
    ? PATTERN_CATEGORIES.filter(c => c.id === cf)
    : PATTERN_CATEGORIES;

  const visibleTotal = cf
    ? groups.reduce((acc, c) => acc + c.patterns.reduce((a, p) => a + (counts[p.key] || 0), 0), 0)
    : ALL_SAMPLES.length;

  let html = `<option value="">${cf ? "该大类全部类型" : "全部类型 (10类)"} (${visibleTotal})</option>`;
  for (const cat of groups) {
    const opts = cat.patterns.map(p => {
      const cnt = counts[p.key] || 0;
      return `<option value="${p.key}">${p.label} · ${p.key} [${p.ratio}] (${cnt})</option>`;
    }).join("");
    html += `<optgroup label="${cat.label}">${opts}</optgroup>`;
  }

  const extraKeys = Object.keys(counts).filter(k => !PATTERN_META[k]).sort();
  if (extraKeys.length > 0 && (!cf || cf === "other")) {
    const opts = extraKeys.map(k => `<option value="${k}">${k} (${counts[k]})</option>`).join("");
    html += `<optgroup label="其他">${opts}</optgroup>`;
  }

  pSel.innerHTML = html;
  pSel.value = [...pSel.options].some(o => o.value === prevPat) ? prevPat : "";
  updatePatternDescBox();
}

function updatePatternDescBox() {
  const pf = document.getElementById("patternFilter").value;
  const cf = document.getElementById("categoryFilter").value;
  const box = document.getElementById("patternDescBox");
  if (pf && PATTERN_META[pf]) {
    const info = PATTERN_META[pf];
    box.style.display = "block";
    box.innerHTML = `<strong>${escapeHtml(info.categoryLabel)} · ${escapeHtml(info.label)}</strong>（默认占比 ${info.ratio}）<br/>${escapeHtml(info.desc)}`;
  } else if (cf) {
    const cat = PATTERN_CATEGORIES.find(c => c.id === cf);
    if (cat) {
      box.style.display = "block";
      box.innerHTML = `<strong>${escapeHtml(cat.label)}</strong>：包含 ${cat.patterns.map(p => escapeHtml(p.label)).join(" / ")}`;
    } else {
      box.style.display = "none";
    }
  } else {
    box.style.display = "none";
  }
}

function onCategoryChange() {
  populatePatternOptions();
  renderList(true);
}

function onPatternChange() {
  updatePatternDescBox();
  renderList(true);
}

function resetDatasetFilters() {
  document.getElementById("categoryFilter").value = "";
  document.getElementById("patternFilter").value = "";
  document.getElementById("langFilter").value = "";
  document.getElementById("searchBox").value = "";
  populatePatternOptions();
  renderList(true);
}

let ALL_SAMPLES = [];
let ALL_VOICES = [];
let DATASET_META = {};
let VOICES_META = {};
let AUDIO_MODE = "fast";
let ENCODER_LABEL = "wav";
let CURRENT = null;
let CURRENT_TAB = "dataset";
let INITIALIZED_TAB = false;
let AUDIO_CTX = null;
let STEREO_NODE = null;
let STEREO_GAINS = null;
let STEREO_MODE = "both";

function switchTab(tab) {
  CURRENT_TAB = tab;
  document.getElementById("tabDataset").classList.toggle("active", tab === "dataset");
  document.getElementById("tabVoices").classList.toggle("active", tab === "voices");
  document.getElementById("viewDataset").classList.toggle("active", tab === "dataset");
  document.getElementById("viewVoices").classList.toggle("active", tab === "voices");
  updateSummaryBar();
}

function onAudioFormatChange() {
  AUDIO_MODE = document.getElementById("audioFormatSelect").value;
  renderVoices();
  if (CURRENT) {
    selectSample(CURRENT.sample_id);
  }
}

function pauseOtherAudios(activeEl) {
  document.querySelectorAll("audio").forEach(a => {
    if (a !== activeEl && !a.paused) {
      a.pause();
    }
  });
}

function updateSummaryBar() {
  const parts = [];
  if (DATASET_META.data_dir) {
    parts.push(`数据集: ${DATASET_META.data_dir} (${ALL_SAMPLES.length} 条)`);
  }
  if (VOICES_META.voices_source) {
    parts.push(`音色库: ${VOICES_META.voices_source} (${ALL_VOICES.length} 个音色)`);
  }
  parts.push(`音频引擎: ${ENCODER_LABEL}`);
  document.getElementById("summaryBar").textContent = parts.join("  |  ");
}

async function reloadAll(forceRefresh = false) {
  await Promise.all([loadSamples(forceRefresh), loadVoices(forceRefresh)]);
  if (!INITIALIZED_TAB) {
    INITIALIZED_TAB = true;
    if (ALL_SAMPLES.length === 0 && ALL_VOICES.length > 0) {
      switchTab("voices");
    } else {
      switchTab("dataset");
    }
  } else {
    updateSummaryBar();
  }
}

async function loadSamples(forceRefresh = false) {
  const url = forceRefresh ? `/api/samples?refresh=1&t=${Date.now()}` : `/api/samples?t=${Date.now()}`;
  const res = await fetch(url, { cache: "no-store" });
  const data = await res.json();
  DATASET_META = data;
  if (data.encoder) ENCODER_LABEL = data.encoder;
  ALL_SAMPLES = data.samples || [];
  document.getElementById("datasetCount").textContent = ALL_SAMPLES.length;

  rebuildPatternFilters();
  renderList(false);
  if (ALL_SAMPLES.length === 0) {
    document.getElementById("detailArea").innerHTML =
      `<div class="card">当前未加载全双工数据集（可用 <code>--dir outputs/trial10</code> 启动）。如只需试听参考音色，请切换到右上角「音色库试听」页签。</div>`;
  } else if (!CURRENT) {
    selectSample(ALL_SAMPLES[0].sample_id);
  }
}

async function loadVoices(forceRefresh = false) {
  const res = await fetch(forceRefresh ? "/api/voices?refresh=1" : "/api/voices");
  const data = await res.json();
  VOICES_META = data;
  if (data.encoder) ENCODER_LABEL = data.encoder;
  ALL_VOICES = data.voices || [];
  document.getElementById("voicesCount").textContent = ALL_VOICES.length;
  renderVoices();
}

function renderVoices() {
  const lf = document.getElementById("vLangFilter").value;
  const rf = document.getElementById("vRoleFilter").value;
  const gf = document.getElementById("vGenderFilter").value;
  const q = document.getElementById("vSearchBox").value.trim().toLowerCase();

  const items = ALL_VOICES.filter(v => {
    if (lf && v.language !== lf) return false;
    if (rf && v.role_hint !== rf) return false;
    if (gf && v.gender !== gf) return false;
    if (q && !JSON.stringify(v).toLowerCase().includes(q)) return false;
    return true;
  });

  const sumEl = document.getElementById("voicesSummary");
  const grid = document.getElementById("voiceGrid");

  if (ALL_VOICES.length === 0) {
    sumEl.textContent = "未检测到音色库。启动时传入 --voices configs/voices.local.jsonl 或 --voices data/voice_bank 即可试听。";
    grid.innerHTML = "";
    return;
  }

  const readyCount = items.filter(v => v.has_audio).length;
  sumEl.textContent = `来源: ${VOICES_META.voices_source || "-"} | 当前筛选显示 ${items.length} / ${ALL_VOICES.length} 个音色（其中 ${readyCount} 个有音频文件 · 服务端已后台预压缩缓存）`;

  grid.innerHTML = items.map(v => {
    const roleCls = v.role_hint === "assistant" ? "assistant" : (v.role_hint === "user" ? "user" : "");
    const durBadge = v.duration_s != null ? `<span class="badge ok">${v.duration_s.toFixed(2)}s</span>` : "";
    const ver = v.mtime_ns || 0;
    const audioUrl = `/api/voice_audio?voice_id=${encodeURIComponent(v.voice_id)}&fmt=${AUDIO_MODE}&v=${ver}`;
    const audioHtml = v.has_audio
      ? `<audio controls preload="none" src="${audioUrl}" onplay="pauseOtherAudios(this)"></audio>`
      : `<div class="sub" style="color:#fb7185">未找到对应 WAV 文件（请检查 ref_audio_path 或运行 build_voice_bank.py）</div>`;

    return `
      <div class="voice-card">
        <div class="voice-card-head">
          <div class="voice-id">${escapeHtml(v.voice_id)}</div>
          <div class="voice-badges">
            ${v.language ? `<span class="badge">${escapeHtml(v.language)}</span>` : ""}
            ${v.role_hint ? `<span class="badge ${roleCls}">${escapeHtml(v.role_hint)}</span>` : ""}
            ${v.gender ? `<span class="badge">${escapeHtml(v.gender)}</span>` : ""}
            ${durBadge}
          </div>
        </div>
        ${audioHtml}
        ${v.ref_text ? `<div class="voice-field"><div class="k">参考文本 (ref_text)</div><div>${escapeHtml(v.ref_text)}</div></div>` : ""}
        ${v.instruct ? `<div class="voice-field"><div class="k">音色描述 (instruct)</div><div>${escapeHtml(v.instruct)}</div></div>` : ""}
        ${v.ref_audio_path ? `<div class="voice-path">${escapeHtml(v.ref_audio_path)}</div>` : ""}
      </div>`;
  }).join("");
}

function renderList(autoSelect = false) {
  const cf = document.getElementById("categoryFilter").value;
  const pf = document.getElementById("patternFilter").value;
  const lf = document.getElementById("langFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();

  const items = ALL_SAMPLES.filter(s => {
    if (cf && getPatternInfo(s.pattern).categoryId !== cf) return false;
    if (pf && s.pattern !== pf) return false;
    if (lf && s.language !== lf) return false;
    if (q) {
      const hay = JSON.stringify(s).toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  document.getElementById("filteredCountText").textContent = `显示 ${items.length} / ${ALL_SAMPLES.length} 条`;

  const el = document.getElementById("sampleList");
  if (items.length === 0) {
    el.innerHTML = `<div class="sub" style="padding:14px 10px;text-align:center;">当前筛选条件下暂无匹配样本</div>`;
    return;
  }

  if (autoSelect && (!CURRENT || !items.some(s => s.sample_id === CURRENT.sample_id))) {
    selectSample(items[0].sample_id);
    return;
  }

  el.innerHTML = items.map(s => {
    const active = CURRENT && CURRENT.sample_id === s.sample_id ? "active" : "";
    const pInfo = getPatternInfo(s.pattern);
    const qcBadge = s.qc
      ? (s.qc.passed ? `<span class="badge ok">QC PASS</span>` : `<span class="badge warn">QC FAIL</span>`)
      : `<span class="badge">No QC</span>`;
    return `
      <div class="sample-item ${active}" onclick="selectSample('${s.sample_id}')">
        <div class="top">
          <span>${s.sample_id}</span>
          <span>${(s.duration_ms / 1000).toFixed(1)}s</span>
        </div>
        <div class="meta">
          <span class="badge">${s.language}</span>
          <span class="badge user" title="${escapeHtml(pInfo.key)}">${escapeHtml(pInfo.label)}</span>
          ${qcBadge}
        </div>
      </div>`;
  }).join("");
}

function setupStereoRouting(audioEl) {
  if (STEREO_NODE) { try { STEREO_NODE.disconnect(); } catch (e) {} }
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return;
  if (!AUDIO_CTX) AUDIO_CTX = new Ctx();
  if (AUDIO_CTX.state === "suspended") AUDIO_CTX.resume();

  if (!audioEl._sourceNode) {
    audioEl._sourceNode = AUDIO_CTX.createMediaElementSource(audioEl);
  }
  const splitter = AUDIO_CTX.createChannelSplitter(2);
  const gLeft = AUDIO_CTX.createGain();
  const gRight = AUDIO_CTX.createGain();
  const merger = AUDIO_CTX.createChannelMerger(2);

  audioEl._sourceNode.connect(splitter);
  splitter.connect(gLeft, 0);
  splitter.connect(gRight, 1);
  gLeft.connect(merger, 0, 0);
  gRight.connect(merger, 0, 1);
  merger.connect(AUDIO_CTX.destination);

  STEREO_NODE = merger;
  STEREO_GAINS = { gLeft, gRight, splitter, merger };
  setStereoChannel(STEREO_MODE);
}

function setStereoChannel(mode) {
  STEREO_MODE = mode;
  document.querySelectorAll(".ch-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  if (!STEREO_GAINS) return;
  const { gLeft, gRight, merger } = STEREO_GAINS;
  gLeft.disconnect(); gRight.disconnect();
  if (mode === "user") {
    gLeft.gain.value = 1; gRight.gain.value = 0;
    gLeft.connect(merger, 0, 0); gLeft.connect(merger, 0, 1);
  } else if (mode === "assistant") {
    gLeft.gain.value = 0; gRight.gain.value = 1;
    gRight.connect(merger, 0, 0); gRight.connect(merger, 0, 1);
  } else {
    gLeft.gain.value = 1; gRight.gain.value = 1;
    gLeft.connect(merger, 0, 0); gRight.connect(merger, 0, 1);
  }
}

function jumpToMs(ms) {
  const mono = document.getElementById("monoPlayer");
  const stereo = document.getElementById("stereoPlayer");
  const target = (stereo && !stereo.paused) ? stereo : (mono || stereo);
  if (!target) return;
  target.currentTime = ms / 1000.0;
  target.play().catch(() => {});
}

function bindPlayhead(audioEl, durationMs) {
  if (!audioEl) return;
  audioEl.addEventListener("timeupdate", () => {
    const head = document.getElementById("timelinePlayhead");
    const tracks = document.getElementById("laneTracksArea");
    if (!head || !tracks || !durationMs) return;
    const pct = Math.min(100, Math.max(0, (audioEl.currentTime * 1000 / durationMs) * 100));
    head.style.display = "block";
    head.style.left = `calc(98px + (100% - 98px) * ${pct / 100})`;
  });
}

function escapeHtml(str) {
  return String(str || "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}

function selectSample(sampleId) {
  CURRENT = ALL_SAMPLES.find(s => s.sample_id === sampleId);
  if (!CURRENT) return;
  renderList();

  const s = CURRENT;
  const dur = Math.max(1, s.duration_ms || 1);
  const events = s.events || [];
  const lanes = [
    { key: "user", label: "Ch0 · User" },
    { key: "assistant", label: "Ch1 · Asst" },
    { key: "bystander", label: "Bystander" },
    { key: "noise", label: "Noise" },
  ].filter(l => (l.key !== "noise" && l.key !== "bystander") || events.some(e => e.track === l.key));

  const lanesHtml = lanes.map(lane => {
    const blocks = events.filter(e => e.track === lane.key).map(ev => {
      const left = (ev.start_ms / dur * 100).toFixed(3);
      const width = Math.max(0.6, ((ev.end_ms - ev.start_ms) / dur * 100)).toFixed(3);
      const isHold = ev.event_type === "hesitation_pause_hold";
      const cls = `ev-block ${lane.key} ${ev.interrupted ? "interrupted" : ""} ${isHold ? "hold" : ""}`;
      const label = isHold ? `HOLD ${ev.end_ms - ev.start_ms}ms` : (ev.actual_spoken_text || ev.event_type);
      const title = `[${ev.start_ms}..${ev.end_ms}ms] (${ev.event_type}) ${ev.actual_spoken_text || ""}`;
      return `<div class="${cls}" style="left:${left}%;width:${width}%" title="${escapeHtml(title)}" onclick="jumpToMs(${ev.start_ms})">${escapeHtml(label)}</div>`;
    }).join("");
    return `<div class="lane"><div class="lane-label">${lane.label}</div><div class="lane-track">${blocks}</div></div>`;
  }).join("");

  const rowsHtml = events.map(ev => {
    let textCell = escapeHtml(ev.actual_spoken_text || ev.event_type);
    if (ev.interrupted && ev.full_text && ev.actual_spoken_text && ev.full_text.startsWith(ev.actual_spoken_text)) {
      const tail = ev.full_text.slice(ev.actual_spoken_text.length);
      textCell = `${escapeHtml(ev.actual_spoken_text)}<span class="cut-tail">${escapeHtml(tail)}</span>`;
    }
    const extra = ev.interrupted
      ? `anchor=${ev.interrupt_anchor_ms}ms, delay=${ev.reaction_delay_ms}ms, fade=${ev.fade_out_ms}ms`
      : (ev.voice_id || "");
    return `
      <tr>
        <td>${ev.turn_id ?? "-"}</td>
        <td><span class="badge">${ev.track}</span></td>
        <td>${escapeHtml(ev.event_type)}</td>
        <td><a href="javascript:void(0)" style="color:#7dd3fc" onclick="jumpToMs(${ev.start_ms})">${ev.start_ms} - ${ev.end_ms} ms</a></td>
        <td>${textCell}</td>
        <td style="color:var(--muted)">${escapeHtml(extra)}</td>
      </tr>`;
  }).join("");

  const pInfo = getPatternInfo(s.pattern);
  const vTok = encodeURIComponent(DATASET_META.cache_token || "");
  const monoUrl = s.mono_audio ? `/api/audio?path=${encodeURIComponent(s.mono_audio.path)}&fmt=${AUDIO_MODE}&v=${vTok}` : "";
  const stereoUrl = s.stereo_audio ? `/api/audio?path=${encodeURIComponent(s.stereo_audio.path)}&fmt=${AUDIO_MODE}&v=${vTok}` : "";

  document.getElementById("detailArea").innerHTML = `
    <div class="card">
      <h2>
        <span>${s.sample_id} · ${escapeHtml(pInfo.label)} <span class="badge">${escapeHtml(s.pattern)}</span> <span class="badge assistant">${escapeHtml(pInfo.categoryLabel)}</span></span>
        <span class="sub">${escapeHtml(s.scenario)}</span>
      </h2>
      ${pInfo.desc ? `<div class="sub" style="margin-bottom:10px;">特征说明：${escapeHtml(pInfo.desc)}</div>` : ""}
      <div class="meta-grid">
        <div class="kv"><div class="k">语言 / 总时长</div><div class="v">${s.language} / ${(s.duration_ms/1000).toFixed(2)}s</div></div>
        ${s.user_emotion ? `<div class="kv"><div class="k">用户情绪</div><div class="v">${escapeHtml(s.user_emotion)}</div></div>` : ""}
        <div class="kv"><div class="k">User 音色</div><div class="v">${escapeHtml(s.user_voice_id)}</div></div>
        <div class="kv"><div class="k">Assistant 音色</div><div class="v">${escapeHtml(s.assistant_voice_id)}</div></div>
        <div class="kv"><div class="k">底噪 / AEC 回声残余</div><div class="v">${s.ambient_noise_dbfs ?? "-"} dBFS / ${s.has_aec_echo ? "有" : "无"}</div></div>
        <div class="kv"><div class="k">QC 状态</div><div class="v">${s.qc ? (s.qc.passed ? "PASS" : "FAIL: " + (s.qc.reasons||[]).join(",")) : "未跑 QC"}</div></div>
      </div>
    </div>

    <div class="card">
      <h2>音频试听（按需加载 · 点击时间轴任意块可跳转播放）</h2>
      <div class="players">
        <div class="player-box">
          <label>混音单声道 (_mono.wav) — 推荐整体听感</label>
          ${monoUrl ? `<audio id="monoPlayer" controls preload="metadata" src="${monoUrl}" onplay="pauseOtherAudios(this)"></audio>` : `<div class="sub">未生成 mono_audio</div>`}
        </div>
        <div class="player-box">
          <label>双声道 (_stereo.wav: 左=User, 右=Assistant · 点击播放再加载)</label>
          ${stereoUrl ? `
            <audio id="stereoPlayer" controls preload="none" src="${stereoUrl}" onplay="pauseOtherAudios(this)"></audio>
            <div class="channel-btns">
              <button class="btn ch-btn active" data-mode="both" onclick="setStereoChannel('both')">双轨立体声</button>
              <button class="btn ch-btn" data-mode="user" onclick="setStereoChannel('user')">只听 User (Ch0)</button>
              <button class="btn ch-btn" data-mode="assistant" onclick="setStereoChannel('assistant')">只听 Assistant (Ch1)</button>
            </div>
          ` : `<div class="sub">未生成 stereo_audio</div>`}
        </div>
      </div>
    </div>

    <div class="card">
      <h2>双轨毫秒级时间轴 <span class="sub">红边=被打断截断 · 虚线=用户犹豫停顿(助手保持静音)</span></h2>
      <div class="timeline-wrap" id="laneTracksArea">
        <div class="playhead" id="timelinePlayhead"></div>
        ${lanesHtml}
      </div>
    </div>

    <div class="card">
      <h2>逐事件标注明细 <span class="sub">删除线部分 = 被打断后未说出的 unspoken_suffix</span></h2>
      <table>
        <thead><tr><th>Turn</th><th>Track</th><th>Event</th><th>时间区间</th><th>实际语音内容 (actual_spoken_text)</th><th>细节</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>原始 JSONL 记录 <button class="btn" onclick="const p=document.getElementById('rawJson'); p.style.display=p.style.display==='none'?'block':'none'">展开/收起</button></h2>
      <pre id="rawJson" style="display:none">${escapeHtml(JSON.stringify(s, null, 2))}</pre>
    </div>
  `;

  const monoEl = document.getElementById("monoPlayer");
  const stereoEl = document.getElementById("stereoPlayer");
  bindPlayhead(monoEl, dur);
  bindPlayhead(stereoEl, dur);
  if (stereoEl) {
    stereoEl.addEventListener("play", () => setupStereoRouting(stereoEl), { once: true });
  }
}

reloadAll(false);
</script>
</body>
</html>
"""

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


@dataclass
class _CachedAudio:
    data: bytes
    media_type: str
    etag: str
    filename: str


class _FastAudioStore:
    """In-memory LRU audio cache with fast on-the-fly MP3 compression (~8-10x smaller over SSH)."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._max_bytes = max_bytes
        self._cur_bytes = 0
        self._cache: OrderedDict[tuple[str, int, int, str], _CachedAudio] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="audio_prewarm")
        self._ffmpeg_bin = shutil.which("ffmpeg")
        self.encoder: Literal["ffmpeg_mp3", "soundfile_mp3", "wav"] = self._detect_encoder()

    def _detect_encoder(self) -> Literal["ffmpeg_mp3", "soundfile_mp3", "wav"]:
        if self._ffmpeg_bin:
            try:
                out = subprocess.check_output(
                    [self._ffmpeg_bin, "-hide_banner", "-encoders"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                if "libmp3lame" in out:
                    return "ffmpeg_mp3"
            except Exception:
                pass
        try:
            import numpy as np
            import soundfile as sf

            if "MP3" in sf.available_formats():
                buf = io.BytesIO()
                sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="MP3")
                if buf.tell() > 0:
                    return "soundfile_mp3"
        except Exception:
            pass
        return "wav"

    @property
    def encoder_label(self) -> str:
        if self.encoder == "ffmpeg_mp3":
            return "ffmpeg MP3 (极速压缩 · 独立双声道)"
        if self.encoder == "soundfile_mp3":
            return "soundfile MP3 (极速压缩)"
        return "原始 WAV (未检测到 MP3 编码器)"

    @staticmethod
    def _wav_channels(path: Path) -> int:
        try:
            with wave.open(str(path), "rb") as wf:
                return max(1, int(wf.getnchannels()))
        except Exception:
            return 1

    def _encode_fast(self, path: Path) -> tuple[bytes, str, str]:
        if self.encoder == "ffmpeg_mp3" and self._ffmpeg_bin:
            channels = self._wav_channels(path)
            cmd = [
                self._ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                str(2 if channels >= 2 else 1),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "96k" if channels >= 2 else "64k",
            ]
            if channels >= 2:
                # Strict simple stereo so Ch0 (User) and Ch1 (Assistant) never bleed when soloed
                cmd.extend(["-joint_stereo", "0"])
            cmd.extend(["-f", "mp3", "pipe:1"])
            try:
                mp3_bytes = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30)
                if mp3_bytes:
                    return mp3_bytes, "audio/mpeg", f"{path.stem}.mp3"
            except Exception:
                pass

        if self.encoder == "soundfile_mp3":
            try:
                import soundfile as sf

                data, sr = sf.read(str(path), dtype="float32")
                buf = io.BytesIO()
                sf.write(buf, data, int(sr), format="MP3")
                mp3_bytes = buf.getvalue()
                if mp3_bytes:
                    return mp3_bytes, "audio/mpeg", f"{path.stem}.mp3"
            except Exception:
                pass

        return path.read_bytes(), "audio/wav", path.name

    def get(self, path: Path, fmt: str = "fast") -> _CachedAudio | None:
        st = path.stat()
        mode = "fast" if fmt == "fast" and self.encoder != "wav" else "wav"
        # Skip RAM caching for unusually huge raw WAV files (> 32 MiB)
        if mode == "wav" and st.st_size > 32 * 1024 * 1024:
            return None

        key = (str(path), st.st_mtime_ns, st.st_size, mode)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit

        if mode == "fast":
            raw, media_type, fname = self._encode_fast(path)
        else:
            raw, media_type, fname = path.read_bytes(), "audio/wav", path.name

        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{mode}"'
        entry = _CachedAudio(data=raw, media_type=media_type, etag=etag, filename=fname)

        with self._lock:
            if key not in self._cache:
                self._cache[key] = entry
                self._cur_bytes += len(raw)
                while self._cur_bytes > self._max_bytes and len(self._cache) > 1:
                    _, evicted = self._cache.popitem(last=False)
                    self._cur_bytes -= len(evicted.data)
            else:
                self._cache.move_to_end(key)
        return entry

    def prewarm(self, paths: list[Path], limit: int = 40) -> None:
        for p in paths[:limit]:
            if p.is_file():
                self._pool.submit(self._safe_prewarm_one, p)

    def _safe_prewarm_one(self, path: Path) -> None:
        try:
            self.get(path, fmt="fast")
        except Exception:
            pass


def _serve_bytes_with_range(request: Request, entry: _CachedAudio) -> Response:
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-cache",
        "ETag": entry.etag,
        "Content-Disposition": f'inline; filename="{entry.filename}"',
    }
    if request.headers.get("if-none-match") == entry.etag:
        return Response(status_code=304, headers=base_headers)

    total = len(entry.data)
    range_hdr = request.headers.get("range")
    if not range_hdr:
        base_headers["Content-Length"] = str(total)
        return Response(content=entry.data, media_type=entry.media_type, headers=base_headers)

    m = _RANGE_RE.match(range_hdr.strip())
    if not m or total == 0:
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{total}", **base_headers},
        )

    start_s, end_s = m.group(1), m.group(2)
    if start_s == "" and end_s == "":
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{total}", **base_headers},
        )
    if start_s == "":
        suffix = int(end_s)
        start = max(0, total - suffix)
        end = total - 1
    else:
        start = int(start_s)
        end = min(total - 1, int(end_s)) if end_s else (total - 1)

    if start >= total or start > end:
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{total}", **base_headers},
        )

    chunk = entry.data[start : end + 1]
    base_headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    base_headers["Content-Length"] = str(len(chunk))
    return Response(content=chunk, status_code=206, media_type=entry.media_type, headers=base_headers)


def _find_manifest(data_dir: Path, explicit_manifest: str | None) -> Path:
    if explicit_manifest:
        p = Path(explicit_manifest)
        if not p.exists():
            raise FileNotFoundError(f"Manifest not found: {p}")
        return p
    for name in ("dataset.jsonl", "rendered.jsonl"):
        cand = data_dir / name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No dataset.jsonl or rendered.jsonl found under {data_dir}. Run `datagen run` or `datagen render` first."
    )


def _load_records(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _wav_duration_s(wav_path: Path) -> float | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            if sr > 0:
                return round(frames / float(sr), 3)
    except Exception:
        return None
    return None


def _resolve_voice_wav(raw_path: str | None, source_path: Path) -> Path | None:
    if not raw_path:
        return None
    cand = Path(raw_path)
    if cand.is_file():
        return cand.resolve()
    for base in (source_path.parent, Path.cwd(), Path.cwd() / "data/voice_bank"):
        alt = (base / raw_path) if not cand.is_absolute() else (base / cand.name)
        if alt.is_file():
            return alt.resolve()
    return None


def _discover_default_voices_source() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    for cand in (
        Path.cwd() / "configs/voices.local.jsonl",
        root / "configs/voices.local.jsonl",
        Path.cwd() / "data/voice_bank",
        root / "data/voice_bank",
    ):
        if cand.is_file():
            return cand.resolve()
        if cand.is_dir() and any(cand.glob("*.wav")):
            return cand.resolve()
    return None


def _load_voices(voices_source: Path | None) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    if voices_source is None or not voices_source.exists():
        return [], {}

    voices: list[dict[str, Any]] = []
    audio_map: dict[str, Path] = {}

    if voices_source.is_dir():
        for wav in sorted(voices_source.glob("*.wav")):
            vid = wav.stem
            low = vid.lower()
            lang = "zh" if low.startswith("zh") else ("en" if low.startswith("en") else "")
            role = "assistant" if "asst" in low or "assistant" in low else ("user" if "user" in low else "")
            resolved = wav.resolve()
            st = resolved.stat()
            audio_map[vid] = resolved
            voices.append(
                {
                    "voice_id": vid,
                    "language": lang,
                    "gender": "",
                    "role_hint": role,
                    "ref_audio_path": str(resolved),
                    "ref_text": "",
                    "instruct": "",
                    "has_audio": True,
                    "duration_s": _wav_duration_s(resolved),
                    "mtime_ns": st.st_mtime_ns,
                }
            )
        return voices, audio_map

    with voices_source.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            vid = str(rec.get("voice_id") or f"voice_{idx:02d}")
            wav_path = _resolve_voice_wav(rec.get("ref_audio_path"), voices_source)
            mtime_ns = 0
            if wav_path is not None:
                audio_map[vid] = wav_path
                mtime_ns = wav_path.stat().st_mtime_ns
            voices.append(
                {
                    "voice_id": vid,
                    "language": rec.get("language", ""),
                    "gender": rec.get("gender", ""),
                    "role_hint": rec.get("role_hint", ""),
                    "speaker_name": rec.get("speaker_name", ""),
                    "ref_audio_path": str(wav_path) if wav_path else (rec.get("ref_audio_path") or ""),
                    "ref_text": rec.get("ref_text", ""),
                    "instruct": rec.get("instruct", ""),
                    "has_audio": wav_path is not None,
                    "duration_s": _wav_duration_s(wav_path) if wav_path is not None else None,
                    "mtime_ns": mtime_ns,
                }
            )
    return voices, audio_map


def create_app(
    data_dir: Path | None = None,
    manifest_path: Path | None = None,
    voices_source: Path | None = None,
) -> FastAPI:
    resolved_dir = data_dir.resolve() if data_dir is not None else None
    resolved_voices = voices_source.resolve() if voices_source is not None else _discover_default_voices_source()
    boot_token = str(time.time_ns())

    audio_store = _FastAudioStore()
    meta_lock = threading.Lock()
    manifest_cache: dict[str, Any] = {"sig": None, "manifest_name": None, "records": []}
    voice_cache: dict[str, Any] = {"loaded": False, "voices": [], "audio_map": {}}

    def _get_voices_cached(force: bool = False) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        with meta_lock:
            if not force and voice_cache["loaded"]:
                return voice_cache["voices"], voice_cache["audio_map"]
        voices, audio_map = _load_voices(resolved_voices)
        with meta_lock:
            voice_cache["loaded"] = True
            voice_cache["voices"] = voices
            voice_cache["audio_map"] = audio_map
        if audio_map:
            audio_store.prewarm(list(audio_map.values()))
        return voices, audio_map

    def _get_samples_cached(force: bool = False) -> tuple[str | None, list[dict[str, Any]]]:
        if resolved_dir is None:
            return None, []
        mf = _find_manifest(resolved_dir, str(manifest_path) if manifest_path else None)
        st = mf.stat()
        sig = (str(mf), st.st_mtime_ns, st.st_size)
        with meta_lock:
            if not force and manifest_cache["sig"] == sig:
                return manifest_cache["manifest_name"], manifest_cache["records"]
        records = _load_records(mf)
        with meta_lock:
            manifest_cache["sig"] = sig
            manifest_cache["manifest_name"] = mf.name
            manifest_cache["records"] = records
        return mf.name, records

    # Pre-load & pre-warm Voice Bank at startup so first click is instant
    if resolved_voices is not None:
        _get_voices_cached(force=True)

    app = FastAPI(title="DataGenerator Full-Duplex & Voice Bank Inspector")
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/samples")
    def list_samples(refresh: int = Query(0)) -> dict[str, Any]:
        mf_name, records = _get_samples_cached(force=bool(refresh))
        sig = manifest_cache.get("sig")
        mtime_part = sig[1] if isinstance(sig, tuple) and len(sig) >= 2 else 0
        return {
            "data_dir": str(resolved_dir) if resolved_dir else None,
            "manifest": mf_name,
            "cache_token": f"{boot_token}_{mtime_part}",
            "encoder": audio_store.encoder_label,
            "samples": records,
        }

    @app.get("/api/audio")
    def get_audio(
        request: Request,
        path: str = Query(..., description="Relative audio path under data_dir"),
        fmt: Literal["fast", "wav"] = Query("fast"),
    ) -> Response:
        if resolved_dir is None:
            raise HTTPException(status_code=404, detail="No dataset directory configured.")
        target = (resolved_dir / path).resolve()
        try:
            target.relative_to(resolved_dir)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Access outside data_dir is forbidden.") from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {path}")

        entry = audio_store.get(target, fmt=fmt)
        if entry is None:
            return FileResponse(target, media_type="audio/wav", filename=target.name)
        return _serve_bytes_with_range(request, entry)

    @app.get("/api/voices")
    def list_voices(refresh: int = Query(0)) -> dict[str, Any]:
        voices, _ = _get_voices_cached(force=bool(refresh))
        return {
            "voices_source": str(resolved_voices) if resolved_voices else None,
            "encoder": audio_store.encoder_label,
            "voices": voices,
        }

    @app.get("/api/voice_audio")
    def get_voice_audio(
        request: Request,
        voice_id: str = Query(..., description="Voice ID from loaded voice bank"),
        fmt: Literal["fast", "wav"] = Query("fast"),
    ) -> Response:
        _, audio_map = _get_voices_cached(force=False)
        target = audio_map.get(voice_id)
        if target is None or not target.is_file():
            _, audio_map = _get_voices_cached(force=True)
            target = audio_map.get(voice_id)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Voice audio not found for voice_id={voice_id}")

        entry = audio_store.get(target, fmt=fmt)
        if entry is None:
            return FileResponse(target, media_type="audio/wav", filename=target.name)
        return _serve_bytes_with_range(request, entry)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Web inspector for Full-Duplex datasets and reference Voice Banks.")
    parser.add_argument("--dir", default=None, help="Optional dataset output directory containing dataset.jsonl and audio/")
    parser.add_argument("--manifest", default=None, help="Optional explicit dataset JSONL path")
    parser.add_argument(
        "--voices",
        default=None,
        help="Optional voice bank JSONL (e.g. configs/voices.local.jsonl) or WAV directory (e.g. data/voice_bank)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    data_dir = Path(args.dir) if args.dir else None
    manifest_path = Path(args.manifest) if args.manifest else None
    voices_source = Path(args.voices) if args.voices else _discover_default_voices_source()

    if data_dir is None and voices_source is None:
        parser.error("请至少指定 --dir <数据集目录> 或 --voices <音色库 JSONL / WAV 目录>。")

    app = create_app(data_dir=data_dir, manifest_path=manifest_path, voices_source=voices_source)
    print(f"Inspector running at http://{args.host}:{args.port}")
    if data_dir:
        print(f"  Dataset dir  : {data_dir.resolve()}")
    if voices_source:
        print(f"  Voice bank   : {voices_source.resolve()}")
    print(f"On your local Mac, forward with: ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server_ip>")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
