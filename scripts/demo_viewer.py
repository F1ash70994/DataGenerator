#!/usr/bin/env python3
"""High-speed, hour-scale web inspector for Full-Duplex datasets AND reference Voice Banks.

Designed for large datasets (thousands to 100k+ samples / tens to hundreds of hours) over SSH:
  - Byte-offset JSONL index: keeps only lightweight summaries + byte offsets in RAM; single-sample
    details are read in O(1) via seek (tolerates incomplete trailing lines during live generation).
  - Server-side 6-category / 12-pattern / language / QC / keyword filtering + pagination (50/page)
    + one-click "随机抽 20 条" sampling.
  - Ultra-fast rapid sample switching: AbortController cancels stale detail fetches, explicit
    `<audio>` teardown cancels abandoned downloads so SSH/HTTP connections never queue up,
    single-read stdin-piped fast MP3 encoding (`-compression_level 9`, 48k mono / 64k simple-stereo),
    foreground-prioritized single-flight LRU cache, and explicit loading indicators everywhere.

Run on the server:
  # 1) 查看小时级全双工数据集（若有 configs/voices.local.jsonl 会自动附带音色库页签）
  ./envs/datagen/bin/python scripts/demo_viewer.py --dir outputs/run01 --port 17860

  # 2) 仅试听参考音色库
  ./envs/datagen/bin/python scripts/demo_viewer.py --voices configs/voices.local.jsonl --port 17860

Then forward the port from your local Mac:
  ssh -L 17860:127.0.0.1:17860 <user>@<SERVER_IP>
and open http://127.0.0.1:17860 in your local browser.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import shutil
import struct
import subprocess
import threading
import time
import wave
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response

PATTERN_TO_CATEGORY: dict[str, str] = {
    "low_latency_turn": "turn_taking",
    "barge_in_modify": "barge_in",
    "barge_in_correction": "barge_in",
    "barge_in_pivot": "barge_in",
    "barge_in_stop": "barge_in",
    "user_hesitation_hold": "anti_false_interrupt",
    "user_backchannel": "anti_false_interrupt",
    "noise_interference": "anti_false_interrupt",
    "bystander_during_assistant": "bystander_focus",
    "bystander_during_user": "bystander_focus",
    "assistant_backchannel": "active_listening",
    "double_start": "active_listening",
    "multi_turn_mixed": "mixed_long",
}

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
  header { padding: 10px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 14px; background: var(--panel-2); flex-wrap: wrap; }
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
  .layout { display: grid; grid-template-columns: 350px 1fr; flex: 1; min-height: 0; width: 100%; }
  .sidebar { border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; background: var(--panel-2); position: relative; }
  .stats-banner { padding: 10px 12px; border-bottom: 1px solid var(--border); background: rgba(30,41,59,0.55); display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  .stats-main { font-weight: 700; color: #f8fafc; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .stats-sub { font-size: 11px; color: var(--muted); display: flex; gap: 8px; flex-wrap: wrap; }
  .filters { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 7px; }
  .filter-row { display: flex; gap: 6px; align-items: center; }
  .filter-summary { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); gap: 6px; }
  .pattern-desc { font-size: 11px; line-height: 1.45; color: #cbd5e1; background: rgba(30,41,59,0.8); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; display: none; }
  .pattern-desc strong { color: #7dd3fc; }
  .mode-banner { display: none; font-size: 11px; padding: 6px 8px; border-radius: 6px; background: rgba(167,139,250,0.16); border: 1px solid rgba(167,139,250,0.45); color: #ddd6fe; justify-content: space-between; align-items: center; gap: 6px; }
  .mode-banner.show { display: flex; }
  .filters select, .filters input, .voice-toolbar select, .voice-toolbar input, .header-select { padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; }
  .filters select, .filters input, .voice-toolbar select, .voice-toolbar input { width: 100%; }
  .sample-list { overflow-y: auto; flex: 1; padding: 6px; transition: opacity 0.12s; }
  .sample-list.loading { opacity: 0.45; pointer-events: none; }
  .sample-item { padding: 9px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 5px; border: 1px solid transparent; background: rgba(30,41,59,0.55); }
  .sample-item:hover { border-color: var(--border); }
  .sample-item.active { border-color: var(--user); background: rgba(56,189,248,0.14); }
  .sample-item .top { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; gap: 8px; }
  .sample-item .meta { margin-top: 4px; font-size: 11px; color: var(--muted); display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }
  .pager { padding: 8px 10px; border-top: 1px solid var(--border); background: var(--panel-2); display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; }
  .pager-info { color: var(--muted); font-size: 11px; display: flex; align-items: center; gap: 4px; }
  .pager input { width: 52px; padding: 3px 6px; border-radius: 5px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 11px; text-align: center; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 11px; background: #334155; color: #e2e8f0; }
  .badge.ok { background: rgba(16,185,129,0.2); color: #34d399; }
  .badge.warn { background: rgba(244,63,94,0.2); color: #fb7185; }
  .badge.user { background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .badge.assistant { background: rgba(167,139,250,0.22); color: #c4b5fd; }
  .main-wrap { position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column; overflow: hidden; }
  .main { overflow-y: auto; flex: 1; padding: 20px; display: flex; flex-direction: column; gap: 16px; transition: opacity 0.12s; }
  .main.loading { opacity: 0.55; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #f8fafc; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .meta-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; font-size: 12px; }
  .kv { background: var(--panel-2); padding: 8px 10px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { margin-top: 2px; font-weight: 600; word-break: break-all; }
  .players { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .player-box { background: var(--panel-2); padding: 10px 12px; border-radius: 8px; }
  .player-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
  .player-box label { display: block; font-size: 12px; color: var(--muted); margin: 0; }
  audio { width: 100%; height: 36px; }
  .channel-btns { display: flex; gap: 6px; margin-top: 8px; }
  .btn { padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 5px; }
  .btn:hover:not(:disabled) { border-color: #64748b; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn.active { border-color: var(--user); background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .btn.primary { border-color: rgba(167,139,250,0.6); background: rgba(167,139,250,0.2); color: #e9d5ff; font-weight: 600; }
  .btn.primary:hover:not(:disabled) { background: rgba(167,139,250,0.3); }
  .btn.sm { padding: 4px 8px; font-size: 11px; }

  /* Explicit loading spinners & status indicators */
  @keyframes spin { to { transform: rotate(360deg); } }
  .spinner { display: inline-block; width: 12px; height: 12px; border: 2px solid rgba(148,163,184,0.35); border-top-color: #38bdf8; border-radius: 50%; animation: spin 0.7s linear infinite; flex-shrink: 0; }
  .list-loading-bar { display: none; padding: 7px 10px; background: rgba(56,189,248,0.12); border-bottom: 1px solid rgba(56,189,248,0.3); color: #7dd3fc; font-size: 12px; align-items: center; gap: 8px; }
  .list-loading-bar.show { display: flex; }
  .detail-loading-toast { display: none; position: absolute; top: 14px; left: 50%; transform: translateX(-50%); z-index: 30; background: rgba(15,23,42,0.95); border: 1px solid rgba(56,189,248,0.55); color: #e0f2fe; padding: 8px 14px; border-radius: 999px; font-size: 12px; font-weight: 600; align-items: center; gap: 8px; box-shadow: 0 8px 24px rgba(0,0,0,0.45); pointer-events: none; }
  .detail-loading-toast.show { display: inline-flex; }
  .audio-status { display: inline-flex; align-items: center; gap: 5px; font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(51,65,85,0.65); color: var(--muted); white-space: nowrap; }
  .audio-status.loading { background: rgba(56,189,248,0.18); color: #7dd3fc; }
  .audio-status.ready { background: rgba(16,185,129,0.18); color: #34d399; }
  .audio-status.playing { background: rgba(167,139,250,0.22); color: #ddd6fe; }
  .audio-status.error { background: rgba(244,63,94,0.2); color: #fb7185; }

  .timeline-wrap { position: relative; background: var(--panel-2); border-radius: 8px; padding: 12px; border: 1px solid var(--border); }
  .lane { display: grid; grid-template-columns: 88px 1fr; align-items: center; gap: 10px; margin-bottom: 10px; }
  .lane:last-child { margin-bottom: 0; }
  .lane-label { font-size: 12px; font-weight: 600; color: var(--muted); }
  .lane-track { position: relative; height: 34px; background: rgba(51,65,85,0.35); border-radius: 6px; overflow: hidden; }
  .ev-block { position: absolute; top: 4px; height: 26px; border-radius: 4px; font-size: 11px; line-height: 26px; padding: 0 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; color: #0f172a; font-weight: 600; }
  .ev-block.user { background: var(--user); }
  .ev-block.assistant { background: var(--asst); }
  .ev-block.bystander { background: #2dd4bf; }
  .ev-block.noise { background: var(--noise); z-index: 3; }
  .ev-block.noise.noise-bg { background: rgba(245,158,11,0.32); color: #fde68a; border: 1px dashed rgba(245,158,11,0.65); z-index: 1; }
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
  .voice-badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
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
    <div class="sub" id="summaryBar">正在初始化加载...</div>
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
    <button class="btn" id="refreshBtn" onclick="reloadAll(true)">刷新</button>
  </div>
</header>

<div class="view-panel active" id="viewDataset">
  <div class="layout">
    <aside class="sidebar">
      <div class="stats-banner" id="datasetStatsBanner">
        <div class="stats-main">
          <span id="statsHeadline">总时长: 加载中...</span>
          <span class="sub" id="statsQcText"></span>
        </div>
        <div class="stats-sub" id="statsLangLine">等待加载统计...</div>
      </div>

      <div class="filters">
        <select id="categoryFilter" onchange="onCategoryChange()">
          <option value="">全部大类</option>
        </select>
        <select id="patternFilter" onchange="onPatternChange()">
          <option value="">全部类型</option>
        </select>
        <div class="filter-row">
          <select id="langFilter" onchange="onFilterChanged()">
            <option value="">全部语言 (ZH + EN)</option>
            <option value="zh">中文 (zh)</option>
            <option value="en">英文 (en)</option>
          </select>
          <select id="qcFilter" onchange="onFilterChanged()" style="max-width:110px">
            <option value="">全部 QC</option>
            <option value="pass">QC PASS</option>
            <option value="fail">QC FAIL</option>
          </select>
        </div>
        <input id="searchBox" placeholder="搜索 sample_id / 场景 / 文本..." oninput="onSearchInput()" />
        <div class="filter-row">
          <button class="btn primary" id="random20Btn" style="flex:1" onclick="drawRandom20()" title="在当前筛选条件下随机抽取 20 条样本盲听抽检">随机抽 20 条</button>
          <button class="btn" id="exitRandomBtn" style="display:none" onclick="exitRandomMode()">返回分页</button>
          <button class="btn" onclick="resetDatasetFilters()" title="重置全部筛选条件">重置</button>
        </div>
        <div class="mode-banner" id="randomBanner">
          <span id="randomBannerText">随机抽检模式：20 条</span>
          <button class="btn sm primary" id="redrawRandomBtn" onclick="drawRandom20()">换一批</button>
        </div>
        <div class="pattern-desc" id="patternDescBox"></div>
        <div class="filter-summary">
          <span id="filteredCountText">显示 0 / 0 条</span>
          <span title="键盘快捷键：↑/↓ 切换样本，Space 播放/暂停">↑↓ 切条 · Space 播停</span>
        </div>
      </div>

      <div class="list-loading-bar" id="listLoadingBar">
        <span class="spinner"></span>
        <span id="listLoadingText">正在加载列表...</span>
      </div>

      <div class="sample-list" id="sampleList"></div>

      <div class="pager" id="pagerBar">
        <button class="btn sm" id="prevPageBtn" onclick="gotoPage(LIST_STATE.page - 1)">上一页</button>
        <div class="pager-info">
          第 <input id="pageJumpInput" type="number" min="1" value="1" onchange="gotoPage(parseInt(this.value, 10) || 1)" />
          / <span id="totalPagesText">1</span> 页
        </div>
        <button class="btn sm" id="nextPageBtn" onclick="gotoPage(LIST_STATE.page + 1)">下一页</button>
      </div>
    </aside>

    <div class="main-wrap">
      <div class="detail-loading-toast" id="detailLoadingToast">
        <span class="spinner"></span>
        <span id="detailLoadingText">正在加载样本...</span>
      </div>
      <main class="main" id="detailArea">
        <div class="card">左侧选择一条样本开始查看时间轴与试听。</div>
      </main>
    </div>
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
        ratio: "15%",
        desc: "用户与助手自然交替，极低轮转间隔（150~400ms），作为基线对话。",
      },
    ],
  },
  {
    id: "barge_in",
    label: "有效打断 (Barge-in)",
    patterns: [
      {
        key: "barge_in_modify",
        label: "修改请求（极早打断）",
        ratio: "7%",
        desc: "助手刚说出简短过渡/确认句（如“好的，我帮您查一下…”）尚未报出结果时，用户极早插话修改或补充自己的原始请求，助手立刻截断并按新需求回复。",
      },
      {
        key: "barge_in_correction",
        label: "纠错打断",
        ratio: "9%",
        desc: "助手已报出部分具体信息/参数时，用户中途插话纠正错误细节，助手经真实反应延迟（150~350ms）后平滑淡出截断，立刻按新信息回应。",
      },
      {
        key: "barge_in_pivot",
        label: "追问/切题打断",
        ratio: "8%",
        desc: "助手已给出部分方案/事实中途，用户针对已说出口的内容插话追问细节或直接切换话题，助手截断并顺着新问题回答。",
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
        ratio: "15%",
        desc: "用户说到一半停顿思考 650~1450ms 再继续说完，助手在停顿期间保持静音不抢话。",
      },
      {
        key: "user_backchannel",
        label: "用户倾听附和",
        ratio: "12%",
        desc: "助手完整回复中途，用户轨道叠加“嗯 / 明白 / uh-huh”等短反馈，助手不被打断、继续说完。",
      },
      {
        key: "noise_interference",
        label: "噪声干扰抗误打断",
        ratio: "8%",
        desc: "助手说话中途，用户麦克风轨道叠加 250~650ms 瞬态环境噪声，助手不受干扰继续说完。",
      },
    ],
  },
  {
    id: "bystander_focus",
    label: "专注用户语音 (旁人干扰)",
    patterns: [
      {
        key: "bystander_during_assistant",
        label: "助手说话时旁人干扰",
        ratio: "7%",
        desc: "助手回复中途，用户麦轨道出现无关旁人闲聊语音，助手抗误打断继续完整说完。",
      },
      {
        key: "bystander_during_user",
        label: "用户说话时旁人干扰",
        ratio: "7%",
        desc: "用户提问同时，用户麦轨道叠加旁人无关说话，助手仅回应目标用户意图并忽略旁人。",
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
        ratio: "15%",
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

function fmtDuration(ms) {
  const sec = (ms || 0) / 1000.0;
  if (sec >= 3600) return `${(sec / 3600).toFixed(2)}h`;
  if (sec >= 60) return `${(sec / 60).toFixed(1)}m`;
  return `${sec.toFixed(1)}s`;
}

let DATASET_STATS = null;
let DATASET_META = {};
let LIST_ITEMS = [];
let LIST_STATE = {
  mode: "page",
  page: 1,
  pageSize: 50,
  totalPages: 1,
  totalFiltered: 0,
  filteredDurationMs: 0,
  randomSize: 20,
};
let CURRENT_ID = null;
let CURRENT_DETAIL = null;
let DETAIL_CACHE = new Map(); // sample_id -> payload (client-side LRU up to 100)
let SAMPLE_ABORT = null;
let LIST_ABORT = null;
let SWITCH_TIMER = null;
let AUDIO_ATTACH_TIMER = null;
let ALL_VOICES = [];
let VOICES_META = {};
let AUDIO_MODE = "fast";
let ENCODER_LABEL = "wav";
let CURRENT_TAB = "dataset";
let INITIALIZED_TAB = false;
let SEARCH_TIMER = null;
let AUDIO_CTX = null;
let STEREO_NODE = null;
let STEREO_GAINS = null;
let STEREO_MODE = "both";

function setRefreshLoading(busy) {
  const btn = document.getElementById("refreshBtn");
  btn.disabled = busy;
  btn.innerHTML = busy ? `<span class="spinner"></span> 刷新中...` : "刷新";
}

function setListLoading(busy, text = "正在加载列表...") {
  const bar = document.getElementById("listLoadingBar");
  const list = document.getElementById("sampleList");
  const rBtn = document.getElementById("random20Btn");
  const rRedraw = document.getElementById("redrawRandomBtn");
  document.getElementById("listLoadingText").textContent = text;
  bar.classList.toggle("show", busy);
  list.classList.toggle("loading", busy);
  rBtn.disabled = busy;
  if (rRedraw) rRedraw.disabled = busy;
  rBtn.innerHTML = busy && LIST_STATE.mode === "random"
    ? `<span class="spinner"></span> 抽取中...`
    : "随机抽 20 条";
}

function setDetailLoading(busy, text = "正在加载样本...") {
  const toast = document.getElementById("detailLoadingToast");
  const area = document.getElementById("detailArea");
  document.getElementById("detailLoadingText").textContent = text;
  toast.classList.toggle("show", busy);
  area.classList.toggle("loading", busy);
}

function setAudioBadge(badgeId, state, text) {
  const el = document.getElementById(badgeId);
  if (!el) return;
  el.className = `audio-status ${state}`;
  if (state === "loading") {
    el.innerHTML = `<span class="spinner"></span> ${escapeHtml(text)}`;
  } else {
    el.textContent = text;
  }
}

function bindAudioStatus(audioEl, badgeId, onReadyOnce = null) {
  if (!audioEl) return;
  let firedReady = false;
  audioEl.addEventListener("loadstart", () => {
    if (audioEl.getAttribute("src")) setAudioBadge(badgeId, "loading", "音频加载中...");
  });
  audioEl.addEventListener("waiting", () => setAudioBadge(badgeId, "loading", "缓冲中..."));
  audioEl.addEventListener("stalled", () => setAudioBadge(badgeId, "loading", "网络等待中..."));
  audioEl.addEventListener("seeking", () => setAudioBadge(badgeId, "loading", "跳转缓冲中..."));
  audioEl.addEventListener("canplay", () => {
    setAudioBadge(badgeId, audioEl.paused ? "ready" : "playing", audioEl.paused ? "已就绪" : "播放中");
    if (!firedReady && onReadyOnce) {
      firedReady = true;
      onReadyOnce();
    }
  });
  audioEl.addEventListener("playing", () => setAudioBadge(badgeId, "playing", "播放中"));
  audioEl.addEventListener("pause", () => {
    if (audioEl.readyState >= 2) setAudioBadge(badgeId, "ready", "已就绪");
  });
  audioEl.addEventListener("ended", () => setAudioBadge(badgeId, "ready", "播放完成"));
  audioEl.addEventListener("error", () => {
    if (audioEl.getAttribute("src")) setAudioBadge(badgeId, "error", "加载失败");
  });
}

function teardownDetailAudios() {
  // Explicitly cancel in-flight audio HTTP streams BEFORE DOM replacement so the
  // browser immediately frees its 6-connection pool & SSH tunnel bandwidth!
  clearTimeout(AUDIO_ATTACH_TIMER);
  document.querySelectorAll("#detailArea audio").forEach(el => {
    try {
      el.pause();
      el.removeAttribute("src");
      el.load();
    } catch (e) {}
  });
}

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
  if (CURRENT_DETAIL) {
    renderSampleDetail(CURRENT_DETAIL, { immediateAudio: true });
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
  if (DATASET_META.data_dir && DATASET_STATS) {
    parts.push(`数据集: ${DATASET_META.data_dir} (${DATASET_STATS.total_count} 条 · ${fmtDuration(DATASET_STATS.total_duration_ms)})`);
  }
  if (VOICES_META.voices_source) {
    parts.push(`音色库: ${VOICES_META.voices_source} (${ALL_VOICES.length} 个音色)`);
  }
  parts.push(`音频引擎: ${ENCODER_LABEL}`);
  document.getElementById("summaryBar").textContent = parts.join("  |  ");
}

function renderStatsBanner() {
  const st = DATASET_STATS;
  if (!st || !st.total_count) {
    document.getElementById("statsHeadline").textContent = "总时长: 0s (0 条)";
    document.getElementById("statsQcText").textContent = "";
    document.getElementById("statsLangLine").textContent = "未加载数据集";
    return;
  }
  const zh = st.by_language.zh || { count: 0, duration_ms: 0 };
  const en = st.by_language.en || { count: 0, duration_ms: 0 };
  document.getElementById("statsHeadline").textContent =
    `总计 ${fmtDuration(st.total_duration_ms)} · ${st.total_count.toLocaleString()} 条`;
  const qcParts = [];
  if (st.qc_passed_count) qcParts.push(`PASS ${st.qc_passed_count}`);
  if (st.qc_failed_count) qcParts.push(`FAIL ${st.qc_failed_count}`);
  document.getElementById("statsQcText").textContent = qcParts.join(" / ");
  document.getElementById("statsLangLine").textContent =
    `ZH: ${zh.count.toLocaleString()} 条 (${fmtDuration(zh.duration_ms)})  ·  EN: ${en.count.toLocaleString()} 条 (${fmtDuration(en.duration_ms)})`;
}

function rebuildPatternFilters() {
  const st = DATASET_STATS || { total_count: 0, total_duration_ms: 0, by_pattern: {}, by_category: {} };
  const byCat = st.by_category || {};

  const cSel = document.getElementById("categoryFilter");
  const prevCat = cSel.value;
  const catOptions = [
    `<option value="">全部大类 (${st.total_count}条 · ${fmtDuration(st.total_duration_ms)})</option>`
  ];
  for (const cat of PATTERN_CATEGORIES) {
    const info = byCat[cat.id] || { count: 0, duration_ms: 0 };
    catOptions.push(`<option value="${cat.id}">${cat.label} (${info.count}条 · ${fmtDuration(info.duration_ms)})</option>`);
  }
  if (byCat.other && byCat.other.count > 0) {
    catOptions.push(`<option value="other">其他 (${byCat.other.count}条 · ${fmtDuration(byCat.other.duration_ms)})</option>`);
  }
  cSel.innerHTML = catOptions.join("");
  cSel.value = [...cSel.options].some(o => o.value === prevCat) ? prevCat : "";

  populatePatternOptions();
}

function populatePatternOptions() {
  const st = DATASET_STATS || { total_count: 0, total_duration_ms: 0, by_pattern: {}, by_category: {} };
  const byPat = st.by_pattern || {};
  const cf = document.getElementById("categoryFilter").value;
  const pSel = document.getElementById("patternFilter");
  const prevPat = pSel.value;

  const groups = cf ? PATTERN_CATEGORIES.filter(c => c.id === cf) : PATTERN_CATEGORIES;
  const visibleCount = cf
    ? ((st.by_category && st.by_category[cf] && st.by_category[cf].count) || 0)
    : st.total_count;

  let html = `<option value="">${cf ? "该大类全部类型" : "全部类型"} (${visibleCount}条)</option>`;
  for (const cat of groups) {
    const opts = cat.patterns.map(p => {
      const info = byPat[p.key] || { count: 0, duration_ms: 0 };
      return `<option value="${p.key}">${p.label} · ${p.key} [${p.ratio}] (${info.count}条 · ${fmtDuration(info.duration_ms)})</option>`;
    }).join("");
    html += `<optgroup label="${cat.label}">${opts}</optgroup>`;
  }

  const extraKeys = Object.keys(byPat).filter(k => !PATTERN_META[k]).sort();
  if (extraKeys.length > 0 && (!cf || cf === "other")) {
    const opts = extraKeys.map(k => {
      const info = byPat[k];
      return `<option value="${k}">${k} (${info.count}条 · ${fmtDuration(info.duration_ms)})</option>`;
    }).join("");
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

async function reloadAll(forceRefresh = false) {
  setRefreshLoading(true);
  if (forceRefresh) {
    DETAIL_CACHE.clear();
  }
  try {
    await Promise.all([loadDatasetOverview(forceRefresh), loadVoices(forceRefresh)]);
    if (!INITIALIZED_TAB) {
      INITIALIZED_TAB = true;
      const totalSamples = (DATASET_STATS && DATASET_STATS.total_count) || 0;
      if (totalSamples === 0 && ALL_VOICES.length > 0) {
        switchTab("voices");
      } else {
        switchTab("dataset");
      }
    } else {
      updateSummaryBar();
    }
  } finally {
    setRefreshLoading(false);
  }
}

async function loadDatasetOverview(forceRefresh = false) {
  setListLoading(true, forceRefresh ? "正在重新扫描数据集..." : "正在加载数据集统计...");
  try {
    const res = await fetch(forceRefresh ? "/api/stats?refresh=1" : "/api/stats");
    const data = await res.json();
    DATASET_META = data;
    DATASET_STATS = data.stats || { total_count: 0, total_duration_ms: 0, by_language: {}, by_pattern: {}, by_category: {} };
    if (data.encoder) ENCODER_LABEL = data.encoder;
    document.getElementById("datasetCount").textContent = DATASET_STATS.total_count;
    renderStatsBanner();
    rebuildPatternFilters();

    if (DATASET_STATS.total_count === 0) {
      LIST_ITEMS = [];
      renderSampleList();
      setListLoading(false);
      document.getElementById("detailArea").innerHTML =
        `<div class="card">当前未加载全双工数据集（可用 <code>--dir outputs/run01</code> 启动）。如只需试听参考音色，请切换到右上角「音色库试听」页签。</div>`;
      return;
    }
    await fetchSampleList({ autoSelectFirst: !CURRENT_ID, refresh: forceRefresh });
  } catch (err) {
    setListLoading(false);
  }
}

async function fetchSampleList({ autoSelectFirst = false, refresh = false, loadingMsg = null } = {}) {
  if (LIST_ABORT) LIST_ABORT.abort();
  LIST_ABORT = new AbortController();

  const msg = loadingMsg || (LIST_STATE.mode === "random" ? "正在随机抽取 20 条..." : "正在加载样本列表...");
  setListLoading(true, msg);

  const params = new URLSearchParams();
  const cf = document.getElementById("categoryFilter").value;
  const pf = document.getElementById("patternFilter").value;
  const lf = document.getElementById("langFilter").value;
  const qcf = document.getElementById("qcFilter").value;
  const q = document.getElementById("searchBox").value.trim();

  if (cf) params.set("category", cf);
  if (pf) params.set("pattern", pf);
  if (lf) params.set("lang", lf);
  if (qcf) params.set("qc", qcf);
  if (q) params.set("q", q);
  if (refresh) params.set("refresh", "1");

  params.set("mode", LIST_STATE.mode);
  if (LIST_STATE.mode === "random") {
    params.set("sample_size", String(LIST_STATE.randomSize));
    params.set("_r", String(Date.now()));
  } else {
    params.set("page", String(LIST_STATE.page));
    params.set("page_size", String(LIST_STATE.pageSize));
  }

  try {
    const res = await fetch(`/api/samples?${params.toString()}`, { signal: LIST_ABORT.signal });
    const data = await res.json();
    if (data.cache_token) DATASET_META.cache_token = data.cache_token;
    LIST_ITEMS = data.items || [];
    LIST_STATE.totalFiltered = data.total_filtered || 0;
    LIST_STATE.filteredDurationMs = data.filtered_duration_ms || 0;
    LIST_STATE.page = data.page || 1;
    LIST_STATE.totalPages = data.total_pages || 1;

    renderSampleList();
    updatePagerUI();
    setListLoading(false);

    if (LIST_ITEMS.length === 0) {
      return;
    }
    const currentStillVisible = CURRENT_ID && LIST_ITEMS.some(item => item.sample_id === CURRENT_ID);
    if (autoSelectFirst || !currentStillVisible) {
      selectSample(LIST_ITEMS[0].sample_id, { debounceMs: 0 });
    }
  } catch (err) {
    if (err && err.name === "AbortError") return;
    setListLoading(false);
  }
}

function updatePagerUI() {
  const isRandom = LIST_STATE.mode === "random";
  const banner = document.getElementById("randomBanner");
  const exitBtn = document.getElementById("exitRandomBtn");
  const pager = document.getElementById("pagerBar");

  banner.classList.toggle("show", isRandom);
  exitBtn.style.display = isRandom ? "inline-block" : "none";
  pager.style.display = isRandom ? "none" : "flex";

  if (isRandom) {
    document.getElementById("randomBannerText").textContent =
      `随机抽检：${LIST_ITEMS.length} / ${LIST_STATE.totalFiltered.toLocaleString()} 条`;
    document.getElementById("filteredCountText").textContent =
      `当前随机 ${LIST_ITEMS.length} 条 · 匹配池 ${LIST_STATE.totalFiltered.toLocaleString()} 条 (${fmtDuration(LIST_STATE.filteredDurationMs)})`;
  } else {
    document.getElementById("filteredCountText").textContent =
      `匹配 ${LIST_STATE.totalFiltered.toLocaleString()} 条 (${fmtDuration(LIST_STATE.filteredDurationMs)})`;
    document.getElementById("pageJumpInput").value = LIST_STATE.page;
    document.getElementById("pageJumpInput").max = LIST_STATE.totalPages;
    document.getElementById("totalPagesText").textContent = LIST_STATE.totalPages;
    document.getElementById("prevPageBtn").disabled = LIST_STATE.page <= 1;
    document.getElementById("nextPageBtn").disabled = LIST_STATE.page >= LIST_STATE.totalPages;
  }
}

function renderSampleList() {
  const el = document.getElementById("sampleList");
  if (LIST_ITEMS.length === 0) {
    el.innerHTML = `<div class="sub" style="padding:16px 10px;text-align:center;">当前筛选条件下暂无匹配样本</div>`;
    return;
  }
  el.innerHTML = LIST_ITEMS.map((s, idx) => {
    const active = CURRENT_ID === s.sample_id ? "active" : "";
    const pInfo = getPatternInfo(s.pattern);
    const qcBadge = s.has_qc
      ? (s.qc_passed ? `<span class="badge ok">QC PASS</span>` : `<span class="badge warn">QC FAIL</span>`)
      : `<span class="badge">No QC</span>`;
    const numPrefix = LIST_STATE.mode === "random" ? `<span style="color:var(--muted);font-weight:400">#${idx + 1}</span> ` : "";
    return `
      <div class="sample-item ${active}" data-sid="${escapeHtml(s.sample_id)}" onclick="selectSample('${escapeHtml(s.sample_id)}', { debounceMs: 80 })">
        <div class="top">
          <span>${numPrefix}${escapeHtml(s.sample_id)}</span>
          <span>${(s.duration_ms / 1000).toFixed(1)}s</span>
        </div>
        <div class="meta">
          <span class="badge">${escapeHtml(s.language)}</span>
          <span class="badge user" title="${escapeHtml(pInfo.key)}">${escapeHtml(pInfo.label)}</span>
          ${qcBadge}
        </div>
      </div>`;
  }).join("");
}

function highlightActiveItem(sampleId) {
  document.querySelectorAll("#sampleList .sample-item").forEach(node => {
    const isMatch = node.dataset.sid === sampleId;
    node.classList.toggle("active", isMatch);
    if (isMatch) {
      node.scrollIntoView({ block: "nearest" });
    }
  });
}

function onCategoryChange() {
  populatePatternOptions();
  LIST_STATE.page = 1;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在按大类筛选..." });
}

function onPatternChange() {
  updatePatternDescBox();
  LIST_STATE.page = 1;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在按类型筛选..." });
}

function onFilterChanged() {
  LIST_STATE.page = 1;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在筛选..." });
}

function onSearchInput() {
  clearTimeout(SEARCH_TIMER);
  SEARCH_TIMER = setTimeout(() => {
    LIST_STATE.page = 1;
    fetchSampleList({ autoSelectFirst: false, loadingMsg: "正在搜索..." });
  }, 240);
}

function drawRandom20() {
  LIST_STATE.mode = "random";
  LIST_STATE.randomSize = 20;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在随机抽取 20 条..." });
}

function exitRandomMode() {
  LIST_STATE.mode = "page";
  LIST_STATE.page = 1;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在返回分页列表..." });
}

function gotoPage(p) {
  const target = Math.max(1, Math.min(LIST_STATE.totalPages, p));
  if (target === LIST_STATE.page && LIST_STATE.mode === "page") return;
  LIST_STATE.mode = "page";
  LIST_STATE.page = target;
  fetchSampleList({ autoSelectFirst: true, loadingMsg: `正在加载第 ${target} 页...` });
}

function resetDatasetFilters() {
  document.getElementById("categoryFilter").value = "";
  document.getElementById("patternFilter").value = "";
  document.getElementById("langFilter").value = "";
  document.getElementById("qcFilter").value = "";
  document.getElementById("searchBox").value = "";
  LIST_STATE.mode = "page";
  LIST_STATE.page = 1;
  populatePatternOptions();
  fetchSampleList({ autoSelectFirst: true, loadingMsg: "正在重置列表..." });
}

function stepSample(delta) {
  if (!LIST_ITEMS.length) return;
  const idx = LIST_ITEMS.findIndex(s => s.sample_id === CURRENT_ID);
  const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(LIST_ITEMS.length - 1, idx + delta));
  if (nextIdx !== idx || idx < 0) {
    // Small debounce (130ms) so holding/spamming ↑↓ never queues up wasted audio downloads
    selectSample(LIST_ITEMS[nextIdx].sample_id, { debounceMs: 130 });
  }
}

document.addEventListener("keydown", (e) => {
  if (CURRENT_TAB !== "dataset") return;
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (e.key === "ArrowDown" || e.key === "j") {
    e.preventDefault();
    stepSample(1);
  } else if (e.key === "ArrowUp" || e.key === "k") {
    e.preventDefault();
    stepSample(-1);
  } else if (e.key === " ") {
    const mono = document.getElementById("monoPlayer");
    const stereo = document.getElementById("stereoPlayer");
    const target = (stereo && !stereo.paused) ? stereo : (mono || stereo);
    if (target) {
      e.preventDefault();
      if (target.paused) target.play().catch(() => {});
      else target.pause();
    }
  }
});

function selectSample(sampleId, { debounceMs = 80 } = {}) {
  CURRENT_ID = sampleId;
  highlightActiveItem(sampleId);

  // Immediately abort any previous pending detail fetch & abandoned audio downloads!
  clearTimeout(SWITCH_TIMER);
  if (SAMPLE_ABORT) SAMPLE_ABORT.abort();
  teardownDetailAudios();

  // Instant UI feedback so rapid clicks feel responsive
  const cached = DETAIL_CACHE.get(sampleId);
  if (cached) {
    CURRENT_DETAIL = cached;
    setDetailLoading(false);
    renderSampleDetail(cached, { immediateAudio: debounceMs === 0 });
    return;
  }

  setDetailLoading(true, `正在加载样本 ${sampleId} ...`);
  const runLoad = async () => {
    if (CURRENT_ID !== sampleId) return;
    SAMPLE_ABORT = new AbortController();
    try {
      const res = await fetch(`/api/sample/${encodeURIComponent(sampleId)}`, { signal: SAMPLE_ABORT.signal });
      if (!res.ok) {
        if (CURRENT_ID === sampleId) {
          setDetailLoading(false);
          document.getElementById("detailArea").innerHTML = `<div class="card">加载样本 ${escapeHtml(sampleId)} 失败。</div>`;
        }
        return;
      }
      const data = await res.json();
      if (DETAIL_CACHE.size >= 100) {
        const oldestKey = DETAIL_CACHE.keys().next().value;
        DETAIL_CACHE.delete(oldestKey);
      }
      DETAIL_CACHE.set(sampleId, data);

      if (CURRENT_ID !== sampleId) return;
      CURRENT_DETAIL = data;
      setDetailLoading(false);
      renderSampleDetail(data, { immediateAudio: true });
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (CURRENT_ID === sampleId) {
        setDetailLoading(false);
        document.getElementById("detailArea").innerHTML = `<div class="card">网络错误：无法加载样本 ${escapeHtml(sampleId)}。</div>`;
      }
    }
  };

  if (debounceMs > 0) {
    SWITCH_TIMER = setTimeout(runLoad, debounceMs);
  } else {
    runLoad();
  }
}

function prefetchNextAfterReady(currentSampleId) {
  const idx = LIST_ITEMS.findIndex(x => x.sample_id === currentSampleId);
  if (idx < 0 || idx + 1 >= LIST_ITEMS.length) return;
  const nextId = LIST_ITEMS[idx + 1].sample_id;
  if (!DETAIL_CACHE.has(nextId)) {
    fetch(`/api/sample/${encodeURIComponent(nextId)}`)
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (!data) return;
        DETAIL_CACHE.set(nextId, data);
        const mono = data.sample && data.sample.mono_audio;
        if (mono && mono.path) {
          fetch(`/api/prewarm?path=${encodeURIComponent(mono.path)}&fmt=${AUDIO_MODE}`).catch(() => {});
        }
      })
      .catch(() => {});
  } else {
    const data = DETAIL_CACHE.get(nextId);
    const mono = data && data.sample && data.sample.mono_audio;
    if (mono && mono.path) {
      fetch(`/api/prewarm?path=${encodeURIComponent(mono.path)}&fmt=${AUDIO_MODE}`).catch(() => {});
    }
  }
}

function renderSampleDetail(payload, { immediateAudio = true } = {}) {
  teardownDetailAudios();
  const s = payload.sample;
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
      const isBgNoise = ev.event_type === "ambient_sound" || ev.event_type === "ambient_music";
      const cls = `ev-block ${lane.key} ${ev.interrupted ? "interrupted" : ""} ${isHold ? "hold" : ""} ${isBgNoise ? "noise-bg" : ""}`;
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
  const ver = payload.cache_token || DATASET_META.cache_token || "0";
  const monoUrl = s.mono_audio ? `/api/audio?path=${encodeURIComponent(s.mono_audio.path)}&fmt=${AUDIO_MODE}&v=${encodeURIComponent(ver)}` : "";
  const stereoUrl = s.stereo_audio ? `/api/audio?path=${encodeURIComponent(s.stereo_audio.path)}&fmt=${AUDIO_MODE}&v=${encodeURIComponent(ver)}` : "";

  const curIdx = LIST_ITEMS.findIndex(x => x.sample_id === s.sample_id);
  const posLabel = curIdx >= 0 ? `${curIdx + 1} / ${LIST_ITEMS.length}` : "";

  document.getElementById("detailArea").innerHTML = `
    <div class="card">
      <h2>
        <span>${escapeHtml(s.sample_id)} · ${escapeHtml(pInfo.label)} <span class="badge">${escapeHtml(s.pattern)}</span> <span class="badge assistant">${escapeHtml(pInfo.categoryLabel)}</span></span>
        <span style="display:flex;align-items:center;gap:6px;">
          <span class="sub">${posLabel}</span>
          <button class="btn sm" onclick="stepSample(-1)" ${curIdx <= 0 ? "disabled" : ""}>上一条 ↑</button>
          <button class="btn sm" onclick="stepSample(1)" ${curIdx < 0 || curIdx >= LIST_ITEMS.length - 1 ? "disabled" : ""}>下一条 ↓</button>
        </span>
      </h2>
      ${s.scenario ? `<div class="sub" style="margin-bottom:6px;">场景：${escapeHtml(s.scenario)}</div>` : ""}
      ${pInfo.desc ? `<div class="sub" style="margin-bottom:10px;">特征说明：${escapeHtml(pInfo.desc)}</div>` : ""}
      <div class="meta-grid">
        <div class="kv"><div class="k">语言 / 总时长</div><div class="v">${escapeHtml(s.language)} / ${(s.duration_ms/1000).toFixed(2)}s</div></div>
        <div class="kv"><div class="k">User 音色</div><div class="v">${escapeHtml(s.user_voice_id)}</div></div>
        <div class="kv"><div class="k">Assistant 音色</div><div class="v">${escapeHtml(s.assistant_voice_id)}</div></div>
        <div class="kv"><div class="k">底噪 / AEC 回声残余</div><div class="v">${s.ambient_noise_dbfs ?? "-"} dBFS / ${s.has_aec_echo ? "有" : "无"}</div></div>
        ${s.ambient_noise_scene ? `<div class="kv"><div class="k">环境背景音</div><div class="v">${escapeHtml(s.ambient_noise_scene)}</div></div>` : ""}
        <div class="kv"><div class="k">QC 状态</div><div class="v">${s.qc ? (s.qc.passed ? "PASS" : "FAIL: " + (s.qc.reasons||[]).join(",")) : "未跑 QC"}</div></div>
      </div>
    </div>

    <div class="card">
      <h2>音频试听（点击时间轴任意块可跳转播放）</h2>
      <div class="players">
        <div class="player-box">
          <div class="player-head">
            <label>混音单声道 (_mono.wav) — 推荐整体听感</label>
            <span id="monoStatusBadge" class="audio-status loading"><span class="spinner"></span> 准备加载...</span>
          </div>
          ${monoUrl ? `<audio id="monoPlayer" controls preload="auto" data-src="${monoUrl}" onplay="pauseOtherAudios(this)"></audio>` : `<div class="sub">未生成 mono_audio</div>`}
        </div>
        <div class="player-box">
          <div class="player-head">
            <label>双声道 (_stereo.wav: 左=User, 右=Assistant)</label>
            <span id="stereoStatusBadge" class="audio-status">点播放按需加载</span>
          </div>
          ${stereoUrl ? `
            <audio id="stereoPlayer" controls preload="none" src="${stereoUrl}" onplay="pauseOtherAudios(this)"></audio>
            <div class="channel-btns">
              <button class="btn ch-btn active" data-mode="both" onclick="setStereoChannel('both', true)">双轨立体声</button>
              <button class="btn ch-btn" data-mode="user" onclick="setStereoChannel('user', true)">只听 User (Ch0)</button>
              <button class="btn ch-btn" data-mode="assistant" onclick="setStereoChannel('assistant', true)">只听 Assistant (Ch1)</button>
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
  if (monoEl) {
    bindAudioStatus(monoEl, "monoStatusBadge", () => prefetchNextAfterReady(s.sample_id));
    const attachMono = () => {
      if (CURRENT_ID !== s.sample_id) return;
      const u = monoEl.dataset.src;
      if (u && !monoEl.getAttribute("src")) {
        setAudioBadge("monoStatusBadge", "loading", "音频加载中...");
        monoEl.src = u;
      }
    };
    if (immediateAudio) {
      attachMono();
    } else {
      // Delay attaching audio src by 120ms when flipping through cached items rapidly
      AUDIO_ATTACH_TIMER = setTimeout(attachMono, 120);
    }
  } else {
    setAudioBadge("monoStatusBadge", "", "无音频");
  }
  if (stereoEl) {
    bindAudioStatus(stereoEl, "stereoStatusBadge");
    stereoEl.addEventListener("play", () => setupStereoRouting(stereoEl), { once: true });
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

  grid.innerHTML = items.map((v, idx) => {
    const roleCls = v.role_hint === "assistant" ? "assistant" : (v.role_hint === "user" ? "user" : "");
    const durBadge = v.duration_s != null ? `<span class="badge ok">${v.duration_s.toFixed(2)}s</span>` : "";
    const ver = v.mtime_ns || 0;
    const audioUrl = `/api/voice_audio?voice_id=${encodeURIComponent(v.voice_id)}&fmt=${AUDIO_MODE}&v=${ver}`;
    const badgeId = `voiceStatus_${idx}`;
    const audioHtml = v.has_audio
      ? `<audio id="voiceAudio_${idx}" controls preload="none" src="${audioUrl}" onplay="pauseOtherAudios(this)"></audio>`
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
            ${v.has_audio ? `<span id="${badgeId}" class="audio-status">点播放试听</span>` : ""}
          </div>
        </div>
        ${audioHtml}
        ${v.ref_text ? `<div class="voice-field"><div class="k">参考文本 (ref_text)</div><div>${escapeHtml(v.ref_text)}</div></div>` : ""}
        ${v.instruct ? `<div class="voice-field"><div class="k">音色描述 (instruct)</div><div>${escapeHtml(v.instruct)}</div></div>` : ""}
        ${v.ref_audio_path ? `<div class="voice-path">${escapeHtml(v.ref_audio_path)}</div>` : ""}
      </div>`;
  }).join("");

  items.forEach((v, idx) => {
    if (!v.has_audio) return;
    const el = document.getElementById(`voiceAudio_${idx}`);
    bindAudioStatus(el, `voiceStatus_${idx}`);
  });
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
  setStereoChannel(STEREO_MODE, false);
}

function setStereoChannel(mode, autoPlay = false) {
  STEREO_MODE = mode;
  document.querySelectorAll(".ch-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  if (STEREO_GAINS) {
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
  if (autoPlay) {
    const stereoEl = document.getElementById("stereoPlayer");
    if (stereoEl && stereoEl.paused) {
      stereoEl.play().catch(() => {});
    }
  }
}

function jumpToMs(ms) {
  const mono = document.getElementById("monoPlayer");
  const stereo = document.getElementById("stereoPlayer");
  const target = (stereo && !stereo.paused) ? stereo : (mono || stereo);
  if (!target) return;
  if (target === mono && !mono.getAttribute("src") && mono.dataset.src) {
    mono.src = mono.dataset.src;
  }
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


@dataclass
class _SampleSummary:
    sample_id: str
    pattern: str
    category: str
    language: str
    duration_ms: int
    has_qc: bool
    qc_passed: bool
    scenario: str
    mono_rel_path: str | None
    search_blob: str
    byte_offset: int
    byte_length: int

    def to_list_item(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "pattern": self.pattern,
            "category": self.category,
            "language": self.language,
            "duration_ms": self.duration_ms,
            "has_qc": self.has_qc,
            "qc_passed": self.qc_passed,
            "scenario": self.scenario,
        }


class _DatasetIndex:
    """Memory-lightweight byte-offset index for huge JSONL datasets (10k-100k+ samples)."""

    def __init__(self, data_dir: Path | None, explicit_manifest: Path | None) -> None:
        self._data_dir = data_dir
        self._explicit_manifest = explicit_manifest
        self._lock = threading.Lock()
        self._sig: tuple[str, int, int] | None = None
        self._manifest_path: Path | None = None
        self._summaries: list[_SampleSummary] = []
        self._by_id: dict[str, _SampleSummary] = {}
        self._stats: dict[str, Any] = self._empty_stats()
        self._detail_cache: OrderedDict[tuple[str, int, int, str], dict[str, Any]] = OrderedDict()

    @staticmethod
    def _empty_stats() -> dict[str, Any]:
        return {
            "total_count": 0,
            "total_duration_ms": 0,
            "total_hours": 0.0,
            "qc_passed_count": 0,
            "qc_failed_count": 0,
            "by_language": {},
            "by_pattern": {},
            "by_category": {},
        }

    def _resolve_manifest(self) -> Path | None:
        if self._data_dir is None:
            return None
        return _find_manifest(self._data_dir, str(self._explicit_manifest) if self._explicit_manifest else None)

    def ensure_loaded(self, force: bool = False) -> tuple[Path | None, tuple[str, int, int] | None]:
        mf = self._resolve_manifest()
        if mf is None:
            return None, None
        st = mf.stat()
        sig = (str(mf), st.st_mtime_ns, st.st_size)
        with self._lock:
            if not force and self._sig == sig:
                return self._manifest_path, self._sig

        summaries: list[_SampleSummary] = []
        by_id: dict[str, _SampleSummary] = {}
        total_dur = 0
        qc_pass = 0
        qc_fail = 0
        by_lang: dict[str, dict[str, int]] = {}
        by_pat: dict[str, dict[str, int]] = {}
        by_cat: dict[str, dict[str, int]] = {}

        with mf.open("rb") as f:
            while True:
                offset = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue

                sid = str(rec.get("sample_id") or "")
                if not sid:
                    continue
                pat = str(rec.get("pattern") or "")
                cat = PATTERN_TO_CATEGORY.get(pat, "other")
                lang = str(rec.get("language") or "")
                dur = int(rec.get("duration_ms") or 0)
                qc = rec.get("qc")
                has_qc = isinstance(qc, dict)
                qc_ok = bool(qc.get("passed")) if has_qc else False
                scenario = str(rec.get("scenario") or "")
                mono = rec.get("mono_audio")
                mono_rel = str(mono.get("path")) if isinstance(mono, dict) and mono.get("path") else None

                text_parts = [sid, pat, lang, scenario, str(rec.get("user_voice_id") or ""), str(rec.get("assistant_voice_id") or "")]
                for ev in rec.get("events") or ():
                    if isinstance(ev, dict):
                        txt = ev.get("actual_spoken_text") or ev.get("full_text")
                        if txt:
                            text_parts.append(str(txt))
                blob = " ".join(text_parts).lower()

                item = _SampleSummary(
                    sample_id=sid,
                    pattern=pat,
                    category=cat,
                    language=lang,
                    duration_ms=dur,
                    has_qc=has_qc,
                    qc_passed=qc_ok,
                    scenario=scenario,
                    mono_rel_path=mono_rel,
                    search_blob=blob,
                    byte_offset=offset,
                    byte_length=len(raw_line),
                )
                summaries.append(item)
                by_id[sid] = item

                total_dur += dur
                if has_qc:
                    if qc_ok:
                        qc_pass += 1
                    else:
                        qc_fail += 1

                for bucket, key in ((by_lang, lang), (by_pat, pat), (by_cat, cat)):
                    if key not in bucket:
                        bucket[key] = {"count": 0, "duration_ms": 0}
                    bucket[key]["count"] += 1
                    bucket[key]["duration_ms"] += dur

        stats = {
            "total_count": len(summaries),
            "total_duration_ms": total_dur,
            "total_hours": round(total_dur / 3_600_000.0, 3),
            "qc_passed_count": qc_pass,
            "qc_failed_count": qc_fail,
            "by_language": by_lang,
            "by_pattern": by_pat,
            "by_category": by_cat,
        }

        with self._lock:
            self._sig = sig
            self._manifest_path = mf
            self._summaries = summaries
            self._by_id = by_id
            self._stats = stats
            self._detail_cache.clear()
        return mf, sig

    def get_stats(self, force: bool = False) -> tuple[str | None, int, dict[str, Any]]:
        mf, sig = self.ensure_loaded(force=force)
        mtime_ns = sig[1] if sig else 0
        with self._lock:
            return (mf.name if mf else None), mtime_ns, self._stats

    def query(
        self,
        *,
        category: str = "",
        pattern: str = "",
        lang: str = "",
        qc: str = "",
        q: str = "",
        mode: Literal["page", "random"] = "page",
        page: int = 1,
        page_size: int = 50,
        sample_size: int = 20,
        seed: int | None = None,
        force: bool = False,
    ) -> tuple[list[_SampleSummary], int, int, int, int, int]:
        _, sig = self.ensure_loaded(force=force)
        mtime_ns = sig[1] if sig else 0
        with self._lock:
            pool = self._summaries

        q_low = q.strip().lower()
        filtered: list[_SampleSummary] = []
        filtered_dur = 0
        for s in pool:
            if category and s.category != category:
                continue
            if pattern and s.pattern != pattern:
                continue
            if lang and s.language != lang:
                continue
            if qc == "pass" and not (s.has_qc and s.qc_passed):
                continue
            if qc == "fail" and not (s.has_qc and not s.qc_passed):
                continue
            if q_low and q_low not in s.search_blob:
                continue
            filtered.append(s)
            filtered_dur += s.duration_ms

        total_filtered = len(filtered)
        if mode == "random":
            k = min(max(1, sample_size), total_filtered)
            rng = random.Random(seed) if seed is not None else random.SystemRandom()
            chosen = rng.sample(filtered, k) if k > 0 else []
            return chosen, total_filtered, filtered_dur, 1, 1, mtime_ns

        ps = max(1, min(200, page_size))
        total_pages = max(1, math.ceil(total_filtered / ps))
        cur_page = max(1, min(total_pages, page))
        start = (cur_page - 1) * ps
        chosen = filtered[start : start + ps]
        return chosen, total_filtered, filtered_dur, cur_page, total_pages, mtime_ns

    def get_sample_detail(self, sample_id: str) -> tuple[dict[str, Any] | None, int]:
        # Fast path: avoid NFS stat() on every single sample click; index is refreshed on /api/stats or /api/samples
        with self._lock:
            mf = self._manifest_path
            sig = self._sig
            summary = self._by_id.get(sample_id)
            if mf is not None and sig is not None and summary is not None:
                cache_key = (sig[0], sig[1], sig[2], sample_id)
                hit = self._detail_cache.get(cache_key)
                if hit is not None:
                    self._detail_cache.move_to_end(cache_key)
                    return hit, sig[1]

        if mf is None or sig is None or summary is None:
            mf, sig = self.ensure_loaded(force=False)
            if mf is None or sig is None:
                return None, 0
            with self._lock:
                summary = self._by_id.get(sample_id)
                if summary is None:
                    return None, sig[1]
                cache_key = (sig[0], sig[1], sig[2], sample_id)

        with mf.open("rb") as f:
            f.seek(summary.byte_offset)
            raw = f.read(summary.byte_length)
        record = json.loads(raw.decode("utf-8"))

        with self._lock:
            self._detail_cache[cache_key] = record
            if len(self._detail_cache) > 256:
                self._detail_cache.popitem(last=False)
        return record, sig[1]


class _FastAudioStore:
    """In-memory LRU audio cache with single-flight dedup, foreground priority & fast MP3 pipe."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._max_bytes = max_bytes
        self._cur_bytes = 0
        self._cache: OrderedDict[tuple[str, int, int, str], _CachedAudio] = OrderedDict()
        self._inflight: dict[tuple[str, int, int, str], threading.Event] = {}
        self._fg_active = 0
        self._lock = threading.Lock()
        # Keep prewarm pool small (2 workers) so background jobs never starve foreground clicks
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio_prewarm")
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
    def _wav_channels_from_bytes(wav_bytes: bytes) -> int:
        # Parse WAV header in memory (avoids an extra NFS open/stat)
        if len(wav_bytes) >= 24 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
            try:
                ch = struct.unpack_from("<H", wav_bytes, 22)[0]
                if ch in (1, 2):
                    return ch
            except Exception:
                pass
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                return max(1, int(wf.getnchannels()))
        except Exception:
            return 1

    def _encode_fast(self, path: Path) -> tuple[bytes, str, str]:
        # Single NFS read into memory, then pipe into fast LAME (`-compression_level 9` is ~4x faster)
        wav_bytes = path.read_bytes()
        if self.encoder == "ffmpeg_mp3" and self._ffmpeg_bin:
            channels = self._wav_channels_from_bytes(wav_bytes)
            cmd = [
                self._ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-vn",
                "-ac",
                str(2 if channels >= 2 else 1),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k" if channels >= 2 else "48k",
                "-compression_level",
                "9",
            ]
            if channels >= 2:
                # Strict simple stereo so Ch0 (User) and Ch1 (Assistant) never bleed when soloed
                cmd.extend(["-joint_stereo", "0"])
            cmd.extend(["-f", "mp3", "pipe:1"])
            try:
                mp3_bytes = subprocess.check_output(cmd, input=wav_bytes, stderr=subprocess.DEVNULL, timeout=30)
                if mp3_bytes:
                    return mp3_bytes, "audio/mpeg", f"{path.stem}.mp3"
            except Exception:
                pass

        if self.encoder == "soundfile_mp3":
            try:
                import soundfile as sf

                data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                buf = io.BytesIO()
                sf.write(buf, data, int(sr), format="MP3")
                mp3_bytes = buf.getvalue()
                if mp3_bytes:
                    return mp3_bytes, "audio/mpeg", f"{path.stem}.mp3"
            except Exception:
                pass

        return wav_bytes, "audio/wav", path.name

    def get(self, path: Path, fmt: str = "fast", foreground: bool = True) -> _CachedAudio | None:
        st = path.stat()
        mode = "fast" if fmt == "fast" and self.encoder != "wav" else "wav"
        if mode == "wav" and st.st_size > 32 * 1024 * 1024:
            return None

        key = (str(path), st.st_mtime_ns, st.st_size, mode)

        # Single-flight dedup: if another thread is already encoding this exact file, wait for it
        wait_event: threading.Event | None = None
        is_owner = False
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            if not foreground and self._fg_active > 0:
                # Yield immediately if a user click is currently being served
                return None
            existing_ev = self._inflight.get(key)
            if existing_ev is not None:
                wait_event = existing_ev
            else:
                ev = threading.Event()
                self._inflight[key] = ev
                is_owner = True
                if foreground:
                    self._fg_active += 1

        if wait_event is not None:
            wait_event.wait(timeout=30.0)
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    return hit
            # Fallback if owner failed
            return self.get(path, fmt=fmt, foreground=foreground)

        try:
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
        finally:
            if is_owner:
                with self._lock:
                    if foreground:
                        self._fg_active = max(0, self._fg_active - 1)
                    done_ev = self._inflight.pop(key, None)
                    if done_ev is not None:
                        done_ev.set()

    def prewarm(self, paths: list[Path], fmt: str = "fast", limit: int = 4) -> None:
        for p in paths[:limit]:
            if p.is_file():
                self._pool.submit(self._safe_prewarm_one, p, fmt)

    def _safe_prewarm_one(self, path: Path, fmt: str) -> None:
        try:
            self.get(path, fmt=fmt, foreground=False)
        except Exception:
            pass


def _serve_bytes_with_range(request: Request, entry: _CachedAudio) -> Response:
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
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
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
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
    dataset_index = _DatasetIndex(resolved_dir, manifest_path)
    meta_lock = threading.Lock()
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
            audio_store.prewarm(list(audio_map.values()), limit=12)
        return voices, audio_map

    if resolved_voices is not None:
        _get_voices_cached(force=True)
    if resolved_dir is not None:
        try:
            dataset_index.ensure_loaded(force=True)
        except FileNotFoundError:
            pass

    app = FastAPI(title="DataGenerator Full-Duplex & Voice Bank Inspector")
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/stats")
    def get_stats(refresh: int = Query(0)) -> dict[str, Any]:
        mf_name, mtime_ns, stats = dataset_index.get_stats(force=bool(refresh))
        return {
            "data_dir": str(resolved_dir) if resolved_dir else None,
            "manifest": mf_name,
            "cache_token": f"{boot_token}_{mtime_ns}",
            "encoder": audio_store.encoder_label,
            "stats": stats,
        }

    @app.get("/api/samples")
    def list_samples(
        category: str = Query(""),
        pattern: str = Query(""),
        lang: str = Query(""),
        qc: str = Query(""),
        q: str = Query(""),
        mode: Literal["page", "random"] = Query("page"),
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
        sample_size: int = Query(20, ge=1, le=100),
        seed: Optional[int] = Query(None),
        refresh: int = Query(0),
    ) -> dict[str, Any]:
        chosen, total_filtered, filtered_dur, cur_page, total_pages, mtime_ns = dataset_index.query(
            category=category,
            pattern=pattern,
            lang=lang,
            qc=qc,
            q=q,
            mode=mode,
            page=page,
            page_size=page_size,
            sample_size=sample_size,
            seed=seed,
            force=bool(refresh),
        )
        # Gently prewarm only the first 3 clips (foreground clicks always preempt prewarm)
        if resolved_dir is not None and chosen:
            prewarm_paths = [
                (resolved_dir / s.mono_rel_path).resolve()
                for s in chosen[:3]
                if s.mono_rel_path
            ]
            audio_store.prewarm(prewarm_paths, limit=3)

        return {
            "data_dir": str(resolved_dir) if resolved_dir else None,
            "cache_token": f"{boot_token}_{mtime_ns}",
            "encoder": audio_store.encoder_label,
            "mode": mode,
            "page": cur_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "total_filtered": total_filtered,
            "filtered_duration_ms": filtered_dur,
            "items": [s.to_list_item() for s in chosen],
        }

    @app.get("/api/sample/{sample_id}")
    def get_sample(sample_id: str) -> dict[str, Any]:
        record, mtime_ns = dataset_index.get_sample_detail(sample_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")
        return {
            "cache_token": f"{boot_token}_{mtime_ns}",
            "sample": record,
        }

    @app.get("/api/prewarm")
    def prewarm_audio(
        path: str = Query(...),
        fmt: Literal["fast", "wav"] = Query("fast"),
    ) -> dict[str, str]:
        if resolved_dir is None:
            return {"status": "ignored"}
        target = (resolved_dir / path).resolve()
        try:
            target.relative_to(resolved_dir)
        except ValueError:
            return {"status": "forbidden"}
        if target.is_file():
            audio_store.prewarm([target], fmt=fmt, limit=1)
        return {"status": "queued"}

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

        entry = audio_store.get(target, fmt=fmt, foreground=True)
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

        entry = audio_store.get(target, fmt=fmt, foreground=True)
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
