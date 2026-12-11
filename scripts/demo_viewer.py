#!/usr/bin/env python3
"""Lightweight web inspector for Full-Duplex generated datasets.

Run on the H200 server:
  ./envs/datagen/bin/python scripts/demo_viewer.py --dir outputs/trial10 --port 7860

Then forward the port from your local Mac:
  ssh -L 7860:127.0.0.1:7860 root@<SERVER_IP>
and open http://127.0.0.1:7860 in your local browser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DataGenerator · Full-Duplex Audio Inspector</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --user: #38bdf8; --asst: #a78bfa;
    --noise: #f59e0b; --danger: #f43f5e; --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
  header { padding: 12px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: var(--panel-2); }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .sub { color: var(--muted); font-size: 12px; }
  .layout { display: grid; grid-template-columns: 320px 1fr; flex: 1; min-height: 0; }
  .sidebar { border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; background: var(--panel-2); }
  .filters { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  .filters select, .filters input { width: 100%; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; }
  .sample-list { overflow-y: auto; flex: 1; padding: 6px; }
  .sample-item { padding: 10px; border-radius: 8px; cursor: pointer; margin-bottom: 6px; border: 1px solid transparent; background: rgba(30,41,59,0.55); }
  .sample-item:hover { border-color: var(--border); }
  .sample-item.active { border-color: var(--user); background: rgba(56,189,248,0.12); }
  .sample-item .top { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }
  .sample-item .meta { margin-top: 4px; font-size: 11px; color: var(--muted); display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 11px; background: #334155; color: #e2e8f0; }
  .badge.ok { background: rgba(16,185,129,0.2); color: #34d399; }
  .badge.warn { background: rgba(244,63,94,0.2); color: #fb7185; }
  .main { overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #f8fafc; display: flex; justify-content: space-between; align-items: center; }
  .meta-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; font-size: 12px; }
  .kv { background: var(--panel-2); padding: 8px 10px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { margin-top: 2px; font-weight: 600; word-break: break-all; }
  .players { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .player-box { background: var(--panel-2); padding: 10px 12px; border-radius: 8px; }
  .player-box label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  audio { width: 100%; height: 36px; }
  .channel-btns { display: flex; gap: 6px; margin-top: 8px; }
  .btn { padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 12px; cursor: pointer; }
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
  .ev-block.interrupted { border-right: 3px solid var(--danger); opacity: 0.92; }
  .ev-block.hold { background: repeating-linear-gradient(45deg, rgba(148,163,184,0.25), rgba(148,163,184,0.25) 6px, transparent 6px, transparent 12px); color: var(--text); border: 1px dashed #64748b; }
  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: #fb7185; pointer-events: none; z-index: 10; display: none; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .cut-tail { color: #fb7185; text-decoration: line-through; opacity: 0.75; }
  pre { margin: 0; background: var(--panel-2); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 11px; max-height: 360px; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } .players { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>DataGenerator · Full-Duplex Audio Inspector</h1>
    <div class="sub" id="summaryBar">Loading dataset...</div>
  </div>
  <div>
    <button class="btn" onclick="loadSamples()">刷新列表</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <select id="patternFilter" onchange="renderList()">
        <option value="">全部 Pattern (10类)</option>
      </select>
      <select id="langFilter" onchange="renderList()">
        <option value="">全部语言 (ZH + EN)</option>
        <option value="zh">中文 (zh)</option>
        <option value="en">英文 (en)</option>
      </select>
      <input id="searchBox" placeholder="搜索 sample_id / 文本..." oninput="renderList()" />
    </div>
    <div class="sample-list" id="sampleList"></div>
  </aside>

  <main class="main" id="detailArea">
    <div class="card">左侧选择一条样本开始查看时间轴与试听。</div>
  </main>
</div>

<script>
let ALL_SAMPLES = [];
let CURRENT = null;
let AUDIO_CTX = null;
let STEREO_NODE = null;
let STEREO_GAINS = null;
let STEREO_MODE = "both";

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  ALL_SAMPLES = data.samples || [];
  document.getElementById("summaryBar").textContent =
    `目录: ${data.data_dir} | 清单: ${data.manifest} | 共 ${ALL_SAMPLES.length} 条样本`;

  const pSel = document.getElementById("patternFilter");
  const prevVal = pSel.value;
  const patterns = [...new Set(ALL_SAMPLES.map(s => s.pattern))].sort();
  pSel.innerHTML = `<option value="">全部 Pattern (${ALL_SAMPLES.length})</option>` +
    patterns.map(p => `<option value="${p}">${p} (${ALL_SAMPLES.filter(s => s.pattern === p).length})</option>`).join("");
  pSel.value = prevVal;

  renderList();
  if (!CURRENT && ALL_SAMPLES.length > 0) selectSample(ALL_SAMPLES[0].sample_id);
}

function renderList() {
  const pf = document.getElementById("patternFilter").value;
  const lf = document.getElementById("langFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();

  const items = ALL_SAMPLES.filter(s => {
    if (pf && s.pattern !== pf) return false;
    if (lf && s.language !== lf) return false;
    if (q) {
      const hay = JSON.stringify(s).toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const el = document.getElementById("sampleList");
  el.innerHTML = items.map(s => {
    const active = CURRENT && CURRENT.sample_id === s.sample_id ? "active" : "";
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
          <span class="badge">${s.pattern}</span>
          ${qcBadge}
        </div>
      </div>`;
  }).join("");
}

function setupStereoRouting(audioEl) {
  // Use Web Audio ChannelSplitter so user can solo Ch0 (User) or Ch1 (Assistant) live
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
  // Route selected channels to both ears when soloed so it's comfortable on headphones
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
  const target = (mono && !mono.paused) ? mono : (stereo || mono);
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
    { key: "noise", label: "Noise" },
  ].filter(l => l.key !== "noise" || events.some(e => e.track === "noise"));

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

  const monoUrl = s.mono_audio ? `/api/audio?path=${encodeURIComponent(s.mono_audio.path)}` : "";
  const stereoUrl = s.stereo_audio ? `/api/audio?path=${encodeURIComponent(s.stereo_audio.path)}` : "";

  document.getElementById("detailArea").innerHTML = `
    <div class="card">
      <h2>
        <span>${s.sample_id} · ${s.pattern}</span>
        <span class="sub">${escapeHtml(s.scenario)}</span>
      </h2>
      <div class="meta-grid">
        <div class="kv"><div class="k">语言 / 总时长</div><div class="v">${s.language} / ${(s.duration_ms/1000).toFixed(2)}s</div></div>
        <div class="kv"><div class="k">User 音色</div><div class="v">${escapeHtml(s.user_voice_id)}</div></div>
        <div class="kv"><div class="k">Assistant 音色</div><div class="v">${escapeHtml(s.assistant_voice_id)}</div></div>
        <div class="kv"><div class="k">底噪 / AEC 回声残余</div><div class="v">${s.ambient_noise_dbfs ?? "-"} dBFS / ${s.has_aec_echo ? "有" : "无"}</div></div>
        <div class="kv"><div class="k">QC 状态</div><div class="v">${s.qc ? (s.qc.passed ? "PASS" : "FAIL: " + (s.qc.reasons||[]).join(",")) : "未跑 QC"}</div></div>
      </div>
    </div>

    <div class="card">
      <h2>音频试听（点击下方时间轴任意块可跳转播放）</h2>
      <div class="players">
        <div class="player-box">
          <label>混音单声道 (_mono.wav) — 推荐整体听感</label>
          ${monoUrl ? `<audio id="monoPlayer" controls src="${monoUrl}"></audio>` : `<div class="sub">未生成 mono_audio</div>`}
        </div>
        <div class="player-box">
          <label>双声道 (_stereo.wav: 左=User, 右=Assistant)</label>
          ${stereoUrl ? `
            <audio id="stereoPlayer" controls src="${stereoUrl}"></audio>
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

loadSamples();
</script>
</body>
</html>
"""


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


def create_app(data_dir: Path, manifest_path: Path | None = None) -> FastAPI:
    resolved_dir = data_dir.resolve()
    app = FastAPI(title="DataGenerator Full-Duplex Inspector")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        mf = _find_manifest(resolved_dir, str(manifest_path) if manifest_path else None)
        records = _load_records(mf)
        return {
            "data_dir": str(resolved_dir),
            "manifest": mf.name,
            "samples": records,
        }

    @app.get("/api/audio")
    def get_audio(path: str = Query(..., description="Relative audio path under data_dir")) -> FileResponse:
        target = (resolved_dir / path).resolve()
        try:
            target.relative_to(resolved_dir)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Access outside data_dir is forbidden.") from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {path}")
        return FileResponse(target, media_type="audio/wav", filename=target.name)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Web inspector for Full-Duplex generated datasets.")
    parser.add_argument("--dir", required=True, help="Output directory containing dataset.jsonl and audio/")
    parser.add_argument("--manifest", default=None, help="Optional explicit JSONL path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = create_app(Path(args.dir), Path(args.manifest) if args.manifest else None)
    print(f"Inspector running at http://{args.host}:{args.port}")
    print(f"On your local Mac, forward with: ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server_ip>")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
