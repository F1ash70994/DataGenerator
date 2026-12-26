#!/usr/bin/env python3
"""Build a zero-copy, reference-indexed bilingual (ZH/EN) voice bank from Emilia-Dataset.

Zero-copy indexing (no audio duplication on disk):
  - Unpacked Emilia files (mp3/wav/flac + sidecar .json or .jsonl manifests):
      `ref_audio_path` stores the direct absolute file path on disk.
  - WebDataset `.tar` shards (official HuggingFace `amphion/Emilia-Dataset` layout):
      `ref_audio_path` stores an O(1) byte-range reference URI:
        tar:///abs/path/to/ZH-B000000.tar?offset=123456&size=48120&ext=.mp3
      Supported natively by `serve_qwen3_tts.py`, `serve_cosyvoice.py`, and `serve_indextts.py`
      via direct `seek(offset)` + `read(size)` with zero persistent disk copies!

Filters every candidate clip to the universal sweet spot for Qwen3-TTS / Fun-CosyVoice3 / IndexTTS-2.5:
  - Duration strictly within `[3.5s, 8.5s]` (ideal ~5.5s)
  - Emilia DNSMOS quality score >= 3.2 (configurable)
  - Clean single-language transcript, natural speaking rate, no music/applause tags
  - Strictly 1 clip per unique speaker ID, spread across shuffled shards for maximal diversity

Usage:
  ./envs/datagen/bin/python scripts/build_emilia_voice_bank.py \
      --emilia-root /path/to/Emilia-Dataset \
      --zh-count 800 \
      --en-count 800 \
      --keep-assistants-from configs/voices.local.jsonl \
      --output-jsonl configs/voices.emilia_1600.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import statistics
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
_BAD_TEXT_RE = re.compile(
    r"(?:\[.*?\]|\(.*?(?:music|applause|laugh|noise|inaudible).*?\)|<[^>]+>|♪|♫|http://|https://|www\.)",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{4,}")


@dataclass
class EmiliaCandidate:
    language: Literal["zh", "en"]
    speaker_id: str
    clip_id: str
    ref_audio_path: str
    ref_text: str
    duration_s: float
    dnsmos: Optional[float]
    gender: Literal["male", "female", "unknown"]
    shard_id: str
    storage_mode: Literal["direct_path", "tar_uri"]
    score: float


def _normalize_language(raw: Any) -> Optional[Literal["zh", "en"]]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("zh", "cn", "zh-cn", "chinese", "mandarin"):
        return "zh"
    if s in ("en", "en-us", "en-gb", "english"):
        return "en"
    return None


def _guess_lang_from_path(path: Path) -> Optional[Literal["zh", "en"]]:
    parts_low = [p.lower() for p in path.parts]
    for p in reversed(parts_low):
        if p in ("zh", "chinese") or p.startswith(("zh-", "zh_")):
            return "zh"
        if p in ("en", "english") or p.startswith(("en-", "en_")):
            return "en"
    return None


def _normalize_gender(raw: Any) -> Literal["male", "female", "unknown"]:
    if raw is None:
        return "unknown"
    s = str(raw).strip().lower()
    if s in ("m", "male", "man", "男"):
        return "male"
    if s in ("f", "female", "woman", "女"):
        return "female"
    return "unknown"


def _parse_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        return v if v == v else None  # reject NaN
    except (TypeError, ValueError):
        return None


def _extract_dnsmos(meta: dict[str, Any]) -> Optional[float]:
    for key in ("dnsmos", "dnsmos_ovrl", "ovrl_mos", "mos"):
        if key in meta:
            v = meta[key]
            if isinstance(v, dict):
                for sub in ("ovrl", "OVRL", "overall", "score"):
                    parsed = _parse_float(v.get(sub))
                    if parsed is not None:
                        return parsed
            else:
                parsed = _parse_float(v)
                if parsed is not None:
                    return parsed
    return None


def _validate_and_score_candidate(
    meta: dict[str, Any],
    ref_audio_path: str,
    storage_mode: Literal["direct_path", "tar_uri"],
    shard_id: str,
    fallback_lang: Optional[Literal["zh", "en"]],
    fallback_clip_id: str,
    min_duration: float,
    max_duration: float,
    ideal_duration: float,
    min_dnsmos: float,
    allow_missing_dnsmos: bool,
) -> Optional[EmiliaCandidate]:
    lang = _normalize_language(meta.get("language") or meta.get("lang")) or fallback_lang
    if lang not in ("zh", "en"):
        return None

    duration = _parse_float(meta.get("duration") or meta.get("duration_s") or meta.get("dur"))
    if duration is None or not (min_duration <= duration <= max_duration):
        return None

    dnsmos = _extract_dnsmos(meta)
    if dnsmos is None:
        if not allow_missing_dnsmos:
            return None
    elif dnsmos < min_dnsmos:
        return None

    text = str(meta.get("text") or meta.get("transcript") or "").strip()
    if not text or _BAD_TEXT_RE.search(text) or _REPEAT_CHAR_RE.search(text):
        return None

    if lang == "zh":
        cjk_chars = _CJK_RE.findall(text)
        n_cjk = len(cjk_chars)
        non_space = len(re.sub(r"[\s，。！？、；：,.!?\"'“”‘’\-—…]+", "", text))
        if n_cjk < 12 or n_cjk > 42:
            return None
        if non_space == 0 or (n_cjk / non_space) < 0.78:
            return None
        # Reject unnaturally slow/mumbled or overly rushed/ASR-misaligned Whisper transcriptions
        # (e.g. >5.6 chars/s in ZH frequently causes Qwen3-TTS ICL voice_clone to miss EOS and loop)
        rate = n_cjk / duration
        if not (2.8 <= rate <= 5.6):
            return None
    else:
        words = _EN_WORD_RE.findall(text)
        n_words = len(words)
        alpha_chars = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        non_space = len(re.sub(r"[\s,.!?;:'\"\-—…]+", "", text))
        if n_words < 8 or n_words > 34:
            return None
        if non_space == 0 or (alpha_chars / non_space) < 0.78:
            return None
        rate = n_words / duration
        if not (1.6 <= rate <= 4.0):
            return None

    clip_id = str(meta.get("id") or fallback_clip_id).strip()
    speaker_id = str(meta.get("speaker") or meta.get("speaker_id") or "").strip()
    if not speaker_id:
        # Derive speaker ID from Emilia naming convention: ZH_B00000_S00123_W000045 -> ZH_B00000_S00123
        m = re.match(r"^([A-Za-z]+_B\d+_S\d+)", clip_id)
        speaker_id = m.group(1) if m else clip_id

    gender = _normalize_gender(meta.get("gender"))
    quality_base = dnsmos if dnsmos is not None else 3.2
    score = round(quality_base - 0.12 * abs(duration - ideal_duration), 4)

    return EmiliaCandidate(
        language=lang,
        speaker_id=speaker_id,
        clip_id=clip_id,
        ref_audio_path=ref_audio_path,
        ref_text=text,
        duration_s=round(duration, 3),
        dnsmos=round(dnsmos, 3) if dnsmos is not None else None,
        gender=gender,
        shard_id=shard_id,
        storage_mode=storage_mode,
        score=score,
    )


def verify_ref_audio_waveform(ref_audio_path: str, expected_duration_s: float) -> tuple[bool, str]:
    """Decode a reference clip (direct path or O(1) `tar://` URI) and reject corrupt/silent/clipping audio."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return True, "soundfile_unavailable_skipped"

    try:
        if ref_audio_path.startswith("tar://"):
            parsed = urlparse(ref_audio_path)
            tar_path = unquote(parsed.path)
            qs = parse_qs(parsed.query)
            if "offset" in qs and "size" in qs:
                with open(tar_path, "rb") as fp:
                    fp.seek(int(qs["offset"][0]))
                    raw_bytes = fp.read(int(qs["size"][0]))
            elif "member" in qs:
                with tarfile.open(tar_path, "r:*") as tf:
                    fobj = tf.extractfile(unquote(qs["member"][0]))
                    if fobj is None:
                        return False, "tar_member_missing"
                    raw_bytes = fobj.read()
            else:
                return False, "invalid_tar_uri"
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        else:
            wav, sr = sf.read(ref_audio_path, dtype="float32", always_2d=False)
    except Exception as exc:
        return False, f"decode_error:{exc.__class__.__name__}"

    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.size == 0 or sr <= 0:
        return False, "empty_audio"

    actual_dur = len(arr) / float(sr)
    if abs(actual_dur - expected_duration_s) > 1.2:
        return False, f"duration_mismatch({actual_dur:.2f}s!={expected_duration_s:.2f}s)"

    peak = float(np.max(np.abs(arr)))
    if peak >= 0.998:
        return False, f"clipping({peak:.3f})"

    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-8))
    if rms_db < -36.0 or rms_db > -6.0:
        return False, f"bad_rms({rms_db:.1f}dBFS)"

    # Active speech ratio across 20ms frames (reject mostly-silent or bursty-noise clips)
    frame_len = max(1, int(sr * 0.02))
    n_frames = len(arr) // frame_len
    if n_frames > 0:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        active_ratio = float(np.mean(frame_rms >= 0.008))
        if active_ratio < 0.50:
            return False, f"low_speech_ratio({active_ratio:.2f})"

    return True, "ok"


def build_tar_uri(tar_path: Path, offset: int, size: int, ext: str, member: str) -> str:
    """Build an O(1) seekable zero-copy URI pointing into a WebDataset `.tar` archive."""
    abs_tar = tar_path.resolve().as_posix()
    safe_ext = ext if ext.startswith(".") else f".{ext}"
    if offset >= 0 and size > 0:
        return f"tar://{quote(abs_tar, safe='/')}?offset={offset}&size={size}&ext={quote(safe_ext)}"
    return f"tar://{quote(abs_tar, safe='/')}?member={quote(member, safe='/')}&ext={quote(safe_ext)}"


def _scan_tar_shard(
    tar_path: Path,
    target_lang: Literal["zh", "en"],
    existing_speakers: set[str],
    max_new_speakers: int,
    min_duration: float,
    max_duration: float,
    ideal_duration: float,
    min_dnsmos: float,
    allow_missing_dnsmos: bool,
) -> dict[str, EmiliaCandidate]:
    """Stream-scan a single Emilia WebDataset `.tar` shard without extracting any files to disk."""
    shard_id = tar_path.name
    is_plain_tar = tar_path.suffix.lower() == ".tar"
    open_mode = "r:" if is_plain_tar else "r:*"
    best_by_speaker: dict[str, EmiliaCandidate] = {}

    pending_json: dict[str, dict[str, Any]] = {}
    pending_audio: dict[str, tuple[int, int, str, str]] = {}  # key -> (offset, size, ext, member_name)

    def _try_pair(key: str) -> None:
        if key not in pending_json or key not in pending_audio:
            return
        meta = pending_json.pop(key)
        offset, size, ext, member_name = pending_audio.pop(key)
        uri = build_tar_uri(
            tar_path=tar_path,
            offset=offset if is_plain_tar else -1,
            size=size if is_plain_tar else -1,
            ext=ext,
            member=member_name,
        )
        cand = _validate_and_score_candidate(
            meta=meta,
            ref_audio_path=uri,
            storage_mode="tar_uri",
            shard_id=shard_id,
            fallback_lang=target_lang,
            fallback_clip_id=Path(key).name,
            min_duration=min_duration,
            max_duration=max_duration,
            ideal_duration=ideal_duration,
            min_dnsmos=min_dnsmos,
            allow_missing_dnsmos=allow_missing_dnsmos,
        )
        if cand is None or cand.language != target_lang:
            return
        if cand.speaker_id in existing_speakers:
            return
        prev = best_by_speaker.get(cand.speaker_id)
        if prev is None or cand.score > prev.score:
            best_by_speaker[cand.speaker_id] = cand

    try:
        with tarfile.open(tar_path, mode=open_mode) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                p = Path(name)
                ext = p.suffix.lower()
                stem_key = str(p.with_suffix(""))
                if ext == ".json":
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    try:
                        meta = json.loads(fobj.read().decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    if isinstance(meta, dict):
                        pending_json[stem_key] = meta
                        _try_pair(stem_key)
                elif ext in _AUDIO_EXTS:
                    pending_audio[stem_key] = (int(member.offset_data), int(member.size), ext, member.name)
                    _try_pair(stem_key)

                # Stop early once this shard already yielded plenty of distinct candidate speakers
                if max_new_speakers > 0 and len(best_by_speaker) >= max_new_speakers * 2:
                    break
    except Exception as exc:
        print(f"  [WARN] Failed scanning tar shard {tar_path}: {exc}")

    if max_new_speakers > 0 and len(best_by_speaker) > max_new_speakers:
        top = sorted(best_by_speaker.values(), key=lambda c: c.score, reverse=True)[:max_new_speakers]
        return {c.speaker_id: c for c in top}
    return best_by_speaker


def _scan_jsonl_manifest(
    jsonl_path: Path,
    emilia_root: Path,
    target_lang: Literal["zh", "en"],
    existing_speakers: set[str],
    max_new_speakers: int,
    min_duration: float,
    max_duration: float,
    ideal_duration: float,
    min_dnsmos: float,
    allow_missing_dnsmos: bool,
) -> dict[str, EmiliaCandidate]:
    """Scan an Emilia `.jsonl` manifest pointing to unpacked audio files on disk."""
    best_by_speaker: dict[str, EmiliaCandidate] = {}
    shard_id = jsonl_path.name
    parent_dir = jsonl_path.parent

    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    meta = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(meta, dict):
                    continue
                raw_audio = meta.get("wav") or meta.get("audio") or meta.get("path") or meta.get("audio_path")
                if not raw_audio:
                    continue
                ap = Path(str(raw_audio))
                if not ap.is_absolute():
                    cand_p = parent_dir / ap
                    ap = cand_p if cand_p.exists() else (emilia_root / ap)
                if not ap.exists():
                    continue

                cand = _validate_and_score_candidate(
                    meta=meta,
                    ref_audio_path=str(ap.resolve()),
                    storage_mode="direct_path",
                    shard_id=shard_id,
                    fallback_lang=target_lang,
                    fallback_clip_id=ap.stem,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    ideal_duration=ideal_duration,
                    min_dnsmos=min_dnsmos,
                    allow_missing_dnsmos=allow_missing_dnsmos,
                )
                if cand is None or cand.language != target_lang or cand.speaker_id in existing_speakers:
                    continue
                prev = best_by_speaker.get(cand.speaker_id)
                if prev is None or cand.score > prev.score:
                    best_by_speaker[cand.speaker_id] = cand
                if max_new_speakers > 0 and len(best_by_speaker) >= max_new_speakers * 2:
                    break
    except Exception as exc:
        print(f"  [WARN] Failed scanning JSONL {jsonl_path}: {exc}")

    if max_new_speakers > 0 and len(best_by_speaker) > max_new_speakers:
        top = sorted(best_by_speaker.values(), key=lambda c: c.score, reverse=True)[:max_new_speakers]
        return {c.speaker_id: c for c in top}
    return best_by_speaker


def _scan_unpacked_dir(
    dir_path: Path,
    target_lang: Literal["zh", "en"],
    existing_speakers: set[str],
    max_new_speakers: int,
    min_duration: float,
    max_duration: float,
    ideal_duration: float,
    min_dnsmos: float,
    allow_missing_dnsmos: bool,
) -> dict[str, EmiliaCandidate]:
    """Scan an unpacked directory containing `<clip>.json` + `<clip>.(mp3|wav|flac)` sidecars."""
    best_by_speaker: dict[str, EmiliaCandidate] = {}
    shard_id = dir_path.name

    for entry in sorted(dir_path.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".json":
            continue
        audio_match: Optional[Path] = None
        for ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a"):
            cand_audio = entry.with_suffix(ext)
            if cand_audio.exists():
                audio_match = cand_audio
                break
        if audio_match is None:
            continue
        try:
            meta = json.loads(entry.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue

        cand = _validate_and_score_candidate(
            meta=meta,
            ref_audio_path=str(audio_match.resolve()),
            storage_mode="direct_path",
            shard_id=shard_id,
            fallback_lang=target_lang,
            fallback_clip_id=audio_match.stem,
            min_duration=min_duration,
            max_duration=max_duration,
            ideal_duration=ideal_duration,
            min_dnsmos=min_dnsmos,
            allow_missing_dnsmos=allow_missing_dnsmos,
        )
        if cand is None or cand.language != target_lang or cand.speaker_id in existing_speakers:
            continue
        prev = best_by_speaker.get(cand.speaker_id)
        if prev is None or cand.score > prev.score:
            best_by_speaker[cand.speaker_id] = cand
        if max_new_speakers > 0 and len(best_by_speaker) >= max_new_speakers * 2:
            break

    if max_new_speakers > 0 and len(best_by_speaker) > max_new_speakers:
        top = sorted(best_by_speaker.values(), key=lambda c: c.score, reverse=True)[:max_new_speakers]
        return {c.speaker_id: c for c in top}
    return best_by_speaker


def _discover_sources(emilia_root: Path) -> tuple[str, dict[Literal["zh", "en"], list[Path]]]:
    """Auto-detect Emilia on-disk layout: WebDataset `.tar`, `.jsonl` manifests, or unpacked `.json` dirs."""
    tars: dict[Literal["zh", "en"], list[Path]] = {"zh": [], "en": []}
    jsonls: dict[Literal["zh", "en"], list[Path]] = {"zh": [], "en": []}
    unpacked_dirs: dict[Literal["zh", "en"], list[Path]] = {"zh": [], "en": []}
    seen_dirs: set[Path] = set()

    for dirpath, dirnames, filenames in os.walk(emilia_root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        dp = Path(dirpath)
        has_sidecar_json = False
        has_audio = False

        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fp = dp / fname
            low = fname.lower()
            if low.endswith(".tar") or low.endswith(".tar.gz") or low.endswith(".tgz"):
                lang = _guess_lang_from_path(fp)
                if lang is not None:
                    tars[lang].append(fp)
            elif low.endswith(".jsonl"):
                lang = _guess_lang_from_path(fp)
                if lang is not None:
                    jsonls[lang].append(fp)
            elif low.endswith(".json"):
                has_sidecar_json = True
            elif Path(fname).suffix.lower() in _AUDIO_EXTS:
                has_audio = True

        if has_sidecar_json and has_audio and dp not in seen_dirs:
            lang = _guess_lang_from_path(dp)
            if lang is not None:
                seen_dirs.add(dp)
                unpacked_dirs[lang].append(dp)

    if unpacked_dirs["zh"] or unpacked_dirs["en"]:
        return "unpacked", unpacked_dirs
    if jsonls["zh"] or jsonls["en"]:
        return "jsonl", jsonls
    if tars["zh"] or tars["en"]:
        return "tar", tars
    return "none", {"zh": [], "en": []}


def _collect_for_language(
    lang: Literal["zh", "en"],
    target_count: int,
    layout: str,
    sources: list[Path],
    emilia_root: Path,
    rng: random.Random,
    max_speakers_per_shard: int,
    min_duration: float,
    max_duration: float,
    ideal_duration: float,
    min_dnsmos: float,
    allow_missing_dnsmos: bool,
    excluded_speakers: Optional[set[str]] = None,
) -> list[EmiliaCandidate]:
    if target_count <= 0:
        return []
    if not sources:
        print(f"  [WARN] No Emilia {lang.upper()} sources found under {emilia_root}")
        return []

    shuffled = list(sources)
    rng.shuffle(shuffled)
    collected: dict[str, EmiliaCandidate] = {}
    base_excluded = set(excluded_speakers or ())

    # Pass 1: Spread across many shards (cap per shard) for maximum speaker/recording diversity.
    # Pass 2: If fewer shards exist than needed, lift per-shard cap to meet `target_count`.
    per_shard_passes = [max_speakers_per_shard, 0] if max_speakers_per_shard > 0 else [0]
    for pass_idx, cap in enumerate(per_shard_passes):
        if len(collected) >= target_count:
            break
        if pass_idx > 0:
            print(
                f"  [{lang.upper()}] Pass 1 collected {len(collected)}/{target_count} speakers; "
                "running Pass 2 without per-shard cap..."
            )
        for src_idx, src in enumerate(shuffled, start=1):
            if len(collected) >= target_count:
                break
            need = target_count - len(collected)
            eff_cap = min(cap, need) if cap > 0 else need
            skip_speakers = base_excluded | set(collected.keys())
            if layout == "tar":
                found = _scan_tar_shard(
                    tar_path=src,
                    target_lang=lang,
                    existing_speakers=skip_speakers,
                    max_new_speakers=eff_cap,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    ideal_duration=ideal_duration,
                    min_dnsmos=min_dnsmos,
                    allow_missing_dnsmos=allow_missing_dnsmos,
                )
            elif layout == "jsonl":
                found = _scan_jsonl_manifest(
                    jsonl_path=src,
                    emilia_root=emilia_root,
                    target_lang=lang,
                    existing_speakers=skip_speakers,
                    max_new_speakers=eff_cap,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    ideal_duration=ideal_duration,
                    min_dnsmos=min_dnsmos,
                    allow_missing_dnsmos=allow_missing_dnsmos,
                )
            else:
                found = _scan_unpacked_dir(
                    dir_path=src,
                    target_lang=lang,
                    existing_speakers=skip_speakers,
                    max_new_speakers=eff_cap,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    ideal_duration=ideal_duration,
                    min_dnsmos=min_dnsmos,
                    allow_missing_dnsmos=allow_missing_dnsmos,
                )
            collected.update(found)
            if src_idx % 20 == 0 or len(collected) >= target_count:
                print(
                    f"  [{lang.upper()}] Scanned {src_idx}/{len(shuffled)} {layout} source(s) -> "
                    f"{len(collected)}/{target_count} unique speakers"
                )

    ranked = sorted(collected.values(), key=lambda c: c.score, reverse=True)
    return ranked[:target_count]


def _load_existing_assistants(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        print(f"  [WARN] --keep-assistants-from not found: {path}")
        return []
    kept: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("role_hint") == "assistant":
                obj.setdefault("source", "voice_design")
                kept.append(obj)
    return kept


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
    return out


def _max_voice_index(records: list[dict[str, Any]], prefix: str) -> int:
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    best = 0
    for r in records:
        m = pat.match(str(r.get("voice_id") or ""))
        if m:
            best = max(best, int(m.group(1)))
    return best


def build_voice_bank(
    emilia_root: Path,
    output_jsonl: Path,
    zh_count: int = 800,
    en_count: int = 800,
    min_duration: float = 3.5,
    max_duration: float = 8.5,
    ideal_duration: float = 5.5,
    min_dnsmos: float = 3.35,
    allow_missing_dnsmos: bool = False,
    max_speakers_per_shard: int = 15,
    keep_assistants_from: Optional[Path] = None,
    assistants_per_lang: int = 5,
    verify_audio: bool = False,
    top_up: bool = False,
    exclude_speakers_from: Optional[Path] = None,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    layout, sources_by_lang = _discover_sources(emilia_root)
    if layout == "none":
        raise FileNotFoundError(
            f"No Emilia ZH/EN .tar shards, .jsonl manifests, or unpacked audio+json directories found under {emilia_root}"
        )

    print(
        f"[EmiliaVoiceBank] Detected layout={layout} under {emilia_root} "
        f"(ZH sources={len(sources_by_lang['zh'])}, EN sources={len(sources_by_lang['en'])})"
    )

    records: list[dict[str, Any]] = []
    excluded_speakers: set[str] = set()
    zh_user_start_idx = 1
    en_user_start_idx = 1
    zh_asst_start_idx = 1
    en_asst_start_idx = 1

    if top_up and output_jsonl.exists():
        records = _load_jsonl_records(output_jsonl)
        for r in records:
            if r.get("speaker_id"):
                excluded_speakers.add(str(r["speaker_id"]))
        # Also automatically exclude any dropped/bad speakers found in sibling `.jsonl.bak` (or explicit exclude file)
        bak_sources = [p for p in (exclude_speakers_from, output_jsonl.with_suffix(".jsonl.bak")) if p and p.exists()]
        for bak_p in bak_sources:
            for r in _load_jsonl_records(bak_p):
                if r.get("speaker_id"):
                    excluded_speakers.add(str(r["speaker_id"]))

        cur_zh_user = sum(1 for r in records if r.get("language") == "zh" and r.get("role_hint") == "user")
        cur_en_user = sum(1 for r in records if r.get("language") == "en" and r.get("role_hint") == "user")
        cur_zh_asst = sum(1 for r in records if r.get("language") == "zh" and r.get("role_hint") == "assistant")
        cur_en_asst = sum(1 for r in records if r.get("language") == "en" and r.get("role_hint") == "assistant")

        need_zh_user = max(0, zh_count - cur_zh_user)
        need_en_user = max(0, en_count - cur_en_user)
        need_zh_asst = 0 if cur_zh_asst > 0 else max(0, assistants_per_lang)
        need_en_asst = 0 if cur_en_asst > 0 else max(0, assistants_per_lang)

        zh_user_start_idx = _max_voice_index(records, "emilia_zh_user") + 1
        en_user_start_idx = _max_voice_index(records, "emilia_en_user") + 1
        zh_asst_start_idx = _max_voice_index(records, "emilia_zh_asst") + 1
        en_asst_start_idx = _max_voice_index(records, "emilia_en_asst") + 1

        print(
            f"[EmiliaVoiceBank] Top-up mode on {output_jsonl}: keeping {len(records)} existing voice(s) "
            f"(zh_user={cur_zh_user}, en_user={cur_en_user}), excluding {len(excluded_speakers)} seen/dropped speaker(s), "
            f"adding zh_user=+{need_zh_user}, en_user=+{need_en_user}"
        )
    else:
        if keep_assistants_from is not None:
            records = _load_existing_assistants(keep_assistants_from)
            print(f"[EmiliaVoiceBank] Kept {len(records)} existing assistant voice(s) from {keep_assistants_from}")
        if exclude_speakers_from is not None and exclude_speakers_from.exists():
            for r in _load_jsonl_records(exclude_speakers_from):
                if r.get("speaker_id"):
                    excluded_speakers.add(str(r["speaker_id"]))
        existing_asst_langs = {a.get("language") for a in records}
        need_zh_asst = 0 if "zh" in existing_asst_langs else max(0, assistants_per_lang)
        need_en_asst = 0 if "en" in existing_asst_langs else max(0, assistants_per_lang)
        need_zh_user = zh_count
        need_en_user = en_count

    def _filter_verified(cands: list[EmiliaCandidate], target: int, label: str) -> list[EmiliaCandidate]:
        if not verify_audio:
            return cands[:target]
        kept: list[EmiliaCandidate] = []
        rejected = 0
        for c in cands:
            if len(kept) >= target:
                break
            ok, _reason = verify_ref_audio_waveform(c.ref_audio_path, c.duration_s)
            if ok:
                kept.append(c)
            else:
                rejected += 1
        if rejected:
            print(f"  [{label}] Audio waveform verification rejected {rejected} corrupt/noisy/silent clip(s).")
        return kept

    oversample = 1.25 if verify_audio else 1.0
    zh_target_total = need_zh_user + need_zh_asst
    en_target_total = need_en_user + need_en_asst

    zh_cands = _collect_for_language(
        lang="zh",
        target_count=int(math.ceil(zh_target_total * oversample)) if zh_target_total > 0 else 0,
        layout=layout,
        sources=sources_by_lang["zh"],
        emilia_root=emilia_root,
        rng=rng,
        max_speakers_per_shard=max_speakers_per_shard,
        min_duration=min_duration,
        max_duration=max_duration,
        ideal_duration=ideal_duration,
        min_dnsmos=min_dnsmos,
        allow_missing_dnsmos=allow_missing_dnsmos,
        excluded_speakers=excluded_speakers,
    )
    en_cands = _collect_for_language(
        lang="en",
        target_count=int(math.ceil(en_target_total * oversample)) if en_target_total > 0 else 0,
        layout=layout,
        sources=sources_by_lang["en"],
        emilia_root=emilia_root,
        rng=rng,
        max_speakers_per_shard=max_speakers_per_shard,
        min_duration=min_duration,
        max_duration=max_duration,
        ideal_duration=ideal_duration,
        min_dnsmos=min_dnsmos,
        allow_missing_dnsmos=allow_missing_dnsmos,
        excluded_speakers=excluded_speakers,
    )
    zh_cands = _filter_verified(zh_cands, zh_target_total, "ZH")
    en_cands = _filter_verified(en_cands, en_target_total, "EN")

    def _to_record(cand: EmiliaCandidate, idx: int, role: Literal["user", "assistant"]) -> dict[str, Any]:
        prefix = f"emilia_{cand.language}_{'asst' if role == 'assistant' else 'user'}"
        instruct_default = (
            "真实自然中文口语说话人" if cand.language == "zh" else "Natural conversational English speaker"
        )
        rec: dict[str, Any] = {
            "voice_id": f"{prefix}_{idx:04d}",
            "language": cand.language,
            "gender": cand.gender,
            "role_hint": role,
            "ref_audio_path": cand.ref_audio_path,
            "ref_text": cand.ref_text,
            "instruct": instruct_default,
            "source": "emilia",
            "speaker_id": cand.speaker_id,
            "duration_s": cand.duration_s,
        }
        if cand.dnsmos is not None:
            rec["dnsmos"] = cand.dnsmos
        return rec

    for offset_i, c in enumerate(zh_cands[:need_zh_asst]):
        records.append(_to_record(c, zh_asst_start_idx + offset_i, "assistant"))
    for offset_i, c in enumerate(zh_cands[need_zh_asst : need_zh_asst + need_zh_user]):
        records.append(_to_record(c, zh_user_start_idx + offset_i, "user"))

    for offset_i, c in enumerate(en_cands[:need_en_asst]):
        records.append(_to_record(c, en_asst_start_idx + offset_i, "assistant"))
    for offset_i, c in enumerate(en_cands[need_en_asst : need_en_asst + need_en_user]):
        records.append(_to_record(c, en_user_start_idx + offset_i, "user"))

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    emilia_recs = [r for r in records if r.get("source") == "emilia"]
    durs = [float(r["duration_s"]) for r in emilia_recs if r.get("duration_s") is not None]
    mos_vals = [float(r["dnsmos"]) for r in emilia_recs if r.get("dnsmos") is not None]
    storage_modes = sorted(
        {
            "tar_uri" if str(r.get("ref_audio_path") or "").startswith("tar://") else "direct_path"
            for r in emilia_recs
        }
    )
    stats: dict[str, Any] = {
        "output_jsonl": str(output_jsonl),
        "emilia_root": str(emilia_root),
        "detected_layout": layout,
        "zero_copy_storage_modes": storage_modes,
        "top_up_mode": bool(top_up),
        "added_zh_user": len(zh_cands[need_zh_asst : need_zh_asst + need_zh_user]),
        "added_en_user": len(en_cands[need_en_asst : need_en_asst + need_en_user]),
        "total_voices": len(records),
        "zh_assistant": sum(1 for r in records if r["language"] == "zh" and r["role_hint"] == "assistant"),
        "zh_user": sum(1 for r in records if r["language"] == "zh" and r["role_hint"] == "user"),
        "en_assistant": sum(1 for r in records if r["language"] == "en" and r["role_hint"] == "assistant"),
        "en_user": sum(1 for r in records if r["language"] == "en" and r["role_hint"] == "user"),
        "unique_emilia_speakers": len({r["speaker_id"] for r in emilia_recs if r.get("speaker_id")}),
        "duration_s_min": min(durs) if durs else None,
        "duration_s_median": round(statistics.median(durs), 3) if durs else None,
        "duration_s_max": max(durs) if durs else None,
        "dnsmos_min": min(mos_vals) if mos_vals else None,
        "dnsmos_median": round(statistics.median(mos_vals), 3) if mos_vals else None,
        "dnsmos_max": max(mos_vals) if mos_vals else None,
    }
    stats_path = output_jsonl.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[EmiliaVoiceBank] Done! Wrote {len(records)} voices to {output_jsonl} (stats: {stats_path})")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Build zero-copy reference-indexed ZH/EN voice bank from Emilia-Dataset.")
    p.add_argument("--emilia-root", required=True, help="Root directory of Emilia-Dataset")
    p.add_argument("--output-jsonl", default="configs/voices.emilia_1600.jsonl", help="Output structured voice bank JSONL")
    p.add_argument("--zh-count", type=int, default=800, help="Target number of unique Chinese user speakers")
    p.add_argument("--en-count", type=int, default=800, help="Target number of unique English user speakers")
    p.add_argument("--min-duration", type=float, default=3.5, help="Min reference clip duration in seconds (default 3.5)")
    p.add_argument("--max-duration", type=float, default=8.5, help="Max reference clip duration in seconds (default 8.5)")
    p.add_argument("--ideal-duration", type=float, default=5.5, help="Preferred reference clip duration in seconds")
    p.add_argument("--min-dnsmos", type=float, default=3.35, help="Min Emilia DNSMOS quality score (default 3.35)")
    p.add_argument(
        "--no-verify-audio",
        action="store_true",
        help="Skip waveform-level decode/RMS/clipping/speech-ratio verification (enabled by default)",
    )
    p.add_argument(
        "--allow-missing-dnsmos",
        action="store_true",
        help="Allow clips whose JSON metadata omits the `dnsmos` field",
    )
    p.add_argument(
        "--max-speakers-per-shard",
        type=int,
        default=15,
        help="Cap speakers sampled per tar/dir shard on pass 1 to spread across many shards",
    )
    p.add_argument(
        "--keep-assistants-from",
        default="configs/voices.local.jsonl",
        help="Preserve existing `role_hint=assistant` voices from this JSONL (pass empty string to pick from Emilia)",
    )
    p.add_argument(
        "--assistants-per-lang",
        type=int,
        default=5,
        help="Fallback assistant voices per language promoted from top-DNSMOS Emilia clips if none kept",
    )
    p.add_argument(
        "--top-up",
        action="store_true",
        help="Incrementally replenish an existing --output-jsonl up to --zh-count / --en-count while preserving all existing voice_ids and excluding previously dropped speakers from .jsonl.bak",
    )
    p.add_argument(
        "--exclude-speakers-from",
        default=None,
        help="Optional JSONL whose speaker_ids will never be sampled",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    keep_path = Path(args.keep_assistants_from) if args.keep_assistants_from else None
    excl_path = Path(args.exclude_speakers_from) if args.exclude_speakers_from else None
    build_voice_bank(
        emilia_root=Path(args.emilia_root),
        output_jsonl=Path(args.output_jsonl),
        zh_count=args.zh_count,
        en_count=args.en_count,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        ideal_duration=args.ideal_duration,
        min_dnsmos=args.min_dnsmos,
        allow_missing_dnsmos=args.allow_missing_dnsmos,
        max_speakers_per_shard=args.max_speakers_per_shard,
        keep_assistants_from=keep_path,
        assistants_per_lang=args.assistants_per_lang,
        verify_audio=not args.no_verify_audio,
        top_up=args.top_up,
        exclude_speakers_from=excl_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
