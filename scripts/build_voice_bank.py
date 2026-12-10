#!/usr/bin/env python3
"""Generate a reusable bilingual Voice Bank using Qwen3-TTS-12Hz-1.7B-VoiceDesign.

Workflow (VoiceDesign -> VoiceClone):
  1. Run this script ONCE against your local VoiceDesign model to synthesize diverse
     reference clips (WAV) and write `configs/voices.local.jsonl`.
  2. Switch `serve_qwen3_tts.py` to `--mode voice_clone` with `Qwen3-TTS-12Hz-1.7B-Base`
     and point `configs/full_duplex.yaml` -> `voices_jsonl: configs/voices.local.jsonl`.
  3. Every multi-turn dialogue now gets 100% locked speaker identity across all turns!

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/build_voice_bank.py \
      --model-path /lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
      --output-dir data/voice_bank \
      --output-jsonl configs/voices.local.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

VOICE_DESIGNS = [
    # Chinese Assistant voices
    {
        "voice_id": "zh_asst_01",
        "language": "zh",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "25岁左右年轻女性，音色清澈温柔，吐字清晰，节奏轻快自然，专业语音助手风格",
        "ref_text": "您好，我是您的智能语音助手，请问今天有什么可以帮您安排的？",
    },
    {
        "voice_id": "zh_asst_02",
        "language": "zh",
        "gender": "male",
        "role_hint": "assistant",
        "instruct": "30岁左右沉稳男声，音色柔和有磁性，表达清晰克制，礼貌干练的智能助理语气",
        "ref_text": "明白，我已经帮您记下了，需要现在为您查询最新的航班信息吗？",
    },
    # Chinese User voices
    {
        "voice_id": "zh_user_01",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "28岁普通年轻男性，日常口语化说话，语气直爽略带松弛感，像在平时聊天",
        "ref_text": "帮我看看明天下午有没有去上海的高铁，最好两点到四点之间出发的。",
    },
    {
        "voice_id": "zh_user_02",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "26岁活泼年轻女性，自然口语风格，语速中等偏快，生活化表达",
        "ref_text": "周末我想带家里人去附近转一转，顺便找个安静一点的酒店住一晚。",
    },
    {
        "voice_id": "zh_user_03",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "42岁中年男性，声音略低沉厚实，语速平稳直接，偏商务沟通口吻",
        "ref_text": "明天上午九点半的会议改到十点吧，顺便帮我通知一下技术组同事。",
    },
    {
        "voice_id": "zh_user_04",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "35岁柔和知性女性，说话从容自然，略带一点生活化停顿",
        "ref_text": "这个会员年卡到底包含哪些权益呀，你挑重点给我说一下就行。",
    },
    # English Assistant voices
    {
        "voice_id": "en_asst_01",
        "language": "en",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "Warm, articulate young adult female voice with crisp pronunciation and friendly helpful assistant tone.",
        "ref_text": "Hi there, I am ready to help. What would you like me to check or schedule today?",
    },
    {
        "voice_id": "en_asst_02",
        "language": "en",
        "gender": "male",
        "role_hint": "assistant",
        "instruct": "Calm, reassuring adult male voice, clear pacing and concise professional assistant style.",
        "ref_text": "Sure thing, I have updated your calendar and set a reminder fifteen minutes before the meeting.",
    },
    # English User voices
    {
        "voice_id": "en_user_01",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Casual late-20s male voice, relaxed everyday conversational American English.",
        "ref_text": "Hey, can you check the weather for this weekend and see if I need a jacket?",
    },
    {
        "voice_id": "en_user_02",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Natural conversational early-30s female voice, friendly and spontaneous pacing.",
        "ref_text": "I need to book a quiet table for four people this Friday evening around seven.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reusable reference voice bank via Qwen3-TTS-VoiceDesign.")
    parser.add_argument("--model-path", default="/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--output-dir", default="data/voice_bank")
    parser.add_argument("--output-jsonl", default="configs/voices.local.jsonl")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSModel

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading VoiceDesign model from {args.model_path} ...")
    model = Qwen3TTSModel.from_pretrained(
        args.model_path,
        device_map=args.device,
        dtype=torch.bfloat16,
    )

    records: list[dict[str, str]] = []
    for idx, spec in enumerate(VOICE_DESIGNS):
        torch.manual_seed(1000 + idx)
        lang_name = "Chinese" if spec["language"] == "zh" else "English"
        print(f"  Designing [{spec['voice_id']}] ({lang_name}) ...")
        wavs, sr = model.generate_voice_design(
            text=spec["ref_text"],
            language=lang_name,
            instruct=spec["instruct"],
        )
        wav_path = out_dir / f"{spec['voice_id']}.wav"
        sf.write(wav_path, wavs[0], int(sr), subtype="PCM_16")
        records.append(
            {
                "voice_id": spec["voice_id"],
                "language": spec["language"],
                "gender": spec["gender"],
                "role_hint": spec["role_hint"],
                "ref_audio_path": str(wav_path),
                "ref_text": spec["ref_text"],
                "instruct": spec["instruct"],
            }
        )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done! Wrote {len(records)} reference voices to {out_jsonl} and {out_dir}")


if __name__ == "__main__":
    main()
