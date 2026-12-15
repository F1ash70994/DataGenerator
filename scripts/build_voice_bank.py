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
    # =========================================================================
    # Chinese Assistant Voices (5)
    # =========================================================================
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
    {
        "voice_id": "zh_asst_03",
        "language": "zh",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "22岁青春元气女声，声线明快清脆，反应敏捷热情，亲和力强的年轻智能助手风格",
        "ref_text": "好呀没问题，我马上帮您查一下附近的评分高餐厅，稍等两秒钟哦。",
    },
    {
        "voice_id": "zh_asst_04",
        "language": "zh",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "36岁端庄知性女声，音色温润大方，语速从容优雅，高端礼宾顾问式的专业助手语气",
        "ref_text": "为您确认一下，明晚七点的行程与用车已经全部安排妥当，请问还有其他需要吗？",
    },
    {
        "voice_id": "zh_asst_05",
        "language": "zh",
        "gender": "male",
        "role_hint": "assistant",
        "instruct": "26岁清爽阳光男声，音色干净利落，吐字干脆有科技感，高效友善的语音助手风格",
        "ref_text": "收到，客厅灯光和空调已经按您的习惯调好了，顺便帮您播报一下明早天气。",
    },
    # =========================================================================
    # Chinese User Voices (20) — diverse ages, occupations, timbres & personalities
    # =========================================================================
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
    {
        "voice_id": "zh_user_05",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "20岁理工科男大学生，声音清亮有朝气，语速偏快随性，带点青春直率感",
        "ref_text": "哎帮我查一下今晚图书馆几点关门，顺便定个十点半回宿舍的提醒。",
    },
    {
        "voice_id": "zh_user_06",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "19岁设计系女大学生，嗓音甜美轻盈，语调灵动活泼，带点好奇和雀跃感",
        "ref_text": "我想找一家周末人少又出片的展馆，最好地铁出来走十分钟就能到的。",
    },
    {
        "voice_id": "zh_user_07",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "31岁互联网软件工程师，音色中性平实，语速均匀紧凑，冷静务实、说话直接",
        "ref_text": "帮我设一个二十分钟后的倒计时，然后把刚才那条报错日志的关键词记进备忘录。",
    },
    {
        "voice_id": "zh_user_08",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "29岁职场产品经理，声音清亮干练，语速较快果断，略显忙碌、逻辑清晰",
        "ref_text": "先别展开讲细节，你直接告诉我下周三评审会还有哪些人没确认参会。",
    },
    {
        "voice_id": "zh_user_09",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "35岁创业公司销售总监，嗓音洪亮饱满，外向热情有感染力，语调起伏明显",
        "ref_text": "帮我挑一家国贸附近环境大气的粤菜馆，明天中午招待两个重要客户。",
    },
    {
        "voice_id": "zh_user_10",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "32岁医院门诊女医生，声线温和笃定，节奏平稳有耐心，条理清楚不慌不忙",
        "ref_text": "帮我看看今晚值班前有没有阵雨，顺便查一下去医院东门这条路堵不堵车。",
    },
    {
        "voice_id": "zh_user_11",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "48岁中学历史老师，音色醇厚温润带书卷气，语速不紧不慢、娓娓道来",
        "ref_text": "周末我想带学生去博物馆参观，帮我查一下团队预约需要提前几天提交名单。",
    },
    {
        "voice_id": "zh_user_12",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "44岁职场妈妈，嗓音亲切爽朗，表达接地气，语速稍快略带操心和生活气息",
        "ref_text": "提醒我下午五点半去接孩子放学，顺路还得在超市买点牛奶和水果回去。",
    },
    {
        "voice_id": "zh_user_13",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "38岁网约车与长途司机，嗓音略显粗糙微哑，性格豪爽实在，日常大白话口吻",
        "ref_text": "帮我规划一条避开高速收费站的路线，顺便看看前面服务区能不能给电车快充。",
    },
    {
        "voice_id": "zh_user_14",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "24岁独立插画师兼咖啡师，声线轻柔慵懒，语速偏慢舒缓，带点文艺松弛感",
        "ref_text": "帮我放一点安静的爵士钢琴曲吧，音量调小一点，我待会儿要画一张草图。",
    },
    {
        "voice_id": "zh_user_15",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "52岁资深律师兼金融高管，声音低沉厚重有威严感，吐字克制沉稳、惜字如金",
        "ref_text": "把明天上午的日程重新过一遍，重点确认十一点那场签约仪式的地址和时间。",
    },
    {
        "voice_id": "zh_user_16",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "50岁企业财务主管，声音清脆利落，严谨认真，提问直接、注重数字细节",
        "ref_text": "帮我核对一下上个月差旅报销的截止日期，还有电子发票抬头是不是已经更新了。",
    },
    {
        "voice_id": "zh_user_17",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "27岁健身教练，中气十足、声线阳刚饱满，性格开朗爽快，语速明快有力",
        "ref_text": "帮我查一下一碗鸡胸肉沙拉大概多少卡路里，再定个明早六点半晨跑的闹钟。",
    },
    {
        "voice_id": "zh_user_18",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "39岁电台主播兼心理咨询师，声线低柔磁润，松弛有安抚感，吐字细腻从容",
        "ref_text": "帮我整理一下今晚读书分享会的提纲，把最后问答环节的时间预留到二十分钟。",
    },
    {
        "voice_id": "zh_user_19",
        "language": "zh",
        "gender": "male",
        "role_hint": "user",
        "instruct": "65岁退休老教授，声音略显苍老温和带微微沙哑，语速偏慢慈祥，说话有条理",
        "ref_text": "小伙子，帮我查查明天早上公园那边的气温怎么样，我早起锻炼要不要多穿件外套。",
    },
    {
        "voice_id": "zh_user_20",
        "language": "zh",
        "gender": "female",
        "role_hint": "user",
        "instruct": "63岁退休阿姨，声音亲切慈爱、温和接地气，语速舒缓，像平时唠家常一样自然",
        "ref_text": "帮我记一下周六上午要去社区医院拿降压药，顺便看看那天下不下雨呀。",
    },
    # =========================================================================
    # English Assistant Voices (5)
    # =========================================================================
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
    {
        "voice_id": "en_asst_03",
        "language": "en",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "Bright, upbeat early-20s female voice, lively responsive pacing and cheerful tech assistant vibe.",
        "ref_text": "Got it! Let me pull up the fastest train options and compare ticket prices for you right now.",
    },
    {
        "voice_id": "en_asst_04",
        "language": "en",
        "gender": "male",
        "role_hint": "assistant",
        "instruct": "Refined mid-30s male voice with crisp British English articulation, polite and polished concierge style.",
        "ref_text": "Certainly, your dinner reservation for four has been confirmed, and I can arrange a car whenever you are ready.",
    },
    {
        "voice_id": "en_asst_05",
        "language": "en",
        "gender": "female",
        "role_hint": "assistant",
        "instruct": "Poised, warm early-40s female voice, smooth executive assistant delivery with calm clarity.",
        "ref_text": "All set. I have summarized the action items from this morning's call and sent them to your inbox.",
    },
    # =========================================================================
    # English User Voices (20) — diverse ages, occupations, accents & personalities
    # =========================================================================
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
    {
        "voice_id": "en_user_03",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Energetic 20-year-old male college student, fast-paced casual American voice, informal and upbeat.",
        "ref_text": "Hey, what time does the campus library close tonight, and can you set an alarm for eight tomorrow?",
    },
    {
        "voice_id": "en_user_04",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Light, expressive 21-year-old female design student, bright airy tone with curious lively intonation.",
        "ref_text": "Could you find a cozy coffee shop nearby with good Wi-Fi where I can finish my studio project?",
    },
    {
        "voice_id": "en_user_05",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Calm 32-year-old male software engineer, steady dry matter-of-fact voice, concise and analytical.",
        "ref_text": "Set a twenty minute timer and add a reminder to review the benchmark pull request after lunch.",
    },
    {
        "voice_id": "en_user_06",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Sharp, brisk 28-year-old female product manager, fast confident delivery, multitasking professional tone.",
        "ref_text": "Skip the background details and just tell me which stakeholders have not confirmed Wednesday's launch review.",
    },
    {
        "voice_id": "en_user_07",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Outgoing 36-year-old male sales lead, resonant enthusiastic voice with warm persuasive energy.",
        "ref_text": "Find a great downtown steakhouse for tomorrow at noon, somewhere lively where we can host two new clients.",
    },
    {
        "voice_id": "en_user_08",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Gentle, composed 34-year-old female hospital nurse, steady caring voice with clear practical pacing.",
        "ref_text": "Check traffic along the main highway before my evening shift, and remind me to pick up groceries on the way home.",
    },
    {
        "voice_id": "en_user_09",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Warm, thoughtful 47-year-old male university professor, rich baritone with measured scholarly cadence.",
        "ref_text": "Could you look up the opening hours for the natural history museum and see if group tickets require advance booking?",
    },
    {
        "voice_id": "en_user_10",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Warm, practical 43-year-old working mother and school teacher, friendly everyday voice, slightly hurried.",
        "ref_text": "Remind me at four thirty to pick up the kids from soccer practice and grab milk and apples before dinner.",
    },
    {
        "voice_id": "en_user_11",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Down-to-earth 41-year-old male delivery driver, slightly gravelly voice, blunt, friendly, and conversational.",
        "ref_text": "Give me a route that avoids the toll bridge and check if the rest stop ahead has fast EV chargers.",
    },
    {
        "voice_id": "en_user_12",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Soft, mellow 25-year-old female indie musician and barista, relaxed slow-paced West Coast cadence.",
        "ref_text": "Play some quiet acoustic jazz at low volume while I sketch out a few ideas for tonight's setlist.",
    },
    {
        "voice_id": "en_user_13",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Deep, authoritative 54-year-old male corporate attorney, deliberate crisp phrasing and serious demeanor.",
        "ref_text": "Walk me through tomorrow morning's calendar and confirm the exact address for the eleven o'clock signing.",
    },
    {
        "voice_id": "en_user_14",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Articulate, no-nonsense 49-year-old female finance director, crisp direct voice focused on accuracy.",
        "ref_text": "Check the submission deadline for last month's expense reports and verify whether the billing entity changed.",
    },
    {
        "voice_id": "en_user_15",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Upbeat, full-bodied 27-year-old male fitness coach, high energy, encouraging and crisp conversational style.",
        "ref_text": "How much protein is in a grilled salmon bowl, and can you set my morning run alarm for six fifteen?",
    },
    {
        "voice_id": "en_user_16",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Engaging 38-year-old British female journalist and podcaster, crisp British English, curious and witty tone.",
        "ref_text": "Could you pull up the latest rail updates to Oxford and save a note about Friday's interview questions?",
    },
    {
        "voice_id": "en_user_17",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Friendly, laid-back 33-year-old Australian male architect, easygoing Australian-accented conversational voice.",
        "ref_text": "Hey, see if there are any flights back to Sydney on Sunday afternoon with decent legroom left.",
    },
    {
        "voice_id": "en_user_18",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Warm, melodic 31-year-old female hospitality manager from the American South, friendly unhurried charm.",
        "ref_text": "Help me check the weekend forecast for Austin so we know whether to move the patio dinner indoors.",
    },
    {
        "voice_id": "en_user_19",
        "language": "en",
        "gender": "male",
        "role_hint": "user",
        "instruct": "Kindly 66-year-old retired engineer, gently raspy warm senior male voice, slower unhurried pacing.",
        "ref_text": "Could you check how chilly it will be in the park tomorrow morning before I head out for my walk?",
    },
    {
        "voice_id": "en_user_20",
        "language": "en",
        "gender": "female",
        "role_hint": "user",
        "instruct": "Gentle, pleasant 64-year-old retired librarian, warm senior female voice, patient and clearly spoken.",
        "ref_text": "Please remind me Saturday morning to pick up my prescription at the pharmacy and check if rain is expected.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reusable reference voice bank via Qwen3-TTS-VoiceDesign.")
    parser.add_argument("--model-path", default="/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--output-dir", default="data/voice_bank")
    parser.add_argument("--output-jsonl", default="configs/voices.local.jsonl")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate all WAVs even if <voice_id>.wav already exists in --output-dir.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    pending = [
        (idx, spec)
        for idx, spec in enumerate(VOICE_DESIGNS)
        if args.overwrite or not (out_dir / f"{spec['voice_id']}.wav").exists()
    ]

    model = None
    if pending:
        from qwen_tts import Qwen3TTSModel

        print(
            f"Loading VoiceDesign model from {args.model_path} "
            f"({len(pending)} to synthesize, {len(VOICE_DESIGNS) - len(pending)} existing skipped) ..."
        )
        model = Qwen3TTSModel.from_pretrained(
            args.model_path,
            device_map=args.device,
            dtype=torch.bfloat16,
        )
    else:
        print(f"All {len(VOICE_DESIGNS)} voice WAVs already exist in {out_dir}; rewriting manifest only.")

    records: list[dict[str, str]] = []
    for idx, spec in enumerate(VOICE_DESIGNS):
        wav_path = out_dir / f"{spec['voice_id']}.wav"
        lang_name = "Chinese" if spec["language"] == "zh" else "English"
        if args.overwrite or not wav_path.exists():
            assert model is not None
            torch.manual_seed(1000 + idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1000 + idx)
            print(f"  [{idx + 1}/{len(VOICE_DESIGNS)}] Designing [{spec['voice_id']}] ({lang_name}) ...")
            wavs, sr = model.generate_voice_design(
                text=spec["ref_text"],
                language=lang_name,
                instruct=spec["instruct"],
            )
            sf.write(wav_path, wavs[0], int(sr), subtype="PCM_16")
        else:
            print(f"  [{idx + 1}/{len(VOICE_DESIGNS)}] Keeping existing [{spec['voice_id']}] -> {wav_path.name}")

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

    zh_cnt = sum(1 for r in records if r["language"] == "zh")
    en_cnt = sum(1 for r in records if r["language"] == "en")
    print(f"Done! Wrote {len(records)} reference voices (zh={zh_cnt}, en={en_cnt}) to {out_jsonl} and {out_dir}")


if __name__ == "__main__":
    main()
