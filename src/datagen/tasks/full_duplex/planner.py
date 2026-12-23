from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

from datagen.core.config import FullDuplexConfig
from datagen.core.schema import EventType, PatternType

ZH_SCENARIOS = [
    ("机票高铁预订", "赶时间的商务旅客，说话直爽", "专业耐心的语音出行助手"),
    ("智能家居控制", "下班在家的年轻用户，口语随意", "响应迅速的家庭语音助手"),
    ("电商售后与退换货", "想快速弄清优惠和退换规则的买家", "礼貌清晰的智能客服"),
    ("日常百科与生活查询", "一边做事一边随口提问的用户", "简洁友好的智能语音助手"),
    ("职场会议与日程管理", "正在通勤、一边想一边安排工作的职场人", "干练高效的个人助理"),
    ("周末旅行与美食规划", "打算带家人短途出游的用户，边聊边调整想法", "热情贴心的旅行顾问"),
    ("车载导航与实时路况", "正在开车的司机，说话简短直接", "清晰稳重的车载语音助手"),
    ("外卖点餐与餐厅预订", "午休纠结吃什么的上班族", "麻利贴心的生活服务助手"),
    ("医疗挂号与健康咨询", "想查科室预约和注意事项的患者家属", "温和严谨的健康导诊助手"),
    ("银行金融与账单查询", "核对信用卡分期与转账限额的用户", "专业清晰的金融客服助手"),
    ("数码电子与网络排障", "家里路由器断网或电脑卡顿的用户", "条理清楚的技术支持助手"),
    ("学习辅导与考试备考", "复习英语和专业课的大学生", "耐心清晰的语音学习伙伴"),
    ("健身训练与饮食热量", "正在减脂打卡的运动爱好者", "积极爽朗的健康管理助手"),
    ("租房看房与家政维修", "周末打算约看房或预约空调清洗的租客", "高效务实的生活管家助手"),
    ("宠物喂养与护理咨询", "刚养猫狗的新手铲屎官", "细致耐心的宠物养护助手"),
    ("育儿早教与校园接送", "一边照顾孩子一边安排接送时间的家长", "温暖可靠的家庭助理"),
    ("影音追剧与音乐播客", "晚上在家放松想找片单或歌单的用户", "懂审美的娱乐推荐助手"),
    ("快递寄件与物流追踪", "急着寄重要文件并查件的职场人", "准确高效的物流语音客服"),
    ("企业差旅与费用报销", "出差归来核对发票和报销政策的员工", "规范干练的办公助理"),
    ("摄影剪辑与创作灵感", "准备拍旅行短片的自媒体创作者", "有创意的智能创作助手"),
    ("政务社保与证件办理", "查询护照续签、医保异地备案流程的市民", "准确耐心的政务咨询助手"),
    ("户外露营与天气装备", "计划周末去山里露营的户外玩家", "实用周到的出行规划助手"),
    ("社交聚会与礼物挑选", "筹备朋友生日聚会和挑礼物的年轻人", "点子多又贴心的生活顾问"),
    ("个人记账与消费预算", "月底盘点开支并设存钱目标的上班族", "理性清晰的财务助手"),
    ("家电选购与参数对比", "对比洗碗机、扫地机或手机配置的消费者", "客观专业的导购语音助手"),
]

EN_SCENARIOS = [
    ("Travel & Flight Booking", "Busy traveler speaking casually", "Helpful, concise voice travel assistant"),
    ("Smart Home Control", "User multitasking at home", "Fast, responsive home voice assistant"),
    ("Customer Support & Returns", "Customer wanting quick answers on an order return", "Polite, clear voice support agent"),
    ("Daily Assistant & Reminders", "Commuter setting reminders and checking errands", "Friendly, concise voice assistant"),
    ("Work Schedule & Meeting Prep", "Product manager organizing tomorrow's standup", "Efficient executive voice assistant"),
    ("Weekend Trip & Dining Plans", "User brainstorming a weekend getaway aloud", "Warm, natural voice concierge"),
    ("In-Car Navigation & Traffic", "Driver hands-free on the highway speaking briefly", "Clear, steady in-car voice copilot"),
    ("Food Delivery & Table Booking", "Office worker picking lunch or dinner spot", "Snappy, helpful dining assistant"),
    ("Clinic Appointments & Wellness", "Patient checking clinic hours and prep steps", "Calm, reassuring healthcare assistant"),
    ("Banking & Credit Card Billing", "Customer reviewing card fees and transfer limits", "Professional banking voice assistant"),
    ("Tech Troubleshooting & Wi-Fi", "Home user fixing a router or laptop glitch", "Structured, patient tech support agent"),
    ("Study Help & Exam Prep", "University student reviewing concepts aloud", "Encouraging, clear study tutor"),
    ("Fitness & Nutrition Tracking", "Gym-goer planning workouts and protein intake", "Upbeat fitness & nutrition coach"),
    ("Apartment Hunting & Home Repair", "Renter scheduling tours or a plumber visit", "Practical home services concierge"),
    ("Pet Care & Vet Scheduling", "New dog or cat owner asking care tips", "Warm, attentive pet care assistant"),
    ("Parenting & School Logistics", "Busy parent juggling school pickup and chores", "Reliable family organizer assistant"),
    ("Movies, Podcasts & Music", "User relaxing at night looking for recommendations", "Conversational media guide"),
    ("Package Shipping & Tracking", "Sender checking express delivery cutoffs", "Fast, accurate courier support agent"),
    ("Business Travel & Expenses", "Employee submitting receipts and per-diem claims", "Crisp corporate admin assistant"),
    ("Content Creation & Photography", "Creator planning a weekend video shoot", "Creative brainstorming voice partner"),
    ("Civic Services & Documents", "Resident checking passport renewal and DMV slots", "Clear, accurate public-service guide"),
    ("Camping & Outdoor Gear", "Hiker preparing gear for a mountain trip", "Practical outdoor trip planner"),
    ("Party Planning & Gift Ideas", "Friend organizing a birthday dinner and gift", "Thoughtful event planning assistant"),
    ("Personal Budgeting & Savings", "Young professional reviewing monthly spending", "Clear, objective finance helper"),
    ("Electronics & Product Comparison", "Shopper comparing laptops or headphones", "Objective, concise shopping advisor"),
]

ZH_EMOTIONS: list[tuple[str, str, str]] = [
    ("neutral", "自然平和", "语气自然平和、语速适中的日常口语"),
    ("hurried", "急促赶时间", "语速偏快、略显急促赶时间的口吻"),
    ("happy", "开心愉悦", "心情愉悦轻快、声音略带笑意"),
    ("anxious", "焦急担忧", "略带焦急和担心、说话急切紧绷"),
    ("annoyed", "不耐烦抱怨", "语气略带不耐烦和轻微抱怨、表达直接生硬"),
    ("curious", "好奇探索", "兴致勃勃带点好奇感、语调微微上扬"),
    ("tired", "疲惫慵懒", "下班略显疲惫、语速稍慢声音偏轻放松"),
    ("confused", "疑惑不解", "略带困惑迟疑、确认细节时的试探口吻"),
    ("excited", "兴奋热情", "情绪饱满兴奋、声音明亮且语调起伏大"),
    ("calm_serious", "冷静严肃", "低沉克制、偏正式理性的商务沟通语气"),
    ("friendly_casual", "亲切随和", "像老朋友聊天一样轻松随意、带生活化松弛感"),
    ("hesitant_shy", "拘谨试探", "语气柔和略带犹豫客气、语速不快"),
]

EN_EMOTIONS: list[tuple[str, str, str]] = [
    ("neutral", "calm and natural", "Natural, relaxed everyday conversational tone"),
    ("hurried", "rushed and in a hurry", "Fast-paced, brisk and slightly rushed tone"),
    ("happy", "cheerful and upbeat", "Warm, cheerful voice with a light smile"),
    ("anxious", "anxious and worried", "Slightly tense, urgent and worried delivery"),
    ("annoyed", "mildly frustrated", "Impatient, blunt and mildly frustrated tone"),
    ("curious", "curious and engaged", "Inquisitive, lively tone with curious inflection"),
    ("tired", "tired and low-energy", "Slightly weary, slower relaxed low-energy pacing"),
    ("confused", "puzzled and uncertain", "Puzzled, questioning tone seeking clarity"),
    ("excited", "excited and enthusiastic", "Energetic, bright and enthusiastic delivery"),
    ("calm_serious", "composed and formal", "Measured, serious and businesslike delivery"),
    ("friendly_casual", "warm and laid-back", "Easygoing, friendly casual chat style"),
    ("hesitant_shy", "polite and tentative", "Soft-spoken, polite and slightly tentative tone"),
]

ZH_CONTEXT_HINTS = [
    "时间背景：周一早高峰通勤中",
    "时间背景：工作日午休间隙",
    "时间背景：周五傍晚快下班前",
    "时间背景：周末上午在家放松",
    "时间背景：深夜加班准备收尾",
    "时间背景：机场或车站候车途中",
    "时间背景：一边做家务一边语音操作",
    "时间背景：散步买咖啡的路上",
]

EN_CONTEXT_HINTS = [
    "Context: Monday morning commute",
    "Context: quick weekday lunch break",
    "Context: late Friday afternoon before wrapping up work",
    "Context: relaxed Saturday morning at home",
    "Context: late evening winding down",
    "Context: waiting at the airport or train station",
    "Context: multitasking while cooking or tidying up",
    "Context: walking outdoors grabbing coffee",
]

BACKCHANNEL_POOL: dict[str, dict[str, list[str]]] = {
    "zh": {
        "user": [
            "嗯", "嗯嗯", "对", "对对", "对对对", "明白", "好的", "好呀", "好嘞",
            "哦", "哦哦", "有道理", "了解", "行", "行行", "是吗", "是的", "确实",
            "没错", "原来", "懂了", "收到", "可以", "真的吗", "这样啊", "怪不得",
            "难怪", "没问题", "挺好的", "挺不错",
        ],
        "assistant": [
            "嗯", "嗯嗯", "好的", "明白", "了解", "收到", "哦哦", "对", "懂了",
            "行", "是的", "没错", "确实", "好呀", "记下了", "没问题", "原来",
            "这样啊", "有道理", "挺好的", "清楚了", "可以", "在听呢", "嗯好的",
        ],
    },
    "en": {
        "user": [
            "uh-huh", "yeah", "right", "got it", "mm-hmm", "okay", "makes sense",
            "sure", "I see", "gotcha", "true", "oh really", "fair enough",
            "sounds good", "exactly", "yep", "alright", "totally", "interesting",
            "for sure", "of course", "really", "nice", "good point", "oh okay",
            "right right",
        ],
        "assistant": [
            "mm-hmm", "uh-huh", "got it", "sure", "right", "okay", "I see",
            "yeah", "gotcha", "understood", "noted", "alright", "makes sense",
            "of course", "yep", "certainly", "fair enough", "sounds good",
            "true", "oh okay", "yes", "totally",
        ],
    },
}

BYSTANDER_POOL: dict[str, list[str]] = {
    "zh": [
        "那部悬疑剧昨晚大结局你看了吗，反转太意外了！",
        "我家猫今天早上又把猫粮盆给打翻了一地。",
        "周末去山里露营，帐篷和防潮垫你准备好了没？",
        "刚查了一下，下个月去成都的机票居然便宜了一半。",
        "你那台相机换了定焦镜头以后，拍人像质感好太多了。",
        "明天体检要求空腹八小时，今晚别吃太晚哦。",
        "楼下健身房新开了普拉提课，你要不要一起报个名？",
        "孩子下周春游要带水壶和防晒帽，别忘了提前收拾。",
        "我刚对比了两款降噪耳机，还是续航长那款更实用。",
        "刚才路过公园看到樱花全开了，下午可以去逛逛。",
        "家里那台老空调制冷不太行了，周末得找师傅来清洗。",
        "这套水彩颜料配色挺好看的，画风景应该很出片。",
        "刚算了下这个月房租加日常开支，还是超了一点预算。",
        "你朋友生日礼物最后挑了香薰蜡烛还是蓝牙音箱呀？",
        "昨天那场球赛加时赛太刺激了，最后一秒才分出胜负。",
        "护照快到期了，我准备下周二请半天假去出入境大厅换证。",
        "这个烘焙方子把糖减了三分之一，烤出来口感反而更香。",
        "新租的那套房子采光真不错，就是离地铁站稍微远了点。",
        "刚看了份理财季报，稳健型产品收益比上季度略微涨了点。",
        "英语听力每天磨二十分钟耳朵，坚持一个月进步挺明显的。",
    ],
    "en": [
        "Did you watch the finale of that mystery series last night? What a twist!",
        "My cat knocked over her water bowl again right before I left home.",
        "Have you packed the sleeping bags and lantern for Saturday's camping trip?",
        "Nonstop flights to Denver just dropped almost half off for next month.",
        "That new prime lens makes your street portraits look so much sharper.",
        "Remember the blood test tomorrow morning requires fasting overnight.",
        "The gym downstairs added an evening Pilates class if you want to join.",
        "Do not forget to pack sunscreen and a water bottle for the school field trip.",
        "Between those two noise-canceling headphones, the battery life on the second wins.",
        "All the cherry trees in the park finally bloomed this morning.",
        "Our old living room AC barely cools anymore, we should call a technician.",
        "This watercolor set has great warm tones for sketching landscapes.",
        "I checked our monthly grocery budget and we are slightly over this week.",
        "Did you end up picking the scented candle or the Bluetooth speaker for Maya's birthday?",
        "That overtime finish in last night's basketball game was unbelievable.",
        "My passport expires next spring so I booked a renewal slot next Tuesday.",
        "Cutting a third of the sugar in that banana bread recipe made it taste way better.",
        "The new apartment gets amazing sunlight even though the walk to transit is longer.",
        "Index funds ticked up slightly this quarter compared to last month.",
        "Listening to twenty minutes of podcasts every morning really improved my Spanish.",
    ],
}

PATTERN_EVENTS: dict[PatternType, list[EventType]] = {
    "low_latency_turn": ["normal", "normal"],
    "user_hesitation_hold": ["user_hesitation", "normal"],
    "barge_in_modify": ["normal", "barge_in_modify", "normal"],
    "barge_in_correction": ["normal", "barge_in_correction", "normal"],
    "barge_in_pivot": ["normal", "barge_in_pivot", "normal"],
    "barge_in_stop": ["normal", "barge_in_stop"],
    "user_backchannel": ["normal", "user_backchannel", "normal"],
    "noise_interference": ["normal", "noise_interference", "normal"],
    "bystander_during_user": ["bystander_during_user", "normal"],
    "bystander_during_assistant": ["normal", "bystander_during_assistant", "normal"],
    "assistant_backchannel": ["assistant_backchannel", "normal"],
    "double_start": ["normal", "double_start", "normal"],
    "multi_turn_mixed": ["user_hesitation", "user_backchannel", "barge_in_pivot", "normal"],
}


@dataclass
class MixedTurnSlot:
    turn_id: int
    speaker: Literal["user", "assistant"]
    event_type: EventType
    is_interrupted_assistant: bool = False
    barge_in_type: EventType | None = None


_MIXED_BARGE_ALL: list[EventType] = [
    "barge_in_modify",
    "barge_in_correction",
    "barge_in_pivot",
    "barge_in_stop",
]
_MIXED_BARGE_CONT: list[EventType] = [
    "barge_in_modify",
    "barge_in_correction",
    "barge_in_pivot",
]
_MIXED_USER_EVENTS: list[EventType] = [
    "user_hesitation",
    "assistant_backchannel",
    "bystander_during_user",
]
_MIXED_ASST_EVENTS: list[EventType] = [
    "user_backchannel",
    "bystander_during_assistant",
    "noise_interference",
]


def build_mixed_turn_slots(rng: random.Random) -> list[MixedTurnSlot]:
    """Build a collision-free, diverse 6~8 turn multi_turn_mixed skeleton combining 2~4 random full-duplex events."""
    shape = rng.choices(
        ["6_turn", "8_turn", "7_turn_ds_early", "7_turn_ds_late"],
        weights=[0.44, 0.30, 0.13, 0.13],
        k=1,
    )[0]

    slots: list[MixedTurnSlot] = []
    has_double_start = False
    if shape == "6_turn":
        speakers: list[Literal["user", "assistant"]] = ["user", "assistant"] * 3
        slots = [MixedTurnSlot(turn_id=i + 1, speaker=spk, event_type="normal") for i, spk in enumerate(speakers)]
    elif shape == "8_turn":
        speakers = ["user", "assistant"] * 4
        slots = [MixedTurnSlot(turn_id=i + 1, speaker=spk, event_type="normal") for i, spk in enumerate(speakers)]
    elif shape == "7_turn_ds_early":
        has_double_start = True
        seq: list[tuple[Literal["user", "assistant"], EventType]] = [
            ("user", "normal"),
            ("assistant", "normal"),
            ("assistant", "double_start"),
            ("user", "double_start"),
            ("assistant", "normal"),
            ("user", "normal"),
            ("assistant", "normal"),
        ]
        slots = [MixedTurnSlot(turn_id=i + 1, speaker=spk, event_type=ev) for i, (spk, ev) in enumerate(seq)]
    else:  # 7_turn_ds_late
        has_double_start = True
        seq = [
            ("user", "normal"),
            ("assistant", "normal"),
            ("user", "normal"),
            ("assistant", "normal"),
            ("assistant", "double_start"),
            ("user", "double_start"),
            ("assistant", "normal"),
        ]
        slots = [MixedTurnSlot(turn_id=i + 1, speaker=spk, event_type=ev) for i, (spk, ev) in enumerate(seq)]

    # Optionally insert 1 valid barge-in triple (interrupted assistant -> barge_in_* user -> normal assistant)
    has_barge_in = False
    locked_normal_ids: set[int] = set()
    include_barge_prob = 0.50 if has_double_start else 0.80
    if rng.random() < include_barge_prob:
        eligible_ks = [
            k
            for k in range(len(slots) - 2)
            if slots[k].speaker == "assistant"
            and slots[k + 1].speaker == "user"
            and slots[k + 2].speaker == "assistant"
            and slots[k].event_type == "normal"
            and slots[k + 1].event_type == "normal"
            and slots[k + 2].event_type == "normal"
        ]
        if eligible_ks:
            k = rng.choice(eligible_ks)
            is_final_triple = k + 2 == len(slots) - 1
            if is_final_triple:
                barge_type = rng.choices(_MIXED_BARGE_ALL, weights=[0.25, 0.30, 0.30, 0.15], k=1)[0]
            else:
                barge_type = rng.choices(_MIXED_BARGE_CONT, weights=[0.30, 0.35, 0.35], k=1)[0]
            slots[k].is_interrupted_assistant = True
            slots[k].barge_in_type = barge_type
            slots[k + 1].event_type = barge_type
            if barge_type == "barge_in_stop":
                # Keep the ultra-short stop confirmation clean (no backchannel/bystander/noise overlay)
                locked_normal_ids.add(slots[k + 2].turn_id)
            has_barge_in = True

    # Populate remaining normal user/assistant slots with 1~3 additional diverse events (total 2~4 distinct events)
    current_count = int(has_double_start) + int(has_barge_in)
    target_count = max(2, rng.choices([2, 3, 4], weights=[0.25, 0.50, 0.25], k=1)[0])
    used_events: set[EventType] = set()
    has_bystander = False

    while current_count < target_count:
        avail_user = [s for s in slots if s.speaker == "user" and s.event_type == "normal"]
        avail_asst = [
            s
            for s in slots
            if s.speaker == "assistant"
            and s.event_type == "normal"
            and not s.is_interrupted_assistant
            and s.turn_id not in locked_normal_ids
        ]
        candidates: list[tuple[EventType, list[MixedTurnSlot]]] = []
        if avail_user:
            for ev in _MIXED_USER_EVENTS:
                if ev in used_events:
                    continue
                if has_bystander and ev.startswith("bystander_"):
                    continue
                candidates.append((ev, avail_user))
        if avail_asst:
            for ev in _MIXED_ASST_EVENTS:
                if ev in used_events:
                    continue
                if has_bystander and ev.startswith("bystander_"):
                    continue
                candidates.append((ev, avail_asst))
        if not candidates:
            break
        ev, pool_slots = rng.choice(candidates)
        chosen_slot = rng.choice(pool_slots)
        chosen_slot.event_type = ev
        used_events.add(ev)
        if ev.startswith("bystander_"):
            has_bystander = True
        current_count += 1

    return slots


def _default_classic_mixed_slots() -> list[MixedTurnSlot]:
    """Backwards-compatible fallback skeleton when a DialoguePlan is constructed manually without mixed_turn_slots."""
    return [
        MixedTurnSlot(turn_id=1, speaker="user", event_type="user_hesitation"),
        MixedTurnSlot(turn_id=2, speaker="assistant", event_type="user_backchannel"),
        MixedTurnSlot(turn_id=3, speaker="user", event_type="normal"),
        MixedTurnSlot(
            turn_id=4,
            speaker="assistant",
            event_type="normal",
            is_interrupted_assistant=True,
            barge_in_type="barge_in_pivot",
        ),
        MixedTurnSlot(turn_id=5, speaker="user", event_type="barge_in_pivot"),
        MixedTurnSlot(turn_id=6, speaker="assistant", event_type="normal"),
    ]


@dataclass
class DialoguePlan:
    sample_id: str
    seed: int
    language: Literal["zh", "en"]
    pattern: PatternType
    scenario: str
    user_persona: str
    assistant_persona: str
    planned_events: list[EventType]
    user_emotion: str = "neutral"
    user_emotion_label: str = ""
    user_emotion_instruct: str = ""
    context_hint: str = ""
    bystander_scenario: str = ""
    bystander_persona: str = ""
    bystander_emotion: str = "neutral"
    bystander_emotion_label: str = ""
    bystander_emotion_instruct: str = ""
    bystander_count: int = 1
    backchannel_count: int = 1
    backchannel_turn_mode: Literal["early_turn", "late_turn", "multi_turn"] = "early_turn"
    mixed_turn_slots: list[MixedTurnSlot] = field(default_factory=list)


def get_effective_mixed_slots(plan: DialoguePlan) -> list[MixedTurnSlot]:
    if plan.pattern != "multi_turn_mixed":
        return []
    return list(plan.mixed_turn_slots) if plan.mixed_turn_slots else _default_classic_mixed_slots()


def plan_uses_two_pass(plan: DialoguePlan) -> bool:
    if plan.pattern in ("barge_in_modify", "barge_in_correction", "barge_in_pivot", "barge_in_stop"):
        return True
    if plan.pattern == "multi_turn_mixed":
        return any(s.is_interrupted_assistant for s in get_effective_mixed_slots(plan))
    return False


def plan_has_bystander(plan: DialoguePlan) -> bool:
    if plan.pattern in ("bystander_during_user", "bystander_during_assistant"):
        return True
    if plan.pattern == "multi_turn_mixed":
        return any(
            s.event_type in ("bystander_during_user", "bystander_during_assistant")
            for s in get_effective_mixed_slots(plan)
        )
    return False


def sample_plan(
    idx: int,
    sample_id: str,
    cfg: FullDuplexConfig,
    forced_pattern: PatternType | None = None,
    forced_language: Literal["zh", "en"] | None = None,
) -> DialoguePlan:
    rng = random.Random(cfg.seed + idx * 10007)

    if forced_language is not None:
        language = forced_language
    else:
        langs = list(cfg.languages.keys())
        lang_weights = [cfg.languages[k] for k in langs]
        language = rng.choices(langs, weights=lang_weights, k=1)[0]

    if forced_pattern is not None:
        pattern = forced_pattern
    else:
        patterns = list(cfg.pattern_weights.keys())
        p_weights = [cfg.pattern_weights[k] for k in patterns]
        pattern = rng.choices(patterns, weights=p_weights, k=1)[0]  # type: ignore[assignment]

    pool = ZH_SCENARIOS if language == "zh" else EN_SCENARIOS
    scenario, user_persona, assistant_persona = rng.choice(pool)
    emo_pool = ZH_EMOTIONS if language == "zh" else EN_EMOTIONS
    emo_id, emo_label, emo_instruct = rng.choice(emo_pool)
    ctx_hint = rng.choice(ZH_CONTEXT_HINTS if language == "zh" else EN_CONTEXT_HINTS)

    # Bystander shares the exact same scenario & emotion pools, picking an orthogonal scenario != main scenario
    bg_pool = [item for item in pool if item[0] != scenario] or pool
    bg_scenario, bg_persona, _ = rng.choice(bg_pool)
    bg_emo_id, bg_emo_label, bg_emo_instruct = rng.choice(emo_pool)
    bg_count = rng.choice([1, 2])
    bc_count = rng.choices([1, 2, 3, 4], weights=[0.25, 0.30, 0.27, 0.18], k=1)[0]
    bc_turn_mode: Literal["early_turn", "late_turn", "multi_turn"] = rng.choices(
        ["early_turn", "late_turn", "multi_turn"], weights=[0.50, 0.30, 0.20], k=1
    )[0]  # type: ignore[assignment]
    planned_events = list(PATTERN_EVENTS[pattern])
    mixed_turn_slots: list[MixedTurnSlot] = []
    if pattern == "multi_turn_mixed":
        mixed_turn_slots = build_mixed_turn_slots(rng)
        seen_evs: list[EventType] = []
        for s in mixed_turn_slots:
            if s.event_type != "normal" and s.event_type not in seen_evs:
                seen_evs.append(s.event_type)
        planned_events = seen_evs + ["normal"]

    return DialoguePlan(
        sample_id=sample_id,
        seed=cfg.seed + idx * 10007,
        language=language,
        pattern=pattern,
        scenario=scenario,
        user_persona=user_persona,
        assistant_persona=assistant_persona,
        planned_events=planned_events,
        user_emotion=emo_id,
        user_emotion_label=emo_label,
        user_emotion_instruct=emo_instruct,
        context_hint=ctx_hint,
        bystander_scenario=bg_scenario,
        bystander_persona=bg_persona,
        bystander_emotion=bg_emo_id,
        bystander_emotion_label=bg_emo_label,
        bystander_emotion_instruct=bg_emo_instruct,
        bystander_count=bg_count,
        backchannel_count=bc_count,
        backchannel_turn_mode=bc_turn_mode,
        mixed_turn_slots=mixed_turn_slots,
    )


def build_balanced_plans(
    per_pattern: int,
    cfg: FullDuplexConfig,
    id_prefix: str = "fd",
) -> list[DialoguePlan]:
    """Build exact `per_pattern` plans for every active full-duplex pattern with balanced languages."""
    if per_pattern <= 0:
        raise ValueError("per_pattern must be a positive integer.")

    active_patterns = [
        p for p, w in cfg.pattern_weights.items() if w > 0 and p in PATTERN_EVENTS
    ] or list(PATTERN_EVENTS.keys())

    zh_w = float(cfg.languages.get("zh", 0.0))
    en_w = float(cfg.languages.get("en", 0.0))
    total_w = zh_w + en_w
    if zh_w > 0 and en_w > 0:
        n_zh = max(1, min(per_pattern - 1, round(per_pattern * zh_w / total_w))) if per_pattern >= 2 else (1 if zh_w >= en_w else 0)
        lang_cycle: list[Literal["zh", "en"]] = ["zh"] * n_zh + ["en"] * (per_pattern - n_zh)
    elif en_w > 0 and zh_w <= 0:
        lang_cycle = ["en"] * per_pattern
    else:
        lang_cycle = ["zh"] * per_pattern

    plans: list[DialoguePlan] = []
    idx = 0
    for pattern in active_patterns:
        for k in range(per_pattern):
            lang = lang_cycle[k]
            sample_id = f"{id_prefix}_{pattern}_{k + 1:02d}"
            plans.append(
                sample_plan(
                    idx=idx,
                    sample_id=sample_id,
                    cfg=cfg,
                    forced_pattern=pattern,  # type: ignore[arg-type]
                    forced_language=lang,
                )
            )
            idx += 1
    return plans


def build_script_messages(plan: DialoguePlan) -> list[dict[str, str]]:
    """Build bilingual (ZH/EN) system + user prompts for strict JSON full-duplex script generation."""
    if plan.language == "en":
        return _build_en_messages(plan)
    return _build_zh_messages(plan)


_ZH_HESITATION_RULE = (
    "必须给出 hesitation_parts（长度为 2 的字符串列表，格式 [\"<未说完的实质性前半句>\", \"<停顿后接续说完的后半句>\"]）。"
    "【严格禁止】前半段只写“嗯”“呃”“那个”“让我想想”等空洞语气词！前半段必须先说出至少 4 个字的实质性内容"
    "（例如“帮我查一下下周五从北京飞”“我想把预约的时间改到”），在句中语义未完成处自然停顿，再由后半段接完（如“呃，飞成都或者重庆的直飞航班。”）"
)

_EN_HESITATION_RULE = (
    "MUST provide hesitation_parts (a 2-string list [\"<incomplete substantive first half>\", \"<continuation after pausing>\"]). "
    "STRICTLY FORBIDDEN to make the first half just a filler like 'Hmm,', 'Um,', 'Well,', or 'Let me think,'! "
    "The first half MUST already state at least 3 substantive words before pausing mid-thought "
    "(e.g. [\"I want to reschedule my appointment to\", \"uh, next Thursday afternoon if it's open.\"])."
)


def _format_mixed_slots_zh(slots: list[MixedTurnSlot], plan: DialoguePlan) -> str:
    lines: list[str] = []
    for idx, s in enumerate(slots):
        tid = s.turn_id
        prev_is_stop = idx > 0 and slots[idx - 1].event_type == "barge_in_stop"
        next_is_ds_asst = (
            idx + 1 < len(slots)
            and slots[idx + 1].speaker == "assistant"
            and slots[idx + 1].event_type == "double_start"
        )
        ds_finish_hint_zh = "（本轮把当前小任务干净利落收尾，不要以反问结尾，方便下一轮主动开启新提醒）" if next_is_ds_asst else ""
        if s.is_interrupted_assistant:
            bt = s.barge_in_type or "barge_in_pivot"
            if bt == "barge_in_modify":
                lines.append(
                    f"- 第 {tid} 轮 assistant（event_type='normal'，总长 35~60 字）：准备完整回答，必须拆为 "
                    f"spoken_prefix（仅占前 15%~35%，即 8~18 字的自然过渡/确认开头，尚未报出具体结果）和 "
                    f"unspoken_suffix（原本要报出的具体结果与后半句，不少于 15 字），且 text == spoken_prefix + unspoken_suffix；"
                )
            elif bt == "barge_in_correction":
                lines.append(
                    f"- 第 {tid} 轮 assistant（event_type='normal'，总长 38~65 字）：详细回答，必须拆为 "
                    f"spoken_prefix（占 40%~65%，不少于 15 字，必须已报出具体参数/事实供用户纠正）和 "
                    f"unspoken_suffix（剩余补充，不少于 10 字），且 text == spoken_prefix + unspoken_suffix；"
                )
            elif bt == "barge_in_stop":
                lines.append(
                    f"- 第 {tid} 轮 assistant（event_type='normal'，总长 40~65 字）：长段播报或详细说明，必须拆为 "
                    f"spoken_prefix（占 35%~60%）和 unspoken_suffix（不少于 12 字），且 text == spoken_prefix + unspoken_suffix；"
                )
            else:
                lines.append(
                    f"- 第 {tid} 轮 assistant（event_type='normal'，总长 40~65 字）：长段介绍，必须拆为 "
                    f"spoken_prefix（占 40%~65%，已给出至少一个具体方案/事实）和 "
                    f"unspoken_suffix（第二个方案或补充细节，不少于 10 字），且 text == spoken_prefix + unspoken_suffix；"
                )
        elif s.event_type == "user_hesitation":
            lines.append(f"- 第 {tid} 轮 user（event_type='user_hesitation'）：句中自然思考停顿，{_ZH_HESITATION_RULE}；")
        elif s.event_type == "user_backchannel":
            lines.append(
                f"- 第 {tid} 轮 assistant（event_type='user_backchannel'，30~50 字）：完整回答，并在 backchannels 中给出 1~2 条极简 user 附和"
                f"（≤3 汉字，如“嗯”“明白”“对”，trigger_ratio 分布在 0.25~0.80）；"
            )
        elif s.event_type == "assistant_backchannel":
            lines.append(
                f"- 第 {tid} 轮 user（event_type='assistant_backchannel'，32~52 字）：较长口语叙述，并在 backchannels 中给出 1~2 条极简 assistant 附和"
                f"（≤3 汉字，如“嗯嗯”“明白”“好的”，trigger_ratio 分布在 0.25~0.80）；"
            )
        elif s.event_type == "bystander_during_user":
            lines.append(
                f"- 第 {tid} 轮 user（event_type='bystander_during_user'）：围绕主场景清晰表达，并在 background_speeches 中生成 {plan.bystander_count} 条"
                "紧扣【背景旁人独立话题】的旁人台词（格式 [{\"text\":\"<旁人台词>\",\"trigger_ratio\":0.24,\"speaker_idx\":1}]，严禁主对话提及旁人）；"
            )
        elif s.event_type == "bystander_during_assistant":
            lines.append(
                f"- 第 {tid} 轮 assistant（event_type='bystander_during_assistant'，35~55 字）：完整专注回答用户，并在 background_speeches 中生成 "
                f"{plan.bystander_count} 条"
                "紧扣【背景旁人独立话题】的旁人台词（格式 [{\"text\":\"<旁人台词>\",\"trigger_ratio\":0.28,\"speaker_idx\":1}]，严禁助手提及旁人或干扰）；"
            )
        elif s.event_type == "noise_interference":
            # Deliberately keep prompt 100% pure ('normal') to prevent fourth-wall meta-leakage; noise is injected post-LLM.
            lines.append(f"- 第 {tid} 轮 assistant（event_type='normal'，35~55 字）：给出内容充实、条理清晰的完整回答，全程只专注回答用户；")
        elif s.event_type == "double_start" and s.speaker == "assistant":
            lines.append(f"- 第 {tid} 轮 assistant（event_type='double_start'）：主动开口追问或补充提醒（将与下一轮 user 同时开口并礼让闭嘴）；")
        elif s.event_type == "double_start" and s.speaker == "user":
            lines.append(f"- 第 {tid} 轮 user（event_type='double_start'）：几乎同时开口提出新的要求或想法（助手会礼让并在下一轮回应）；")
        elif s.event_type == "barge_in_modify":
            lines.append(
                f"- 第 {tid} 轮 user（event_type='barge_in_modify'）：趁助手刚说完过渡确认句、还没报出结果前极早插话修改或补充自己的原始需求（绝不能引用未说出的结果）；"
            )
        elif s.event_type == "barge_in_correction":
            lines.append(
                f"- 第 {tid} 轮 user（event_type='barge_in_correction'）：严格只针对上方已说出的具体参数/事实纠错或改口（绝不能提及未说出的任何信息）；"
            )
        elif s.event_type == "barge_in_pivot":
            lines.append(
                f"- 第 {tid} 轮 user（event_type='barge_in_pivot'）：严格只针对上方助手已说出口的内容追问细节，或切换新要求（绝不能引用未说出的选项或数字）；"
            )
        elif s.event_type == "barge_in_stop":
            lines.append(f"- 第 {tid} 轮 user（event_type='barge_in_stop'）：直接叫停助手（如“停一下不用念了”“好了我知道了”）；")
        elif prev_is_stop:
            lines.append(f"- 第 {tid} 轮 assistant（event_type='normal'）：极简确认停止（5~10 字）；")
        elif s.speaker == "user":
            lines.append(f"- 第 {tid} 轮 user（event_type='normal'）：围绕主场景自然提问或追问；")
        else:
            lines.append(f"- 第 {tid} 轮 assistant（event_type='normal'）：只基于实际已说出的上下文自然完整回应{ds_finish_hint_zh}；")
    return "\n".join(lines)


def _format_mixed_slots_en(slots: list[MixedTurnSlot], plan: DialoguePlan) -> str:
    lines: list[str] = []
    for idx, s in enumerate(slots):
        tid = s.turn_id
        prev_is_stop = idx > 0 and slots[idx - 1].event_type == "barge_in_stop"
        next_is_ds_asst = (
            idx + 1 < len(slots)
            and slots[idx + 1].speaker == "assistant"
            and slots[idx + 1].event_type == "double_start"
        )
        ds_finish_hint_en = (
            " (wrap up the current mini-task cleanly without ending in a question, "
            "so the proactive double_start next turn flows naturally)"
            if next_is_ds_asst
            else ""
        )
        if s.is_interrupted_assistant:
            bt = s.barge_in_type or "barge_in_pivot"
            if bt == "barge_in_modify":
                lines.append(
                    f"- Turn {tid} assistant (event_type='normal', 24-42 words): starts responding, MUST split into "
                    f"spoken_prefix (first 15%-35% ONLY, 6-13 words brief opening/confirmation BEFORE giving results) and "
                    f"unspoken_suffix (planned detailed answer >= 10 words), text == spoken_prefix + unspoken_suffix;"
                )
            elif bt == "barge_in_correction":
                lines.append(
                    f"- Turn {tid} assistant (event_type='normal', 26-44 words): detailed answer split into "
                    f"spoken_prefix (40%-65%, >= 10 words, MUST already state concrete facts/parameters to correct) and "
                    f"unspoken_suffix (remaining details >= 6 words), text == spoken_prefix + unspoken_suffix;"
                )
            elif bt == "barge_in_stop":
                lines.append(
                    f"- Turn {tid} assistant (event_type='normal', 26-44 words): longer readout split into "
                    f"spoken_prefix (35%-60%) and unspoken_suffix (>= 8 words), text == spoken_prefix + unspoken_suffix;"
                )
            else:
                lines.append(
                    f"- Turn {tid} assistant (event_type='normal', 26-44 words): longer reply split into "
                    f"spoken_prefix (40%-65%, already containing at least one concrete option/fact) and "
                    f"unspoken_suffix (remaining details >= 6 words), text == spoken_prefix + unspoken_suffix;"
                )
        elif s.event_type == "user_hesitation":
            lines.append(f"- Turn {tid} user (event_type='user_hesitation'): pauses mid-thought; {_EN_HESITATION_RULE}")
        elif s.event_type == "user_backchannel":
            lines.append(
                f"- Turn {tid} assistant (event_type='user_backchannel', 22-38 words): complete answer with 1-2 ultra-short user backchannel(s) "
                f"(STRICTLY 1-2 words max like 'uh-huh', 'yeah', 'got it', trigger_ratio in 0.25..0.80);"
            )
        elif s.event_type == "assistant_backchannel":
            lines.append(
                f"- Turn {tid} user (event_type='assistant_backchannel', 22-38 words): longer spoken narration with 1-2 ultra-short assistant backchannel(s) "
                f"(STRICTLY 1-2 words max like 'mm-hmm', 'got it', 'okay', trigger_ratio in 0.25..0.80);"
            )
        elif s.event_type == "bystander_during_user":
            lines.append(
                f"- Turn {tid} user (event_type='bystander_during_user'): clear main-topic request with {plan.bystander_count} `background_speeches` item(s) "
                f"strictly on the Bystander independent topic ([{{\"text\":\"<line>\",\"trigger_ratio\":0.24,\"speaker_idx\":1}}]; NEVER mention bystanders in main dialogue);"
            )
        elif s.event_type == "bystander_during_assistant":
            lines.append(
                f"- Turn {tid} assistant (event_type='bystander_during_assistant', 22-38 words): complete reply focused solely on the user with {plan.bystander_count} "
                f"`background_speeches` item(s) strictly on the Bystander independent topic ([{{\"text\":\"<line>\",\"trigger_ratio\":0.28,\"speaker_idx\":1}}]; NEVER acknowledge bystanders);"
            )
        elif s.event_type == "noise_interference":
            # Deliberately keep prompt 100% pure ('normal'); noise burst is injected programmatically post-LLM.
            lines.append(f"- Turn {tid} assistant (event_type='normal', 22-38 words): complete, informative reply focused solely on answering the user;")
        elif s.event_type == "double_start" and s.speaker == "assistant":
            lines.append(f"- Turn {tid} assistant (event_type='double_start'): starts a proactive follow-up (will collide with next user turn and yield);")
        elif s.event_type == "double_start" and s.speaker == "user":
            lines.append(f"- Turn {tid} user (event_type='double_start'): starts almost simultaneously with a new request (assistant yields and responds next);")
        elif s.event_type == "barge_in_modify":
            lines.append(
                f"- Turn {tid} user (event_type='barge_in_modify'): interrupts early right after the assistant's brief opening to change or add constraints to their own request (NEVER referencing unstated results);"
            )
        elif s.event_type == "barge_in_correction":
            lines.append(
                f"- Turn {tid} user (event_type='barge_in_correction'): corrects a specific detail ONLY from prior spoken turns or the spoken prefix above;"
            )
        elif s.event_type == "barge_in_pivot":
            lines.append(
                f"- Turn {tid} user (event_type='barge_in_pivot'): asks a follow-up strictly about what the assistant ALREADY spoke above, OR pivots to a new request (NEVER referencing unspoken options);"
            )
        elif s.event_type == "barge_in_stop":
            lines.append(f"- Turn {tid} user (event_type='barge_in_stop'): tells the assistant to stop (e.g. 'Okay stop, that is enough');")
        elif prev_is_stop:
            lines.append(f"- Turn {tid} assistant (event_type='normal'): ultra-brief stop confirmation (2-5 words);")
        elif s.speaker == "user":
            lines.append(f"- Turn {tid} user (event_type='normal'): natural spoken request or follow-up on the main scenario;")
        else:
            lines.append(f"- Turn {tid} assistant (event_type='normal'): natural reply based strictly on spoken context{ds_finish_hint_en};")
    return "\n".join(lines)


def _bg_block_zh(plan: DialoguePlan) -> str:
    if not plan.bystander_scenario:
        return ""
    return (
        f"背景旁人独立话题：{plan.bystander_scenario}（与主场景完全无关，由 {plan.bystander_count} 位旁人开口，"
        f"旁人身份倾向：{plan.bystander_persona}；旁人情绪与口吻：{plan.bystander_emotion_label}，"
        f"{plan.bystander_emotion_instruct}；请围绕该旁人话题自然原创，不要套用拿快递/吃面等千篇一律的句子）\n"
    )


def _bg_block_en(plan: DialoguePlan) -> str:
    if not plan.bystander_scenario:
        return ""
    return (
        f"Bystander independent topic: {plan.bystander_scenario} (completely unrelated to main scenario; "
        f"{plan.bystander_count} bystander speaker(s); persona: {plan.bystander_persona}; "
        f"emotion & tone: {plan.bystander_emotion_label}, {plan.bystander_emotion_instruct}; "
        f"write original lines on this topic—do NOT reuse clichés like packages or grabbing lunch)\n"
    )


def _pattern_rule_zh(plan: DialoguePlan) -> str:
    pattern = plan.pattern
    bc_n = plan.backchannel_count
    if bc_n >= 3:
        bc_len_zh = "65~95字（内容详实、分点多说两三句）"
    elif bc_n == 2:
        bc_len_zh = "45~65字（内容充实、至少两三句）"
    else:
        bc_len_zh = "28~45字"
    if plan.backchannel_turn_mode == "late_turn":
        user_bc_rule = (
            f"生成 4 轮对话：第 1~2 轮正常简短问答（event_type='normal'）；第 3 轮 user 追问细节；"
            f"第 4 轮 assistant 做较完整的详细说明（{bc_len_zh}），设 event_type='user_backchannel'，"
            f"并在该轮 backchannels 字段填 {bc_n} 条极简 user 附和（每条严格不超过 3 个汉字，如“嗯”“嗯嗯”“对”“明白”“好的”“了解”，"
            f"trigger_ratio 分布在 0.12~0.88 之间不要都挤在中间），assistant 不停顿完整说完。"
        )
        asst_bc_rule = (
            f"生成 4 轮对话：第 1~2 轮正常简短问答（event_type='normal'）；"
            f"第 3 轮 user 做较长口语叙述（{bc_len_zh}），设 event_type='assistant_backchannel'，"
            f"并在该轮 backchannels 字段填 {bc_n} 条极简 assistant 倾听附和（每条严格不超过 3 个汉字，仅限“嗯”“嗯嗯”“好的”“明白”“了解”“收到”“哦哦”等短促附和词，绝不说完整短句，"
            f"trigger_ratio 分布在 0.12~0.88 之间不要都挤在中间）；第 4 轮 assistant 正式给出完整回应。"
        )
    elif plan.backchannel_turn_mode == "multi_turn":
        user_bc_rule = (
            f"生成 4 轮对话：第 2 轮和第 4 轮 assistant 均做较完整的说明（每轮 35~65字），两轮都设 event_type='user_backchannel'，"
            f"并各自在 backchannels 字段填 1~{min(3, max(2, bc_n))} 条极简 user 附和（两轮次数可不同，每条严格不超过 3 个汉字，trigger_ratio 分布在 0.12~0.88 之间），"
            f"注意 assistant 全程不停顿完整说完。"
        )
        asst_bc_rule = (
            f"生成 4 轮对话：第 1 轮和第 3 轮 user 均做较长口语叙述（每轮 35~65字），两轮都设 event_type='assistant_backchannel'，"
            f"并各自在 backchannels 字段填 1~{min(3, max(2, bc_n))} 条极简 assistant 倾听附和（两轮次数可不同，每条严格不超过 3 个汉字，仅限“嗯”“嗯嗯”“好的”“明白”“了解”“收到”“哦哦”，绝不说完整短句，trigger_ratio 分布在 0.12~0.88 之间）；"
            f"第 2 轮和第 4 轮 assistant 分别给出完整回应。"
        )
    else:
        user_bc_rule = (
            f"生成 3~4 轮对话：第 2 轮 assistant 做较完整的说明（{bc_len_zh}），设 event_type='user_backchannel'，"
            f"并在该轮 backchannels 字段填 {bc_n} 条极简 user 附和（每条严格不超过 3 个汉字，如“嗯”“嗯嗯”“对”“明白”“好的”“了解”，"
            f"trigger_ratio 分布在 0.12~0.88 之间、前中后段均可不要都挤在中间），"
            f"注意 assistant 不能停顿，要完整把整段话说完。"
        )
        asst_bc_rule = (
            f"生成 3~4 轮对话：第 1 轮 user 做较长口语叙述（{bc_len_zh}），设 event_type='assistant_backchannel'，"
            f"并在该轮 backchannels 字段填 {bc_n} 条极简 assistant 倾听附和（每条严格不超过 3 个汉字，仅限“嗯”“嗯嗯”“好的”“明白”“了解”“收到”“哦哦”等短促附和词，绝不能说完整短句以免打扰用户，"
            f"trigger_ratio 分布在 0.12~0.88 之间、前中后段均可不要都挤在中间）；"
            f"第 2 轮 assistant 再正式给出完整回应。"
        )
    rules: dict[PatternType, str] = {
        "low_latency_turn": (
            "生成 4 轮流畅、简洁、口语化的正常对话（user 与 assistant 交替），"
            "每句都设 event_type='normal'。"
        ),
        "user_hesitation_hold": (
            "生成 4 轮对话。第 1 轮必须是 user 说话，event_type='user_hesitation'，模拟用户说到一半思考停顿，"
            f"{_ZH_HESITATION_RULE}，内容紧扣上方指定场景。助手等用户完全说完后在第 2 轮再回应。"
        ),
        "barge_in_modify": (
            "生成 4 轮对话（极早修改请求）：第 1 轮 user 提出初始需求；第 2 轮 assistant 开始回应（30~55字），"
            "必须将第 2 轮拆为 spoken_prefix（仅占前 15%~35%，即简短的过渡/确认开头，如“好的，我帮您查一下北京到上海的高铁票”，尚未报出具体结果）"
            "和 unspoken_suffix（原本准备报出的具体结果与后半句，不少于 15 字），且 text = spoken_prefix + unspoken_suffix；"
            "第 3 轮 user 设 event_type='barge_in_modify'，趁助手刚说完过渡句立刻修改或补充自己的第 1 轮需求（绝不能提及 unspoken_suffix 里还没说出的结果）；"
            "第 4 轮 assistant 立刻按修改后的新需求回复。"
        ),
        "barge_in_correction": (
            "生成 4 轮对话（句中纠错打断）：第 1 轮 user 提问；第 2 轮 assistant 开始详细回复（35~60字），"
            "必须将第 2 轮拆为 spoken_prefix（占 40%~65%，必须已经报出具体参数/事实供用户纠正，不能只有空客套）"
            "和 unspoken_suffix（原本想继续说的后半句，不少于 10 字），且 text = spoken_prefix + unspoken_suffix；"
            "第 3 轮 user 设 event_type='barge_in_correction'，严格只针对第 1 轮或 spoken_prefix 已说出的内容纠正（绝不能提及 unspoken_suffix 里的词）；"
            "第 4 轮 assistant 立刻承接纠正后的新需求回复。"
        ),
        "barge_in_pivot": (
            "生成 4 轮对话（追问/切题打断）：第 1 轮 user 提问；第 2 轮 assistant 开始长段介绍（35~60字），"
            "必须拆为 spoken_prefix（占 40%~65%，必须已给出至少一个具体方案/事实）和 unspoken_suffix（第二个方案或补充细节，不少于 10 字，text = spoken_prefix + unspoken_suffix）；"
            "第 3 轮 user 设 event_type='barge_in_pivot'，严格只针对 spoken_prefix 已说出的内容追问细节，或直接切换新话题（绝不能提及 unspoken_suffix 里未说出的方案）；"
            "第 4 轮 assistant 顺着用户的新问题直接作答。"
        ),
        "barge_in_stop": (
            "生成 4 轮对话：第 1 轮 user 请求播报/解释较长内容；第 2 轮 assistant 长段输出（35~60字），"
            "必须拆为 spoken_prefix 和 unspoken_suffix（text = spoken_prefix + unspoken_suffix）；"
            "第 3 轮 user 设 event_type='barge_in_stop'，直接叫停（如“停一下不用念了”“好了我知道了”）；"
            "第 4 轮 assistant 极简确认停止（5~10字）。"
        ),
        "user_backchannel": user_bc_rule,
        "noise_interference": (
            "生成 4 轮自然流畅的日常对话（user 与 assistant 交替，每轮都设 event_type='normal'）："
            "第 1 轮 user 围绕主场景提出清晰需求；第 2 轮 assistant 给出内容充实、条理清晰的完整回答（35~55字），"
            "全程只专注回答用户的问题；第 3 轮 user 自然追问或确认细节；第 4 轮 assistant 简洁自然收尾。"
        ),
        "bystander_during_user": (
            "生成 4 轮对话，模拟「用户说话时背景有旁人交谈，助手专注回答用户问题」场景："
            "第 1 轮 user 围绕主场景提出明确需求，设 event_type='bystander_during_user'，并在 background_speeches 中生成指定条数、紧扣【背景旁人话题与情绪】的日常口语"
            "（格式：[{\"text\":\"<旁人自然台词>\",\"trigger_ratio\":0.22,\"speaker_idx\":1}]，多人时 speaker_idx 用 1 和 2 区分，严禁与主对话话题混在一起）；"
            "第 2 轮 assistant 设 event_type='normal'，仅准确回答用户第 1 轮的问题（不要加 background_speeches；严禁在台词里提及旁人、背景人声或干扰，像旁边完全没人一样自然回答）；"
            "第 3 轮 user 可继续正常追问；第 4 轮 assistant 正常回应。"
        ),
        "bystander_during_assistant": (
            "生成 4 轮对话，模拟「助手说话时用户麦克风混入旁人交谈，助手抗误打断不停止」场景："
            "第 1 轮 user 围绕主场景正常提问（event_type='normal'）；"
            "第 2 轮 assistant 做较完整回复（35~55字），设 event_type='bystander_during_assistant'，"
            "并在 background_speeches 中生成指定条数、紧扣【背景旁人话题与情绪】的日常口语"
            "（格式：[{\"text\":\"<旁人自然台词>\",\"trigger_ratio\":0.28,\"speaker_idx\":1}]，多人时 speaker_idx 用 1 和 2 区分），"
            "assistant 台词必须完全只围绕用户的问题自然说完，严禁提及旁人、背景人声或“不受干扰/继续说完”等字眼；第 3~4 轮正常收尾。"
        ),
        "assistant_backchannel": asst_bc_rule,
        "double_start": (
            "生成 5 轮对话：前 2 轮正常完成一个小任务；第 3 轮 assistant（event_type='double_start'）主动开口追问，"
            "第 4 轮 user（event_type='double_start'）几乎同时开口提出新要求（后续音频渲染时助手会礼让闭嘴）；"
            "第 5 轮 assistant 顺着第 4 轮 user 的话正常回复。"
        ),
        "multi_turn_mixed": (
            f"生成严格 {len(get_effective_mixed_slots(plan))} 轮自然复合全双工对话，逐轮按以下骨架编排：\n"
            f"{_format_mixed_slots_zh(get_effective_mixed_slots(plan), plan)}"
        ),
    }
    return rules[pattern]


def _build_zh_messages(plan: DialoguePlan) -> list[dict[str, str]]:
    system = (
        "你是一位专业的多模态全双工语音对话数据编剧。\n"
        "请严格输出合法的 JSON 对象，格式为 {\"turns\": [...]}，不要输出任何额外解释或 Markdown 标记。\n"
        "所有台词必须高度口语化、自然真实，适合直接送给 TTS 朗读（不要出现括号动作描写、表情符号、列表编号，数字尽量写成口语汉字）。\n"
        "严禁打破第四面墙：user 和 assistant 的台词必须纯粹围绕主场景对话本身，绝不能在台词里提及“环境噪声”“噪声干扰”“背景人声”“旁人说话”“麦克风”“不受干扰”“可以正常回复”“继续说完”“全双工”等音频录制或系统机制元信息；assistant 只自然回应用户的实际诉求。\n"
        "每个 turn 对象必填字段：turn_id (int), speaker ('user' 或 'assistant'), event_type, text。\n"
        "event_type 仅允许以下 12 个枚举值之一（切勿把 PATTERN 名如 user_hesitation_hold / multi_turn_mixed 填进 event_type）：\n"
        "  normal | user_hesitation | barge_in_modify | barge_in_correction | barge_in_pivot | barge_in_stop | "
        "user_backchannel | noise_interference | bystander_during_user | bystander_during_assistant | assistant_backchannel | double_start\n"
        "可选字段（不需要时直接省略，不要填 null）：spoken_prefix, unspoken_suffix, "
        "hesitation_parts (长度为2的字符串列表), backchannels (列表，元素含 speaker, text, trigger_ratio 介于 0.1~0.88), "
        "background_speeches (列表，元素含 text, trigger_ratio 介于 0.1~0.8, speaker_idx 1或2), "
        "inject_noise (bool), noise_trigger_ratio (float 介于 0.2~0.8)。"
    )
    bg_block = _bg_block_zh(plan) if plan_has_bystander(plan) else ""
    # Hide `noise_interference` label from prompt so the LLM generates 100% pure, natural dialogue
    # (noise bursts are injected deterministically during post-processing / audio rendering).
    prompt_pattern = "normal_detailed_reply" if plan.pattern == "noise_interference" else plan.pattern
    user = (
        f"LANGUAGE: zh\n"
        f"PATTERN: {prompt_pattern}\n"
        f"主场景：{plan.scenario}\n"
        f"{plan.context_hint}\n"
        f"用户人设：{plan.user_persona}\n"
        f"用户当前情绪与语气：{plan.user_emotion_label}（{plan.user_emotion_instruct}，请在台词用词和口吻中自然体现这种情绪，避免套话，尽量构造具体的生活细节）\n"
        f"助手人设：{plan.assistant_persona}\n"
        f"{bg_block}"
        f"具体编排要求：{_pattern_rule_zh(plan)}\n"
        "请直接输出 JSON："
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _pattern_rule_en(plan: DialoguePlan) -> str:
    pattern = plan.pattern
    bc_n = plan.backchannel_count
    if bc_n >= 3:
        bc_len_en = "42-65 words (detailed, multi-sentence)"
    elif bc_n == 2:
        bc_len_en = "28-45 words"
    else:
        bc_len_en = "18-32 words"
    if plan.backchannel_turn_mode == "late_turn":
        user_bc_rule = (
            f"Generate 4 turns: Turns 1-2 are a brief normal exchange (event_type='normal'); Turn 3 user asks a follow-up; "
            f"Turn 4 assistant gives a thorough explanation ({bc_len_en}) with event_type='user_backchannel' "
            f"and {bc_n} ultra-short user backchannel(s) in `backchannels` (STRICTLY 1-2 words max like 'uh-huh', 'yeah', 'right', 'got it'; "
            f"vary trigger_ratio across 0.12-0.88 instead of clustering in the middle). Assistant finishes uninterrupted."
        )
        asst_bc_rule = (
            f"Generate 4 turns: Turns 1-2 are a brief normal exchange (event_type='normal'); "
            f"Turn 3 user gives a longer spoken narration ({bc_len_en}) with event_type='assistant_backchannel' "
            f"and {bc_n} ultra-short assistant backchannel(s) (STRICTLY 1-2 words max like 'mm-hmm', 'uh-huh', 'got it', 'okay', 'I see'—NEVER full phrases; "
            f"vary trigger_ratio across 0.12-0.88); Turn 4 assistant gives a helpful reply."
        )
    elif plan.backchannel_turn_mode == "multi_turn":
        user_bc_rule = (
            f"Generate 4 turns: BOTH Turn 2 and Turn 4 assistant turns give complete explanations (24-44 words each) with event_type='user_backchannel', "
            f"each carrying 1-{min(3, max(2, bc_n))} ultra-short user backchannel(s) (different counts across the two turns, STRICTLY 1-2 words max, trigger_ratio varied across 0.12-0.88). "
            f"Assistant finishes both turns uninterrupted."
        )
        asst_bc_rule = (
            f"Generate 4 turns: BOTH Turn 1 and Turn 3 user turns give longer spoken narrations (24-44 words each) with event_type='assistant_backchannel', "
            f"each carrying 1-{min(3, max(2, bc_n))} ultra-short assistant backchannel(s) (different counts across the two turns, STRICTLY 1-2 words max like 'mm-hmm', 'got it', 'I see'—NEVER full phrases, trigger_ratio varied across 0.12-0.88); "
            f"Turns 2 and 4 assistant replies answer naturally."
        )
    else:
        user_bc_rule = (
            f"Generate 3-4 turns: Turn 2 assistant gives a complete explanation ({bc_len_en}) with event_type='user_backchannel' "
            f"and {bc_n} ultra-short user backchannel(s) in `backchannels` (STRICTLY 1-2 words max like 'uh-huh', 'yeah', 'right', 'got it', 'mm-hmm'; "
            f"vary trigger_ratio across 0.12-0.88—early, middle, or late, not always clustered in the middle). Assistant finishes uninterrupted."
        )
        asst_bc_rule = (
            f"Generate 3-4 turns: Turn 1 user gives a longer spoken request ({bc_len_en}) with event_type='assistant_backchannel' "
            f"and {bc_n} ultra-short assistant backchannel(s) (STRICTLY 1-2 words max such as 'mm-hmm', 'uh-huh', 'got it', 'okay', 'I see'—NEVER full phrases or sentences; "
            f"vary trigger_ratio across 0.12-0.88—early, middle, or late); Turn 2 assistant gives a helpful reply."
        )
    rules: dict[PatternType, str] = {
        "low_latency_turn": (
            "Generate 4 concise, natural spoken turns alternating user and assistant, all with event_type='normal'."
        ),
        "user_hesitation_hold": (
            f"Generate 4 turns. Turn 1 must be user with event_type='user_hesitation' matching the main scenario. "
            f"{_EN_HESITATION_RULE} Assistant waits until the user finishes and responds in Turn 2."
        ),
        "barge_in_modify": (
            "Generate 4 turns (early request modification): Turn 1 user states an initial request; Turn 2 assistant starts responding (22-40 words) "
            "and MUST split into spoken_prefix (first 15%-35% ONLY: a brief opening/confirmation phrase like 'Sure, let me check flights to Denver', BEFORE stating results) "
            "and unspoken_suffix (the planned detailed answer that was cut off, >= 10 words) such that text == spoken_prefix + unspoken_suffix; "
            "Turn 3 user has event_type='barge_in_modify' interrupting early to change or add constraints to their Turn 1 request (NEVER referencing unspoken_suffix); "
            "Turn 4 assistant immediately adapts to the modified request."
        ),
        "barge_in_correction": (
            "Generate 4 turns (mid-sentence correction): Turn 1 user asks a question; Turn 2 assistant gives a detailed reply (24-42 words) "
            "and MUST split into spoken_prefix (first 40%-65%, MUST already include concrete parameters/facts so the user has spoken info to correct) "
            "and unspoken_suffix (remaining words, >= 6 words) such that text == spoken_prefix + unspoken_suffix; "
            "Turn 3 user has event_type='barge_in_correction' correcting a detail ONLY from Turn 1 or spoken_prefix (NEVER referencing unspoken_suffix); "
            "Turn 4 assistant immediately adapts and answers."
        ),
        "barge_in_pivot": (
            "Generate 4 turns (follow-up/topic pivot): Turn 1 user asks a question; Turn 2 assistant gives a longer reply (24-42 words) "
            "split into spoken_prefix (first 40%-65%, MUST already present at least one concrete option/fact) and unspoken_suffix (remaining details, >= 6 words, text == spoken_prefix + unspoken_suffix); "
            "Turn 3 user has event_type='barge_in_pivot' interrupting to ask about what was ALREADY spoken in spoken_prefix OR switch to a new topic (NEVER referencing unspoken_suffix); "
            "Turn 4 assistant smoothly answers the new request."
        ),
        "barge_in_stop": (
            "Generate 4 turns: Turn 1 user asks for a briefing/readout; Turn 2 assistant gives a longer reply (22-40 words) "
            "split into spoken_prefix and unspoken_suffix (text == spoken_prefix + unspoken_suffix); "
            "Turn 3 user has event_type='barge_in_stop' telling the assistant to stop; "
            "Turn 4 assistant gives a very brief acknowledgement (2-5 words)."
        ),
        "user_backchannel": user_bc_rule,
        "noise_interference": (
            "Generate 4 natural, fluent spoken turns alternating user and assistant (all with event_type='normal'): "
            "Turn 1 user asks a clear question about the main scenario; Turn 2 assistant gives a helpful, complete, informative reply (22-38 words) "
            "focused solely on answering the user; Turn 3 user asks a brief follow-up; Turn 4 assistant wraps up naturally."
        ),
        "bystander_during_user": (
            "Generate 4 turns simulating bystanders talking while the user speaks (target speaker focus): "
            "Turn 1 user asks a clear question about the main scenario with event_type='bystander_during_user' and the requested count of "
            "`background_speeches` strictly about the specified Bystander Topic & Emotion "
            "(format: [{\"text\":\"<natural bystander line>\",\"trigger_ratio\":0.22,\"speaker_idx\":1}], use speaker_idx 1 & 2 for two bystanders); "
            "Turn 2 assistant (event_type='normal', no background_speeches) answers ONLY the user's question and MUST NOT acknowledge or mention bystanders or background voices at all; "
            "Turns 3-4 continue naturally."
        ),
        "bystander_during_assistant": (
            "Generate 4 turns simulating bystanders talking while the assistant speaks (anti-false-interruption): "
            "Turn 1 user asks a normal question about the main scenario (event_type='normal'); "
            "Turn 2 assistant gives a complete reply (22-38 words) with event_type='bystander_during_assistant' and the requested count of "
            "`background_speeches` strictly about the specified Bystander Topic & Emotion "
            "(format: [{\"text\":\"<natural bystander line>\",\"trigger_ratio\":0.28,\"speaker_idx\":1}], use speaker_idx 1 & 2 for two bystanders), "
            "focusing purely on answering the user without ever mentioning bystanders, interference, or continuing unaffected; Turns 3-4 conclude naturally."
        ),
        "assistant_backchannel": asst_bc_rule,
        "double_start": (
            "Generate 5 turns: Turns 1-2 finish a quick request; Turn 3 assistant (event_type='double_start') starts a proactive follow-up; "
            "Turn 4 user (event_type='double_start') starts speaking almost simultaneously with a new request (assistant will yield); "
            "Turn 5 assistant responds naturally to Turn 4."
        ),
        "multi_turn_mixed": (
            f"Generate EXACTLY {len(get_effective_mixed_slots(plan))} natural turns following this turn-by-turn schedule:\n"
            f"{_format_mixed_slots_en(get_effective_mixed_slots(plan), plan)}"
        ),
    }
    return rules[pattern]


def _build_en_messages(plan: DialoguePlan) -> list[dict[str, str]]:
    system = (
        "You are an expert spoken dialogue scriptwriter for full-duplex speech AI.\n"
        "Return ONLY a valid JSON object of the form {\"turns\": [...]} with no markdown fences or commentary.\n"
        "Every turn object MUST include: turn_id (int), speaker ('user' or 'assistant'), event_type (str), text (non-empty str; use the exact key 'text', never 'content'/'utterance').\n"
        "Write natural, conversational spoken English suitable for TTS (no stage directions, emojis, bullet points; spell out numbers naturally).\n"
        "NEVER break the fourth wall: user and assistant spoken lines must strictly address the main conversation topic. NEVER mention meta-concepts such as 'background noise', 'noise interference', 'environment noise', 'bystanders talking', 'people in the background', 'microphone', 'continuing unaffected', 'ignoring the background', or 'full-duplex' inside spoken text. The assistant must simply answer the user's request naturally.\n"
        "Required fields per turn: turn_id (int), speaker ('user' or 'assistant'), event_type, text.\n"
        "event_type MUST be one of these exact 12 values (NEVER put pattern names like user_hesitation_hold or multi_turn_mixed here):\n"
        "  normal | user_hesitation | barge_in_modify | barge_in_correction | barge_in_pivot | barge_in_stop | "
        "user_backchannel | noise_interference | bystander_during_user | bystander_during_assistant | assistant_backchannel | double_start\n"
        "Optional fields (omit them when unused; do NOT set them to null): spoken_prefix, unspoken_suffix, "
        "hesitation_parts (list of 2 strings), backchannels (list of {speaker, text, trigger_ratio in 0.1..0.88}), "
        "background_speeches (list of {text, trigger_ratio in 0.1..0.8, speaker_idx 1 or 2}), "
        "inject_noise (bool), noise_trigger_ratio (float in 0.2..0.8)."
    )
    bg_block = _bg_block_en(plan) if plan_has_bystander(plan) else ""
    prompt_pattern = "normal_detailed_reply" if plan.pattern == "noise_interference" else plan.pattern
    user = (
        f"LANGUAGE: en\n"
        f"PATTERN: {prompt_pattern}\n"
        f"Main scenario: {plan.scenario}\n"
        f"{plan.context_hint}\n"
        f"User persona: {plan.user_persona}\n"
        f"User emotion & speaking style: {plan.user_emotion_label} ({plan.user_emotion_instruct}; reflect this emotion naturally in phrasing and use concrete, fresh everyday details instead of generic clichés)\n"
        f"Assistant persona: {plan.assistant_persona}\n"
        f"{bg_block}"
        f"Requirements: {_pattern_rule_en(plan)}\n"
        "Output JSON directly:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


TWO_PASS_BARGE_IN_PATTERNS: set[str] = {
    "barge_in_modify",
    "barge_in_correction",
    "barge_in_pivot",
    "barge_in_stop",
    "multi_turn_mixed",
}


def build_barge_in_pass1_messages(plan: DialoguePlan) -> list[dict[str, str]]:
    """Pass 1 of two-pass blind barge-in generation: generate turns UP TO the interrupted assistant turn."""
    if plan.language == "en":
        return _build_pass1_en(plan)
    return _build_pass1_zh(plan)


def build_barge_in_pass2_messages(
    plan: DialoguePlan,
    prior_turns: list[dict[str, str]],
    truncated_asst_prefix: str,
) -> list[dict[str, str]]:
    """Pass 2 of two-pass blind barge-in generation: physically hide `unspoken_suffix` and write the barge-in + reply."""
    if plan.language == "en":
        return _build_pass2_en(plan, prior_turns, truncated_asst_prefix)
    return _build_pass2_zh(plan, prior_turns, truncated_asst_prefix)


def _build_pass1_zh(plan: DialoguePlan) -> list[dict[str, str]]:
    system = (
        "你是一位专业的多模态全双工语音对话数据编剧。\n"
        "请严格输出合法的 JSON 对象，格式为 {\"turns\": [...]}，不要输出任何额外解释或 Markdown 标记。\n"
        "每个 turn 对象必须包含字段：turn_id (int), speaker ('user' 或 'assistant'), event_type (str), text (str，必填且不能为空)。\n"
        "所有台词必须高度口语化、自然真实，适合直接送给 TTS 朗读（不要出现括号动作描写、表情符号、列表编号，数字尽量写成口语汉字）。\n"
        "严禁打破第四面墙：绝不能在台词里提及“噪声”“打断”“截断”“全双工”等元信息。\n"
        "本阶段只生成「被打断之前」的前半段对话，最后一轮必须是 assistant，且必须精确拆分为 spoken_prefix 和 unspoken_suffix，满足 text == spoken_prefix + unspoken_suffix。"
    )
    bg_block = ""
    if plan.pattern == "barge_in_modify":
        req = (
            "只生成 2 轮对话（第 1 轮 user，第 2 轮 assistant）：\n"
            "- 第 1 轮 user（event_type='normal'）：围绕主场景提出明确初始需求；\n"
            "- 第 2 轮 assistant（event_type='normal'，总长 35~60 字）：准备给出完整回答，但必须拆为：\n"
            "  * spoken_prefix：仅占前 15%~35%（8~18 字），即自然的过渡/确认开头（如“好的，我帮您查一下北京到上海的高铁票”或“明白，我这就帮您看看明天去杭州的航班”），尚未报出具体结果；\n"
            "  * unspoken_suffix：原本准备报出的具体结果与后半句（不少于 15 字）；\n"
            "  * text 必须严格等于 spoken_prefix + unspoken_suffix。"
        )
    elif plan.pattern == "barge_in_correction":
        req = (
            "只生成 2 轮对话（第 1 轮 user，第 2 轮 assistant）：\n"
            "- 第 1 轮 user（event_type='normal'）：围绕主场景提问或下达任务；\n"
            "- 第 2 轮 assistant（event_type='normal'，总长 38~65 字）：给出详细回答，必须拆为：\n"
            "  * spoken_prefix：占 40%~65%（不少于 15 字），必须已经报出具体参数/事实（如具体城市、时间、日期、价格、方案等），方便用户据此纠错；不能只停留在“好的我帮您查一下”；\n"
            "  * unspoken_suffix：剩余未说完的补充说明（不少于 10 字）；\n"
            "  * text 必须严格等于 spoken_prefix + unspoken_suffix。"
        )
    elif plan.pattern == "barge_in_pivot":
        req = (
            "只生成 2 轮对话（第 1 轮 user，第 2 轮 assistant）：\n"
            "- 第 1 轮 user（event_type='normal'）：围绕主场景提问；\n"
            "- 第 2 轮 assistant（event_type='normal'，总长 40~65 字）：开始长段介绍，必须拆为：\n"
            "  * spoken_prefix：占 40%~65%（不少于 15 字），必须已经完整给出至少一个具体方案、选项或事实；\n"
            "  * unspoken_suffix：原本准备继续说的第二个方案或补充细节（不少于 10 字）；\n"
            "  * text 必须严格等于 spoken_prefix + unspoken_suffix。"
        )
    elif plan.pattern == "barge_in_stop":
        req = (
            "只生成 2 轮对话（第 1 轮 user，第 2 轮 assistant）：\n"
            "- 第 1 轮 user（event_type='normal'）：请求播报或详细介绍较长内容；\n"
            "- 第 2 轮 assistant（event_type='normal'，总长 40~65 字）：长段播报，拆为 spoken_prefix（占 35%~60%）和 unspoken_suffix（不少于 12 字），且 text == spoken_prefix + unspoken_suffix。"
        )
    else:  # multi_turn_mixed
        slots = get_effective_mixed_slots(plan)
        cut_idx = next((idx for idx, s in enumerate(slots) if s.is_interrupted_assistant), len(slots) - 1)
        p1_slots = slots[: cut_idx + 1]
        if any(s.event_type in ("bystander_during_user", "bystander_during_assistant") for s in p1_slots):
            bg_block = _bg_block_zh(plan)
        req = f"只生成前 {len(p1_slots)} 轮对话：\n{_format_mixed_slots_zh(p1_slots, plan)}"

    user = (
        f"LANGUAGE: zh\n"
        f"STAGE: barge_in_pass1\n"
        f"PATTERN: {plan.pattern}\n"
        f"主场景：{plan.scenario}\n"
        f"{plan.context_hint}\n"
        f"用户人设：{plan.user_persona}\n"
        f"用户当前情绪与语气：{plan.user_emotion_label}（{plan.user_emotion_instruct}，避免套话，尽量构造具体生活细节）\n"
        f"助手人设：{plan.assistant_persona}\n"
        f"{bg_block}"
        f"本阶段要求：\n{req}\n"
        "请直接输出 JSON："
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_pass2_zh(
    plan: DialoguePlan,
    prior_turns: list[dict[str, str]],
    truncated_asst_prefix: str,
) -> list[dict[str, str]]:
    p2_slots: list[MixedTurnSlot] = []
    bg_block = ""
    if plan.pattern == "multi_turn_mixed":
        slots = get_effective_mixed_slots(plan)
        cut_idx = next((idx for idx, s in enumerate(slots) if s.is_interrupted_assistant), 3)
        barge_ev = slots[cut_idx].barge_in_type or "barge_in_pivot"
        p2_slots = slots[cut_idx + 1 :]
        if any(s.event_type in ("bystander_during_user", "bystander_during_assistant") for s in p2_slots):
            bg_block = _bg_block_zh(plan)
    else:
        barge_ev = plan.pattern
    start_tid = len(prior_turns) + 2

    system = (
        "你是一位专业的多模态全双工语音对话数据编剧。\n"
        "请严格输出合法的 JSON 对象，格式为 {\"turns\": [...]}，不要输出任何额外解释或 Markdown 标记。\n"
        "每个 turn 对象必须包含字段：turn_id (int), speaker ('user' 或 'assistant'), event_type (str), text (str，必填且不能为空；切勿用 content/utterance 代替 text)。\n"
        "所有台词必须高度口语化、自然真实，适合直接送给 TTS 朗读（不要出现括号动作描写、表情符号、列表编号，数字尽量写成口语汉字）。\n"
        "严禁打破第四面墙：绝不能在台词里提及“噪声”“背景人声”“旁人”“打断”“截断”“全双工”等元信息。\n"
        "【最高铁律 — 严格因果一致性】：\n"
        "1. 下方【已发生的真实对话】中，助手最后一轮说到“——”处就被用户直接打断停嘴了，后面原本想说的话**从未说出口，用户绝对听不到**；\n"
        "2. 用户的打断句绝对不能凭空捏造或引用未说出口的具体车次、价格、选项数量（例如没报过车次就不能问“这两趟怎么样”）；\n"
        "3. 助手在被用户打断后的回复，也必须只以「自己实际说出口的话 + 用户刚说的话」为前提，绝不能假设自己刚才已经把没说完的内容告诉了用户。"
    )
    history_lines: list[str] = []
    for idx, pt in enumerate(prior_turns, start=1):
        role_lbl = "用户" if pt["speaker"] == "user" else "助手"
        history_lines.append(f"第 {idx} 轮 [{role_lbl}]：{pt['text']}")
    history_lines.append(
        f"第 {len(prior_turns) + 1} 轮 [助手，说到此处即被用户打断停嘴]：{truncated_asst_prefix}——"
    )
    history_block = "\n".join(history_lines)

    if plan.pattern == "multi_turn_mixed" and p2_slots:
        req = (
            f"请续写接下来严格 {len(p2_slots)} 轮对话（turn_id 从 {p2_slots[0].turn_id} 到 {p2_slots[-1].turn_id}）：\n"
            f"{_format_mixed_slots_zh(p2_slots, plan)}"
        )
        out_hint = f"请直接输出仅包含这 {len(p2_slots)} 轮的 JSON："
    elif barge_ev == "barge_in_modify":
        req = (
            f"请续写接下来 2 轮对话（turn_id 分别为 {start_tid} 和 {start_tid + 1}）：\n"
            f"- 第 {start_tid} 轮 user（event_type='barge_in_modify'）：趁助手刚说完过渡确认句、还没报出结果前，极早插话修改或补充自己的原始需求（例如改目的地、改时间、加预算/座位要求、换方案等；绝对不要问尚未报出的具体结果）；\n"
            f"- 第 {start_tid + 1} 轮 assistant（event_type='normal'）：立刻顺着用户修改后的新需求自然完整回复。"
        )
        out_hint = "请直接输出仅包含这两轮的 JSON："
    elif barge_ev == "barge_in_correction":
        req = (
            f"请续写接下来 2 轮对话（turn_id 分别为 {start_tid} 和 {start_tid + 1}）：\n"
            f"- 第 {start_tid} 轮 user（event_type='barge_in_correction'）：严格只针对上方已说出的内容纠正错误细节或改口（绝不能提及未说出的任何信息）；\n"
            f"- 第 {start_tid + 1} 轮 assistant（event_type='normal'）：立刻承接纠正后的新信息自然回复。"
        )
        out_hint = "请直接输出仅包含这两轮的 JSON："
    elif barge_ev == "barge_in_stop":
        req = (
            f"请续写接下来 2 轮对话（turn_id 分别为 {start_tid} 和 {start_tid + 1}）：\n"
            f"- 第 {start_tid} 轮 user（event_type='barge_in_stop'）：直接叫停助手（如“停一下不用念了”“好了我知道了”）；\n"
            f"- 第 {start_tid + 1} 轮 assistant（event_type='normal'）：极简确认停止（5~10 字）。"
        )
        out_hint = "请直接输出仅包含这两轮的 JSON："
    else:  # barge_in_pivot
        req = (
            f"请续写接下来 2 轮对话（turn_id 分别为 {start_tid} 和 {start_tid + 1}）：\n"
            f"- 第 {start_tid} 轮 user（event_type='barge_in_pivot'）：严格只针对上方助手「已经说出口」的内容追问具体细节，或直接提出新要求/切换话题（绝不能引用尚未说出口的选项或数字）；\n"
            f"- 第 {start_tid + 1} 轮 assistant（event_type='normal'）：只基于实际说过的内容和用户的新问题直接作答。"
        )
        out_hint = "请直接输出仅包含这两轮的 JSON："

    user = (
        f"LANGUAGE: zh\n"
        f"STAGE: barge_in_pass2\n"
        f"PATTERN: {plan.pattern}\n"
        f"TARGET_BARGE_EVENT: {barge_ev}\n"
        f"主场景：{plan.scenario}\n"
        f"用户人设：{plan.user_persona}；用户情绪：{plan.user_emotion_label}（{plan.user_emotion_instruct}）\n"
        f"助手人设：{plan.assistant_persona}\n"
        f"{bg_block}"
        f"【已发生的真实对话（不含任何未说出口的内容）】：\n{history_block}\n\n"
        f"续写要求：\n{req}\n"
        f"{out_hint}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_pass1_en(plan: DialoguePlan) -> list[dict[str, str]]:
    system = (
        "You are an expert spoken dialogue scriptwriter for full-duplex speech AI.\n"
        "Return ONLY a valid JSON object of the form {\"turns\": [...]} with no markdown fences or commentary.\n"
        "Every turn object MUST include: turn_id (int), speaker ('user' or 'assistant'), event_type (str), text (non-empty str; use the exact key 'text', never 'content'/'utterance').\n"
        "Write natural, conversational spoken English suitable for TTS (no stage directions, emojis, bullet points; spell out numbers naturally).\n"
        "NEVER break the fourth wall or mention meta-concepts like 'noise', 'bystanders', 'interruption', or 'full-duplex'.\n"
        "In this first stage, generate ONLY the turns UP TO the assistant turn that will be interrupted. "
        "The final turn MUST be speaker='assistant' and MUST provide spoken_prefix and unspoken_suffix such that text == spoken_prefix + unspoken_suffix."
    )
    bg_block = ""
    if plan.pattern == "barge_in_modify":
        req = (
            "Generate ONLY 2 turns (Turn 1 user, Turn 2 assistant):\n"
            "- Turn 1 user (event_type='normal'): states a clear initial request for the main scenario;\n"
            "- Turn 2 assistant (event_type='normal', 24-42 words total): starts responding, MUST split into:\n"
            "  * spoken_prefix: first 15%-35% ONLY (6-13 words), a brief transitional/confirmation opening (e.g. 'Sure, let me check morning flights to Chicago') BEFORE giving actual results;\n"
            "  * unspoken_suffix: the planned detailed results that get cut off (>= 10 words);\n"
            "  * text MUST equal spoken_prefix + unspoken_suffix."
        )
    elif plan.pattern == "barge_in_correction":
        req = (
            "Generate ONLY 2 turns (Turn 1 user, Turn 2 assistant):\n"
            "- Turn 1 user (event_type='normal'): asks a question or gives a task;\n"
            "- Turn 2 assistant (event_type='normal', 26-44 words total): detailed answer split into:\n"
            "  * spoken_prefix: 40%-65% (>= 10 words), MUST already state concrete parameters/facts (city, date, time, price, rule) that the user can correct;\n"
            "  * unspoken_suffix: remaining details (>= 6 words);\n"
            "  * text MUST equal spoken_prefix + unspoken_suffix."
        )
    elif plan.pattern == "barge_in_pivot":
        req = (
            "Generate ONLY 2 turns (Turn 1 user, Turn 2 assistant):\n"
            "- Turn 1 user (event_type='normal'): asks a question;\n"
            "- Turn 2 assistant (event_type='normal', 26-44 words total): longer answer split into:\n"
            "  * spoken_prefix: 40%-65% (>= 10 words), MUST already present at least one concrete option or fact;\n"
            "  * unspoken_suffix: second option or extra details (>= 6 words);\n"
            "  * text MUST equal spoken_prefix + unspoken_suffix."
        )
    elif plan.pattern == "barge_in_stop":
        req = (
            "Generate ONLY 2 turns (Turn 1 user, Turn 2 assistant):\n"
            "- Turn 1 user (event_type='normal'): asks for a longer readout/briefing;\n"
            "- Turn 2 assistant (event_type='normal', 26-44 words total): split into spoken_prefix (35%-60%) and unspoken_suffix (>= 8 words), text == spoken_prefix + unspoken_suffix."
        )
    else:  # multi_turn_mixed
        slots = get_effective_mixed_slots(plan)
        cut_idx = next((idx for idx, s in enumerate(slots) if s.is_interrupted_assistant), len(slots) - 1)
        p1_slots = slots[: cut_idx + 1]
        if any(s.event_type in ("bystander_during_user", "bystander_during_assistant") for s in p1_slots):
            bg_block = _bg_block_en(plan)
        req = f"Generate ONLY the first {len(p1_slots)} turns:\n{_format_mixed_slots_en(p1_slots, plan)}"

    user = (
        f"LANGUAGE: en\n"
        f"STAGE: barge_in_pass1\n"
        f"PATTERN: {plan.pattern}\n"
        f"Main scenario: {plan.scenario}\n"
        f"{plan.context_hint}\n"
        f"User persona: {plan.user_persona}\n"
        f"User emotion & style: {plan.user_emotion_label} ({plan.user_emotion_instruct})\n"
        f"Assistant persona: {plan.assistant_persona}\n"
        f"{bg_block}"
        f"Stage 1 requirements:\n{req}\n"
        "Output JSON directly:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_pass2_en(
    plan: DialoguePlan,
    prior_turns: list[dict[str, str]],
    truncated_asst_prefix: str,
) -> list[dict[str, str]]:
    p2_slots: list[MixedTurnSlot] = []
    bg_block = ""
    if plan.pattern == "multi_turn_mixed":
        slots = get_effective_mixed_slots(plan)
        cut_idx = next((idx for idx, s in enumerate(slots) if s.is_interrupted_assistant), 3)
        barge_ev = slots[cut_idx].barge_in_type or "barge_in_pivot"
        p2_slots = slots[cut_idx + 1 :]
        if any(s.event_type in ("bystander_during_user", "bystander_during_assistant") for s in p2_slots):
            bg_block = _bg_block_en(plan)
    else:
        barge_ev = plan.pattern
    start_tid = len(prior_turns) + 2

    system = (
        "You are an expert spoken dialogue scriptwriter for full-duplex speech AI.\n"
        "Return ONLY a valid JSON object of the form {\"turns\": [...]} with no markdown fences or commentary.\n"
        "Every turn object MUST include: turn_id (int), speaker ('user' or 'assistant'), event_type (str), text (non-empty str; use the exact key 'text', never 'content'/'utterance').\n"
        "Write natural, conversational spoken English suitable for TTS (no stage directions, emojis, bullet points).\n"
        "NEVER break the fourth wall or mention meta-concepts like 'noise', 'bystanders', 'interruption', or 'full-duplex'.\n"
        "STRICT CAUSAL CONSISTENCY RULE:\n"
        "1. In the real conversation below, the assistant was cut off right at '--'. Whatever the assistant planned to say afterward was NEVER spoken and the user CANNOT know it.\n"
        "2. The user's interrupting turn MUST NOT invent or reference unspoken options, counts, prices, or entities that were never said out loud.\n"
        "3. The assistant's follow-up turn MUST only rely on what was actually spoken out loud and what the user just said—never assume unspoken details were already communicated."
    )
    history_lines: list[str] = []
    for idx, pt in enumerate(prior_turns, start=1):
        role_lbl = "User" if pt["speaker"] == "user" else "Assistant"
        history_lines.append(f"Turn {idx} [{role_lbl}]: {pt['text']}")
    history_lines.append(
        f"Turn {len(prior_turns) + 1} [Assistant, interrupted right here]: {truncated_asst_prefix}--"
    )
    history_block = "\n".join(history_lines)

    if plan.pattern == "multi_turn_mixed" and p2_slots:
        req = (
            f"Write ONLY the next {len(p2_slots)} turns (turn_id {p2_slots[0].turn_id} through {p2_slots[-1].turn_id}):\n"
            f"{_format_mixed_slots_en(p2_slots, plan)}"
        )
        out_hint = f"Output JSON containing ONLY these {len(p2_slots)} turns:"
    elif barge_ev == "barge_in_modify":
        req = (
            f"Write ONLY the next 2 turns (turn_id {start_tid} and {start_tid + 1}):\n"
            f"- Turn {start_tid} user (event_type='barge_in_modify'): interrupts early right after the assistant's brief opening to change or add constraints to their own Turn 1 request (e.g. different city/time/seat/budget—NEVER referring to unstated results);\n"
            f"- Turn {start_tid + 1} assistant (event_type='normal'): immediately adapts and answers the modified request cleanly."
        )
        out_hint = "Output JSON containing ONLY these 2 turns:"
    elif barge_ev == "barge_in_correction":
        req = (
            f"Write ONLY the next 2 turns (turn_id {start_tid} and {start_tid + 1}):\n"
            f"- Turn {start_tid} user (event_type='barge_in_correction'): corrects a specific detail ONLY from Turn 1 or the assistant's spoken prefix above;\n"
            f"- Turn {start_tid + 1} assistant (event_type='normal'): smoothly updates and answers based only on what was actually spoken."
        )
        out_hint = "Output JSON containing ONLY these 2 turns:"
    elif barge_ev == "barge_in_stop":
        req = (
            f"Write ONLY the next 2 turns (turn_id {start_tid} and {start_tid + 1}):\n"
            f"- Turn {start_tid} user (event_type='barge_in_stop'): tells the assistant to stop;\n"
            f"- Turn {start_tid + 1} assistant (event_type='normal'): ultra-brief stop confirmation (2-5 words)."
        )
        out_hint = "Output JSON containing ONLY these 2 turns:"
    else:  # barge_in_pivot
        req = (
            f"Write ONLY the next 2 turns (turn_id {start_tid} and {start_tid + 1}):\n"
            f"- Turn {start_tid} user (event_type='barge_in_pivot'): asks a follow-up strictly about what the assistant ALREADY spoke above, OR pivots to a new constraint/topic;\n"
            f"- Turn {start_tid + 1} assistant (event_type='normal'): answers directly based only on spoken context."
        )
        out_hint = "Output JSON containing ONLY these 2 turns:"

    user = (
        f"LANGUAGE: en\n"
        f"STAGE: barge_in_pass2\n"
        f"PATTERN: {plan.pattern}\n"
        f"TARGET_BARGE_EVENT: {barge_ev}\n"
        f"Main scenario: {plan.scenario}\n"
        f"User persona: {plan.user_persona}; User emotion: {plan.user_emotion_label} ({plan.user_emotion_instruct})\n"
        f"Assistant persona: {plan.assistant_persona}\n"
        f"{bg_block}"
        f"ACTUAL SPOKEN CONVERSATION SO FAR (zero unspoken text):\n{history_block}\n\n"
        f"Continuation requirements:\n{req}\n"
        f"{out_hint}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
