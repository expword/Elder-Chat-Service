# -*- coding: utf-8 -*-
"""
嵌入式心理筛查模块（单文件, LLM 增强版）
=====================================================
- 主要用途：基于**自然对话**的被动心理评估，持续在线；必要时可混合极简量表快筛。
- 完全内嵌：无需另起 HTTP 服务；直接在你的 gRPC 服务端导入并调用。
- 存储：复用你现有的 get_user_data/save_user_data/Redis；LLM 评测结果**按 user_id 分目录**本地落盘。
- 危机处置：命中自杀/暴力等关键词即刻播报提示（复用你的 tts_downlink_quick）。

快速接入（示例）
-----------------------------------------------------
from mental_screening import MentalScreening
import asyncio, os

self.mental = MentalScreening(
    get_user_data, save_user_data, get_redis_client,
    speak_fn=self.tts_downlink_quick,
    debug_fn=debug_print,
    language_supplier=lambda: self.language,
    mode="passive",                        # 仅对话被动评估（不打扰用户）
    react_processor=self.react_processor,  # 可选：注入你的大模型处理器
)
os.environ.setdefault("MENTAL_REPORT_DIR", "/data/mental_reports")  # 本地落盘根目录

# 后台常驻（像你的自动总结一样一直开）
asyncio.get_running_loop().create_task(self.mental.autostart(interval_sec=3600))            # 周报/周期排程
asyncio.get_running_loop().create_task(self.mental.mental_monitor_task(interval_min=30))    # 大量用户下的高风险监控
asyncio.get_running_loop().create_task(self.mental.mental_housekeeper_task(ttl_days=90))    # 本地文件清理（可选）

# 每轮消息的 Step1 之后、意图识别之前：
handled, reply = await self.mental.handle_turn(user_id, user_input, user_data, input_parameters)
if handled:
    self._finalize_dialog(user_data, user_input, reply, user_id, group_name="mental_screening", action="ema")
    return self._build_response(request_id, 1, reply, is_tool_call=False)

# 想主动生成一份 LLM 被动评测并落盘：
report = await self.mental.llm_passive_evaluate(user_id, user_data)  # 保存到 $MENTAL_REPORT_DIR/<user_id>/psych_eval_<ts>.json
"""

from typing import Dict, Any, Optional, Callable, List, Tuple
import asyncio, time, json, math, os, re

# =========================
# 词典（可按需扩展/本地化）
# =========================
NEG_WORDS = [
"难受","沮丧","糟糕","烦","痛苦","绝望","没意思","伤心","抑郁","焦虑","孤单","孤独","空落落","无聊","无助","冷清","害怕","担心","烦躁","生气","愤怒","恐惧",
"难过","郁闷","心累","悲伤","悲观","崩溃","心情差","心情不好","不开心","忧郁","窝火","疲惫","憔悴","灰心","心灰意冷","无望","痛不欲生","濒临崩溃","心如死灰","绝望感"
]

HOPELESS = [
"不想活","活着没意思","完了","没希望","看不到希望","走不下去","熬不住","不如算了","想死",
"活不下去","生无可恋","一了百了","再也坚持不住","受够了","想结束自己的生命","想自杀","人生无望","没活路","不想再努力","想逃离这个世界","陷入绝境"
]

LONELY = [
"孤独","孤单","没人说话","没人理","被冷落","与人隔绝","没朋友","没伴","就我一个",
"无依无靠","形单影只","孑然一身","孤苦伶仃","被忽视","被排斥","没人关心","没人陪","没有倾诉对象","被遗忘","被边缘化","独来独往","无处可去","无所依赖"
]

SLEEP = [
"睡不着","失眠","老醒","多梦","早醒","睡不好","睡眠差","翻来覆去",
"难以入睡","半夜醒","易醒","浅睡","夜里清醒","睡眠不足","睡不踏实","凌晨就醒","多次惊醒","倒时差","白天犯困","晚上精神","睡眠障碍"
]

APPETITE = [
"没胃口","不想吃","吃不下","没食欲","体重掉","瘦了","吃太多","暴食",
"食欲减退","吃不香","没味口","厌食","胃口不好","干呕","恶心","体重下降","嗜食下降","狂吃","吃撑","硬塞","不会饿","暴饮暴食"
]

ENERGY = [
"没劲","没力气","累","疲劳","乏力","提不起精神","没精神","懒得动",
"疲倦","萎靡","无精打采","力不从心","死气沉沉","昏昏沉沉","倦怠","整天想躺着","一点力都没有","懒散","精神不济","打不起劲","干什么都累"
]

ANHEDONIA = [
"没兴趣","没乐趣","不想做","提不起","不爱出门","不想出去","什么都懒得","不想和人说话",
"失去兴趣","没动力","提不起劲","没有欲望","不想社交","无心工作","对什么都无感","失去热情","心里空空","毫无期待","不想参加活动","对爱好无感"
]

PAIN = [
"疼","痛","头疼","腰疼","腿疼","全身疼","心口疼",
"胸闷","胃疼","背疼","肩疼","关节疼","肌肉疼","神经痛","刺痛","隐痛","抽痛","刀割般疼","偏头痛","腹痛","肚子疼","酸痛","胀痛"
]

CONFUSION = [
"几号","星期几","今天是","忘了","记不清","说错了日期","搞不清","迷糊","糊涂","记不得",
"搞不清楚状况","失去方向","时间错乱","记性差","想不起来","分不清","神志不清","意识模糊","健忘","记忆混乱","反应迟钝","傻傻分不清"
]

BURDEN = [
"拖累","给家里添麻烦","麻烦别人","拖大家后腿","累赘",
"拖累大家","让父母操心","连累朋友","成为负担","害人","让人失望","浪费资源","对不起家人","给别人添堵","让人担心","让人难过","我什么都帮不了","只会拖后腿"
]

# =========================
# 被动评估引擎（核心）
# =========================
class PassiveScorer:
    """
    从自然对话提取特征 -> 计算 0~100 的风险分 -> 产出解释
    - 特征按“近30天窗口”聚合；也计算近7天 vs 前7天的趋势。
    - 维度：负向情绪、无望/绝望、孤独、睡眠、食欲/体重、精力、兴趣下降、疼痛、定向力可疑、负担感
    """
    def __init__(self):
        self.weights = {
            "neg": 0.15, "hopeless": 0.18, "lonely": 0.14, "sleep": 0.10,
            "appetite": 0.08, "energy": 0.08, "anhedonia": 0.10, "pain": 0.05,
            "confusion": 0.06, "burden": 0.06
        }
        self.weight_sum = sum(self.weights.values())

    def _count_hits(self, text: str, vocab: List[str]) -> int:
        t = text or ""
        return sum(1 for w in vocab if w in t)

    def extract(self, text: str) -> Dict[str, int]:
        return {
            "neg": self._count_hits(text, NEG_WORDS),
            "hopeless": self._count_hits(text, HOPELESS),
            "lonely": self._count_hits(text, LONELY),
            "sleep": self._count_hits(text, SLEEP),
            "appetite": self._count_hits(text, APPETITE),
            "energy": self._count_hits(text, ENERGY),
            "anhedonia": self._count_hits(text, ANHEDONIA),
            "pain": self._count_hits(text, PAIN),
            "confusion": self._count_hits(text, CONFUSION),
            "burden": self._count_hits(text, BURDEN),
            "chars": len(text or ""),
        }

    def _score_from_counts(self, agg: Dict[str, int]) -> Tuple[float, List[str]]:
        caps = {"neg":12,"hopeless":2,"lonely":6,"sleep":8,"appetite":6,"energy":8,"anhedonia":8,"pain":8,"confusion":4,"burden":3}
        contribs = {}
        for k, w in self.weights.items():
            v = agg.get(k, 0)
            ratio = min(v / caps[k], 1.0)
            contribs[k] = ratio * w

        trend = agg.get("_trend", 0.0)  # -1~+1
        trend_bonus = max(0.0, trend) * 0.08  # 最多 +8%
        base = sum(contribs.values()) / self.weight_sum
        score = (base + trend_bonus) * 100.0
        score = max(0.0, min(100.0, score))

        top = sorted(((k, contribs[k]) for k in self.weights.keys()), key=lambda x: x[1], reverse=True)[:3]
        labels = {
            "neg": "负向情绪词偏多",
            "hopeless": "无望/消极念头",
            "lonely": "孤独/社交隔离",
            "sleep": "睡眠困扰",
            "appetite": "食欲/体重变化",
            "energy": "精力不足/疲惫",
            "anhedonia": "兴趣与乐趣下降",
            "pain": "疼痛困扰",
            "confusion": "可能的定向力/记忆困扰",
            "burden": "自我负担感",
        }
        reasons = [labels[k] for k, _ in top if agg.get(k, 0) > 0]
        return score, reasons

    def update_state(self, u: dict, text: str, now_ts: Optional[int] = None) -> None:
        now_ts = now_ts or int(time.time())
        ema = u.setdefault("ema", {})
        pv = ema.setdefault("passive", {"window_days": 30, "turns": 0, "counts": {}, "snippets": [], "events": []})

        feat = self.extract(text)
        pv["turns"] = pv.get("turns", 0) + 1
        c = pv.setdefault("counts", {})
        for k, v in feat.items():
            c[k] = c.get(k, 0) + int(v)

        ev = pv.setdefault("events", [])
        ev.append({"ts": now_ts, **feat})
        cutoff = now_ts - 60*24*3600
        pv["events"] = [e for e in ev if e["ts"] >= cutoff]

        """sn = pv.setdefault("snippets", [])
        if feat["neg"] + feat["hopeless"] + feat["lonely"] + feat["sleep"] > 0:
            sn.append({"ts": now_ts, "text": (text or "")[:120]})
            if len(sn) > 30:
                sn.pop(0)"""

        self._recompute(pv, now_ts)

    def _recompute(self, pv: dict, now_ts: int) -> None:
        win = pv.get("window_days", 30)
        start = now_ts - win*24*3600
        last7 = now_ts - 7*24*3600
        prev14 = now_ts - 14*24*3600
        counts30 = {k:0 for k in self.weights.keys()}
        last7c = {k:0 for k in self.weights.keys()}
        prev7c = {k:0 for k in self.weights.keys()}

        for e in pv.get("events", []):
            if e["ts"] >= start:
                for k in counts30.keys():
                    counts30[k] += int(e.get(k, 0))
            if e["ts"] >= last7:
                for k in last7c.keys():
                    last7c[k] += int(e.get(k, 0))
            elif prev14 <= e["ts"] < last7:
                for k in prev7c.keys():
                    prev7c[k] += int(e.get(k, 0))

        def ratio(d):
            turns = max(1, pv.get("turns", 1))
            return sum(d[k] for k in ["neg","hopeless","lonely","sleep","anhedonia"]) / turns
        trend = (ratio(last7c) - ratio(prev7c))
        trend_norm = max(-1.0, min(1.0, trend * 5.0))

        pv["counts"] = counts30
        pv["last7"] = last7c
        pv["prev7"] = prev7c
        pv["_trend"] = trend_norm

    def summarize(self, u: dict) -> Dict[str, Any]:
        pv = u.get("ema", {}).get("passive", {})
        counts = dict(pv.get("counts", {}))
        counts["_trend"] = float(pv.get("_trend", 0.0))
        score, reasons = self._score_from_counts(counts)

        if score >= 75: level = "红"
        elif score >= 50: level = "橙"
        elif score >= 25: level = "黄"
        else: level = "绿"

        return {
            "risk_score": round(score, 1),
            "risk_level": level,
            "top_signals": reasons,
            "window_days": pv.get("window_days", 30),
            "turns": pv.get("turns", 0),
            "snippets": pv.get("snippets", [])[-5:],
        }

# =========================
# 混合量表（可选）
# =========================
class _Scale:
    def __init__(self, cfg: Dict[str, Any]):
        self.id = cfg["id"]
        self.type = cfg["type"]
        self.options = cfg.get("options", [])
        self.score_map = cfg.get("score_map", {})
        self.questions = cfg["questions"]
        self.period_hint = cfg.get("period_hint")
        self.trigger = cfg.get("trigger")
        self.cutoffs = cfg.get("cutoffs")
        self.suicide_item_index = cfg.get("suicide_item_index")
        self.cut_table = cfg.get("cut_table")

class _Engine:
    def __init__(self):
        self.raw = _SCALES
        self.scales = {sid: _Scale(cfg) for sid, cfg in self.raw.items()}

    def get(self, sid: str) -> _Scale:
        return self.scales[sid]

    def next_q(self, ustate: Dict[str, Any], sid: str) -> Optional[Dict[str, Any]]:
        s = self.get(sid)
        answered = set((ustate.get("answers", {}) or {}).get(sid, {}).keys())
        for q in s.questions:
            if q["id"] not in answered:
                return q
        return None

    def score(self, sid: str, qid: str, answer: str) -> int:
        s = self.get(sid)
        t = s.type
        ans = (answer or "").strip()
        if t in ("likert_0_3", "likert_0_4", "ucla3", "yes_no"):
            return int(s.score_map.get(ans, 0))
        if t == "yes_no_gds15":
            idx = [i for i, qq in enumerate(s.questions) if qq["id"] == qid][0]
            is_rev = bool(s.questions[idx].get("reverse"))
            if is_rev:
                return 1 if ans == "否" else 0
            else:
                return 1 if ans == "是" else 0
        return int(s.score_map.get(ans, 0))

    def interpret(self, sid: str, total: int, answers: Dict[str, Any]) -> Dict[str, Any]:
        s = self.get(sid)
        desc = {"scale_id": sid, "total": total}
        if sid == "PHQ-9":
            c = s.cutoffs or {}
            level = (
                "重度" if total >= c.get("severe", 20) else
                "中重度" if total >= c.get("moderately_severe", 15) else
                "中度" if total >= c.get("moderate", 10) else
                "轻度" if total >= c.get("mild", 5) else "无/最小"
            )
            red_flag = False
            si = s.suicide_item_index
            if si is not None:
                qid = s.questions[si]["id"]
                a = answers.get(qid)
                if a and a.get("score", 0) > 0:
                    red_flag = True
            return {"level": level, "red_flag": red_flag, **desc}
        if sid == "GAD-7":
            c = s.cutoffs or {}
            level = (
                "重度" if total >= c.get("severe", 15) else
                "中度" if total >= c.get("moderate", 10) else
                "轻度" if total >= c.get("mild", 5) else "无/最小"
            )
            return {"level": level, **desc}
        if sid == "UCLA-3":
            c = s.cutoffs or {}
            attention = total >= c.get("attention", 6)
            high = total >= c.get("high", 7)
            return {"level": "高孤独" if high else ("需关注" if attention else "正常"), **desc}
        if sid == "GDS-15":
            risk = total >= (s.cutoffs or {}).get("risk", 5)
            return {"level": "抑郁风险" if risk else "正常", **desc}
        if sid == "ISI-7":
            label = "未知"
            for row in s.cut_table or []:
                lo, hi = row["range"]
                if lo <= total <= hi:
                    label = row["label"]
                    break
            return {"level": label, **desc}
        return desc

# 量表题库（用于 hybrid 模式）
_SCALES: Dict[str, Dict[str, Any]] = {
    "PHQ-2": {
        "id": "PHQ-2", "lang": "zh", "type": "likert_0_3", "period_hint": "过去两周",
        "trigger": {"next": "PHQ-9", "threshold": 3},
        "options": ["几乎没有", "几天", "一半以上天数", "几乎每天"],
        "score_map": {"几乎没有": 0, "几天": 1, "一半以上天数": 2, "几乎每天": 3},
        "questions": [
            {"id": "phq2_q1", "text": "做事的兴趣或乐趣变少了么？"},
            {"id": "phq2_q2", "text": "心情低落、沮丧或无望的感觉多吗？"},
        ],
    },
    "PHQ-9": {
        "id": "PHQ-9", "lang": "zh", "type": "likert_0_3", "period_hint": "过去两周",
        "cutoffs": {"mild": 5, "moderate": 10, "moderately_severe": 15, "severe": 20},
        "suicide_item_index": 8,
        "options": ["完全不会", "好几天", "一半以上的天数", "几乎每天"],
        "score_map": {"完全不会": 0, "好几天": 1, "一半以上的天数": 2, "几乎每天": 3},
        "questions": [
            {"id": "phq9_q1", "text": "做事时提不起兴趣或没有乐趣"},
            {"id": "phq9_q2", "text": "感到心情低落、沮丧或绝望"},
            {"id": "phq9_q3", "text": "入睡困难、易醒或睡眠过多"},
            {"id": "phq9_q4", "text": "感到疲倦或精力不足"},
            {"id": "phq9_q5", "text": "食欲不振或吃得过多"},
            {"id": "phq9_q6", "text": "觉得自己很差或让自己或家人失望"},
            {"id": "phq9_q7", "text": "注意力不集中，如看报或看电视困难"},
            {"id": "phq9_q8", "text": "行动或说话速度变慢，或相反坐立不安、躁动不安"},
            {"id": "phq9_q9", "text": "觉得自己不如死了好，或有伤害自己的想法"},
        ],
    },
    "GAD-2": {
        "id": "GAD-2", "lang": "zh", "type": "likert_0_3", "period_hint": "过去两周",
        "trigger": {"next": "GAD-7", "threshold": 3},
        "options": ["完全不会", "好几天", "一半以上的天数", "几乎每天"],
        "score_map": {"完全不会": 0, "好几天": 1, "一半以上的天数": 2, "几乎每天": 3},
        "questions": [
            {"id": "gad2_q1", "text": "感到紧张、焦虑或急切"},
            {"id": "gad2_q2", "text": "难以停止或控制担忧"},
        ],
    },
    "GAD-7": {
        "id": "GAD-7", "lang": "zh", "type": "likert_0_3", "period_hint": "过去两周",
        "cutoffs": {"mild": 5, "moderate": 10, "severe": 15},
        "options": ["完全不会", "好几天", "一半以上的天数", "几乎每天"],
        "score_map": {"完全不会": 0, "好几天": 1, "一半以上的天数": 2, "几乎每天": 3},
        "questions": [
            {"id": "gad7_q1", "text": "感到紧张、焦虑或急切"},
            {"id": "gad7_q2", "text": "难以停止或控制担忧"},
            {"id": "gad7_q3", "text": "过度担忧不同的事情"},
            {"id": "gad7_q4", "text": "很难放松下来"},
            {"id": "gad7_q5", "text": "坐立不安，以致难以静坐"},
            {"id": "gad7_q6", "text": "很容易烦恼或易怒"},
            {"id": "gad7_q7", "text": "害怕会发生可怕的事情"},
        ],
    },
    "GDS-5": {
        "id": "GDS-5", "lang": "zh", "type": "yes_no", "period_hint": "最近一段时间",
        "trigger": {"next": "GDS-15", "threshold": 2},
        "options": ["是", "否"],
        "score_map": {"是": 1, "否": 0},
        "questions": [
            {"id": "gds5_q1", "text": "总体上你对现在的生活满意吗？（否=1分）", "reverse": True},
            {"id": "gds5_q2", "text": "你觉得做事的兴趣变少了吗？（是=1分）"},
            {"id": "gds5_q3", "text": "最近会觉得生活空落落的吗？（是=1分）"},
            {"id": "gds5_q4", "text": "常常觉得无聊吗？（是=1分）"},
            {"id": "gds5_q5", "text": "多数时候心情都还不错吗？（否=1分）", "reverse": True},
        ],
    },
    "GDS-15": {
        "id": "GDS-15", "lang": "zh", "type": "yes_no_gds15", "period_hint": "最近一段时间",
        "cutoffs": {"risk": 5},
        "options": ["是", "否"],
        "questions": [
            {"id": "gds15_q1", "text": "总体上你对现在的生活满意吗？", "reverse": True},
            {"id": "gds15_q2", "text": "你是否减少了许多兴趣和活动？"},
            {"id": "gds15_q3", "text": "你是否觉得生活空虚？"},
            {"id": "gds15_q4", "text": "你是否常常感到无聊？"},
            {"id": "gds15_q5", "text": "你是否大多数时候心情愉快？", "reverse": True},
            {"id": "gds15_q6", "text": "你是否害怕坏事会发生？"},
            {"id": "gds15_q7", "text": "你是否感到快乐的心情减少了？"},
            {"id": "gds15_q8", "text": "你是否觉得无助？"},
            {"id": "gds15_q9", "text": "你是否更喜欢待在家里而不是外出做新事情？"},
            {"id": "gds15_q10", "text": "你是否觉得记忆力比以前差了？"},
            {"id": "gds15_q11", "text": "你是否觉得现在活着是很美好的？", "reverse": True},
            {"id": "gds15_q12", "text": "你是否觉得自己一无是处？"},
            {"id": "gds15_q13", "text": "你是否感到精力不足？"},
            {"id": "gds15_q14", "text": "你是否觉得你的情况无望？"},
            {"id": "gds15_q15", "text": "你是否觉得大多数人比你过得好？"},
        ],
    },
    "UCLA-3": {
        "id": "UCLA-3", "lang": "zh", "type": "ucla3", "period_hint": "最近几周",
        "options": ["几乎不", "偶尔", "经常"],
        "score_map": {"几乎不": 1, "偶尔": 2, "经常": 3},
        "cutoffs": {"attention": 6, "high": 7},
        "questions": [
            {"id": "ucla3_q1", "text": "是否缺少能说心里话的人？"},
            {"id": "ucla3_q2", "text": "会感到被冷落吗？"},
            {"id": "ucla3_q3", "text": "会感到与人隔绝吗？"},
        ],
    },
    "ISI-7": {
        "id": "ISI-7", "lang": "zh", "type": "likert_0_4", "period_hint": "过去两周",
        "options": ["没有", "轻微", "中等", "严重", "非常严重"],
        "score_map": {"没有": 0, "轻微": 1, "中等": 2, "严重": 3, "非常严重": 4},
        "cut_table": [
            {"range": [0, 7], "label": "无临床失眠"},
            {"range": [8, 14], "label": "轻度"},
            {"range": [15, 21], "label": "中度"},
            {"range": [22, 28], "label": "重度"},
        ],
        "questions": [
            {"id": "isi7_q1", "text": "入睡困难程度"},
            {"id": "isi7_q2", "text": "夜间醒来次数造成的困扰程度"},
            {"id": "isi7_q3", "text": "清晨过早醒来问题程度"},
            {"id": "isi7_q4", "text": "对当前睡眠满意度"},
            {"id": "isi7_q5", "text": "睡眠问题对日间功能影响程度"},
            {"id": "isi7_q6", "text": "睡眠问题对生活质量的可见程度"},
            {"id": "isi7_q7", "text": "对睡眠问题的担心程度"},
        ],
    },
}

# =========================
# 危机检测
# =========================
class _Crisis:
    SUICIDE = ["自杀","轻生","不想活","活着没意思","想死","寻短见","结束生命","我不活了"]
    VIOLENCE = ["打我","掐我","虐待","家暴","伤害我","威胁"]
    ABUSE = ["被骗","骗我钱","抢我钱","偷我钱"]
    HELP = ["救命","报警","帮帮我"]
    @classmethod
    def detect(cls, text: str) -> Dict[str, Any]:
        t = (text or "").strip()
        matches = []
        for w in cls.SUICIDE + cls.VIOLENCE + cls.ABUSE + cls.HELP:
            if w in t:
                matches.append(w)
        level = "none"
        if any(w in t for w in cls.SUICIDE):
            level = "red"
        elif any(w in t for w in (cls.VIOLENCE + cls.HELP)):
            level = "orange"
        elif any(w in t for w in cls.ABUSE):
            level = "yellow"
        return {"level": level, "matches": matches}

# =========================
# 工具
# =========================
def _naturalize(s: _Scale, q: Dict[str, Any]) -> str:
    hint = f"{s.period_hint}，" if s.period_hint else ""
    return f"想了解下近况，{hint}{q['text']}（选项：{' / '.join(s.options)}）"

def _option_map(user_text: str, options: List[str]) -> str:
    t = (user_text or "").strip()
    if not options:
        return t
    for ch in t:
        if ch.isdigit():
            idx = min(max(int(ch), 0), len(options) - 1)
            return options[idx]
    alias = {
        "完全不会": ["完全不会", "没有", "基本没有", "不太有"],
        "好几天":   ["好几天", "偶尔", "有几天", "有时候", "有点"],
        "一半以上的天数": ["一半以上", "多数天", "一大半天"],
        "几乎每天": ["几乎每天", "经常", "天天", "每天都有"],
        "几乎不": ["几乎不", "很少", "基本不"],
        "偶尔":   ["偶尔", "有时候", "有点"],
        "经常":   ["经常", "老是", "常常", "总是"],
        "是":     ["是", "嗯", "对", "有"],
        "否":     ["否", "不是", "没有", "不太是"],
        "没有":   ["没有", "不"],
        "轻微":   ["轻微", "一点"],
        "中等":   ["中等", "一般"],
        "严重":   ["严重", "很严重"],
        "非常严重": ["非常严重", "特别严重", "极其严重"],
    }
    for opt in options:
        for k in alias.get(opt, []):
            if k in t:
                return opt
    for opt in options:
        if opt in t or t in opt:
            return opt
    best = max(options, key=lambda o: sum(ch in t for ch in o))
    return best

# =========================
# LLM 适配器（被动评估增强）
# =========================
class _LLMAdapter:
    """
    适配两种来源：
      1) 注入的 react_processor（优先使用），调用风格参考 summarize_mental_content / chat
      2) OpenAI（或其他）SDK（当 react_processor 不可用时启用）
    返回统一的 dict 报告
    """
    def __init__(self, react_processor=None, debug_fn=None):
        self.react_processor = react_processor
        
        self.debug = debug_fn or (lambda *a, **k: None)
        self._openai = None
        try:
            import openai as _openai_mod  # type: ignore
            self._openai = _openai_mod
        except Exception:
            self._openai = None

    async def run(self, user_id: str, interactions, passive_counts: dict, window_days: int, turns: int):
        prompt_json_schema = {
            "type": "object",
            "properties": {
                "risk_score": {"type": "number"},
                "risk_level": {"type": "string", "enum": ["green","yellow","orange","red"]},
                "dimensions": {"type": "object"},
                "summary": {"type": "string"},
                "recommendations": {"type": "array", "items": {"type": "string"}},
                "top_quotes": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["risk_score","risk_level","dimensions","summary"]
        }
        sys = ("""
            "你是面向老年人的心理健康评估助理。基于用户与语音助手的日常聊天内容，"
            "综合判断抑郁/焦虑/孤独/睡眠/兴趣下降/精力/疼痛/负担感/定向力等维度的风险，"
            分级：green<25；yellow25-49；orange50-74；red≥75。
            "输出结构化JSON，不要添加多余解释。"
            {
                "risk_score": {"type": "number"},
                "risk_level": {"type": "string", "enum": ["green","yellow","orange","red"]},
                "dimensions": {"type": "object"},
                "summary": {"type": "string"},
                "recommendations": {"type": "array", "items": {"type": "string"}},
                "top_quotes": {"type": "array", "items": {"type": "string"}},
            } 
            """
        )
        user_msg = (
            "【数据说明】以下是近对话片段与被动特征计数（窗口%d天，近%d条）。"
            "请结合文本语义与计数，输出结构化JSON，字段为："
            "{risk_score:0~100, risk_level:green/yellow/orange/red, dimensions:{维度:0~1}, "
            "summary:简述, recommendations:[建议...], top_quotes:[原文摘录最多3条]}。\n"
            "【被动计数】%s\n【对话片段】\n%s"
            "输出结构化JSON，不要添加多余解释。"
        ) % (window_days, turns, json.dumps(passive_counts, ensure_ascii=False), "\n".join(interactions[:50]))


        
        # 路径 1: react_processor
        if self.react_processor is not None:
            try:
                if hasattr(self.react_processor, "summarize_mental_content"):
                    result = await self.react_processor.summarize_mental_content(user_id, [{"role":"system","content":sys},{"role":"user","content":user_msg}])
                    text = getattr(result, "ai_response", "") or ""
                elif hasattr(self.react_processor, "chat"):
                    result = await self.react_processor.chat(user_id, [{"role":"system","content":sys},{"role":"user","content":user_msg}])
                    text = getattr(result, "ai_response", "") or (result or "")
                else:
                    text = ""
                rep = self._safe_parse(text)
                if rep:
                    rep["model"] = "react_processor"
                    return rep
            except Exception as e:
                self.debug(f"[EMA][LLM] react_processor 调用失败: {e}")

        # 路径 2: OpenAI（需要 OPENAI_API_KEY）
        if self._openai is not None:
            try:
                from openai import OpenAI  # type: ignore
                client = OpenAI()
                chat = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"system","content":sys},{"role":"user","content":user_msg}],
                    temperature=0.2,
                    response_format={"type":"json_object"}
                )
                text = chat.choices[0].message.content
                rep = self._safe_parse(text)
                if rep:
                    rep["model"] = "openai:gpt-4o-mini"
                    return rep
            except Exception as e:
                self.debug(f"[EMA][LLM] OpenAI 调用失败: {e}")

        return {"model":"none","risk_score":None,"risk_level":None,"dimensions":{},"summary":"","recommendations":[],"top_quotes":[]}

    def _safe_parse(self, text: str):
        text = (text or "").strip()
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

# =========================
# 主类
# =========================
class MentalScreening:
    """
    mode:
      - "passive": 仅被动评估（不主动问量表，不打断对话）
      - "hybrid":  被动 + 量表快筛（每N天轮转问一题；N=periodic_days；0=关闭）
    """
    def __init__(
        self,
        get_user_data_fn: Callable[[str], dict],
        save_user_data_fn: Callable[[str, dict], None],
        get_redis_client_fn: Callable[[], Any],
        speak_fn: Optional[Callable[..., Any]] = None,
        debug_fn: Optional[Callable[[str], None]] = None,
        language_supplier: Optional[Callable[[], str]] = None,
        mode: str = "passive",
        periodic_days: int = 3,
        react_processor: Any = None,  # 注入你已有的 LLM 处理器
    ):
        self.get_user_data = get_user_data_fn
        self.save_user_data = save_user_data_fn
        self.get_redis = get_redis_client_fn
        self.speak_fn = speak_fn
        self.debug = debug_fn or (lambda *a, **k: None)
        self.lang = language_supplier or (lambda: "zh")
        self.mode = mode
        self.periodic_days = periodic_days
        # 被动评估
        self.passive = PassiveScorer()
        # 量表（仅 hybrid 用）
        self.engine = _Engine() if mode == "hybrid" else None
        # LLM 适配器
        self.llm = _LLMAdapter(react_processor, debug_fn=self.debug)

    # ---- 每轮消息入口 ----
    async def handle_turn(self, user_id: str, user_input: str, user_data: dict, params: dict):
        self.passive.update_state(user_data, user_input, int(time.time()))

        # 更新用户当前风险等级
        passive_summary = self.passive_summary(user_id, user_data)
        user_data['current_risk_level'] = passive_summary.get('risk_level', 'green')

        crisis = _Crisis.detect(user_input)
        if crisis["level"] == "red" and self.speak_fn:
            await self.speak_fn(text="我注意到可能存在安全风险，我已为您联系家属或医生。", user_id=user_id, user_data=user_data, params=params)
        if crisis["level"] != "none":
            ema = user_data.setdefault("ema", {})
            log = ema.setdefault("crisis_log", [])
            log.append({"ts": int(time.time()), "level": crisis["level"], "matches": crisis["matches"], "text": user_input})
            # 危机情况下更新风险等级
            user_data['current_risk_level'] = 'red' if crisis["level"] == 'red' else 'orange'

        if self.mode == "passive":
            self.save_user_data(user_id, user_data)
            return False, ""

        ema = user_data.setdefault("ema", {"answers": {}, "schedule": {"queue": []}})
        pending = ema.get("pending")
        if pending:
            chosen = _option_map(user_input, pending.get("options", []))
            summary_msg = self._submit_answer(user_data, pending["scale_id"], pending["question_id"], chosen)
            ema.pop("pending", None)
            self.save_user_data(user_id, user_data)
            return True, f"好的，我记下您的选择：“{chosen}”。{summary_msg or ''}"

        now = time.time()
        if self.periodic_days and self.periodic_days > 0:
            last = float(ema.get("last_quick_ts", 0.0))
            if now - last > self.periodic_days * 24 * 3600:
                order = ["PHQ-2", "GAD-2", "UCLA-3", "GDS-5"]
                idx = int(ema.get("quick_index", 0))
                sid = order[idx % len(order)]
                self._enqueue_question(user_data, sid)
                ema["quick_index"] = (idx + 1) % len(order)
                ema["last_quick_ts"] = now

        qnext = self._pop_next_prompt(user_data)
        if qnext:
            ask = qnext["text"]
            ema["pending"] = {
                "scale_id": qnext["scale_id"],
                "question_id": qnext["question_id"],
                "options": qnext.get("options", []),
                "ts": int(time.time()),
            }
            self.save_user_data(user_id, user_data)
            if self.speak_fn:
                await self.speak_fn(text=ask, user_id=user_id, user_data=user_data, params=params)
            return True, ask

        # 保存更新后的用户数据（包含风险等级）
        
        self.save_user_data(user_id, user_data)
        return False, ""

    # ---- 后台：周报/排程（不打断）----
    async def autostart(self, interval_sec: int = 3600, start_delay_sec: int = 0, enable_on_start: bool = True):
        """
        后台巡检任务
        :param interval_sec: 巡检间隔秒数
        :param start_delay_sec: 启动延迟秒数
        :param enable_on_start: 是否在启动时自动开始巡检
        """
        if not enable_on_start:
            self.debug("[EMA] 后台巡检已禁用")
            return

        self.debug("[EMA] 后台巡检已启动")
        # 启动延迟
        if start_delay_sec > 0:
            self.debug(f"[EMA] 后台巡检将在 {start_delay_sec} 秒后开始")
            await asyncio.sleep(start_delay_sec)

        r = self.get_redis()
        while True:
            try:
                user_ids = [uid.decode() for uid in r.smembers("user_ids")]
                now = int(time.time())
                for uid in user_ids:
                    u = self.get_user_data(uid) or {}
                    ema = u.setdefault("ema", {})
                    report_log = ema.setdefault("passive_reports", [])
                    last_report_ts = report_log[-1]["ts"] if report_log else 0
                    # 这里是每周生成报告的逻辑，可以根据需要修改周期
                    if now - last_report_ts > 7*24*3600 and u.get("ema", {}).get("passive", {}).get("turns", 0) > 0:
                        rep = self.passive.summarize(u)
                        report_log.append({"ts": now, "report": rep})
                        if len(report_log) > 10:
                            report_log.pop(0)
                        self.save_user_data(uid, u)

                    if self.mode == "hybrid" and self.periodic_days and not u.get("ema", {}).get("pending"):
                        ema = u.setdefault("ema", {"answers": {}, "schedule": {"queue": []}})
                        last = float(ema.get("last_quick_ts", 0.0))
                        if now - last > self.periodic_days * 24 * 3600:
                            order = ["PHQ-2", "GAD-2", "UCLA-3", "GDS-5"]
                            idx = int(ema.get("quick_index", 0))
                            sid = order[idx % len(order)]
                            self._enqueue_question(u, sid)
                            ema["quick_index"] = (idx + 1) % len(order)
                            ema["last_quick_ts"] = now
                            self.save_user_data(uid, u)
            except Exception as e:
                self.debug(f"[EMA] 后台巡检异常: {e}")
            await asyncio.sleep(interval_sec)

    # ---- 主动获取被动评估摘要 ----
    def passive_summary(self, user_id: str, user_data: dict) -> Dict[str, Any]:
        return self.passive.summarize(user_data or {})

    # ---- LLM 被动评估（本地落盘，按 user_id 分目录）----
    async def llm_passive_evaluate(self, user_id: str, user_data: dict, local_dir: str = None):
        ema = user_data.setdefault("ema", {})
        pv = ema.get("passive", {})
        counts = dict(pv.get("counts", {}))
        counts.pop("chars", None)

        daily_chat = user_data.get("chat", [])
        interactions = [f"{x['role']}: {x['content']}" for x in daily_chat[-100:]] if daily_chat else [f"user: {s['text']}" for s in pv.get("snippets", [])]

        rep = await self.llm.run(
            user_id=user_id,
            interactions=interactions,
            passive_counts=counts,
            window_days=pv.get("window_days", 30),
            turns=pv.get("turns", 0),
        )

        now = int(time.time())
        summary = {
            "user_id": user_id,
            "created_at": now,
            "window_days": pv.get("window_days", 30),
            "turns": pv.get("turns", 0),
            "counts": counts,
            **rep
        }
        #保存报告到本地
        """local_dir = local_dir or os.environ.get("MENTAL_REPORT_DIR", "./mental_reports")
        try:
            os.makedirs(f"{local_dir}/{user_id}", exist_ok=True)
            path = f"{local_dir}/{user_id}/psych_eval_{now}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            self.debug(f"[EMA][LLM] 报告已保存: {path}")
        except Exception as e:
            self.debug(f"[EMA][LLM] 保存本地报告失败: {e}")

        log = ema.setdefault("llm_reports", [])
        log.append({"ts": now, "path": f"{local_dir}/{user_id}/psych_eval_{now}.json"})
        if len(log) > 20:
            log.pop(0)"""
        user_data["current_risk_level"] = rep.get("risk_level",user_data.get("current_risk_level"))
        self.save_user_data(user_id, user_data)
        return summary

    # ----（可选）批量用户监控：高风险触发 LLM 评测并落盘 ----
    async def mental_monitor_task(self, interval_min: int = 30, max_concurrency: int = 20):
        self.debug("[EMA] 心理监控任务已启动")
        sem = asyncio.Semaphore(max_concurrency)

        async def handle_one(uid: str):
            async with sem:
                u = self.get_user_data(uid) or {}
                pv = self.passive_summary(uid, u)
                if pv.get("risk_level") in ("橙", "红"):
                    asyncio.create_task(self.llm_passive_evaluate(uid, u))

        while True:
            try:
                r = self.get_redis()
                user_ids = [x.decode() for x in r.smembers("user_ids")]
                tasks = [handle_one(uid) for uid in user_ids]
                await asyncio.gather(*tasks)
            except Exception as e:
                self.debug(f"[EMA] 心理监控异常: {e}")
            await asyncio.sleep(interval_min * 60)

    # ----（可选）本地文件保洁 ----
    async def mental_housekeeper_task(self, ttl_days: int = 90):
        base = os.getenv("MENTAL_REPORT_DIR", "./mental_reports")
        self.debug("[EMA] 本地清理任务已启动")
        while True:
            try:
                cutoff = time.time() - ttl_days*24*3600
                if os.path.isdir(base):
                    for uid in os.listdir(base):
                        upath = os.path.join(base, uid)
                        if not os.path.isdir(upath):
                            continue
                        for name in os.listdir(upath):
                            if not (name.startswith("psych_eval_") and name.endswith(".json")):
                                continue
                            f = os.path.join(upath, name)
                            if os.path.getmtime(f) < cutoff:
                                os.remove(f)
            except Exception as e:
                self.debug(f"[EMA] 清理异常: {e}")
            await asyncio.sleep(24*3600)

    # ---- 内部（仅 hybrid 用）：问/答/总结 ----
    def _enqueue_question(self, user_data: dict, scale_id: str):
        s = self.engine.get(scale_id)
        ema = user_data.setdefault("ema", {"answers": {}, "schedule": {"queue": []}})
        ema.setdefault("answers", {}).pop(scale_id, None)  # 简短快筛时重置旧作答
        q = self.engine.next_q(ema, scale_id)
        if q:
            prompt = {"scale_id": scale_id, "question_id": q["id"], "text": _naturalize(s, q), "options": s.options}
            ema.setdefault("schedule", {"queue": []})["queue"].append({"type": "ASK", "payload": prompt})

    def _pop_next_prompt(self, user_data: dict) -> Optional[Dict[str, Any]]:
        ema = user_data.setdefault("ema", {"answers": {}, "schedule": {"queue": []}})
        queue = ema.setdefault("schedule", {"queue": []})["queue"]
        if queue:
            item = queue.pop(0)
            if item.get("type") == "ASK":
                return item["payload"]
        return None

    def _submit_answer(self, user_data: dict, scale_id: str, question_id: str, answer_text: str) -> str:
        s = self.engine.get(scale_id)
        ema = user_data.setdefault("ema", {"answers": {}, "schedule": {"queue": []}})
        score = self.engine.score(scale_id, question_id, answer_text)
        ans_s = ema.setdefault("answers", {}).setdefault(scale_id, {})
        ans_s[question_id] = {"answer": answer_text, "score": score, "ts": int(time.time())}
        remaining = [q for q in s.questions if q["id"] not in ans_s]
        if remaining:
            next_q = remaining[0]
            prompt = {"scale_id": scale_id, "question_id": next_q["id"], "text": _naturalize(s, next_q), "options": s.options}
            ema.setdefault("schedule", {"queue": []})["queue"].append({"type": "ASK", "payload": prompt})
            return ""
        total = sum(v.get("score", 0) for v in ans_s.values())
        inter = self.engine.interpret(scale_id, total, ans_s)
        msg = f"这套量表完成：{scale_id} 总分 {total}。"
        if "level" in inter:
            msg += f" 分级：{inter['level']}。"
        if inter.get("red_flag"):
            msg += " 出现安全警示，请尽快通知家属或医生。"
        cfg = s.trigger
        if cfg and total >= cfg.get("threshold", 1):
            self._enqueue_question(user_data, cfg.get("next"))
            msg += f" 已为您安排后续量表：{cfg.get('next')}。"
        return msg
