# -*- coding: utf-8 -*-
"""
fall_down.py — 摔倒确认(分词库版：jieba 分词 + 词表匹配 + LLM收集对话 + 30s/60s 再问 + 120s无交互通知家人)

核心逻辑
--------
1) 接收到触发信号 -> 立即进入摔倒模式，播报首轮询问；摔倒模式期间接管所有消息；
   每次操作(触发/用户说话/系统提醒/通知家人)都刷新 last_active_time。
2) 每条文本先用 jieba 分词，与词表对比：
   - 命中"OK/无碍/取消" => 立刻结束模式；
   - 命中“HELP/摔倒/受伤相关” => 进入/维持 COLLECT 状态，调用 LLM 做问诊收集与严重度评估；
   - 未命中 => 也进入/维持 COLLECT，调用 LLM 收集与评估。
3) 无回应：进入模式后或每次用户回应后，30s/60s 自动再次问候(各一次)；120s 内无任何输入 => 自动通知家人。

外部回调(按需提供)：
- say(text, user_id, params)                    -> 语音播报
- escalate_family(user_id, reason, severity, params) -> 通知家人（可留空，留空时仅打印日志）
- dial_phone(phone, tts_text, meta)             -> 外呼(可选，不在本版自动触发；预留接口）
- send_control(user_id, control_data)           -> 设备控制(比如音量++)
- get_user_data(user_id) / save_user_data(user_id, ud) -> 用户数据持久化(可选)
"""
from __future__ import annotations
import traceback
import asyncio
import time
import re
import json
from typing import Callable, Optional, Dict, Any, List, Set

# 强制使用分词库
try:
    import jieba
except Exception as e:
    raise ImportError("需要安装分词库 jieba：`pip install jieba`") from e

DEFAULT_TRIGGER_PHRASE = "*****救命，老人摔倒了*****"

# ===================== 词表(可按需扩充) =====================
FALL_OK_WORDS: Set[str] = {
    "我没事","没事","不用","不用了","取消","没关系","不需要","没问题","我很好","不要紧",
    "没摔倒","没摔着","没摔坏","没摔伤","没受伤","没大碍","没大事","没啥事","无碍","无大碍",
    "不用帮忙","我自己可以","自己能起来","我起来了","已经起来了","我站起来了","已经好了","问题不大",
    "不用了谢谢","谢谢不用"
}
FALL_HELP_WORDS: Set[str] = {
    "救命","救救我","快救救我","快来","快点","来人啊","帮忙","帮我一下","快帮我","需要帮助",
    "我摔倒了","摔倒了","跌倒了","摔了一跤","摔了跤",
    "好痛","很疼","疼啊","疼死了","疼得不行","疼得受不了","痛得受不了",
    "起不来","起不来了","站不起来","站不住","爬不起来","翻不起来","翻不过身",
    "走不了","走不动","无法行走","扶我一下",
    "叫救护车","打120","报警","电话","帮我叫救护车","帮我打120","帮我报警","帮我打电话",
    "头晕","眼前一黑",
    "流血","出血","出血不止","流了很多血","血止不住","骨折","骨头断"
}
FALL_GENERIC_WORDS: Set[str] = {
    "摔倒","跌倒","滑倒","绊倒","摔了一跤","跌了一跤","滑了一跤","摔了一下","摔了下","跌了一下","跌了下",
    "扭伤","崴脚","受伤","伤到","疼痛","流血","骨折"
}
FALL_STOP_WORDS: Set[str] = {"取消","不用了","停一下","先不用","算了","别管了"}

SEVERE_SIGNS = {
    "conscious": {"晕","昏","意识不清","说不出话","说话含糊","口齿不清","呼吸困难","胸口","胸痛","抽搐","失去意识","昏迷","眼前一黑"},
    "injury": {"出血","流血","出血不止","流了很多血","大量出血","血止不住","骨折","骨头断","畸形","变形","伤口很深","皮开肉绽","肿胀","肿了","青紫"},
    "function": {"站不起来","起不来","爬不起来","翻不过身","站不稳","走不了","走不动","无法行走","动不了","动一下就疼","抬不起来"}
}

# ===================== 配置(可按需调整) =====================
REMIND_DELAYS = [30, 60]        # 无回应后的二次问候时间点(秒)
EMERGENCY_TIMEOUT_SECS = 120    # 120 秒无任何输入 -> 通知家人

# ===================== LLM 提示词(沟通收集) =====================
COLLECT_PROMPT = """你是一个“家用语音助手”的跌倒应急对话收集员。用简短、温和、明确的中文，与老人沟通并记录以下关键信息：
1) 是否真的摔倒；是否需要帮助（need_help）
2) 位置/场景（在家哪个房间/是否独处）
3) 意识：清醒吗？有无“说话含糊/眼前一黑/失去意识/抽搐”
4) 受伤情况：是否出血（量/是否止住）；是否疑似骨折或畸形；疼痛部位；疼痛程度(0-10)
5) 功能：能否站起/移动/呼救；是否头部撞击；是否正在服用抗凝药
6) 当前最需要的帮助（家庭联络/120/邻居/无需）
对话规则：
- 一次只问一到两个最关键问题，句子短、语速慢，避免复杂词汇。
- 已知信息不要重复追问；逐步补齐未知字段。
- 老人可能不会回答或者回答很少，不要一直问相同问题。
- 老人持续说身体疼或者说一堆与疼痛相关的语气词，则需要帮助。
- 如果老人表示“没事/无碍/不需要帮助”，将 need_help 设为 false，severity 设为 light 或 unknown，并以温和话术收尾（提醒注意安全）。
- 如果出现“无法起身/大量出血/意识异常/胸痛/抽搐”等，need_help 设为 true，severity 设为 moderate 或 severe，并建议立刻联系家人或急救。
- help是需要帮助，ok是没问题，none是摔倒了但没问题，就要保持none收集数据。
- 输出必须是 JSON，不要任何额外文字，字段如下：
{
  "assistant_tts": "<你要对老人说的一句话（非常简短）>",
  "intent": "help|ok|none",(除非明确，不然就是none)
  "severity": "light|moderate|severe|unknown",
  "need_help": true/false,
  "collected": {
    "fell": true/false/null,
    "location": "<地点或null>",
    "alone": true/false/null,
    "conscious": "<清醒/含糊/黑蒙/抽搐/不清楚等或null>",
    "bleeding": "<无/少量/较多/不止 或 null>",
    "fracture_suspect": true/false/null,
    "pain_site": "<身体部位或null>",
    "pain_scale": "<0-10或null>",
    "mobility": "<能否站起/行走/呼救 或 null>",
    "head_hit": true/false/null,
    "anticoagulants": true/false/null,
    "need": "<家人/120/邻居/无需 或 null>"
  },
  "reason": "<你做出上述判断的原因，简短中文>"
}
请基于“老人最新一句话”和你已知的对话上下文来填写。必须严格返回 JSON。
"""

class FallDownManager:
    def __init__(
        self,
        owner: Any,
        say: Callable[[str, str, Dict[str, Any]], Any],
        send_control: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        escalate_family: Optional[Callable[[str, str, str, Dict[str, Any]], Any]] = None,
        dial_phone: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
        get_user_data: Optional[Callable[[str], Dict[str, Any]]] = None,
        save_user_data: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        trigger_phrase: str = DEFAULT_TRIGGER_PHRASE,
    ) -> None:
        self.owner = owner
        self.say = say
        self.send_control = send_control
        self.escalate_family = escalate_family
        self.dial_phone = dial_phone
        self.get_user_data = get_user_data
        self.save_user_data = save_user_data
        self.trigger_phrase = trigger_phrase

        self._mem_ud: Dict[str, Dict[str, Any]] = {}
        self._reminder_tasks: Dict[str, List[asyncio.Task]] = {}
        self._emergency_tasks: Dict[str, asyncio.Task] = {}
        print("[摔倒检测] 管理器已初始化 (使用jieba分词 + 收集模式)")

        self._init_tokenizer()

    # ===================== 外部入口 =====================
    async def on_trigger(self, user_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """收到IMU/触发词：进入摔倒模式，立刻询问；接管后续全部消息；开30/60秒提醒 + 120秒无交互升级。"""
        params = params or {}
        print(f"[摔倒检测] on_trigger被调用 - user_id: {user_id}")
        user_data = self._get_user_data(user_id)
        print(f"[摔倒检测] on_trigger获取用户数据前 - fall_detected: {user_data.get('fall_detected', False)}")

        print(f"[摔倒检测] 将在fall_session中设置用户{user_id}的fall_detected=True")

        if self._is_session_active(user_data):
            print(f"[摔倒检测] 步骤1: 触发摔倒检测 - 用户{user_id}的会话已激活")
            self._touch_active(user_id)
            self._start_reminders(user_id, params)
            self._start_emergency_watch(user_id, params)
            return {"handled": True, "message": "摔倒确认模式进行中。"}

        if self.send_control:
            try:
                print("[摔倒检测] 步骤2: 音量控制 - 提高设备音量")
                await maybe_await(self.send_control(user_id, {"type": "0", "vlue": "++"}))
            except Exception as e:
                print(f"[摔倒检测] 步骤2: 音量控制失败 - {e}")
                print(f"[摔倒检测] 异常类型: {type(e).__name__}")
                print(f"[摔倒检测] 异常详情: {str(e)}")
                print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")

        now = int(time.time())
        user_data["fall_session"] = {
            "state": "ACTIVE",          # ACTIVE / COLLECT / DONE
            "fall_detected": True,      # 摔倒检测状态
            "created_ts": now,
            "last_user_ts": now,        # 用于无回应计时
            "severity": "unknown",
            "final_decision": "",
            "collect_ctx": [],          # 可选：保存若干轮 JSON 以提供上下文（不发给用户）
            "dialog_history": []        # 摔倒模式期间的对话历史记录
        }
        self._save_user_data(user_id, user_data)
        self._touch_active(user_id)

        initial_message = "检测到可能摔倒。您现在怎么样？"
        await maybe_await(self.say(initial_message, user_id, params))
        # 记录初始AI回复
        self._record_ai_response(user_id, initial_message)
        self._touch_active(user_id)

        self._start_reminders(user_id, params)
        self._start_emergency_watch(user_id, params)
        return {"handled": True, "message": "摔倒确认模式已启动。"}

    async def on_text(
        self,
        user_id: str,
        text: str,
        params: Optional[Dict[str, Any]] = None,
        dialog_history: Optional[Any] = None,
        user_data: Optional[Dict[str, Any]] = None,
        tts_stream_callback: Optional[Any] = None,
        predicted_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        若处于摔倒模式：接管（handled=True）。
        - 分词→词表；命中 HELP/GENERIC/严重症状 => 维持/进入 COLLECT，并调用 LLM 收集；
        - 未命中也进入 COLLECT 并调用 LLM；
        - 明确 OK/无碍 => 结束模式；
        - 每次调用刷新 last_active_time，并重置 30/60 提醒与 120s 升级计时。
        """
        params = params or {}
        print(f"[摔倒检测] on_text被调用 - user_id: {user_id}, text: '{text}'")
        user_data = self._get_user_data(user_id)
        print(f"[摔倒检测] on_text获取用户数据 - fall_detected: {user_data.get('fall_detected', False)}")
        session = user_data.get("fall_session")
        self._touch_active(user_id)
        # 检查是否处于摔倒检测状态（从 fall_session 中获取）
        session = user_data.get("fall_session", {})
        is_fall_detected = session.get("fall_detected", False)
        if not is_fall_detected and not self._is_session_active(user_data):
            # 如果不在摔倒状态且没有活跃会话，检查是否为触发词
            if text == self.trigger_phrase:
                print("[摔倒检测] 步骤3: 文本处理 - 检测到触发词，转向触发处理")
                return await self.on_trigger(user_id, params)
            return {"handled": False}

        # 如果处于摔倒检测状态但没有活跃会话，先触发会话
        if is_fall_detected and not self._is_session_active(user_data):
            print("[摔倒检测] 步骤3a: 检测到fall_detected=True但无活跃会话，重新启动")
            # 重新启动摔倒会话
            await self.on_trigger(user_id, params)
            # 重新获取用户数据，因为on_trigger已经修改了状态
            user_data = self._get_user_data(user_id)
            session = user_data.get("fall_session")

        if not self._is_session_active(user_data):
            return {"handled": False}

        # 硬取消（设备键/手势）
        if str((params or {}).get("box_cancel")) == "1":
            print("[摔倒检测] 步骤4: 硬取消 - 用户通过设备键取消摔倒检测")
            cancel_message = "好的，先结束本次提醒。请注意安全。"
            await maybe_await(self.say(cancel_message, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, cancel_message)
            session.update({"state":"DONE","final_decision":"ok","fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] 硬取消后设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._stop_emergency_watch(user_id)
            self._touch_active(user_id)
            return {"handled": True, "state":"DONE", "final": True, "message":"已取消"}

        # 记录用户回应时刻 & 重置计时器
        session["last_user_ts"] = int(time.time())
        
        # 记录用户输入到对话历史
        if "dialog_history" not in session:
            session["dialog_history"] = []
        session["dialog_history"].append({
            "role": "user",
            "content": text
        })
        
        self._save_user_data(user_id, user_data)
        self._start_reminders(user_id, params)
        self._start_emergency_watch(user_id, params)
        self._touch_active(user_id)

        # 分词
        norm = self._normalize(text)
        tokens = self._tokenize(norm)
        print(f"[摔倒检测] 步骤5: 文本分析 - 标准化文本='{norm}', 分词前20个={tokens[:20]}..., 当前状态={session.get('state')}")

        # 1) OK/取消 => 退出
        if self._any_match(tokens, FALL_OK_WORDS, norm) or self._any_match(tokens, FALL_STOP_WORDS, norm):
            ok_message = "收到。如果不需要帮助，请您日常生活中一定要小心。"
            await maybe_await(self.say(ok_message, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, ok_message)
            session.update({"state":"DONE","final_decision":"ok","severity": session.get("severity","unknown"),"fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] 用户表示无碍，设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._stop_emergency_watch(user_id)
            self._touch_active(user_id)
            return {"handled": True, "state":"DONE", "final": True, "message":"用户表示无碍/取消"}

        # 2) 与跌倒/受伤相关 => 维持/进入 COLLECT（LLM 收集与沟通）
        elif self._related(tokens, norm) and self._related(tokens, norm) in ("severe", "help"):
            help_message = "收到，请您先冷静，我马上帮您联系家人。"
            await maybe_await(self.say(help_message, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, help_message)
            await self._call_escalate_family(user_id, reason="词表匹配检测到严重情况", severity="severe", params=params)
            session.update({"state":"DONE","final_decision":"escalate_family","severity":"severe","fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] 用户表示需要帮助，设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._stop_emergency_watch(user_id)
            self._touch_active(user_id)
            return {"handled": True, "state":"DONE", "final": True, "message":"已通知家人"}

        else:
            session["state"] = "COLLECT"
            fall_session = user_data.get("fall_session", {})
            fall_session["state"] = "COLLECT"
            user_data["fall_session"] = fall_session
            self._save_user_data(user_id, user_data)
            cls = await self._llm_collect_and_classify(
                user_id=user_id,
                latest_text=text,
                params=params,
                dialog_history=dialog_history,
                user_data=user_data,
                tts_stream_callback=tts_stream_callback,
                predicted_label=predicted_label,
                collect_ctx=session.get("collect_ctx") or []
            )
            # 记录收集上下文（最多保留若干条，避免过大）
            try:
                if isinstance(cls.get("raw_json"), dict):
                    session["collect_ctx"].append(cls["raw_json"])
                    session["collect_ctx"] = session["collect_ctx"][-1]
                    self._save_user_data(user_id, user_data)
            except Exception:
                pass

            # 播报 LLM 的简短回复
            severity = cls.get("severity","unknown")
            need_help = bool(cls.get("need_help", False))
            intent = cls.get("intent","none")
            assistant_tts = (cls.get("assistant_tts") or "").strip()
            if assistant_tts and intent not in ["ok","help"] and severity != "severe" and not need_help:
                await maybe_await(self.say(assistant_tts, user_id, params))
                # 记录AI回复
                self._record_ai_response(user_id, assistant_tts)
                self._touch_active(user_id)

            # 决策（need_help / severity）
            

            print(f"[摔倒检测] 步骤6: LLM收集分析 => 意图={intent}, 严重度={severity}, 需要帮助={need_help}")

            # 明确 OK => 退出
            if intent == "ok":
                ok_message = "好的，我放心了，也请您继续注意安全。"
                await maybe_await(self.say(ok_message, user_id, params))
                # 记录AI回复
                self._record_ai_response(user_id, ok_message)
                session.update({"state":"DONE","final_decision":"ok","severity":severity,"fall_detected":False,"dialog_history":[]})
                # 确保fall_session状态同步更新
                user_data["fall_session"] = session
                print(f"[摔倒检测] LLM判定OK，设置用户{user_id}的fall_detected=False")
                self._save_user_data(user_id, user_data)
                self._stop_reminders(user_id)
                self._stop_emergency_watch(user_id)
                self._touch_active(user_id)
                return {"handled": True, "state":"DONE", "final": True, "message":"LLM判定OK-结束"}

            if need_help or severity in ("moderate","severe") or intent == "help":
                help_message = "收到，我现在联系家人，请您坚持住。"
                await maybe_await(self.say(help_message, user_id, params))
                # 记录AI回复
                self._record_ai_response(user_id, help_message)
                await self._call_escalate_family(user_id, reason=f"LLM收集判定：{cls.get('reason','')}", severity=severity, params=params)
                session.update({"state":"DONE","final_decision":"escalate_family","severity":severity,"fall_detected":False,"dialog_history":[]})
                # 确保fall_session状态同步更新
                user_data["fall_session"] = session
                print(f"[摔倒检测] 已通知家人，设置用户{user_id}的fall_detected=False")
                self._save_user_data(user_id, user_data)
                self._stop_reminders(user_id)
                self._stop_emergency_watch(user_id)
                self._touch_active(user_id)
                return {"handled": True, "state":"DONE", "final": True, "message":"已通知家人"}

            # 继续 COLLECT
            return {"handled": True, "state":"COLLECT", "final": False, "message":"继续收集与沟通"}

        # 3) 未命中也进入 COLLECT，调用 LLM
        session["state"] = "COLLECT"
        fall_session = user_data.get("fall_session", {})
        fall_session["state"] = "COLLECT"
        user_data["fall_session"] = fall_session
        self._save_user_data(user_id, user_data)
        cls = await self._llm_collect_and_classify(
            user_id=user_id,
            latest_text=text,
            params=params,
            dialog_history=dialog_history,
            user_data=user_data,
            tts_stream_callback=tts_stream_callback,
            predicted_label=predicted_label,
            collect_ctx=session.get("collect_ctx") or []
        )
        try:
            if isinstance(cls.get("raw_json"), dict):
                session["collect_ctx"].append(cls["raw_json"])
                session["collect_ctx"] = session["collect_ctx"][-6:]
                self._save_user_data(user_id, user_data)
        except Exception:
            pass



        intent = cls.get("intent","none")
        severity = cls.get("severity","unknown")
        need_help = bool(cls.get("need_help", False))
        assistant_tts = (cls.get("assistant_tts") or "").strip()
        if assistant_tts and intent not in ["ok","help"] and severity != "severe" and not need_help:
            await maybe_await(self.say(assistant_tts, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, assistant_tts)
            self._touch_active(user_id)

        if intent == "ok":
            ok_message = "好的，我放心了，也请您继续注意安全。"
            await maybe_await(self.say(ok_message, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, ok_message)
            session.update({"state":"DONE","final_decision":"ok","severity":severity,"fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] LLM判定OK(第二次)，设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._stop_emergency_watch(user_id)
            self._touch_active(user_id)
            return {"handled": True, "state":"DONE", "final": True, "message":"LLM判定OK-结束"}

        if need_help or severity in ("moderate","severe") or intent == "help":
            help_message = "收到，我现在联系家人，请您坚持住。"
            await maybe_await(self.say(help_message, user_id, params))
            # 记录AI回复
            self._record_ai_response(user_id, help_message)
            await self._call_escalate_family(user_id, reason=f"LLM收集判定：{cls.get('reason','')}", severity=severity, params=params)
            session.update({"state":"DONE","final_decision":"escalate_family","severity":severity,"fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] 已通知家人(第二次)，设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._stop_emergency_watch(user_id)
            self._touch_active(user_id)
            return {"handled": True, "state":"DONE", "final": True, "message":"已通知家人"}

        return {"handled": True, "state":"COLLECT", "final": False, "message":"继续收集与沟通"}

    # ===================== LLM：收集 + 判定 =====================
    async def _llm_collect_and_classify(
        self,
        user_id: str,
        latest_text: str,
        params: Dict[str, Any],
        dialog_history: Optional[Any],
        user_data: Optional[Dict[str, Any]],
        tts_stream_callback: Optional[Any],
        predicted_label: Optional[str],
        collect_ctx: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        将“收集提示词 + 少量历史收集上下文 + 最新话语”一起发给模型。
        期望模型返回 JSON（见 COLLECT_PROMPT 说明）。
        """
        # 仅拼接最近的若干条收集 JSON，作为上下文提示（不要求模型逐字记忆）
        ctx_str = ""
        text = user_data.get("fall_session", {}).get("dialog_history",[])
        try:
            if collect_ctx:
                ctx_str = "【已知信息(JSON合并，可能不完整)】\n" + f"{text}"
        except Exception:
            ctx_str = ""
        prompt = f"{COLLECT_PROMPT}\n{ctx_str}\n【老人最新话语】\n{latest_text}\n【请严格输出JSON】"

        result = None
        try:
            result = await self.owner.react_processor.process_user_input(
                user_input=prompt,
                user_id=user_id,
                input_parameters=params,
                dialog_history=dialog_history,
                user_data=user_data,
                tts_stream_callback=tts_stream_callback,
                predicted_label=predicted_label,
            )
        except Exception as e:
            print(f"[摔倒检测] 步骤7: LLM调用失败 - {e}")
            print(f"[摔倒检测] 异常类型: {type(e).__name__}")
            print(f"[摔倒检测] 异常详情: {str(e)}")
            print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")
        print(result)
        print(result.ai_response)
        model_text = ""
        try:
            model_text = result.ai_response if result is not None else ""
        except Exception:
            model_text = ""
        print(f"[摔倒检测] 步骤8: LLM原始响应前200字符={model_text}")
        try:
            data = json.loads(model_text)
        except Exception as e:
            print(f"[摔倒检测] 步骤8: JSON解析失败 - {e}, 尝试使用备用解析方法...")
            print(f"[摔倒检测] 异常类型: {type(e).__name__}")
            print(f"[摔倒检测] 异常详情: {str(e)}")
            print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")
            data = self._extract_json_block(model_text)
        
        if not data:
            # 若解析失败，给一个保守追问
            return {
                "assistant_tts": "我没听清楚，能告诉我现在能站起来吗？有没有出血？",
                "intent": "none",
                "severity": "unknown",
                "need_help": False,
                "raw_json": {}
            }
       
        # 规范化
        intent = str(data.get("intent","none")).lower()
        severity = str(data.get("severity","unknown")).lower()
        need_help = bool(data.get("need_help", False))
        assistant_tts = (data.get("assistant_tts") or "").strip()
        reason = data.get("reason") or ""

        if intent not in ("help","ok","none"):
            intent = "none"
        if severity not in ("light","moderate","severe","unknown"):
            severity = "unknown"

        return {
            "assistant_tts": assistant_tts,
            "intent": intent,
            "severity": severity,
            "need_help": need_help,
            "reason": reason,
            "raw_json": data
        }

    # ===================== 计时器：30/60 再问 + 120s 升级 =====================
    def _start_reminders(self, user_id: str, params: Dict[str, Any]) -> None:
        """重置 30/60s 提醒"""
        self._stop_reminders(user_id)
        user_data = self._get_user_data(user_id)
        session = user_data.get("fall_session") or {}
        baseline = int(session.get("last_user_ts") or time.time())

        self._reminder_tasks[user_id] = []
        for delay in REMIND_DELAYS:
            task = asyncio.create_task(self._remind_once(user_id, params, baseline, delay))
            self._reminder_tasks[user_id].append(task)
        print(f"[摔倒检测] 步骤9: 提醒定时器重置 - 基准时间={baseline} 延迟时间={REMIND_DELAYS}秒")

    def _stop_reminders(self, user_id: str) -> None:
        tasks = self._reminder_tasks.pop(user_id, [])
        for t in tasks:
            if t and not t.done():
                t.cancel()
        if tasks:
            print("[摔倒检测] 步骤9: 提醒定时器已取消")

    async def _remind_once(self, user_id: str, params: Dict[str, Any], baseline_ts: int, delay: int) -> None:
        try:
            await asyncio.sleep(delay)
            user_data = self._get_user_data(user_id)
            session = user_data.get("fall_session")
            if not self._is_session_active(user_data):
                return
            if int((session or {}).get("last_user_ts", 0)) != int(baseline_ts):
                print(f"[摔倒检测] 步骤10: 跳过{delay}秒提醒 - 用户已响应")
                return
            print(f"[摔倒检测] 步骤10: 执行{delay}秒提醒 - 重新询问用户状况")
            remind_message = "我还没有听到你的回应。现在能告诉我：能站起来吗？有没有出血？哪里最疼？"
            await maybe_await(self.say(remind_message, user_id, params))
            # 记录AI回复
            user_data = self._get_user_data(user_id)
            session = user_data.get("fall_session", {})
            if "dialog_history" not in session:
                session["dialog_history"] = []
            session["dialog_history"].append({
                "role": "assistant",
                "content": remind_message
            })
            user_data["fall_session"] = session
            self._save_user_data(user_id, user_data)
            self._touch_active(user_id)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[摔倒检测] 步骤10: 提醒异常 - {e}")
            print(f"[摔倒检测] 异常类型: {type(e).__name__}")
            print(f"[摔倒检测] 异常详情: {str(e)}")
            print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")

    def _start_emergency_watch(self, user_id: str, params: Dict[str, Any]) -> None:
        """重置 120s 无交互升级"""
        self._stop_emergency_watch(user_id)
        user_data = self._get_user_data(user_id)
        session = user_data.get("fall_session") or {}
        baseline = int(session.get("last_user_ts") or time.time())
        self._emergency_tasks[user_id] = asyncio.create_task(self._emergency_once(user_id, params, baseline))

    def _stop_emergency_watch(self, user_id: str) -> None:
        t = self._emergency_tasks.pop(user_id, None)
        if t and not t.done():
            t.cancel()
            print("[摔倒检测] 步骤11: 紧急监控已取消")

    async def _emergency_once(self, user_id: str, params: Dict[str, Any], baseline_ts: int) -> None:
        try:
            await asyncio.sleep(EMERGENCY_TIMEOUT_SECS)
            user_data = self._get_user_data(user_id)
            session = user_data.get("fall_session")
            if not self._is_session_active(user_data):
                return
            # 若期间用户响应过（last_user_ts != baseline）则不触发
            if int((session or {}).get("last_user_ts", 0)) != int(baseline_ts):
                print("[摔倒检测] 步骤11: 跳过120秒紧急升级 - 用户已响应")
                return
            print("[摔倒检测] 步骤11: 执行120秒紧急升级 - 联系家人")
            emergency_message = "长时间未收到你的回应，我将联系家人确认你的安全。"
            await maybe_await(self.say(emergency_message, user_id, params))
            # 记录AI回复
            if "dialog_history" not in session:
                session["dialog_history"] = []
            session["dialog_history"].append({
                "role": "assistant",
                "content": emergency_message
            })
            await self._call_escalate_family(user_id, reason="120秒内无输入", severity=session.get("severity","unknown"), params=params)
            # 升级后结束会话，清空对话历史
            session.update({"state":"DONE","final_decision":"escalate_family","fall_detected":False,"dialog_history":[]})
            # 确保fall_session状态同步更新
            user_data["fall_session"] = session
            print(f"[摔倒检测] 120秒超时升级，设置用户{user_id}的fall_detected=False")
            self._save_user_data(user_id, user_data)
            self._stop_reminders(user_id)
            self._touch_active(user_id)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[摔倒检测] 步骤11: 紧急处理异常 - {e}")
            print(f"[摔倒检测] 异常类型: {type(e).__name__}")
            print(f"[摔倒检测] 异常详情: {str(e)}")
            print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")

    def _record_ai_response(self, user_id: str, response_text: str) -> None:
        """记录AI回复到摔倒模式的对话历史中"""
        user_data = self._get_user_data(user_id)
        session = user_data.get("fall_session", {})
        
        if "dialog_history" not in session:
            session["dialog_history"] = []
            
        session["dialog_history"].append({
            "role": "assistant",
            "content": response_text
        })
        
        user_data["fall_session"] = session
        self._save_user_data(user_id, user_data)
        print(f"[摔倒检测] 记录AI回复到对话历史: {response_text[:50]}...")

    # ===================== 工具：分词/匹配/相关性 =====================
    def _init_tokenizer(self) -> None:
        """把所有关键词注入 jieba 词典，确保关键短语不被切碎。"""
        all_keywords: Set[str] = set()
        all_keywords |= FALL_OK_WORDS
        all_keywords |= FALL_HELP_WORDS
        all_keywords |= FALL_GENERIC_WORDS
        all_keywords |= FALL_STOP_WORDS
        for s in SEVERE_SIGNS.values():
            all_keywords |= s
        for w in all_keywords:
            try:
                jieba.add_word(w, freq=2000000)
            except Exception:
                pass
        try:
            _ = list(jieba.cut("预热分词器"))
        except Exception:
            pass
        print("[摔倒检测] jieba分词器已初始化并加载自定义词典")

    def _normalize(self, text: str) -> str:
        if not text:
            return ""
        t = str(text)
        t = re.sub(r"\s+", "", t)
        t = re.sub(r"[，。！？、,.!?:；;“”\"'（）()《》<>【】\[\]—\-~·…]+", "", t)
        return t

    def _tokenize(self, normalized_text: str) -> List[str]:
        if not normalized_text:
            return []
        toks = [w for w in jieba.cut(normalized_text, HMM=True) if w and w.strip()]
        return toks

    def _any_match(self, tokens: List[str], keywords: Set[str], text: str) -> bool:
        return any(k in tokens for k in keywords) or any(k in text for k in keywords)

    def _related(self, tokens: List[str], text: str):
        # 检查 FALL_HELP_WORDS 是否有匹配的词
        if self._any_match(tokens, FALL_HELP_WORDS, text):
            return "help"

        # 检查 FALL_GENERIC_WORDS 是否有匹配的词
        if self._any_match(tokens, FALL_GENERIC_WORDS, text):
            return "generic"

        # 检查 SEVERE_SIGNS 中是否有匹配的词
        for cat in SEVERE_SIGNS.values():
            if self._any_match(tokens, cat, text):
                return "severe"

        # 如果所有类别都没有匹配，返回 "none"
        return None


    # ===================== 通知家人（预留接口） =====================
    async def _call_escalate_family(self, user_id: str, reason: str, severity: str, params: Dict[str, Any]) -> None:
        if self.escalate_family:
            try:
                print(f"[摔倒检测] 步骤12: 通知家人 - 原因={reason}, 严重度={severity}")
                await maybe_await(self.escalate_family(user_id, reason, severity, params))
            except Exception as e:
                print(f"[摔倒检测] 步骤12: 通知家人失败 - {e}")
                print(f"[摔倒检测] 异常类型: {type(e).__name__}")
                print(f"[摔倒检测] 异常详情: {str(e)}")
                print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")
        else:
            print(f"[摔倒检测] 步骤12: 跳过通知家人 - 未配置回调函数，原因={reason}, 严重度={severity}")

    # ===================== JSON 提取 & 会话/状态 & 活跃时间 =====================
    @staticmethod
    def _extract_json_block(s: str) -> dict:
        if not s:
            return {}
        try:
            m = re.search(r'(\{.*?\}|\[.*?\])', s, re.S)
            if not m:
                return {}
            block = m.group(1)
            data = json.loads(block)
            if isinstance(data, dict):
                return data
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
            return {}
        except Exception:
            return {}

    def _get_user_data(self, user_id: str) -> Dict[str, Any]:
        if self.get_user_data and self.save_user_data:
            try:
                return self.get_user_data(user_id) or {}
            except Exception as e:
                print(f"[摔倒检测] _get_user_data(获取用户数据)失败: {e}")
                print(f"[摔倒检测] 异常类型: {type(e).__name__}")
                print(f"[摔倒检测] 异常详情: {str(e)}")
                print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")
        return self._mem_ud.setdefault(user_id, {})

    def _save_user_data(self, user_id: str, user_data: Dict[str, Any]) -> None:
        if self.get_user_data and self.save_user_data:
            try:
                self.save_user_data(user_id, user_data)
                return
            except Exception as e:
                print(f"[摔倒检测] _save_user_data(保存用户数据)失败: {e}")
                print(f"[摔倒检测] 异常类型: {type(e).__name__}")
                print(f"[摔倒检测] 异常详情: {str(e)}")
                print(f"[摔倒检测] 异常堆栈:\n{traceback.format_exc()}")
        self._mem_ud[user_id] = user_data

    def _is_session_active(self, user_data: Dict[str, Any]) -> bool:
        s = user_data.get("fall_session")
        return bool(s and s.get("state") in ("ACTIVE","COLLECT"))

    def is_active(self, user_id: str) -> bool:
        return self._is_session_active(self._get_user_data(user_id))

    def is_fall_detected(self, user_id: str) -> bool:
        """检查是否处于摔倒检测状态，仅从fall_session中获取"""
        user_data = self._get_user_data(user_id)
        session = user_data.get("fall_session", {})
        return bool(session.get("fall_detected", False))

    def set_fall_detected(self, user_id: str, detected: bool = True) -> None:
        """设置摔倒检测状态，仅在fall_session中更新"""
        user_data = self._get_user_data(user_id)
        
        # 仅在fall_session中更新fall_detected状态
        session = user_data.get("fall_session", {})
        if not session:
            # 如果没有fall_session，则创建一个简单的
            session = {"fall_detected": detected}
        else:
            session["fall_detected"] = detected
        
        user_data["fall_session"] = session
        self._save_user_data(user_id, user_data)
        print(f"[摔倒检测] 设置fall_detected状态: 用户{user_id} -> {detected}")

    def get_fall_status(self, user_id: str) -> Dict[str, Any]:
        """获取摔倒检测的完整状态信息"""
        user_data = self._get_user_data(user_id)
        session = user_data.get("fall_session", {})
        # 仅从fall_session中获取fall_detected状态
        fall_detected = session.get("fall_detected", False)
        return {
            "fall_detected": fall_detected,
            "is_active": self._is_session_active(user_data),
            "state": session.get("state", "NONE"),
            "severity": session.get("severity", "unknown"),
            "final_decision": session.get("final_decision", ""),
            "created_ts": session.get("created_ts"),
            "last_user_ts": session.get("last_user_ts")
        }

    def _update_active_time(self, user_id: str) -> None:
        """更新用户活跃时间为当前时间+60秒"""
        user_data = self._get_user_data(user_id)
        user_data["last_active_time"] = int(time.time()) + 60
        print(f"[摔倒检测] 步骤13: 更新用户活跃时间 - 用户{user_id}: {user_data['last_active_time']}")
        self._save_user_data(user_id, user_data)

    def _touch_active(self, user_id: str) -> None:
        user_data = self._get_user_data(user_id)
        user_data["last_active_time"] = int(time.time()) + 60
        self._save_user_data(user_id, user_data)
        print(f"[摔倒检测] 步骤13: 更新活跃时间 -> {user_data['last_active_time']}")

# 允许回调同步/异步两用
async def maybe_await(x):
    if asyncio.iscoroutine(x):
        return await x
    return x
