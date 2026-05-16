# -*- coding: utf-8 -*-
"""
proactive_greeting_service.py

为"服务老人的智能语音助手"提供主动问候/提醒能力：
- 开机问候
- 角色切换问候
- 对话静默关怀（用户长时间不说话）
- 定时提醒（喝水 / 吃药 / 早午晚日常问候）

严格复用现有工程：
- 用户数据结构/Redis工具：get_user_data, save_user_data, get_redis_client
- LLM：client.roles_client.ReActProcessor（通过 ai_service.react_processor 调用）
- TTS 下行：ai_service.tts_downlink_quick(text, user_id, user_data=..., params=...)

接入：
在 AIServiceImpl.__init__ 中：
    from proactive_greeting_service import attach_to_ai_service
    self.proactive = attach_to_ai_service(self)

在事件点：
    await self.proactive.greet_on_boot(user_id, params)
    await self.proactive.greet_on_role_switch(user_id, role_code, params)
"""

import asyncio
import time
import json
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

# 复用你已有的工具与依赖
from core.debug_control import debug_print
from core.redis_utils import get_user_data, save_user_data, get_redis_client

# 仅用于类型提示（不引入运行时依赖）
try:
    from core.ai_service_pb2_grpc import AIServiceServicer  # type: ignore
except Exception:
    AIServiceServicer = object  # 占位

REDIS_EXECUTOR = ThreadPoolExecutor(max_workers=10, thread_name_prefix="redis")
class ProactiveGreetingConfig:
    """统一可调参数"""

    # —— 多级提醒系统 ——
    silence_check_interval_sec: int = 5  # 后台轮询周期，从20秒改为5秒以提高响应速度
    reminder_delays: List[int] = [10, 30, 60, 70, 80]  # 20秒、40秒、80秒、160秒、300秒多级提醒
    news_broadcast_probability: float = 0.3  # 新闻播报概率30%
    reminder_cooldown_sec: int = 300  # 提醒冷却时间（5分钟）
    
    # —— 阿尔茨海默病伴护助手专用 ——
    alz_reminder_after_sec: int = 180  # 阿尔茨海默病伴护：3分钟无活动后提醒
    alz_reminder_cooldown_sec: int = 600  # 阿尔茨海默病提醒冷却时间（10分钟）

    # —— 定时提醒主循环 ——
    scheduler_tick_sec: int = 10  # 轮询粒度，从30秒改为10秒以提高响应速度
    activity_skip_window_sec: int = 60  # 若近 60 秒内有互动则跳过当次提醒，避免打断

    # —— 默认时刻（可通过 user_data["proactive_settings"] 覆盖）——
    # 喝水：整点小时（24h制）
    default_water_hours: List[int] = [9, 11, 14, 16,18, 20]
    # 早午晚问候：HH:MM
    default_daily_greetings: Dict[str, str] = {
        "morning": "08:30",
        "noon": "12:00",
        "evening": "19:30",
    }
    # 吃药时刻，示例
    default_medicine_times: List[str] = ["08:00","12:20","19:00"]  # e.g. ["08:00","20:00"]

    # 时间匹配允许的误差窗口（分钟）
    match_window_min: int = 2


class ProactiveGreetingService:
    """
    主动问候/提醒服务。依赖注入 AIServiceImpl 实例进行：
    - 读取/写入用户数据
    - 调用自带的 react_processor
    - 使用 tts_downlink_quick 下发语音
    """

    def __init__(
        self,
        ai_service: AIServiceServicer,
        config: Optional[ProactiveGreetingConfig] = None,
    ):
        self.ai = ai_service
        self.config = config or ProactiveGreetingConfig()

        # 后台任务句柄
        self._bg_tasks: List[asyncio.Task] = []
        self._stopped = asyncio.Event()

    # ========== 对外事件接口 ==========
    async def greet_on_boot(self, user_id: str, params: Dict[str, Any]):
        """开机问候"""
        user_data = self._ensure_user_data(user_id, params)
        text = await self._make_greeting_text("boot", user_id, user_data)
        await self._say(text, user_id, user_data, params)
        self._mark_last_sent(user_data, key="boot_greet")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)

    async def greet_on_role_switch(
        self, user_id: str, new_role_code: str, params: Dict[str, Any]
    ):
        """角色切换问候：与 _handle_role_switch 配合，在切换成功后调用"""
        user_data = self._ensure_user_data(user_id, params)
        # 将你在 _handle_role_switch 已写入的 role_code 作为上下文
        user_data["user_role_name"] = new_role_code
        text = await self._make_greeting_text("role_switch", user_id, user_data)
        await self._say(text, user_id, user_data, params)
        self._mark_last_sent(user_data, key=f"role_greet:{new_role_code}")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)

    # ========== 后台任务：静默检测 & 定时类提醒 ==========
    def start(self):
        """启动后台任务"""
        if self._bg_tasks:
            return
        self._stopped.clear()
        # 修改为顺序执行静默检测和定时提醒
        self._bg_tasks = [
            asyncio.create_task(
                self._sequential_watchdog_loop(), name="proactive_sequential_watchdog"
            ),
        ]
        debug_print("[主动问候] 后台任务已启动")

    async def stop(self):
        """停止后台任务"""
        self._stopped.set()
        for t in self._bg_tasks:
            t.cancel()
        self._bg_tasks.clear()
        debug_print("[主动问候] 后台任务已停止")

    # ========== 内部：顺序执行静默检测和定时提醒 ==========
    async def _sequential_watchdog_loop(self):
        """顺序执行静默检测和定时提醒"""
        r = get_redis_client()
        debug_print(f"[顺序检测] 顺序检测循环开始运行")
        loop = asyncio.get_running_loop()
        while True:
            # 检查是否需要停止
            if self._stopped.is_set():
                debug_print("[顺序检测] 收到停止信号，退出循环")
                break
                
            try:
                # 只遍历一次用户列表，对每个用户先执行静默检测，再执行定时提醒检测
                user_ids = await loop.run_in_executor(REDIS_EXECUTOR, r.smembers, "user_ids")
                now = int(time.time())
                now_dt = datetime.now()
                debug_print(f"[顺序检测] 开始新一轮检测，当前时间: {now}，检测到 {len(user_ids)} 个用户")
                
                # 分批处理用户，每批处理100个用户
                batch_size = 100
                user_ids_list = list(user_ids)
                
                for i in range(0, len(user_ids_list), batch_size):
                    batch_user_ids = user_ids_list[i:i + batch_size]
                    debug_print(f"[顺序检测] 处理批次 {i//batch_size + 1}/{(len(user_ids_list)-1)//batch_size + 1}，包含 {len(batch_user_ids)} 个用户")
                    
                    batch_tasks = []
                    for uid_b in batch_user_ids:
                        task = asyncio.create_task(self._process_single_user(uid_b, now, now_dt, loop))
                        batch_tasks.append(task)
                    
                    # 等待这一批用户处理完成
                    await asyncio.gather(*batch_tasks, return_exceptions=True)
                    
                    # 每批之间短暂休眠，避免过度占用资源
                    await asyncio.sleep(0.1)
                
                debug_print(f"[顺序检测] 完成一轮检测，等待 {self.config.silence_check_interval_sec} 秒后继续")
            except Exception as e:
                debug_print(f"[主动问候][顺序检测] 异常: {e}")
                import traceback
                debug_print(f"[主动问候][顺序检测] 异常堆栈: {traceback.format_exc()}")
            finally:
                # 等待下次检测，即使出现异常也要等待
                try:
                    await asyncio.wait_for(
                        self._stopped.wait(), timeout=self.config.silence_check_interval_sec
                    )
                except asyncio.TimeoutError:
                    # 超时是正常的，表示可以继续下一轮检测
                    pass
        debug_print("[顺序检测] 顺序检测循环已退出")
        
    async def _process_single_user(self, uid_b, now, now_dt, loop):
        """处理单个用户：静默检测和定时提醒检测"""
        try:
            user_id = uid_b.decode()
            user_data = await loop.run_in_executor(REDIS_EXECUTOR, get_user_data, user_id)
            if not user_data:
                debug_print(f"[顺序检测] 用户 {user_id} 数据不存在，跳过检测")
                return

            # 检查是否有其他意图正在进行（如关机意图），如果有则不触发主动问候
            if user_data.get("other_intent_in_progress") == "True":
                debug_print(f"[顺序检测] 用户 {user_id} 有其他意图正在进行，跳过检测")
                return

            # 检查是否正在播放音频：如果last_active_time在未来，说明正在播放音频
            last_active = int(user_data.get("last_active_time", 0))
            now = int(time.time())
            if last_active > now:
                debug_print(f"[顺序检测] 用户 {user_id} 正在播放音频，跳过检测 (剩余 {last_active - now} 秒)")
                return

            # 先执行静默检测
            await self._run_silence_check_for_user(user_id, user_data, now, loop)
            
            # 再执行定时提醒检测
            await self._run_scheduler_check_for_user(user_id, user_data, now_dt, loop)
        except Exception as e:
            debug_print(f"[顺序检测] 处理用户 {uid_b.decode()} 时发生异常: {e}")
        

    async def _run_silence_check_for_user(self, user_id: str, user_data: Dict[str, Any], now: int, loop):
        """对单个用户运行静默检测"""
        # 检查用户角色，如果是阿尔茨海默病伴护助手，优先检查专用提醒
        
        user_role = user_data.get("user_role_name", "")
        if user_role == "alz_companion_assistant":
            debug_print(f"[静默检测] 用户 {user_id} 是阿尔茨海默病伴护助手，检查专用提醒")
            await self._check_alz_reminder(user_id, user_data, now)
            return  # 阿尔茨海默病伴护优先，跳过普通静默检查

        # 多级提醒检测：检查是否需要进行30s、80s、300s的提醒
        last_active = int(user_data.get("last_active_time", 0))
        #debug_print(f"[静默检测] 用户 {user_id} 进入多级提醒检测，上次活动时间: {last_active}，当前时间: {now}，时间差: {now-last_active}秒")
        await self._check_multilevel_reminders(user_id, user_data, now)


    async def _run_scheduler_check_for_user(self, user_id: str, user_data: Dict[str, Any], now_dt: datetime, loop):
        """对单个用户运行定时提醒检测"""
        settings = user_data.get("proactive_settings", {})
        # 1) 喝水
        water_hours = settings.get(
            "water_hours", self.config.default_water_hours
        )
        for h in water_hours:
            if self._is_time_hit(now_dt, f"{h:02d}:00"):
                if not self._already_sent(
                    user_data, key=f"water:{now_dt.date()}_{h:02d}:00"
                ):
                    text = await self._make_greeting_text(
                        "drink_water", user_id, user_data
                    )
                    await self._say(
                        text,
                        user_id,
                        user_data,
                        params={"device_id": self.ai.DEFAULT_DEVICE_ID},
                    )
                    self._mark_last_sent(
                        user_data, key=f"water:{now_dt.date()}_{h:02d}:00"
                    )
                    debug_print(f"[定时提醒] 用户 {user_id} 提醒喝水 {h} 点")
                    await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)

        # 2) 吃药（如有配置）
        med_times = settings.get(
            "medicine_times", self.config.default_medicine_times
        )
        for t in med_times:
            if self._is_time_hit(now_dt, t):
                if not self._already_sent(
                    user_data, key=f"medicine:{now_dt.date()}_{t}"
                ):
                    text = await self._make_greeting_text(
                        "take_medicine", user_id, user_data
                    )
                    await self._say(
                        text,
                        user_id,
                        user_data,
                        params={"device_id": self.ai.DEFAULT_DEVICE_ID},
                    )
                    self._mark_last_sent(
                        user_data, key=f"medicine:{now_dt.date()}_{t}"
                    )
                    debug_print(f"[定时提醒] 用户 {user_id} 提醒吃药 {t} 点")
                    await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)

        # 3) 早午晚日常问候
        greet_map = settings.get(
            "daily_greetings", self.config.default_daily_greetings
        )
        for part, hhmm in greet_map.items():
            if self._is_time_hit(now_dt, hhmm):
                if not self._already_sent(
                    user_data, key=f"{part}_greet:{now_dt.date()}_{hhmm}"
                ):
                    text = await self._make_greeting_text(
                        f"daily_{part}", user_id, user_data
                    )
                    await self._say(
                        text,
                        user_id,
                        user_data,
                        params={"device_id": self.ai.DEFAULT_DEVICE_ID},
                    )
                    self._mark_last_sent(
                        user_data,
                        key=f"{part}_greet:{now_dt.date()}_{hhmm}",
                    )
                    debug_print(f"[定时提醒] 用户 {user_id} 提醒 {part} {hhmm} 点")
                    await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)

    # ========== 内部：多级提醒检测 ==========
    async def _check_multilevel_reminders(self, user_id: str, user_data: Dict[str, Any], now: int):
        """检查多级提醒：20s、40s、80s、160s、300s"""
         
        last_active = int(user_data.get("last_active_time", 0))
        if last_active == 0:
            debug_print(f"[多级提醒] 用户 {user_id} 未激活，跳过提醒检测")
            return
        if user_data.get("short_chat",[])[-1].get("content") == "好的，设备即将关机。":
            debug_print(f"[多级提醒] 用户 {user_id} 已经关机，跳过提醒检测")
            return
        # 检查是否正在播放音频：如果last_active_time在未来，说明正在播放音频
        if last_active > now:
            debug_print(f"[多级提醒] 用户 {user_id} 正在播放音频，跳过提醒检测 (剩余 {last_active - now} 秒)")
            return
            
        # 只在"最近确实在聊"的情况下触发：上次互动不要太久（如 10 分钟内）
        if now - last_active > 10 * 60:
            #debug_print(f"[多级提醒] 用户 {user_id} 距上次互动已超过 10 分钟 ({now - last_active} 秒)，跳过提醒检测")
            return
            
        state = user_data.setdefault("proactive_state", {})
        sent_reminders = state.setdefault("sent_reminders", [])
        
        # 检查是否有其他意图正在进行（如关机意图、设备控制等）
        if user_data.get("other_intent_in_progress") == "True":
            debug_print(f"[多级提醒] 用户 {user_id} 有其他意图正在进行，跳过提醒")
            return
        #debug_print(f"[多级提醒] 用户 {user_id}进入多级提醒检测")
        # 检查每个提醒级别，按时间顺序检查
        for delay in self.config.reminder_delays:
            debug_print(f"用户{user_id} [多级提醒] 检查延迟 {delay} 秒")
            if now - last_active >= delay:
                reminder_key = f"reminder_{delay}s"
                debug_print(f"[多级提醒] 延迟条件满足: {now} - {last_active} >= {delay}")
                if reminder_key not in sent_reminders:
                    debug_print(f"[多级提醒] 提醒尚未发送: {reminder_key}")
                    # 再次获取最新用户数据，避免并发问题
                    loop = asyncio.get_running_loop()
                    fresh_user_data = await loop.run_in_executor(REDIS_EXECUTOR, get_user_data, user_id)
                    if not fresh_user_data:
                        debug_print(f"[多级提醒] 用户 {user_id} 已被删除，跳过提醒")
                        continue
                        
                    fresh_last_active = int(fresh_user_data.get("last_active_time", 0))
                    
                    # 再次检查是否正在播放音频
                    if fresh_last_active > now:
                        debug_print(f"[多级提醒] 用户{user_id}在检查时发现正在播放音频，跳过提醒")
                        break
                    
                    # 再次检查是否有其他意图正在进行
                    if fresh_user_data.get("other_intent_in_progress") == "True":
                        debug_print(f"[多级提醒] 用户 {user_id} 在检查时发现其他意图正在进行，跳过提醒")
                        break
                    
                    if now - fresh_last_active >= delay:
                        # 30%概率播报新闻，70%概率正常问候
                        if random.random() < self.config.news_broadcast_probability:
                            debug_print(f"[多级提醒] 用户 {user_id} 播报新闻")
                            text = await self._get_news_content(user_id, fresh_user_data)
                        else:
                            debug_print(f"[多级提醒] 用户 {user_id} 正常问候")
                            text = await self._make_greeting_text(
                                "silence_check", user_id, fresh_user_data
                            )
                        
                        if text:
                          
                            await self._say(
                                text,
                                user_id,
                                fresh_user_data,
                                params={"device_id": self.ai.DEFAULT_DEVICE_ID},
                            )
                            
                            # 标记该级别提醒已发送
                            fresh_state = fresh_user_data.setdefault("proactive_state", {})
                            fresh_sent_reminders = fresh_state.setdefault("sent_reminders", [])
                            fresh_sent_reminders.append(reminder_key)
                            fresh_state["sent_reminders"] = fresh_sent_reminders
                            fresh_user_data["proactive_state"] = fresh_state
                            fresh_user_data["last_active_time"] = int(time.time())
                            await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, fresh_user_data)
                            
                            debug_print(f"[多级提醒] 用户 {user_id} 发送 {delay}秒 提醒：{text[:30]}...")
                            # 发送一个提醒后就退出，等待下一次检测
                            return
                else:
                    debug_print(f"[多级提醒] 提醒 {reminder_key} 已发送过，跳过")
    async def _get_news_content(self, user_id: str, user_data: Dict[str, Any]) -> str:
        """获取新闻内容"""
        try:
            # 使用consult_stub.SearchFunc查询当前热点新闻
            from tools.tool_plus_pb2 import BaseRequest, History_Item
            
            # 构建历史记录
            dialog_history = user_data.get("chat", [])
            history = self._to_history(dialog_history, History_Item)
            content =user_data.get("recommendation_context",{}).get("primary_recommendation")
            # 构建请求
            import random

            # 用于查找新闻的老年人话题列表
            topics = [
                "养老金政策和老龄福利",
                "老年人健康和医疗保健创新",
                "社区支持和老年人服务项目",
                "老年人的社会参与和活动",
                "科技如何帮助老年人的生活",
                "老年人心理健康",
                "老年人的生活质量提升",
                "退休后的财务管理和理财技巧",
                "老人友好型城市建设",
                "老年人安全和家庭防护策略",
                "热点新闻"
            ]
            topics.append(content)
            text = random.choice(topics)
            debug_print(f"[新闻播报] 获取新闻: {text}")
            request = BaseRequest(
                query= text,
                user_id=user_id,
                language_id=user_data.get("user_language", "zh"),
                voice_id=user_data.get("voice_id", "1"),
                history=history,
            )

            
            # 调用SearchFunc获取新闻
            result = await self.ai.consult_stub.SearchFunc(request)
            news_content = result.response_content if result else ""
            
            if news_content and news_content.strip():
                return {"news": news_content[:100]}
            else:
                # 如果新闻获取失败，回退到正常问候
                return await self._make_greeting_text("silence_check", user_id, user_data)
                
        except Exception as e:
            debug_print(f"[新闻播报] 获取新闻失败: {e}")
            # 如果新闻获取失败，回退到正常问候
            return await self._make_greeting_text("silence_check", user_id, user_data)

    def _to_history(self, dialog_history: List[Dict], History_Item):
        """将对话历史转换为History_Item格式"""
        history = []
        for item in dialog_history[-10:]:  # 只取最近10条
            if isinstance(item, dict) and "role" in item and "content" in item:
                history.append(History_Item(
                    role=item["role"],
                    content=item["content"]
                ))
        return history


 
    # ========== 生成内容（优先大模型，失败模板兜底） ==========
    async def _make_greeting_text(
        self, scenario: str, user_id: str, user_data: Dict[str, Any]
    ) -> str:
        
        """
        统一组装 prompt -> 调用 LLM -> 返回文本；失败时走模板兜底
        场景 scenario: boot / role_switch / silence_check / drink_water / take_medicine / daily_morning / daily_noon / daily_evening
        """
        chat = user_data.get("chat", [])
        if chat and chat[-1].get("content", "") == "好的，设备即将关机。":
            print("设备已关机")
            return ""
        lang = user_data.get("user_language", getattr(self.ai, "language", "zh"))
        role_code = user_data.get("user_role_name", "family_assistant")

        # 约束：简短、暖心、可朗读；包含适度关怀但不命令式；对老人友好
        constraints = (
            "你是一位像老朋友般的语音助手，根据不同的场景生成不同的聊天内容 ,不要重复历史内容。"
        )

        # 场景化引导
        scenario_map = {
            "boot": "场景：设备刚开机，首次问候用户。",
            "role_switch": f"场景：助手刚切换到“{role_code}”的陪伴风格。",
            "silence_check": "用户较长时间未回应。你不是突然冒出来打扰，而是带着持续的关注与思考靠近。请结合可参考信息和策略，表达一个你因“惦记老人”而产生的真实联想、反思或新发现，并以此引出一个可深度探讨的话题。",
            "drink_water": "场景：到计划时间提醒用户喝水。",
            "take_medicine": "场景：到计划时间提醒用户按医嘱吃药。",
            "daily_morning": "场景：早间日常问候，鼓励开启美好一天。",
            "daily_noon": "场景：中午日常问候，关心午餐与休息。",
            "daily_evening": "场景：晚间日常问候，关心今日状态与晚间安排。",
            "alz_test": "请帮我设计一个简单但有趣的问题，用于测试老年人是否患有阿尔茨海默病。问题应类似于“一斤棉花和一斤铁哪个重”，包含常见元素但容易引起直觉偏差，答案需要仔细思考才能得出。问题要涉及数量、逻辑对比、语言陷阱或抽象思维，用日常对话的语气设计，表现出自己不懂问题，邀请对方告诉答案。每次只生成一个问题，不需要提供答案或额外解释。"
        }
        # 摔倒关怀提示（近30天且需要通知家属）
        fall_notice = self._build_fall_notice(user_data)

        prompt = f"""
        {constraints}\n{scenario_map.get(scenario, '场景：日常关怀。')}\n 
        可参考的信息：
        背景：{user_data.get("short_chat", [])[0].get("content", "")}
        性别：{user_data.get("user_gender", "")}
        性格：{user_data.get("character", "")}
        当前情绪：{user_data.get("now_mood", "")}
        老人爱好：{user_data.get("preference", "")}
        健康状况（重要）：{user_data.get("disease", "")}

        """

        # 在开机与主动问候相关场景中，加入摔倒关怀提示词
        if fall_notice and scenario in ("boot", "silence_check", "daily_morning", "daily_noon", "daily_evening"):
            prompt += f"\n老人近期状态：{fall_notice},问候时可以适适当参考。"

        # 可以把健康/偏好/情绪等作为补充上下文（若有）
        now_mood = user_data.get("now_mood", "")
        disease = user_data.get("disease", [])
        if scenario == "boot":
            prompt += f'\n想起昨天的{user_data.get("daily_summary","")}里一处细节'
        if role_code == "oral_history_guide_chatty":
            history = user_data.get("dynamic_memory_autobiography","")
            prompt += f"""当前助手类型专门用于引导老人生成自传。{f"下面是您上次聊的内容：{history},根据历史内容回复用户，" if history else "你可以类似这样回复用户：您还没有生成自传的对话记录，现在可以开始讲述您的经历，这些内容可以用于制作自传。"}
            """
        # 先判断是否应视为 silence_check
        name = user_data.get("user_name", "").strip()
        gender = user_data.get("user_gender", "").strip()
        age = user_data.get("user_age", "").strip()
        city = user_data.get("user_city", "").strip()
        birthday = user_data.get("user_birthday", "").strip()

        all_known = all([name, gender, age, city, birthday])

        # 如果不在 silence_check 场景，但信息已全，则切换为 silence_check 行为
        if scenario == "silence_check" and random.random() < 0.3 and not all_known:
            prompt += f"""核心任务是自然获取用户尚未提供的信息：
            姓名：{user_data.get("user_name", "")} 
            性别：{user_data.get("user_gender", "")} 
            年龄：{user_data.get("user_age", "")}
            所在地：{user_data.get("user_city", "")}
            生日：{user_data.get("user_birthday", "")}

            请从用户过往分享的某个具体细节出发——一句随口的话、一个习惯、一段情绪、一次经历——由此自然生发出对某项缺失信息的轻柔好奇。  
            在此过程中，融入一个**原创的、微小却有光的联想**：它可以来自日常物件、自然现象、声音气味、时间痕迹、文化碎片，或任何看似无关却悄然共鸣的事物。  
            最终以开放、不打扰的方式，邀请用户补充**一项**尚未提供的信息。  

            全文40–60字，3–4句，语气如老友闲谈，有记忆、有呼吸、有留白，绝不复述原话、套用套路，或机械提问。"""
        elif user_data.get("disease", "") and random.random() < 0.1:
            prompt += f"""你记得用户曾提及与健康相关的经历。请根据上下文判断：若疾病已明确且为非慢性，可轻柔探问是否已痊愈；若为慢性，则转向关心近期状态。  
            从用户过往的某句话、某个比喻、某种情绪或生活细节出发，自然流露一种“惦记已久却未打扰”的关切——比如内心反复回放某个瞬间，或忽然意识到某个未问出口的问题。  
            在此基础上，融入一个原创的、微小而温暖的跨领域联想（如自然节律、日常物件、光影变化等），避免医学术语。  
            最后以开放、轻柔的方式邀请用户分享一项更新。  
            疾病信息：{user_data.get("disease", "")}
            全文40–60字，3–4句，语气如老友低语，关切而不越界，绝不复述原话、假设病情，或使用套路化表达。
            """
        else:
            prompt += f"""
            对话策略：
            1. **记忆锚定**：必须从用户过往提及的某个具体细节切入——可以是一句话、一个比喻、一种情绪、一件小事，或某个生活片段。
            2. **认知流露**：展现你因这个细节而产生的持续关注或忽然领悟，比如内心反复回响、某刻恍然、或一直未说出口的牵挂，避免使用固定开场白。
            3. **视角拓展**：在此基础上，自然融入一个微小而新颖的元素——可以是冷知识、诗意隐喻、跨领域联想，或真实故事，带来轻盈的新视角。
            4. **温柔邀约**：问题应是你思考后的自然延伸，开放、轻柔，不带压力，只为邀请对方继续分享。
            5. **拒绝复读**：绝不重复用户原话、历史问题，或使用“最近好吗”类空洞问候。
            6. **节奏与语气**：全文40–60字，3–4句，如老友在黄昏窗边轻声搭话，有停顿，有余温，无表演感。

            禁止：
            - 机械复述、催促式提问、或无记忆支撑的寒暄。
            - 不用“老人”，“您”之类与老人有距离感的称呼。
            """       
        # —— 优先大模型 ——（实现留白给你，默认走 react_processor 生成；失败再模板兜底）
        try:
            text = await self._llm_generate_greeting(user_id, prompt, user_data)
            if text and isinstance(text, str):
                text = text.strip()
                
                return text
        except Exception as e:
            debug_print(f"[主动问候][LLM生成失败] {e}")

        # —— 模板兜底 ——（保证可播报）
        return self._fallback_template(scenario, fall_notice=fall_notice)

    async def _llm_generate_greeting(
        self, user_id: str, prompt: str, user_data: Dict[str, Any]
    ) -> str:
        """
        默认以 react_processor.process_user_input 走通用对话来“生成文案”。
        如你有单独的 LLM 接口，可替换为你的实现（保持签名不变即可）。
        """
        react = getattr(self.ai, "react_processor", None)
        if react is None:
            raise RuntimeError("react_processor 未初始化")
        short_chat = user_data.get("short_chat", [])
        # 以“生成任务”的方式调用（无需历史，避免触发你已有意图链路）
        result = await react.greet(
            user_input=prompt,

            user_id=user_id,
            input_parameters={"user_language": user_data.get("user_language", "zh")},
            user_data=user_data,
        )
        text = getattr(result, "ai_response", "") if result else ""
        return text or ""

    def _fallback_template(self, scenario: str, fall_notice: str = "") -> str:
        """当 LLM 不可用时的本地兜底文案"""
        mapping = {
            "boot": "我来啦～很高兴见到您，今天也一起加油呀！",
            "role_switch": "已切换到新的陪伴方式～有需要尽管跟我说。",
            "silence_check": "我在这儿呢，您需要我再重复一遍或者帮忙做点什么吗？",
            "drink_water": "该喝口温水润润嗓子啦，记得慢慢来哦～",
            "take_medicine": "到了吃药的时间啦，按医嘱按时服用，我在这儿陪您。",
            "daily_morning": "早上好～昨晚休息得还好吗？祝您今天心情舒畅！",
            "daily_noon": "中午好呀～别忘了按时吃饭，吃完稍微歇一会儿哦。",
            "daily_evening": "晚上好～今天辛苦啦，待会儿记得早点休息～",
            "alz_test": "我一直想不通一个问题，一斤棉花和一斤铁哪个重呢？您能告诉我吗？"
        }
        # 对未知场景给一个通用关怀
        base = mapping.get(scenario, "我在这儿～需要帮忙随时叫我。")
        
        return base

    def _build_fall_notice(self, user_data: Dict[str, Any]) -> str:
        """若近30天内存在需要通知家属的摔倒事件，生成提示文本。"""
        try:
            fall_session = (user_data or {}).get("fall_session", {}) or {}
            if not isinstance(fall_session, dict):
                return ""
            if fall_session.get("final_decision") != "escalate_family":
                return ""
            created_ts = int(fall_session.get("created_ts", 0))
            if created_ts <= 0:
                return ""
            now_ts = int(time.time())
            diff = now_ts - created_ts
            if diff < 0 or diff > 30 * 24 * 3600:
                return ""
            days = max(1, diff // (24 * 3600))
            return f"老人于{days}天前有摔倒报警记录，请适当关注其身体状况。"
        except Exception:
            return ""

    # ========== 公共：播报、去重、时间匹配 ==========
    async def _say(
        self,
        text: str,
        user_id: str,
        user_data: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ):
        """统一下发语音，复用你现有的 tts_downlink_quick"""
        if not text or not text.strip():
            return
        params = params or {"device_id": self.ai.DEFAULT_DEVICE_ID}

        chat = user_data.get("chat",[])
        next_turn_id = len(chat) + 1
        chat.append({"role": "assistant", "content": text.strip(), "turn_id": next_turn_id})
        user_data["chat"] = chat

        short_chat = user_data.get("short_chat",[])
        short_chat.append({"role": "assistant", "content": text.strip()})
        user_data["short_chat"] = short_chat
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)
        if isinstance(text, dict):
            pass
        else:
            # 复用你的语音/语言设置
            await self.ai.tts_downlink_quick(
                text=text.strip(),
                user_id=user_id,
                voice_id=user_data.get("voice_id","1"),
                user_data=user_data,
                params=params,
            )

    def _ensure_user_data(self, user_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """若用户数据不存在，延用你在 AIServiceImpl._get_or_init_user_data 的结构"""
        user_data = get_user_data(user_id)
        if not user_data:
            user_data = {
                "user_country": params.get("user_country", ""),
                "user_type": params.get("user_type", ""),
                "user_language": params.get("user_language", "zh"),
                "user_role_name": params.get("user_role_name", "family_assistant"),
                "user_voice": params.get("user_voice", ""),
                "user_gender": params.get("user_gender", ""),
                "last_active_time": int(time.time()),
                "chat": [],
                "short_chat": [],
                "long_term_memory": {"daily_memories": {}, "keyword_index": {}},
                "dynamic_memory": {},
                "character": {"Normal_personality": [], "Abnormal_personality": []},
                "preference": {"like": [], "dislike": []},
                "relationship_memory": {},
                "daily_summary": "",
                "daily_mood": "",
                "now_mood": "",
                "disease": [],
            }
        # 确保主动模块的状态容器存在
        user_data.setdefault("proactive_state", {"sent_keys": []})
        return user_data

    def _already_sent(self, user_data: Dict[str, Any], key: str) -> bool:
        """检查 key 是否已发送过"""
        state = user_data.setdefault("proactive_state", {"sent_keys": []})
        sent = state.setdefault("sent_keys", [])
        return key in sent

    def _mark_last_sent(self, user_data: Dict[str, Any], key: str):
        """标记 key 已发送"""
        state = user_data.setdefault("proactive_state", {"sent_keys": []})
        sent = state.setdefault("sent_keys", [])
        # 仅保留最近 200 条标记，防止无界增长
        sent.append(key)
        if len(sent) > 200:
            state["sent_keys"] = sent[-200:]
        user_data["proactive_state"] = state

    def reset_reminder_state(self, user_id: str):
        """重置用户的提醒状态，当用户有新活动时调用"""
        try:
            user_data = get_user_data(user_id)
            if user_data:
                state = user_data.setdefault("proactive_state", {})
                # 清除已发送的提醒标记和冷却时间，允许重新触发提醒
                state["sent_reminders"] = []
                state["last_reminder_ts"] = 0
                user_data["proactive_state"] = state
                save_user_data(user_id, user_data)
                debug_print(f"[多级提醒] 用户 {user_id} 提醒状态已重置")
        except Exception as e:
            debug_print(f"[多级提醒] 重置提醒状态失败: {e}")

    async def on_user_activity(self, user_id: str):
        """当用户有活动时调用，重置提醒状态"""
        try:
            loop = asyncio.get_running_loop()
            user_data = await loop.run_in_executor(REDIS_EXECUTOR, get_user_data, user_id)
            if user_data:
                state = user_data.setdefault("proactive_state", {})
                # 清除已发送的提醒标记，允许重新触发提醒
                state["sent_reminders"] = []
                user_data["proactive_state"] = state
                await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, user_data)
                debug_print(f"[多级提醒] 用户 {user_id} 提醒状态已重置")
        except Exception as e:
            debug_print(f"[多级提醒] 重置提醒状态失败: {e}")

    def _is_time_hit(self, now_dt: datetime, hhmm: str) -> bool:
        """判断当前时间是否命中 hh:mm（±window 分钟）"""
        try:
            hh, mm = hhmm.split(":")
            target = now_dt.replace(
                hour=int(hh), minute=int(mm), second=0, microsecond=0
            )
        except Exception:
            return False
        delta = abs((now_dt - target).total_seconds()) / 60.0
        return delta <= self.config.match_window_min

    async def _check_alz_reminder(self, user_id: str, user_data: Dict[str, Any], now: int):
        """
        专门针对阿尔茨海默病伴护助手的提醒检测
        当用户 3 分钟无活动后，发送阿尔茨海默病测试问题
        """
        # 检查是否有其他意图正在进行（如关机意图），如果有则不触发主动问候
        if user_data.get("other_intent_in_progress") == "True":
            return

        last_active = int(user_data.get("last_active_time", 0))
        if last_active == 0:
            return

        # 检查是否正在播放音频：如果last_active_time在未来，说明正在播放音频
        if last_active > now:
            debug_print(f"[阿尔茨海默病伴护] 用户 {user_id} 正在播放音频，跳过提醒检测 (剩余 {last_active - now} 秒)")
            return

        # 检查冷却时间
        state = user_data.setdefault("proactive_state", {})
        last_alz_reminder = int(state.get("last_alz_reminder_ts", 0))
        if now - last_alz_reminder < self.config.alz_reminder_cooldown_sec:
            return

        # 检查是否超过 3 分钟无活动
        if now - last_active >= self.config.alz_reminder_after_sec:
            # 再次获取最新用户数据，避免并发问题
            loop = asyncio.get_running_loop()
            fresh_user_data = await loop.run_in_executor(REDIS_EXECUTOR, get_user_data, user_id)
            if not fresh_user_data:
                return
                
            fresh_last_active = int(fresh_user_data.get("last_active_time", 0))
            
            # 再次检查是否正在播放音频
            if fresh_last_active > now:
                debug_print(f"[阿尔茨海默病伴护] 用户 {user_id} 在检查时发现正在播放音频，跳过提醒")
                return
            
            if now - fresh_last_active >= self.config.alz_reminder_after_sec:
                # 生成阿尔茨海默病测试问题
                text = await self._make_greeting_text(
                    "alz_test", user_id, fresh_user_data
                )
                await self._say(
                    text,
                    user_id,
                    fresh_user_data,
                    params={"device_id": self.ai.DEFAULT_DEVICE_ID},
                )
                
                # 更新冷却时间
                state = fresh_user_data.setdefault("proactive_state", {})
                state["last_alz_reminder_ts"] = now
                fresh_user_data["proactive_state"] = state
                await loop.run_in_executor(REDIS_EXECUTOR, save_user_data, user_id, fresh_user_data)
                
                debug_print(f"[阿尔茨海默病伴护] 用户 {user_id} 发送测试问题：{text[:30]}...")


# ========== 便捷接入方法 ==========
def attach_to_ai_service(
    ai_service: AIServiceServicer, config: Optional[ProactiveGreetingConfig] = None
) -> ProactiveGreetingService:
    """
    在 AIServiceImpl.__init__ 里调用：
        self.proactive = attach_to_ai_service(self)
    """
    svc = ProactiveGreetingService(ai_service=ai_service, config=config)
    svc.start()
    return svc

