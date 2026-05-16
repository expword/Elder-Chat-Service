#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AI服务服务器端
负责接收gRPC请求并处理，将AI系统功能包装为gRPC服务
"""
import traceback

import subprocess
import sys
import time
import uuid
import re
import os
import asyncio
from typing import Dict, Any, List, Optional
import json
import hashlib
import random
from emoji import replace_emoji
from datetime import datetime, timedelta
import grpc
import grpc.aio
import aiohttp
import paho.mqtt.client as mqtt

import aiohttp

from fall_down import FallDownManager, DEFAULT_TRIGGER_PHRASE
from pypinyin import lazy_pinyin, Style

from tools.alarm_pb2 import InfoProcessRequest, InfoProcessResponse
from tools.alarm_pb2_grpc import AlarmServiceStub
from tools.tool_plus_pb2_grpc import ToolServicePlusStub
from tools.tool_plus_pb2 import BaseRequest, History_Item
from tools.cooking_pb2 import CookingRequest, CookingResponse
from tools.cooking_pb2 import History_Item as Cooking_History_Item
from tools.cooking_pb2_grpc import CookingAdvisorStub
from tools.food_safe_pb2 import ConsultRequest
from tools.food_safe_pb2 import History_Item as FoodSafe_History_Item
from tools.food_safe_pb2_grpc import FoodSafetyConsultServiceStub


# 调试工具
from core.debug_control import debug_print

# 生成的pb2文件
from core.ai_service_pb2 import ai_service_pb2_grpc
from core.ai_service_pb2 import ai_service_pb2

# Redis
from core.redis_utils import get_user_data, save_user_data, get_redis_client
from core.config.settings import get_setting

# AI系统核心组件
from client.roles_client import ReActProcessor

# Memory模块（Mem0）
try:
    from mem0 import Memory
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False
    print("警告: mem0模块未安装，记忆功能将被禁用")

# TTS
from core.tools.tts_downlink_manager import (
    TTSDownlinkService,
    TTSConfig,
    TTSRequestWithTaskId,
)
from core.tools.downlink_client import DownlinkClient
from proactive_greeting_service import attach_to_ai_service
from mental_screening import MentalScreening
from proactive_recommendation_system import recommendation_system
os.environ.setdefault("MENTAL_REPORT_DIR", "./data/mental_reports")  # 按 user_id 分目录落盘

class AIServiceImpl(ai_service_pb2_grpc.AIServiceServicer):
    """AI服务gRPC实现"""

    # 统一默认常量，集中管理，避免散落魔法值
    DEFAULT_VOICE_ID = "Chinese (Mandarin)_Gentle_Senior"
    DEFAULT_LANGUAGE = "zh"
    DEFAULT_DEVICE_ID = "179437604591560000"
    DEFAULT_DEVICE_TYPE = "doll"

    def __init__(self):
        """初始化AI服务"""
        # 创建ReAct处理器
        self.react_processor = ReActProcessor()
        
        # 从配置文件读取TTS和Downlink配置
        tts_endpoint = get_setting("tts.endpoint", "192.168.2.130:50051")
        downlink_endpoint = get_setting("tts.downlink_endpoint", "localhost:50055")
        
        self.config = TTSConfig(
            tts_endpoint=tts_endpoint, 
            downlink_endpoint=downlink_endpoint,
            grpc_timeout=30  # gRPC连接超时时间设置为200秒
        )
        self.downlink_client = DownlinkClient(endpoint=downlink_endpoint)

        self.tts_client = TTSDownlinkService(config=self.config)
        self.active_requests: Dict[str, asyncio.Task] = {}

        # gRPC客户端通道与桩（从配置文件读取）
        alarm_service_addr = get_setting("external_services.alarm_service", "192.168.2.119:50054")
        consult_service_addr = get_setting("external_services.consult_service", "192.168.2.119:50053")
        cooking_service_addr = get_setting("external_services.cooking_service", "192.168.2.119:50057")
        food_safe_service_addr = get_setting("external_services.food_safe_service", "192.168.2.119:50056")
        self._connection_initialized = False
        self.alarm_channel = grpc.aio.insecure_channel(alarm_service_addr)
        self.consult_channel = grpc.aio.insecure_channel(consult_service_addr)
        self.cooking_channel = grpc.aio.insecure_channel(cooking_service_addr)
        self.food_safe_channel = grpc.aio.insecure_channel(food_safe_service_addr)

        self.alarm_stub = AlarmServiceStub(self.alarm_channel)
        self.consult_stub = ToolServicePlusStub(self.consult_channel)
        self.cooking_stub = CookingAdvisorStub(self.cooking_channel)
        self.food_safe_stub = FoodSafetyConsultServiceStub(self.food_safe_channel)
        # 问候
        self.proactive = attach_to_ai_service(self)  # 启动后台任务：静默检测 + 定时提醒

        # 心理健康
        # —— 心理筛查引擎（被动评估 + LLM本地落盘）——
       
        self.mental = MentalScreening(
            get_user_data, save_user_data, get_redis_client,
            speak_fn=None,            # 危机词命中时播一句提示self.tts_downlink_quick
            debug_fn=debug_print,
            language_supplier=lambda: self.language,
            mode="passive",                              # 只基于对话，不主动问卷；如需穿插量表可改 "hybrid"
            react_processor=getattr(self, "react_processor", None),  # 有就注入；没有可去掉
        )

        # —— 持续后台任务（已接入的可以保留）——
        loop = asyncio.get_running_loop()
        loop.create_task(self.mental.autostart(interval_sec=3600))             # 周报/排程（每小时）
        loop.create_task(self.mental.mental_monitor_task(interval_min=300))     # 高风险巡检（每30min，橙/红就触发一份报告）
        # —— 新增：心理日报（每天固定时间为所有用户各生成一份 LLM 报告）——
        loop.create_task(self.daily_psych_eval_task(run_hour=2, run_minute=0, max_concurrency=20))
        loop.create_task(self.mental.mental_housekeeper_task(ttl_days=90))     # 本地文件清理（可选）
        

        # 用户默认设置
        self.voice_id = self.DEFAULT_VOICE_ID
        self.language = self.DEFAULT_LANGUAGE
        self.max_history = 10  # 默认对话历史长度
        self.chat = []
        
        # 记忆功能初始化（Mem0）
        self.memory = None
        self.memory_keywords = [
            "刚才", "之前", "刚刚", "过去", "小时候", "曾经", "那时候", "从前", "很多年前",
            "早些时候", "晚些时候", "上次", "那天", "昨日", "昨天", "前天", "上周", "去年",
            "过去的事", "那段时间", "很久以前", "以前", "当年", "那时候的事", "之前说过",
            "记得", "我们提过", "我们聊过", 
            "那件事", "那个问题", "刚说过", "那时候聊过", "某个时刻", "上次的讨论",
            "当初", "之前提过", "还记得", "想起来了", "是不是以前", "提到过", "上次说过",
            "过去的那些", "当初的决定", "之前提到过", "你上次提的", "之前的计划", "刚才的内容",
            "怀念", "回忆", "追忆", "回忆起来", "想起来", "忆起", "过去的画面", "念念不忘",
            "旧事", "旧时光", "早年", "之前聊的", "早些时候聊过", "刚刚提到", "上次",
            "我们聊的", "我们说的", 
        ]
        
        if MEMORY_AVAILABLE:
            try:
                # 从配置文件获取Memory配置
                memory_config = {
                    "llm": {  # 语言模型配置
                        "provider": "azure_openai",
                            "config": {
                                "model": "gpt-4.1-mini",
                                "temperature": 0.1,
                                "max_tokens": 2000,
                                "azure_kwargs": {
                                    "azure_deployment": "gpt-4.1-mini",
                                    "api_version": "2025-01-01-preview",
                                    "azure_endpoint": "https://admin-mb0fue71-eastus2.cognitiveservices.azure.com",
                                    "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
                                }
                            }
                        },
                    "embedder": {  # 文本嵌入配置
                        "provider": "azure_openai",
                        "config": {
                            "model": "text-embedding-3-large",
                            "azure_kwargs": {
                                "dimensions": 1536,
                                "api_version": "2023-05-15",
                                "azure_deployment": "text-embedding-3-large",
                                "azure_endpoint": "https://ai-box-ttt.openai.azure.com",
                                "api_key": os.getenv("AZURE_EMBEDDING_API_KEY", ""),
                            }
                        }
                    },
                    "vector_store": {
                        "provider": "chroma",
                        "config": {
                            "collection_name": "test",
                            "path": "./data/memory_db",  # 修改为家目录下的路径
                        }
                        }
                }

                
                
                self.memory = Memory.from_config(memory_config)
                debug_print("[Memory] 记忆模块初始化成功")
            except Exception as e:
                debug_print(f"[Memory] 记忆模块初始化失败: {e}")
                debug_print(f"[Memory] 异常类型: {type(e).__name__}")
                debug_print(f"[Memory] 异常详情: {str(e)}")
                debug_print(f"[Memory] 异常堆栈:\n{traceback.format_exc()}")
                self.memory = None
        else:
            debug_print("[Memory] mem0模块未安装，记忆功能禁用")

        # ====== 意图配置表（可扩展/可配置） ======
        self.intent_config = {
            # 设备控制
            "device_control": {
                "map": {
                    11: "volume_up",
                    12: "volume_down",
                    13: "volume_max",
                    14: "volume_min",
                    15: "mute",
                    16: "power_off",
                },
                "handler": self._handle_device_control,
            },
            # 角色切换
            "role_switch": {
                "map": {
                   
                    17: "family_assistant",
                    18: "alz_companion_assistant",
                    19: "autobiography_assistant",
                },
                "handler": self._handle_role_switch,
            },
            # 语言切换
            "language_switch": {
                "map": {
                    22: "zh",
                    23: "en",
                    24: "de",
                    25: "es",
                    26: "fr",
                    27: "ja",
                    28: "ko",
                    29: "pt",
                },
                "handler": self._handle_language_switch,
            },
            # 已有意图保持原逻辑
            "special": {  # 闹钟/做菜/食品安全
                "labels": [7, 4, 5],
                "handler": self._handle_special_intents,
            },
            "general": {  # 通用问答/搜索等
                "labels": [0, 1, 3,6],
                "handler": self._handle_general_qa,
            },
        }

        # —— 摔倒流程管理器：落地在独立模块 fall_down.py —— 
        self.fall_mgr = FallDownManager(
            owner=self,  # 关键：让模块内部能直接调用 self.react_processor.process_user_input(...)
            say=lambda text, user_id, params: self.tts_downlink_quick(
                text=text, user_id=user_id,
                voice_id=(get_user_data(user_id) or {}).get("voice_id", self.voice_id),
                user_data=get_user_data(user_id),
                params=params,
            ),
            send_control=lambda user_id, ctrl: self._send_control_command(
                user_id=user_id, control_data=ctrl
            ),
            escalate_family=lambda user_id, reason, severity, params: self._escalate_via_http(
                user_id=user_id,
                reason=reason,
                severity=severity,
                params=params,
            ),
            # 可选：如果你后面接了电话网关再打开
            # dial_phone=lambda phone, tts_text, meta: your_dialer.call(phone, tts_text, meta),
            get_user_data=get_user_data,
            save_user_data=save_user_data,
        )

        # 初始化MQTT客户端
        self._init_mqtt_client()
    
    # ========= 记忆功能相关方法 =========
    
    def _check_memory_trigger(self, user_input: str) -> bool:
        """检查用户输入是否包含记忆触发关键词"""
        if not self.memory:
            return False
        
        user_input_lower = user_input.lower()
        for keyword in self.memory_keywords:
            if keyword in user_input_lower:
                debug_print(f"[Memory] 检测到记忆关键词: '{keyword}'")
                return True
        return False
    
    async def _search_memories(self, query: str, user_id: str, limit: int = 3) -> dict:
        """搜索相关记忆"""
        if not self.memory:
            return {"results": []}
        
        try:
            debug_print(f"[Memory] 开始搜索记忆: query='{query[:50]}...', user_id={user_id}")
            start_time = time.time()
            
            # 调用mem0搜索
            relevant_memories = self.memory.search(query=query, user_id=user_id, limit=limit)
            
            search_duration = time.time() - start_time
            debug_print(f"[Memory] 记忆搜索完成，耗时: {search_duration:.3f}秒，找到 {len(relevant_memories['results'])} 条记忆")
            
            return relevant_memories
        except Exception as e:
            debug_print(f"[Memory] 记忆搜索失败: {e}")
            debug_print(f"[Memory] 异常类型: {type(e).__name__}")
            debug_print(f"[Memory] 异常详情: {str(e)}")
            debug_print(f"[Memory] 异常堆栈:\n{traceback.format_exc()}")
            return {"results": []}
    
    async def _save_conversation_to_memory(self, messages: list, user_id: str) -> None:
        """异步保存对话到记忆数据库，不阻塞"""
        if not self.memory:
            debug_print("[Memory] 无效的 memory 实例，跳过保存")
            return

        async def save_task():
            try:
                debug_print(f"[Memory] 开始保存对话记忆: user_id={user_id}, messages={len(messages)}")
                start_time = time.time()

                # 异步保存对话
                await asyncio.to_thread(self.memory.add, messages, user_id=user_id)

                save_duration = time.time() - start_time
                debug_print(f"[Memory] 对话记忆保存成功，耗时: {save_duration:.3f}秒")
            except Exception as e:
                debug_print(f"[Memory] 对话记忆保存失败: {e}")
                debug_print(f"[Memory] 异常类型: {type(e).__name__}")
                debug_print(f"[Memory] 异常详情: {str(e)}")
                debug_print(f"[Memory] 异常堆栈:\n{traceback.format_exc()}")

        # 使用 asyncio.create_task 创建后台任务
        asyncio.create_task(save_task())
    
    def _build_memory_enhanced_prompt(self, user_input: str, memories: list, base_prompt: str = "") -> str:
        """构建包含记忆信息的增强提示词"""
        if not memories:
            return base_prompt or user_input
        
        # 整理记忆内容
        memories_str = "\n".join(f"- {entry['memory']}" for entry in memories)
        
        # 构建增强提示词
        enhanced_prompt = f"""基于以下相关记忆回答用户问题：

            相关记忆：
            {memories_str}

            用户当前问题：{user_input}

            请结合上述记忆内容，给出准确、有用的回答。如果记忆中没有相关信息，请正常回答。"""
        
        debug_print(f"[Memory] 构建增强提示词，包含 {len(memories)} 条记忆")
        return enhanced_prompt

    def _build_response(
        self,
        request_id: str,
        result: int,
        message: str,
        is_tool_call=False,
        tool_name="",
        tool_params="",
    ):
        return ai_service_pb2.UserMessageResponse(
            result=result,
            message=message,
            request_id=request_id,
            is_tool_call=is_tool_call,
            tool_name=tool_name or "",
            tool_params=tool_params or "",
        )
    

    
    def _is_wake_word(self, text: str) -> bool:
        def to_pinyin_letters(text: str) -> str:
            # 仅取字母，忽略声调与非中文字符
            pys = lazy_pinyin(text, style=Style.NORMAL, errors='ignore')  # ['xiao','ya',...]
            return ''.join(pys)  # 'xiaoya...'
        s = to_pinyin_letters(text).lower()  # 例: 'xiaoyaxiao'
        if not s:
            return False
        i = 0
        has_xiao = False
        while i < len(s):
            if s.startswith('xiao', i):
                has_xiao = True
                i += 4
            elif s.startswith('ya', i):
                i += 2
            else:
                return False
        return has_xiao

    @staticmethod
    def _safe_json_dumps(obj) -> str:
        try:
            return json.dumps(obj, ensure_ascii=False) if obj else ""
        except Exception as e:
            debug_print(f"[gRPC服务端] 工具参数JSON化失败: {e}")
            debug_print(f"[gRPC服务端] 异常类型: {type(e).__name__}")
            debug_print(f"[gRPC服务端] 异常详情: {str(e)}")
            debug_print(f"[gRPC服务端] 异常堆栈:\n{traceback.format_exc()}")
            return ""

    @staticmethod
    def _to_history(dialog_history: List[Dict[str, str]], cls):
        """将通用历史列表转换为不同proto的History_Item类型。
        先过滤掉不满足 List[Dict[str, str]] 要求的条目（必须为 dict，且包含 'role' 和 'content'，两者为 str）。
        """
        if not isinstance(dialog_history, list):
            return []

        filtered = []
        for item in dialog_history:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if isinstance(role, str) and isinstance(content, str):
                filtered.append(item)
        return [cls(role=x["role"], content=x["content"]) for x in filtered]

    def _prepare_user_context(self, user_input, user_id, input_parameters):
        """初始化用户数据 & 会话历史"""
        user_data = self._get_or_init_user_data(user_id, input_parameters)
        dialog_history = self._update_user_data_with_user_input(
            user_data, user_input, user_id
        )
        last_dialogs = user_data.get("chat", [])[-10:]
        
        return user_data, dialog_history, last_dialogs

    async def _recognize_intent(self, user_id, last_chat, user_input, user_data) -> int:
        """调用意图识别模块"""
        import time
        start_time = time.time()
        debug_print(f"[意图识别] 开始识别用户 {user_id} 的意图")
        predicted_label = await self.react_processor.intention_recognition(
            user_id=user_id, dialog_history=last_chat, user_input=user_input, user_data=user_data
        )
        end_time = time.time()
        predicted_label = predicted_label.ai_response
        debug_print(f"[gRPC服务端] 识别意图标签: {predicted_label}")
        debug_print(f"[gRPC服务端] 意图识别耗时: {end_time - start_time:.3f}秒")
        debug_print(f"[意图识别] 意图识别完成，结果为: {predicted_label}")
        return predicted_label

    async def _invoke_ai(self, user_input, user_id, input_parameters, dialog_history):
        user_data = get_user_data(user_id)
        return await self.react_processor.process_user_input(
            user_input=user_input,
            user_id=user_id,
            input_parameters=input_parameters,
            dialog_history=dialog_history,
            user_data=user_data,
        )

    def _finalize_dialog(
        self, user_data, user_input, ai_response, user_id, group_name=None, action=None, predicted_label: int = None
    ):
        """
        更新会话并保存
        """
        user_data = self._update_user_data_with_ai_response(
            user_data, user_input, ai_response, group_name=group_name, action=action, predicted_label=predicted_label
        )

        save_user_data(user_id, user_data)
        
        # 异步保存完整对话到记忆库的逻辑已移动到总结short_chat时进行

    # ========= 对外gRPC接口 =========

    def HealthCheck(self, request, context):
        debug_print(f"接收到健康检查请求: service={request.service}")
        try:
            return ai_service_pb2.HealthCheckResponse(
                status=ai_service_pb2.HealthCheckResponse.ServingStatus.SERVING
            )
        except Exception as e:
            debug_print(f"健康检查失败: {e}")
            debug_print(f"异常类型: {type(e).__name__}")
            debug_print(f"异常详情: {str(e)}")
            debug_print(f"异常堆栈:\n{traceback.format_exc()}")
            return ai_service_pb2.HealthCheckResponse(
                status=ai_service_pb2.HealthCheckResponse.ServingStatus.NOT_SERVING
            )

    async def ProcessUserMessage(self, request, context):
        """
        处理用户消息请求 - 异步版本
        Args:
            request: gRPC请求对象
            context: gRPC上下文
        """
        user_input = request.user_input or "*****救命，老人摔倒了*****"

        user_id = request.user_id
        request_id = request.request_id or str(uuid.uuid4())
        
        # 生命周期控制检查
        if not hasattr(self, '_user_request_timestamps'):
            self._user_request_timestamps = {}
        
        debug_print(
            f"[gRPC服务端] 接收到用户消息 - user_id: {user_id}, request_id: {request_id}, request: {request}"
        )

        input_parameters = {
            "user_id": user_id,
            "request_id": request_id,
            "user_language": request.user_language,
            "user_type": request.user_type,
            "user_country": request.user_country,
            "box_imu_value": request.box_imu_value,
            "box_touch_value": request.box_touch_value,
            "box_battery_value": request.box_battery_value,
            "box_cancel": request.box_cancel,
            "reserved_param_1": request.reserved_param_1,
            "reserved_param_2": request.reserved_param_2,
            "reserved_param_3": request.reserved_param_3,
            "timestamp": request.timestamp,
            # 兼容下游可能读取 device_id 的地方
            "device_id": getattr(request, "user_id", self.DEFAULT_DEVICE_ID),
        }
        # await self.proactive.greet_on_boot(user_id, input_parameters)

        try:
            async def process_request():
                return await self._process_user_message_internal(
                    user_input, user_id, request_id, input_parameters
                )
            task = asyncio.create_task(process_request())
            self.active_requests[request_id] = task

            try:
                result = await task
                return result
            except asyncio.CancelledError:
                debug_print(f"[gRPC服务端] 请求被取消 - request_id: {request_id}")
                return self._build_response(
                    request_id, 0, "请求被取消", is_tool_call=False
                )
            finally:
                self.active_requests.pop(request_id, None)

        except Exception as e:
            debug_print(f"[gRPC服务端] 处理用户消息异常: {e}")
            debug_print(f"[gRPC服务端] 异常类型: {type(e).__name__}")
            debug_print(f"[gRPC服务端] 异常详情: {str(e)}")
            debug_print(f"[gRPC服务端] 异常堆栈:\n{traceback.format_exc()}")
            self.active_requests.pop(request_id, None)
            return self._build_response(
                request_id, 0, f"处理异常: {str(e)}", is_tool_call=False
            )

    async def _process_user_message_internal(
        self,
        user_input: str,
        user_id: str,
        request_id: str,
        input_parameters: Dict[str, Any],
    ):
        try:

            # 创建局部时间记录字典，避免多用户并发问题
            time_stats = {}
            time_stats["用户请求时间"] = time.time()

            current_time = time.time()
            last_request_time = self._user_request_timestamps.get(user_id, 0)
            time_since_last = current_time - last_request_time
            time_since_last1 = current_time - last_request_time 
            lifecycle_seconds = 10.0

            debug_print(f"[流程跟踪] 开始处理用户 {user_id} 的消息，请求ID: {request_id}")
            
            # Wake-word 过滤：仅唤醒称呼时不继续处理
            if self._is_wake_word(user_input):
                debug_print(f"[流程跟踪] 检测到唤醒词，直接返回空响应")
                return self._build_response(request_id, 1, "", is_tool_call=False)

            # Step 1: 初始化数据
            debug_print(f"[流程跟踪] 初始化用户数据和对话历史")
            user_data, dialog_history, last_chat = self._prepare_user_context(
                user_input, user_id, input_parameters
            )


            if user_input == "device startup":
                debug_print(f"[流程跟踪] 检测到设备启动信号，进入启动处理流程")
                return await self._handle_with_tts_fallback(
                request_id=request_id,
                user_input=user_input,
                user_id=user_id,
                input_parameters=input_parameters,
                dialog_history=dialog_history,
                user_data=user_data,
                time_stats=time_stats,
            )
            # >>> 摔倒流程优先接管（会话/锁定/LLM兜底） <<<
            # 检查摔倒触发词
            if user_input == DEFAULT_TRIGGER_PHRASE:
                debug_print(f"[流程跟踪] 检测到摔倒触发词，进入摔倒处理流程")
                print(f"[AI_SERVICE] 检测到摔倒触发词，将在fall_session中设置fall_detected=True")
                res = await self.fall_mgr.on_trigger(user_id, params=input_parameters)
                user_data["fall_session"]["fall_detected"] = True
                user_data["fall_session"]["state"] = "ACTIVE"
                save_user_data(user_id, user_data)
                return self._build_response(request_id, 1, res.get("message", ""), is_tool_call=False)
            debug_print(f'正在处理摔倒检测结果:  {user_data.get("fall_session", {}).get("fall_detected", False)}')
            # 使用fall_mgr的方法获取摔倒检测状态
            if user_data.get("fall_session", {}).get("fall_detected", False):
                debug_print(f"[流程跟踪] 摔倒状态已激活，使用fall_mgr处理用户输入")
                try:
                    print(f"[AI_SERVICE] 摔倒状态激活，调用fall_mgr.on_text处理用户输入: {user_input}")
                    fall_res = await self.fall_mgr.on_text(
                        user_id, user_input, input_parameters,
                        dialog_history=dialog_history,
                        user_data=user_data,
                        tts_stream_callback=None,   # 这里传 None 即可，模块内部已做兼容
                        predicted_label=None,       # 这里传 None 即可
                    )
                    print(f"[AI_SERVICE] fall_mgr.on_text返回结果: {fall_res}")
                    
                    if fall_res.get("handled"):
                        debug_print(f"[流程跟踪] 摔倒检测处理了消息，返回响应")
                        print(f"[AI_SERVICE] 摔倒检测处理了消息，返回响应")
                        return self._build_response(request_id, 1, fall_res.get("message", ""), is_tool_call=False)
                    #return self._build_response(request_id, 1, fall_res.get("message", ""), is_tool_call=False)
                except Exception as e:
                    print(f"[AI_SERVICE] 摔倒检测处理异常: {e}")
                    import traceback
                    traceback.print_exc()
                    
        
            # 设置其他意图正在进行的标志（用于意图9的检查）
            
            time_stats["记忆检查开始时间"] = time.time()
            enhanced_user_input = user_input  # 默认使用原始输入
                                   
            time_stats["意图识别开始时间"] = time.time()
            # 获取 chat_repeat 数据
            chat_repeat_data = user_data.get("chat_repeat", {})
            #预设为聊天意图
            predicted_label = 10
            # 检查 chat_repeat_data 是否为字典，并进行意图8的判断
            if isinstance(chat_repeat_data, dict) and "8" in chat_repeat_data and chat_repeat_data["8"] > 0:
                debug_print(f"********强制执行意图8，value{chat_repeat_data['8']}******\n\n")
                debug_print(f"[流程跟踪] 检测到chat_repeat_data中意图8的标记，直接设置predicted_label为8")
                predicted_label = 8
            elif user_data.get("song_state",{}).get("is_song",False):
                debug_print(f"********强制执行意图0，******\n\n")
                predicted_label = 0
            else:
                # 检查记忆触发条件
                if self._check_memory_trigger(user_input):
                    debug_print(f"[流程跟踪] 触发记忆功能，跳过意图识别")
                    debug_print(f"[Memory] 触发记忆功能，开始搜索相关记忆")
                    
                    # 搜索相关记忆
                    if user_data.get("user_role_name") == "autobiography_assistant":
                        relevant_memories = await self._search_memories(user_input, user_id, limit=2)
                    else:
                        relevant_memories = await self._search_memories(user_input, user_id, limit=20)
                    
                    # 将记忆内容与用户输入合并
                    memories_text = "\n".join([f"记忆: {entry['memory']}" for entry in relevant_memories["results"]])
                    enhanced_user_input = f"用户当前输入: {user_input}\n\n相关历史记忆:\n{memories_text}"
                    
                    debug_print(f"[Memory] 已将 {len(relevant_memories['results'])} 条记忆合并到用户输入中，跳过意图识别直接进入对话处理")
                    
                    # 异步保存当前对话到记忆库（不阻塞主流程）
                    conversation_messages = [
                        {"role": "user", "content": user_input}
                    ]
                    # 记录跳过意图识别的时间点
                    time_stats["记忆检查结束时间"] = time.time()
                    time_stats["LLM开始推理"] = time.time()
                    
                    # 直接进入_handle_with_tts_fallback处理，跳过意图识别
                    self._user_request_timestamps[user_id] = current_time
                    debug_print(f"[流程跟踪] 跳过意图识别，直接进入对话处理")
                    return await self._handle_with_tts_fallback(
                        request_id=request_id,
                        user_input=enhanced_user_input,  # 使用增强后的输入
                        user_id=user_id,
                        input_parameters=input_parameters,
                        dialog_history=dialog_history,
                        user_data=user_data,
                        time_stats=time_stats,
                        predicted_label=10
                    )
                else:
                    # 如果没有触发记忆功能，启动意图识别任务但不等待结果
                    debug_print(f"[流程跟踪] 启动异步意图识别任务")
                    intent_task = asyncio.create_task(self._recognize_intent(
                        user_id, last_chat, user_input, user_data
                    ))
                    debug_print(f"[gRPC服务端] 启动意图识别任务")

            # time_stats["意图识别结束时间"] = time.time()
            # 记录请求下发到首次推理返回的开始时间
            time_stats["LLM开始推理"] = time.time()
            
            
            
            # 其他：fallback + TTS
            # 将time_stats传递给_handle_with_tts_fallback方法
            self._user_request_timestamps[user_id] = current_time
            
            # 启动流式推理但暂不下发内容
            if predicted_label not in [8, 0]:
                debug_print(f"[流程跟踪] 启动流式推理任务")
                streaming_task = asyncio.create_task(self._handle_with_tts_fallback(
                    request_id=request_id,
                    user_input=user_input,
                    user_id=user_id,
                    input_parameters=input_parameters,
                    dialog_history=dialog_history,
                    user_data=user_data,
                    time_stats=time_stats,
                    intent_task=intent_task if 'intent_task' in locals() else None,
                ))
                
            # 等待意图识别完成
            if 'intent_task' in locals():
                debug_print(f"[流程跟踪] 等待意图识别完成")
                predicted_label = await intent_task
                time_stats["意图识别结束时间"] = time.time()
                debug_print(f"[gRPC服务端] 意图识别完成，耗时: {time_stats['意图识别结束时间'] - time_stats['意图识别开始时间']:.3f}秒")
                debug_print(f"[流程跟踪] 意图识别结果: {predicted_label}")
                
                # 如果意图不是10，需要取消流式推理任务
                if predicted_label != 10:
                    debug_print(f"[流程跟踪] 意图不是10，取消流式推理任务")
                    if not streaming_task.done():
                        # 取消流式推理任务
                        streaming_task.cancel()
                        try:
                            await streaming_task
                        except asyncio.CancelledError:
                            debug_print("[gRPC服务端] 流式推理任务已取消")
            else:
                debug_print(f"[流程跟踪] 同步执行意图识别")
                if predicted_label not in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57]:
                    predicted_label = await self._recognize_intent(
                        user_id, last_chat, user_input, user_data
                    )
                time_stats["意图识别结束时间"] = time.time()
                debug_print(f"[gRPC服务端] 意图识别完成，耗时: {time_stats['意图识别结束时间'] - time_stats['意图识别开始时间']:.3f}秒")
                debug_print(f"[流程跟踪] 提前意图识别结果: {predicted_label}")
            # 根据意图标签处理结果
            # 先检查三类新增：设备控制 / 角色切换 / 语言切换
            # —— 推荐系统学习用户偏好 ——
            if user_data["user_role_name"] == "family_assistant" and predicted_label == 10:
                debug_print(f"[流程跟踪] 学习用户偏好")
                try:
                    await self._learn_user_preferences(user_input, user_id)
                except Exception as e:
                    debug_print(f"[推荐系统] 学习用户偏好异常: {e}")
            for group_name in ("device_control", "role_switch", "language_switch"):
                group = self.intent_config[group_name]
                intent_map = group.get("map", {})
                if predicted_label in intent_map:
                    action = intent_map[predicted_label]
                    debug_print(f"[流程跟踪] 命中 {group_name} 意图，执行相应处理")
                    debug_print(f"[意图映射] 命中 {group_name} -> {action}")
                    msg = await group["handler"](
                        action,
                        predicted_label,
                        user_input,
                        user_data,
                        user_id,
                        input_parameters,
                    )
                    if group_name == "role_switch":
                        debug_print(f"[流程跟踪] 角色切换处理完成，进入TTS回退处理")
                        return await self._handle_with_tts_fallback(
                        
                        request_id=request_id,
                        user_input=f"介绍你是什么助手，有什么功能，并且承接上文",
                        user_id=user_id,
                        input_parameters=input_parameters,
                        dialog_history=dialog_history,
                        user_data=user_data,
                        time_stats=time_stats,
                        group_name=group_name,
                        action=action,
                        predicted_label=predicted_label,
                    )
                    else:
                        debug_print(f"[流程跟踪] 执行对话记录更新")
                        self._finalize_dialog(
                            user_data, user_input, msg, user_id, group_name, action
                        )

                        return self._build_response(request_id, 1, msg, is_tool_call=False)
            # 再按原有分类处理：special / general
            if predicted_label in self.intent_config["special"]["labels"]:
                msg = await self.intent_config["special"]["handler"](
                    predicted_label,
                    user_input,
                    user_id,
                    input_parameters,
                    dialog_history,
                    user_data,
                )

                # 修复：检查msg是否为字符串，如果不是则提取内容
                if hasattr(msg, 'message'):
                    msg_content = msg.message
                elif isinstance(msg, str):
                    msg_content = msg
                else:
                    msg_content = str(msg)
                    
                self._finalize_dialog(user_data, user_input, msg_content[:100], user_id, predicted_label=predicted_label)
                self._user_request_timestamps[user_id] = current_time
                return self._build_response(request_id, 1, msg_content, is_tool_call=False)

            elif predicted_label in self.intent_config["general"]["labels"]:
                msg = await self.intent_config["general"]["handler"](
                    predicted_label,
                    user_input,
                    user_id,
                    input_parameters,
                    dialog_history,
                    user_data,
                )
                self._user_request_timestamps[user_id] = current_time
                # 修复：检查msg是否为字符串，如果不是则提取内容
                if hasattr(msg, 'message'):
                    msg_content = msg.message
                elif isinstance(msg, str):
                    msg_content = msg
                else:
                    msg_content = str(msg)
                self._finalize_dialog(user_data, user_input, msg_content[:100], user_id, predicted_label=predicted_label)
              
                return self._build_response(request_id, 1, msg_content, is_tool_call=True)


            elif predicted_label == 8:
                debug_print(f"[流程跟踪] 命中意图8，处理自传相关操作")
                repeat = user_data.get("chat_repeat",{})
                text = user_data.get("autobio_outputs", {}).get("chapters_md","")    
                if repeat.get("8",0) > 0:
                         
                    # 临时设置gRPC连接超时时间为200秒
                    original_grpc_timeout = self.config.grpc_timeout
                    
                    self.config.grpc_timeout = len(text)//150 * 15
                    try:
                        debug_print(f"[流程跟踪] 继续朗读自传内容")
                        return await self._handle_with_tts_fallback(
                            request_id=request_id,
                            user_input=user_input,
                            user_id=user_id,
                            input_parameters=input_parameters,
                            dialog_history=dialog_history,
                            user_data=user_data,
                            time_stats=time_stats,
                            predicted_label=predicted_label,
                        )
                    finally:
                        # 恢复原来的gRPC连接超时时间
                        self.config.grpc_timeout = original_grpc_timeout
                        repeat["8"] = repeat["8"] - 1
                        user_data["chat_repeat"] = repeat
                        save_user_data(user_id, user_data)

                else:
                    if text:
                        repeat["8"] = 2
                        user_data["chat_repeat"] = repeat
                        save_user_data(user_id, user_data)
                        chapters = user_data.get("autobio_outputs",{}).get("outline",{}).get("chapters",[])
                        titles = [chapter["title"] for chapter in chapters]
                        read_text = f"现在自传一共有{len(titles)}个章节，分别是{', '.join(titles)}。你想听哪个部分呢？"
                    else:
                        read_text = "您当前还没有自传内容哦。"
                    await self.tts_downlink_quick(
                                text=read_text,
                                user_id=user_id,
                                voice_id=user_data.get("voice_id", self.voice_id),
                                user_data=user_data,
                                params=input_parameters,
                            )
                    self._finalize_dialog(user_data, user_input, read_text, user_id, predicted_label = 8)       
                    return self._build_response(request_id, 1, read_text, is_tool_call=False)
                    

            
            elif predicted_label == 9:
                debug_print(f"[流程跟踪] 命中意图9，处理混沌聊天")
                self._user_request_timestamps[user_id] = current_time
                user_data["chaos_chat"].append({"role": "user", "content": user_input})
                if len(user_data["chaos_chat"]) >= 5:
                    user_input = user_data["chaos_chat"]
                    user_data["chaos_chat"] = []
                    save_user_data(user_id, user_data)
                    debug_print(f"[流程跟踪] 混沌聊天达到5条，进入TTS回退处理")
                    return await self._handle_with_tts_fallback(                       
                        request_id=request_id,
                        user_input=f"{user_input}",
                        user_id=user_id,
                        input_parameters=input_parameters,
                        dialog_history=dialog_history,
                        user_data=user_data,
                        time_stats=time_stats,
                        predicted_label=predicted_label,
                    )

                else:
                    no_understand_sentences = [
                        "哎呀，不好意思，我好像还没完全明白你的意思，可以再说得明白点不？",
                        "让我想想……嗯，我好像有点没理解到位，再给我解释一下呗~",
                        "啊？等等，我还没反应过来，再跟我说一遍好不啦？",
                        "别急别急，我有点懵了，能不能再告诉我一次？这次我肯定仔细听！",
                        "哎呦，不好意思啊，我这会儿有点乱套了，能不能再帮我捋一捋？",
                        "好像有点复杂，让我理理头绪，你能再说清楚点吗？",
                        "抱歉抱歉，我脑袋一团浆糊了，能不能再耐心说一下？谢啦！",
                        "欸，我怎么感觉好像没听懂呢……能不能再帮我讲讲细节呀？",
                        "哎呀，这回是真的绕住我了，再给我解释得明白点呗？",
                        "呃，听着是听着了，但我好像还没整明白，你能再跟我说一次吗？",
                        "咦？我怎么有点迷糊了，可以再说得清楚一点吗？",
                        "这句话我有点没琢磨过来，你再帮我多说两句吧？",
                        "嗯？你这意思好像挺深奥，我需要再听一遍才能搞明白！",
                        "脑袋有点转不过弯了，方便再多解释一下吗？",
                        "现在有点糊涂了，你能再顺顺思路跟我讲一下吗？",
                        "唔，我有点没跟上，麻烦再细一点说明一下吧？",
                        "欸，我是不是误解了呀？你要不给我再讲仔细点？",
                        "哇，这个信息有点多，我脑子卡了一下，能不能再分开讲讲？",
                        "我感觉有点绕弯子了，你直白点跟我说是不是好些~？",
                        "等等等等，我这还没弄明白，再跟我详细说明一下吧！"
                    ]

                    await self.tts_downlink_quick(
                        text=random.choice(no_understand_sentences),
                        user_id=user_id,
                        voice_id=user_data.get("voice_id", self.voice_id),
                        user_data=user_data,
                        params=input_parameters,
                    )
                    self._user_request_timestamps[user_id] = current_time

                    return self._build_response(request_id, 1, "", is_tool_call=False)

            # 如果意图识别结果是10，等待流式推理完成并返回结果
            if predicted_label == 10:
                debug_print(f"[流程跟踪] 意图识别结果为10，等待流式推理完成")
                return await streaming_task
            else:
                # 对于其他意图，直接返回空响应
                debug_print(f"[流程跟踪] 意图识别结果不为10，直接返回空响应")
                return self._build_response(request_id, 1, "", is_tool_call=False)

        except Exception as e:
            debug_print(f"[gRPC服务端] 异常类型: {type(e).__name__}")
            debug_print(f"[gRPC服务端] 异常详情: {e}")
            debug_print(f"[gRPC服务端] 异常堆栈:\n{traceback.format_exc()}")
            # 异常情况下也重置标志
            user_data["other_intent_in_progress"] = "False"
            save_user_data(user_id, user_data)
            return self._build_response(request_id, 0, str(e), is_tool_call=False)
        finally:
            # 确保time_stats存在
            if 'time_stats' not in locals():
                time_stats = {}
            # 记录请求结束时间
            time_stats["用户请求结束时间"] = time.time()

            # 计算并打印时间统计
            stages = [
                ('意图识别',      '意图识别开始时间', '意图识别结束时间'),
                ('请求下发到首次推理返回', '用户请求时间',   'LLM推理结束'),
                ('首次推理返回耗时',     'LLM开始推理',    '首包时间'),
                ('请求到首包总耗时',     '用户请求时间',    '第一次downlink=2开始'),
                ('第一次tts_downlink(final=2)耗时', '用户请求时间', '第一次downlink=2结束'),
                ('tts_downlink(final=2)总耗时', 'downlink=2开始', 'downlink=2结束'),
                ('总请求',       '用户请求时间',      '用户请求结束时间'),
            ]

            for name, start_key, end_key in stages:
                start = time_stats.get(start_key)
                end = time_stats.get(end_key)
                if start is not None and end is not None:
                    cost = end - start
                    print(f"{name}:")
                    print(f"  开始时间 = {start}")
                    print(f"  结束时间 = {end}")
                    print(f"  耗时     = {cost:.3f} 秒\n")
                else:
                    print(f"{name}: 缺少数据\n")

    # ========= 各类意图处理 =========
    async def _handle_device_control(
        self,
        action: str,
        label: int,
        user_input: str,
        user_data: Dict[str, Any],
        user_id: str,
        params: Dict[str, Any],
    ) -> str:
        """
        设备控制（仅下发，不维护本地状态）：
        - 支持：volume_up / volume_down / volume_max / volume_min / power_off / sleep
        - 不支持：mute（当前协议未提供）
        """
        # 记录开始时间
        start_time = time.time()
        debug_print(
            f"[设备控制] action={action}, label={label}, user_input={user_input}, 开始时间={start_time}"
        )


        # 仅用下发映射（注意字段名为 'vlue'）
        control_mapping = {
            "volume_max": {"type": "0", "vlue": "++"},  # 音量最大
            "volume_up": {"type": "0", "vlue": "+"},  # 音量增加
            "volume_down": {"type": "0", "vlue": "-"},  # 音量减小
            "volume_min": {"type": "0", "vlue": "--"},  # 音量最小
            "power_off": {"type": "1", "vlue": ""},  # 关机
            "mute": {"type": "3", "vlue": ""},  # 休眠/待机
        }

        # 应答文案
        reply_text = {
            "volume_max": "好的，音量已调到最大。",
            "volume_up": "好的，我已把音量调大。",
            "volume_down": "好的，我已把音量调小。",
            "volume_min": "好的，音量已调到最小。",
            "power_off": "好的，设备即将关机。",
            "mute": "好的，设备已进入待机/休眠模式。",
        }

        control_data = control_mapping.get(action)
        
        if not control_data:
            return "抱歉，暂不支持该控制指令。"
        try:
            # 记录指令下发前时间
            before_command_time = time.time()
                    # 记录tts_downlink_quick开始时间
            tts_start_time = time.time()
            
            
            ok = await self._send_control_command(
                user_id=user_id, control_data=control_data
            )
            
            # 记录指令下发后时间
            after_command_time = time.time()
            debug_print(
                f"[设备控制] 指令下发耗时: {after_command_time - before_command_time:.3f}秒"
            )
            debug_print(
                f"[设备控制] 从接收请求到下发指令总耗时: {after_command_time - start_time:.3f}秒"
            )
        except Exception as e:
            debug_print(f"[设备控制] 下发异常: {e}")
            debug_print(f"[设备控制] 异常类型: {type(e).__name__}")
            debug_print(f"[设备控制] 异常详情: {str(e)}")
            debug_print(f"[设备控制] 异常堆栈:\n{traceback.format_exc()}")
            ok = False


        # 记录tts_downlink_quick结束时间
        tts_end_time = time.time()

        debug_print(
            f"[设备控制] tts_downlink_quick执行耗时: {tts_end_time - tts_start_time:.3f}秒"
        )
        if ok:
            return f"{reply_text.get(action, '已执行。')}"
        else:
            return f"{reply_text.get(action, '已执行。')}（但设备指令发送失败，请稍后重试）"

    async def _handle_role_switch(
        self,
        role_code: str,
        label: int,
        user_input: str,
        user_data: Dict[str, Any],
        user_id: str,
        params: Dict[str, Any],
    ) -> str:
        """
        角色切换：
          - family / friend / encyclopedia / memory / assistant
        将当前角色写入 user_data['user_role_name']，兼容你已有字段。
        """
        # 记录开始时间
        start_time = time.time()
        role_name_map = {
            "alz_companion_assistant": "",
            "family_assistant": "家人型",
            "autobiography_assistant": "自传型",
            
        }
        user_data = self._get_or_init_user_data(user_id, params)

        new_role = role_name_map.get(role_code, role_code)
        
        prev_role = user_data.get("user_role_name", "")

        debug_print(f"[角色切换] from={prev_role} to={new_role} (code={role_code}), 开始时间={start_time}")
        user_data["user_role_name"] = role_code
        save_user_data(user_id, user_data)

        # 记录指令下发前时间
        before_command_time = time.time()
        #await self.proactive.greet_on_role_switch(user_id, new_role, params)
        # 记录指令下发后时间
        after_command_time = time.time()
        debug_print(
            f"[角色切换] 指令下发耗时: {after_command_time - before_command_time:.3f}秒"
        )
        debug_print(
            f"[角色切换] 从接收请求到下发指令总耗时: {after_command_time - start_time:.3f}秒"
        )
        
        
        return f"已切换为{new_role}助手～"

    async def _handle_language_switch(
        self,
        lang_code: str,
        label: int,
        user_input: str,
        user_data: Dict[str, Any],
        user_id: str,
        params: Dict[str, Any],
    ) -> str:
        """
        语言切换：
          - zh/en/de/es/fr/ja/ko/pt
        同步修改 self.language 与 user_data['user_language']，TTS将使用该语言。
        """
        # 记录开始时间
        start_time = time.time()
        lang_name_map = {
            "zh": "中文",
            "en": "English",
            "de": "Deutsch",
            "es": "Español",
            "fr": "Français",
            "ja": "日本語",
            "ko": "한국어",
            "pt": "Português",
        }
        prev_lang = user_data.get("user_language", self.language)
        self.language = lang_code
        debug_print(user_data["user_language"])

        debug_print(f"[语言切换] from={prev_lang} to={lang_code}, 开始时间={start_time}")

        # 返回一句简短确认（尽量用目标语言）
        confirm_in_target = {
            "zh": "好的，后续将使用中文与您交流。",
            "en": "OK, I will use English from now on.",
            "de": "Alles klar, ich werde ab jetzt Deutsch verwenden.",
            "es": "De acuerdo, usaré español a partir de ahora.",
            "fr": "D'accord, j'utiliserai le français à partir de maintenant.",
            "ja": "了解しました。これからは日本語で話します。",
            "ko": "알겠습니다. 이제부터 한국어로 대화하겠습니다.",
            "pt": "Certo, passarei a usar português a partir de agora.",
        }
        # 记录指令下发前时间（语言切换中tts_downlink_quick即为下发指令）
        before_command_time = time.time()
        # 记录tts_downlink_quick開始时间
        tts_start_time = time.time()
        await self.tts_downlink_quick(
            text=confirm_in_target.get(
                lang_code,
                f"Language switched to {lang_name_map.get(lang_code, lang_code)}.",
            ),
            user_id=user_id,
            voice_id=user_data.get("voice_id", self.voice_id),
            user_data=user_data,
            params=params,
        )
        # 记录tts_downlink_quick结束时间
        tts_end_time = time.time()
        debug_print(
            f"[语言切换] tts_downlink_quick执行耗时: {tts_end_time - tts_start_time:.3f}秒"
        )
        debug_print(
            f"[语言切换] 从接收请求到下发指令总耗时: {tts_end_time - start_time:.3f}秒"
        )

        return confirm_in_target.get(
            lang_code,
            f"Language switched to {lang_name_map.get(lang_code, lang_code)}.",
        )

    async def _handle_special_intents(
        self, label, user_input, user_id, params, dialog_history, user_data
    ):
        """
        处理闹钟、做菜、食品安全等特殊需求
        label: 8=闹钟, 4=做菜咨询, 5=食品安全
        """
        # 统一原始历史为通用proto History_Item
        history_common = self._to_history(dialog_history, History_Item)

        # 标记处理进行中，避免主动问候打断


        if label == 7:
            request = InfoProcessRequest(
                user_id=user_id,
                user_input=user_input,
                language_id=params["user_language"],
                voice_id=int("2" if user_data.get("voice_id", self.voice_id) == "Chinese (Mandarin)_Gentle_Senior" else "3"),
                user_type=params["user_type"],
            )
            
            result = await self.alarm_stub.InfoProcess(request)
            return result.msg


        if label == 4:  # 做菜咨询
            cooking_history = [
                Cooking_History_Item(role=x.role, content=x.content)
                for x in history_common
            ]
            request = CookingRequest(
                user_id=user_id,
                user_voice=user_data.get("voice_id", self.voice_id),
                user_input=user_input,
                conversation_history=cooking_history,
                user_type=params["user_type"],
                user_language=params["user_language"],
            )

            result = await self.cooking_stub.GetCookingAdvice(request)
            return result.msg


        if label == 5:  # 食品安全
            foodsafe_history = [
                FoodSafe_History_Item(role=x.role, content=x.content)
                for x in history_common
            ]
            request = ConsultRequest(
                user_id=user_id,
                user_voice=user_data.get("voice_id", self.voice_id),
                user_input=user_input,
                conversation_history=foodsafe_history,
                user_type=params["user_type"],
                user_language=params["user_language"],
            )
        
            result = await self.food_safe_stub.Consult(request)
            return result.data.answer





    async def _handle_general_qa(
        self, label, user_input, user_id, params, dialog_history, user_data
    ):
        """
        处理通用问答（包括患者咨询、搜索等）
        label: 0=AudioFunc, 1=MedicalChat, 其他 => SearchFunc
        """
        disease = user_data.get("disease", "")
        diseases = ""
        for i in disease:
            diseases += i.get("name", "")+","

        dialog_history.append({
            "role":"user",
            "content":diseases
            }      
        )
        history = self._to_history(dialog_history, History_Item)       
        request = BaseRequest(
            query=user_input,
            user_id=user_id,
            language_id=params["user_language"],
            voice_id = user_data.get("voice_id", self.voice_id),
            history=history,
        )
        possible_texts = [
        "好的，请稍等。",
        "明白了，马上为您准备。",
        "收到，请稍候。",
        "好的，正在处理。",
        "这就去找找",
        "我这就去找找看",
        "那您等待一下哦。"
        ]
        text_to_speak = random.choice(possible_texts)
        is_song = user_data.get("song_state",{}).get("is_song",0)

        
        if label == 0 and is_song == 0:  # AudioFunc 播放音乐
            user_data["song_state"] = {"is_song": 1}
            debug_print(user_data["song_state"])
            save_user_data(user_id, user_data)
            await self.tts_downlink_quick(
                text=text_to_speak,
                user_id=user_id,
                voice_id=user_data.get("voice_id", self.voice_id),
                user_data=user_data,
                params=params,
            )

            result = await self.consult_stub.AudioFunc(request)

            # === 新增: 延迟主动问候触发 ===
            response_content = getattr(result, "response_content", "0")
            debug_print(f"response_content: {response_content}")
            if response_content == "0":
              
                user_data["song_state"] = {"is_song": 0}
                debug_print(user_data["song_state"])
                save_user_data(user_id, user_data)
         
            return result.response_content
        elif label == 0 and is_song == 1:
            debug_print("[AudioFunc] 音频模式...")
            
            # 音频仍在播放中
            # result值: 0=和播放音频无关的消息, 1=暂停/继续播放, 2=播放其他歌曲, 3=停止音频
            # 这里需要根据实际的判断逻辑来确定result的值
            result = await self.react_processor.audio_control(user_id, user_input,dialog_history)               
            result = result.ai_response
            if result == 0:
                debug_print("[AudioFunc] 与音频无关的消息...")
                # 与播放音频无关的消息，直接返回空响应
                return ""
            elif result == 1:
                debug_print("[AudioFunc] 暂停/继续播放...")
                # 暂停或继续播放，直接调用AudioFunc
                result = await self.consult_stub.AudioFunc(request)
                response_content = getattr(result, "response_content", "0")
                debug_print(f"response_content: {response_content}")
                if response_content == "0":
                    
                    user_data["song_state"] = {"is_song": 0}
                    save_user_data(user_id, user_data)
                return result.response_content
            elif result == 2:
                debug_print("[AudioFunc] 播放其他歌曲...")
                # 播放其他歌曲，需要重置播放时间
                
                
                result = await self.consult_stub.AudioFunc(request)
                response_content = getattr(result, "response_content", "0")
                debug_print(f"response_content: {response_content}")
                if response_content == "0":
                    
                    user_data["song_state"] = {"is_song": 0}
                    save_user_data(user_id, user_data)
                return result.response_content
            elif result in [4, 5,6,7,8]:
                # 仅用下发映射（注意字段名为 'vlue'）
                control_mapping = {
                    "4": {"type": "0", "vlue": "++"},  # 音量最大
                    "6": {"type": "0", "vlue": "+"},  # 音量增加
                    "7": {"type": "0", "vlue": "-"},  # 音量减小
                    "5": {"type": "0", "vlue": "--"},  # 音量最小
                    "8": {"type": "1", "vlue": ""},  # 关机
                }
                
                control_data = control_mapping.get(str(result))
                debug_print(f"[AudioFunc] 音量控制: {control_data}")
                await self._send_control_command(
                        user_id=user_id, control_data=control_data
                    )
                return control_data
            else:
                result = await self.consult_stub.AudioFunc(request)
                user_data["song_state"] = {"is_song": 0}
                save_user_data(user_id, user_data)
                debug_print("[AudioFunc] 停止音频...")
                # 当int(time.time())大于user_data["last_active_time"]的时候也等于停止音频
                

                return "音乐已停止"              
        elif label == 1:            
            result = await self.consult_stub.MedicalChat(request)
        elif label == 6:

            result = await self.consult_stub.LawChat(request)
        else:
            await self.tts_downlink_quick(
                text=text_to_speak,
                user_id=user_id,
                voice_id=user_data.get("voice_id", self.voice_id),
                user_data=user_data,
                params=params,
            )
            result = await self.consult_stub.SearchFunc(request)       
        return result.response_content

    async def _handle_with_tts_fallback(
        self,     
        request_id: str,
        user_input: str,
        user_id: str,
        input_parameters: Dict[str, Any],
        dialog_history: List[Dict[str, str]],
        user_data: dict,
        time_stats: Dict[str, float],  # 添加time_stats参数
        group_name = None,
        action = None,
        predicted_label = None,
        intent_task = None,

    ):
        """
        统一的 fallback + TTS 流式输出流程，避免重复代码
        """
        def clean_text(text: str) -> str:
            # 去掉 * 号
            text = text.replace("*", "")
            # 用 emoji 库删除所有 emoji 表情
            text = replace_emoji(text, replace='')
            return text.strip()
                
        opening_fillers = [
            # 单音/短停顿
            "嗯…", "呃…", "哦…", 

            # 感叹/语气
            "唉…", "哎呀…", 

            # 句首缓冲
             "嗯嗯…",  
        ]


        def add_opening_filler(text: str="", prob: float = 0.3) -> str:
            """
            随机在开头加一个语气词，默认 40% 概率
            """
            if random.random() < prob:
                return random.choice(opening_fillers) + text
            return text

        
        PUNCTUATION = ("。", "！", "？", ".", "!", "?","，","、","；","~")   
        buffer_str = ""
        begin = add_opening_filler()
        # 生成 task_id
        # 使用传入的time_stats
        self._time_stats = time_stats  # 保存到实例属性供回调使用
        if 'LLM开始推理' in time_stats:
                time_stats['LLM推理结束'] = time.time()
        
        task_id = f"tts_task_{int(time.time()*1000)}"
      
        device_id = input_parameters.get("device_id", self.DEFAULT_DEVICE_ID)

        debug_print(f"[流程跟踪] 进入TTS回退处理流程，任务ID: {task_id}")
        
       
        # 保存时间统计到实例变量，供回调函数使用
        self._time_stats = time_stats
        
        # 初始化首包时间标志
        is_first_chunk = True
        
        # 用于存储流式内容但不下发
        buffered_content = []
        # 用于标记是否已经开始下发内容
        downlink_started = False
        # 用于标记是否已经发送了开始信号(is_final=1)
        start_signal_sent = False
        # 用于标记是否需要发送结束信号(is_final=3)
        need_send_end_signal = False

        async def tts_stream_callback(piece: str):
            nonlocal buffer_str, is_first_chunk, downlink_started, start_signal_sent, need_send_end_signal
            time_stats = getattr(self, '_time_stats', {})
            # 记录第一次downlink=2开始时间

            piece = clean_text(piece) 
          
            # 记录首包时间
            if is_first_chunk and piece:
                is_first_chunk = False
                time_stats['首包时间'] = time.time()
                self._time_stats = time_stats
            buffer_str += piece
            last_punct_index = max(buffer_str.rfind(p) for p in PUNCTUATION)
            if last_punct_index != -1:
                sentence = buffer_str[: last_punct_index + 1]
                # 移除所有空白字符（包括空格、换行、tab等）
                sentence_clean = re.sub(r"\s+", "", sentence)
                buffer_str = buffer_str[last_punct_index + 1 :]
                if sentence_clean:  # 如果句子非空
                    # 检查是否需要下发内容
                    if intent_task is not None and not downlink_started:
                        # 存储内容但不下发
                        buffered_content.append(sentence_clean)
                        debug_print(f"[流程跟踪] 缓存内容: {sentence_clean}")
                        # 检查意图识别是否完成
                        if intent_task.done():
                            # 获取意图识别结果
                            predicted_label_value = intent_task.result()
                            debug_print(f"[流程跟踪] 意图识别已完成，结果: {predicted_label_value}")
                            # 如果意图识别结果是10，则开始下发所有缓存的内容
                            if predicted_label_value == 10:
                                debug_print(f"[流程跟踪] 意图识别结果为10，开始下发所有缓存的内容")
                                downlink_started = True
                                need_send_end_signal = True
                                for content in buffered_content:
                                    # Step1: 开始任务
                                    if not start_signal_sent:
                                        debug_print(f"[流程跟踪] 发送TTS开始信号")
                                        await self.tts_downlink(
                                            text="",
                                            user_id=user_id,
                                            voice_id=user_data.get("voice_id", self.voice_id),
                                            language=self.language,
                                            device_id=user_id,
                                            is_final=1,
                                            task_id=task_id,
                                        )
                                        start_signal_sent = True
                                        if 'downlink=2开始' not in time_stats:
                                            time_stats['downlink=2开始'] = time.time()
                                            self._time_stats = time_stats
                                    await self.tts_downlink(
                                        text=content,
                                        user_id=user_id,
                                        voice_id=user_data.get("voice_id", self.voice_id),
                                        language=self.language,
                                        device_id=user_id,
                                        is_final=2,
                                        task_id=task_id,
                                    )
                                    # === 新增: 记录第一次downlink=2结束时间 ===
                                    time_stats = getattr(self, '_time_stats', {})
                                    if '第一次downlink=2结束' not in time_stats:
                                        time_stats['第一次downlink=2结束'] = time.time()
                                        self._time_stats = time_stats
                                    # === 新增: 播报时刷新活跃时间 ===
                                    
                    elif downlink_started:

                        if 'downlink=2开始' not in time_stats:
                            time_stats['downlink=2开始'] = time.time()
                            self._time_stats = time_stats
                        debug_print(f"[流程跟踪] 已开始下发，直接下发新内容: {sentence_clean}")
                        await self.tts_downlink(
                            text=sentence_clean,
                            user_id=user_id,
                            voice_id=user_data.get("voice_id", self.voice_id),
                            language=self.language,
                            device_id=user_id,
                            is_final=2,
                            task_id=task_id,
                        )
                        # === 新增: 记录第一次downlink=2结束时间 ===
                        time_stats = getattr(self, '_time_stats', {})
                        if '第一次downlink=2结束' not in time_stats:
                            time_stats['第一次downlink=2结束'] = time.time()
                            self._time_stats = time_stats
                        # === 新增: 播报时刷新活跃时间 ===

                    elif user_input == "device startup":
                        if not start_signal_sent:
                            await self.tts_downlink(
                                text="",
                                user_id=user_id,
                                voice_id=user_data.get("voice_id", self.voice_id),
                                language=self.language,
                                device_id=user_id,
                                is_final=1,
                                task_id=task_id,
                            )
                            start_signal_sent = True
                        await self.tts_downlink(
                            text=sentence_clean,
                            user_id=user_id,
                            voice_id=user_data.get("voice_id", self.voice_id),
                            language=self.language,
                            device_id=user_id,
                            is_final=2,
                            task_id=task_id,
                        )

                    elif predicted_label==10:
                        if not start_signal_sent:
                            await self.tts_downlink(
                                text="",
                                user_id=user_id,
                                voice_id=user_data.get("voice_id", self.voice_id),
                                language=self.language,
                                device_id=user_id,
                                is_final=1,
                                task_id=task_id,
                            )
                            start_signal_sent = True
                        await self.tts_downlink(
                            text=sentence_clean,
                            user_id=user_id,
                            voice_id=user_data.get("voice_id", self.voice_id),
                            language=self.language,
                            device_id=user_id,
                            is_final=2,
                            task_id=task_id,
                        )





        
           
        # 调用大模型流式接口
        debug_print(f"[流程跟踪] 调用大模型流式接口")
        result = await self._handle_fallback(
            user_input,
            user_id,
            input_parameters,
            dialog_history,
            tts_stream_callback=tts_stream_callback,
            predicted_label=predicted_label,
        )
        debug_print(f"[流程跟踪] 大模型流式接口调用完成")
       
        # 记录downlink=2结束时间
        time_stats = getattr(self, '_time_stats', {})
        time_stats['downlink=2结束'] = time.time()
        
        # 清理实例变量
        if hasattr(self, '_time_stats'):
            delattr(self, '_time_stats')
            
        # 处理缓存的内容（如果还没有开始下发）
        if intent_task is not None and buffered_content and not downlink_started:
            debug_print(f"[流程跟踪] 处理剩余缓存内容")
            # 等待意图识别完成
            predicted_label_value = await intent_task
            # 如果意图识别结果是10，则下发缓存的内容
            if predicted_label_value == 10:
                debug_print(f"[流程跟踪] 意图识别结果为10，下发剩余缓存内容")
                downlink_started = True
                need_send_end_signal = True
                for content in buffered_content:
                    if not start_signal_sent:
                        await self.tts_downlink(
                            text="",
                            user_id=user_id,
                            voice_id=user_data.get("voice_id", self.voice_id),
                            language=self.language,
                            device_id=user_id,
                            is_final=1,
                            task_id=task_id,
                        )
                        start_signal_sent = True
                    await self.tts_downlink(
                        text=content,
                        user_id=user_id,
                        voice_id=user_data.get("voice_id", self.voice_id),
                        language=self.language,
                        device_id=user_id,
                        is_final=2,
                        task_id=task_id,
                    )
                    # === 新增: 记录第一次downlink=2结束时间 ===
                    time_stats = getattr(self, '_time_stats', {})
                    if '第一次downlink=2结束' not in time_stats:
                        time_stats['第一次downlink=2结束'] = time.time()
                        self._time_stats = time_stats

            
        # 收尾，把最后剩余的部分播完
        if buffer_str.strip():
            debug_print(f"[流程跟踪] 处理最后剩余内容")
            # 检查是否需要下发最后的内容
            if intent_task is not None and not downlink_started:
                # 等待意图识别完成
                predicted_label_value = await intent_task
                # 如果意图识别结果是10，则下发最后的内容
                if predicted_label_value == 10:
                    debug_print(f"[流程跟踪] 意图识别结果为10，下发最后内容")
                    downlink_started = True
                    need_send_end_signal = True
                    # 确保记录downlink=2开始时间
                    if not start_signal_sent:
                        await self.tts_downlink(
                            text="",
                            user_id=user_id,
                            voice_id=user_data.get("voice_id", self.voice_id),
                            language=self.language,
                            device_id=user_id,
                            is_final=1,
                            task_id=task_id,
                        )
                        start_signal_sent = True
                        time_stats = getattr(self, '_time_stats', {})
                        if 'downlink=2开始' not in time_stats:
                            time_stats['downlink=2开始'] = time.time()
                            self._time_stats = time_stats
                    await self.tts_downlink(
                        text=buffer_str.strip(),
                        user_id=user_id,
                        voice_id=user_data.get("voice_id", self.voice_id),
                        language=self.language,
                        device_id=user_id,
                        is_final=2,
                        task_id=task_id,
                    )
                    # === 新增: 记录第一次downlink=2结束时间 ===
                    time_stats = getattr(self, '_time_stats', {})
                    if '第一次downlink=2结束' not in time_stats:
                        time_stats['第一次downlink=2结束'] = time.time()
                        self._time_stats = time_stats

            elif downlink_started:
                # 如果已经开始下发，则下发剩余内容
                debug_print(f"[流程跟踪] 已开始下发，下发最后内容")
                await self.tts_downlink(
                    text=buffer_str.strip(),
                    user_id=user_id,
                    voice_id=user_data.get("voice_id", self.voice_id),
                    language=self.language,
                    device_id=user_id,
                    is_final=2,
                    task_id=task_id,
                )
                # === 新增: 记录第一次downlink=2结束时间 ===
                time_stats = getattr(self, '_time_stats', {})
                if '第一次downlink=2结束' not in time_stats:
                    time_stats['第一次downlink=2结束'] = time.time()
                    self._time_stats = time_stats

            else:
                debug_print(f"[流程跟踪] 直接下发最后内容")
                # 确保记录downlink=2开始时间
                if not start_signal_sent:
                    await self.tts_downlink(
                        text="",
                        user_id=user_id,
                        voice_id=user_data.get("voice_id", self.voice_id),
                        language=self.language,
                        device_id=user_id,
                        is_final=1,
                        task_id=task_id,
                    )
                    start_signal_sent = True
                    time_stats = getattr(self, '_time_stats', {})
                    if 'downlink=2开始' not in time_stats:
                        time_stats['downlink=2开始'] = time.time()
                        self._time_stats = time_stats
                await self.tts_downlink(
                    text=buffer_str.strip(),
                    user_id=user_id,
                    voice_id=user_data.get("voice_id", self.voice_id),
                    language=self.language,
                    device_id=user_id,
                    is_final=2,
                    task_id=task_id,
                )
                # === 新增: 记录第一次downlink=2结束时间 ===
                time_stats = getattr(self, '_time_stats', {})
                if '第一次downlink=2结束' not in time_stats:
                    time_stats['第一次downlink=2结束'] = time.time()
                    self._time_stats = time_stats

     
        # Step3: 结束任务（仅在发送了开始信号的情况下发送结束信号）
        if start_signal_sent:
            debug_print(f"[流程跟踪] 发送TTS结束信号")
            await self.tts_downlink(
                text="",
                user_id=user_id,
                voice_id=user_data.get("voice_id", self.voice_id),
                language=self.language,
                device_id=user_id,
                is_final=3,
                task_id=task_id,
            )

        # 通知主动问候服务用户有新活动，重置提醒状态
        try:
            if hasattr(self, 'proactive') and self.proactive:
                await self.proactive.on_user_activity(user_id)
        except Exception as e:
            debug_print(f"[主动问候] 重置提醒状态失败: {e}")

        if result and result.ai_response:
            debug_print(f"[流程跟踪] 更新对话记录")
            self._finalize_dialog(
                            user_data, user_input, result.ai_response, user_id, group_name, action, predicted_label
                        )
            tool_params_json = self._safe_json_dumps(
                getattr(result, "tool_params", None)
            )
            
                              
            resp = self._build_response(
                request_id,
                1,
                result.ai_response,
                is_tool_call=getattr(result, "is_tool_call", False),
                tool_name=getattr(result, "tool_name", ""),
                tool_params=tool_params_json,
            )
            debug_print(f"[流程跟踪] TTS回退处理流程完成，返回响应")
            return resp
        else:
            resp = self._build_response(
                request_id,
                0,
                getattr(result, "error", "处理失败") if result else "处理失败",
            )
            # 出错同样重置标志
            debug_print(f"[流程跟踪] TTS回退处理流程出错，返回错误响应")
            return resp

    async def _handle_fallback(
        self, user_input, user_id, params, dialog_history, tts_stream_callback=None,predicted_label=None
    ):
    
        return await self.react_processor.process_user_input(
            user_input=user_input,
            user_id=user_id,
            input_parameters=params,
            dialog_history=dialog_history,
            user_data=self._get_or_init_user_data(user_id, params),
            tts_stream_callback=tts_stream_callback,
            predicted_label=predicted_label,
        )


    # ========= 用户数据与记忆 =========

    def _get_or_init_user_data(self, user_id, input_parameters):
        user_data = get_user_data(user_id)
        if not user_data:
            
            user_data = {
                "user_id": input_parameters.get("user_id", ""),
                "user_name": input_parameters.get("user_name", ""),
                "user_country": input_parameters.get("user_country", ""),
                "user_city": input_parameters.get("user_city", ""),
                "user_birthday": input_parameters.get("user_birthday", ""),
                "user_type": input_parameters.get("user_type", ""),
                "user_language": input_parameters.get("user_language", "zh"),
                "user_role_name": input_parameters.get("user_role_name", "family_assistant"),
                "voice_id": input_parameters.get("user_voice", self.voice_id),
                "user_gender": input_parameters.get("user_gender", ""),
                "current_risk_level":"green",
                "chat_repeat":{},
                "dialogue_style":{
                    "like":{
                        "short_chat_like":"",
                        "long_chat_like":""
                    },
                    "dislike":{
                        "short_chat_dislike":"",
                        "long_chat_dislike":""
                    }
                },
                "last_active_time": int(time.time()), 
                "other_intent_in_progress": "False",
                "character": {
                    "Normal_personality": [],
                    "Abnormal_personality": [],
                },
                "preference": {
                    "like":{
                        "short_like_preference":[],
                        "long_like_preference":[]
                    },
                    "dislike":{
                        "short_dislike_preference":[],
                        "long_dislike_preference":[]
                    }
                },
                "favorite_songs":[],
                "relationship_memory": {},
                "daily_summary": "",
                "daily_mood": "",
                "now_mood": "",
                "disease": [],
                "short_chat": [],
                "chaos_chat": [],
                "chat_autobiography": [],
                "long_term_memory": {
                    "daily_memories": {},
                    "keyword_index": {},
                },
                "long_term_memory_autobiography": [],
                "dynamic_memory": {},
                "finish_autobiography": [],
                "dynamic_memory_autobiography":[],
                "chat": [],
                
            }
        return user_data

    def _update_user_data_with_user_input(self, user_data, user_input, user_id):
        user_data["other_intent_in_progress"] = "True"
        if user_input == "device startup":
            user_data["song_state"] = {"is_song": 0}
        save_user_data(user_id, user_data)
        short_chat = user_data.get("short_chat", [])

        
        # 记录用户活动数据
        self._track_user_activity(user_id)
        
        # 重置多级提醒状态，允许重新触发提醒
        if hasattr(self, 'proactive') and self.proactive:
            # 使用 asyncio.create_task 运行同步方法
            self.proactive.reset_reminder_state(user_id)
        
        # 达到max_history触发总结（异步，不阻塞）
        if len(short_chat) // 2 >= self.max_history:
           
            asyncio.create_task(self._summarize_short_chat(user_id, user_data))

        return short_chat

    def _track_user_activity(self, user_id: str):
        """
        跟踪用户活动数据
        """
        try:
            from user_activity_tracker import UserActivityTracker
            tracker = UserActivityTracker()
            tracker.track_user_activity(user_id)
            debug_print(f"[用户活动跟踪] 已成功跟踪用户 {user_id} 的活动")
        except Exception as e:
            debug_print(f"[用户活动跟踪] 跟踪用户 {user_id} 活动时出错: {e}")
            import traceback
            debug_print(f"[用户活动跟踪] 错误堆栈: {traceback.format_exc()}")

    async def _summarize_short_chat(self, user_id: str, user_data: dict):
        short_chat = user_data.get("short_chat", [])
        short_chat = short_chat[-20:]
        if not short_chat:
            return
        temp = short_chat[-4:]

        if self.memory:
            
            if short_chat and isinstance(short_chat[0], dict) and "role" in short_chat[0] and short_chat[0]["role"] == "system":
                short_chat = short_chat[5:]
            else:
                short_chat = short_chat
            
            # 在保存记忆前调用大模型总结用户内容
            try:
                # 创建 ReActProcessor 实例并调用总结函数
                content = [msg for msg in short_chat if isinstance(msg, dict) and msg.get("role") == "user"]
             
                summary_result = await self.react_processor.summarize_user_content(user_id, content)
                
                if summary_result.ai_response:
                    debug_print(f"[记忆总结] 用户 {user_id} 对话内容已成功总结")
                    # 使用总结后的内容作为记忆
                    try:
                        summarized_messages = json.loads(summary_result.ai_response)
                        # 将总结后的消息保存到记忆
                        asyncio.create_task(self._save_conversation_to_memory(summarized_messages, user_id))
                        debug_print(f"[记忆保存] 用户 {user_id} 对话记忆（总结后）已异步保存，共 {len(summarized_messages)} 条消息, 总结内容: {summarized_messages}")
                    except Exception as json_e:
                        debug_print(f"[记忆总结] 解析总结结果失败: {json_e}，使用原始内容")
                        # 如果解析失败，回退到使用原始内容
                        memory_messages = []
                        for msg in content:
                            memory_messages.append({
                                "role": msg.get("role", "user"),
                                "content": msg.get("content", "")
                            })
                        asyncio.create_task(self._save_conversation_to_memory(memory_messages, user_id))
                        debug_print(f"[记忆保存] 用户 {user_id} 对话记忆（原始）已异步保存，共 {len(memory_messages)} 条消息")
                else:
                    debug_print(f"[记忆总结] 用户 {user_id} 对话内容总结失败: {summary_result.error}")
                    # 总结失败，使用原始内容
                    memory_messages = []
                    for msg in content:
                        memory_messages.append({
                            "role": msg.get("role", "user"),
                            "content": msg.get("content", "")
                        })
                    asyncio.create_task(self._save_conversation_to_memory(memory_messages, user_id))
                    debug_print(f"[记忆保存] 用户 {user_id} 对话记忆（原始）已异步保存，共 {len(memory_messages)} 条消息")
            except Exception as e:
                debug_print(f"[记忆总结] 用户 {user_id} 总结异常: {e}")
                debug_print(f"[记忆总结] 异常类型: {type(e).__name__}")
                debug_print(f"[记忆总结] 异常详情: {str(e)}")
                debug_print(f"[记忆总结] 异常堆栈:\n{traceback.format_exc()}")
                # 发生异常，使用原始内容
                memory_messages = []
                for msg in content:
                    memory_messages.append({
                        "role": msg.get("role", "user"),
                        "content": msg.get("content", "")
                    })
                asyncio.create_task(self._save_conversation_to_memory(memory_messages, user_id))
                debug_print(f"[记忆保存] 用户 {user_id} 对话记忆（原始）已异步保存，共 {len(memory_messages)} 条消息")


        try:
            daily_interactions = [
                f"{msg['role']}: {msg['content']}" for msg in short_chat
            ]
           
            result = await self.react_processor.summarize_chat_content(
                user_id, daily_interactions, user_data
            )
           
            if result and result.ai_response:
                summary = json.loads(result.ai_response)
                temp.insert(0, {"role": "system", "content": f'用户历史对话总结：\n {summary["summary"]}'})
                user_data["short_chat"] = temp
                user_data["user_name"] = summary.get("name", "")
                user_data["now_mood"] = summary.get("now_mood", "")
                user_data["user_age"] = summary.get("user_age", "")
                user_data["user_gender"] = summary.get("user_gender", "")
                user_data["user_city"] = summary.get("user_city", "")
                user_data["user_birthday"] = summary.get("user_birthday", "")

                disease = user_data.get("disease", [])
                new_disease = summary.get("disease") 
                disease_names = {d["name"] for d in disease if "name" in d}


                for dis in summary.get("disease", []):
                    if dis.get("name") and dis["name"] not in disease_names:
                        disease.append(dis)
                        disease_names.add(dis["name"])
                
                

                # 删除满足条件的疾病记录
                if new_disease:
                    disease = [
                        d
                        for d in new_disease
                        if not (d.get("is_cured") == True and d.get("is_chronic") == False)
                    ]
                else:
                    disease = []
                user_data["disease"] = disease

                # 提取并保存 dialogue_style 中的 long_chat_like、long_chat_dislike、short_chat_like 和 short_chat_dislike
                dialogue_style = user_data.get("dialogue_style", {"like": {}, "dislike": {}})
                dialogue_style["like"]["short_chat_like"] = summary.get("dialogue_style", {}).get("like", {}).get("short_chat_like", dialogue_style["like"].get("short_chat_like", ""))
                dialogue_style["dislike"]["short_chat_dislike"] = summary.get("dialogue_style", {}).get("dislike", {}).get("short_chat_dislike", dialogue_style["dislike"].get("short_chat_dislike", ""))
                user_data["dialogue_style"] = dialogue_style


                # 统一、规范化 preference 结构，仅保留 short_/long_ 四个数组
                preference = user_data.get("preference", {
                    "like": {"short_like_preference": [], "long_like_preference": []},
                    "dislike": {"short_dislike_preference": [], "long_dislike_preference": []}
                })

                if "like" not in preference:
                    preference["like"] = {"short_like_preference": [], "long_like_preference": []}
                if "dislike" not in preference:
                    preference["dislike"] = {"short_dislike_preference": [], "long_dislike_preference": []}
                if "short_like_preference" not in preference["like"]:
                    preference["like"]["short_like_preference"] = []
                if "long_like_preference" not in preference["like"]:
                    preference["like"]["long_like_preference"] = []
                if "short_dislike_preference" not in preference["dislike"]:
                    preference["dislike"]["short_dislike_preference"] = []
                if "long_dislike_preference" not in preference["dislike"]:
                    preference["dislike"]["long_dislike_preference"] = []

                # 从 LLM summary 解析，兼容 list 或 dict 结构
                like_raw = summary.get("preference", {}).get("like", [])
                dislike_raw = summary.get("preference", {}).get("dislike", [])

                if isinstance(like_raw, dict):
                    preference["like"]["short_like_preference"] = like_raw.get("short_like_preference", []) or preference["like"]["short_like_preference"]
                    preference["like"]["long_like_preference"] = like_raw.get("long_like_preference", []) or preference["like"]["long_like_preference"]
                else:
                    # 若是列表，则归入短期喜好
                    preference["like"]["short_like_preference"] = like_raw or preference["like"]["short_like_preference"]

                if isinstance(dislike_raw, dict):
                    preference["dislike"]["short_dislike_preference"] = dislike_raw.get("short_dislike_preference", []) or preference["dislike"]["short_dislike_preference"]
                    preference["dislike"]["long_dislike_preference"] = dislike_raw.get("long_dislike_preference", []) or preference["dislike"]["long_dislike_preference"]
                else:
                    preference["dislike"]["short_dislike_preference"] = dislike_raw or preference["dislike"]["short_dislike_preference"]

                user_data["preference"] = preference

                save_user_data(user_id, user_data)

                # 总结完成后进行心理筛查
                handled, reply = await self.mental.handle_turn(
                    user_id=user_id,
                    user_input=summary['summary'],  # 使用总结内容作为输入
                    user_data=user_data,
                    params={}
                )
                if handled:
                    self._finalize_dialog(user_data, summary['summary'], reply, user_id,
                                        group_name="mental_screening", action="ema")
                    debug_print(f"[心理筛查] 用户 {user_id} 总结后筛查完成")
                # 检查风险等级并触发报告
                pv = self.mental.passive_summary(user_id, user_data)
                if pv.get("risk_level") in ("橙", "红"):
                    asyncio.create_task(self.mental.llm_passive_evaluate(user_id, user_data))
                    debug_print(f"[风险报告] 用户 {user_id} 高风险，已触发LLM报告")
        except Exception as e:
            debug_print(f"[自动总结] 用户 {user_id} 短对话总结异常: {e}")
            debug_print(f"[自动总结] 异常类型: {type(e).__name__}")
            debug_print(f"[自动总结] 异常详情: {str(e)}")
            debug_print(f"[自动总结] 异常堆栈:\n{traceback.format_exc()}")

    def _update_user_data_with_ai_response(
        self, user_data, user_input, ai_response, group_name=None, action=None, predicted_label: int = 99
    ):
        history = user_data.get("chat", [])
        next_turn_id = len(history) + 1
        if user_input == "device startup":
            history.append({"role": "user", "content": "", "turn_id": next_turn_id})
        else:
            history.append({"role": "user", "content": user_input, "turn_id": next_turn_id})
        history.append({"role": "assistant", "content": ai_response, "turn_id": next_turn_id + 1})
        
        # 根据意图类型设置不同的last_active_time，考虑语音播放时间
        current_time = int(time.time())
        
        if predicted_label in (1, 2, 6):  # 医疗咨询、法律咨询等
            user_data["last_active_time"] = current_time + 60
        elif predicted_label == 8:  # 自传朗读
            # 根据文本长度估算播放时间：每150字符约1分钟
            estimated_duration = (len(ai_response) // 150 + 1) * 60
            user_data["last_active_time"] = current_time + estimated_duration
            ai_response = "已朗读自传"
        elif predicted_label == 0:  # 音频播放
            user_data["last_active_time"] = current_time 
        elif predicted_label in (1, 3, 4, 5):  # 做菜咨询、食品安全等
            # 根据文本长度估算播放时间：每100字符约30秒
            estimated_duration = max(30, len(ai_response) // 100 * 30)
            user_data["last_active_time"] = current_time + estimated_duration
        elif predicted_label in (9, 10):  # 闲聊对话、其他对话
            # 根据文本长度估算播放时间：每100字符约30秒
            estimated_duration = max(10, len(ai_response) // 100 * 20)
            user_data["last_active_time"] = current_time + estimated_duration
        else:
            # 其他意图，默认30秒播放时间
            user_data["last_active_time"] = current_time + 5
        utc_time = datetime.utcfromtimestamp(user_data["last_active_time"])

        # 转换为北京时间 (UTC+8)
        beijing_time = utc_time + timedelta(hours=8)
        debug_print(f'{predicted_label}-活跃时间变动为{beijing_time.strftime("%Y-%m-%d %H:%M:%S")}')
        # 重置多级提醒状态
        if hasattr(self, 'proactive') and hasattr(self.proactive, 'on_user_activity'):
            user_id = user_data.get("user_id", "")
            if user_id:
                asyncio.create_task(self.proactive.on_user_activity(user_id))
                  
        user_data["chat"] = history
        if predicted_label == 10:
            asyncio.create_task(
                self._auto_summarize_intent(user_data, history[-10:])
            )

        if user_data.get("user_role_name") == "autobiography_assistant":
            
            user_id = user_data.get("user_id")
            history_autobiography = user_data.get("chat_autobiography", [])
            history_autobiography.append({"role": "user", "content": user_input, "turn_id": next_turn_id})
            history_autobiography.append({"role": "assistant", "content": ai_response, "turn_id": next_turn_id + 1})
            user_data["chat_autobiography"] = history_autobiography

            # === 触发 B：累计达到 10 轮（user/assistant 对各 10 次）就自动总结 ===
            try:
                if len(history_autobiography) // 2 >= self.max_history:
                    # 异步触发，不阻塞主流程
                    asyncio.create_task(
                        self._auto_summarize_now(
                            user_id, user_data, prefer_autobiography=True
                        )
                    )
            except Exception as e:
                debug_print(f"[自传自动总结] {self.max_history} 轮触发异常: {e}")
                debug_print(f"[自传自动总结] 异常类型: {type(e).__name__}")
                debug_print(f"[自传自动总结] 异常详情: {str(e)}")
                debug_print(f"[自传自动总结] 异常堆栈:\n{traceback.format_exc()}")

        short_chat = user_data.get("short_chat", [])
        short_chat.append({"role": "user", "content": user_input})
        short_chat.append({"role": "assistant", "content": ai_response})
        user_data["short_chat"] = short_chat
        voice_select = {
            "alz_companion_assistant": "Chinese (Mandarin)_Gentle_Senior",
            "family_assistant": "Chinese (Mandarin)_Gentle_Senior",       
            "autobiography_assistant": "Chinese (Mandarin)_Gentle_Senior",
        }
        if group_name and action:
            if group_name == "role_switch":
                user_data["user_role_name"] = action
                user_data["voice_id"] = voice_select.get(action,"Chinese (Mandarin)_Gentle_Senior")
            elif group_name == "language_switch":
                user_data["user_language"] = action
        # 当处理的是关机意图时，不重置other_intent_in_progress标志
        if predicted_label == 16 or predicted_label == 0:
            user_data["other_intent_in_progress"] = "True"
        else:
            user_data["other_intent_in_progress"] = "False"
        return user_data

    # ========= Downlink =========
    async def ensure_connection(self):
        """确保Downlink连接已初始化"""
        if not self._connection_initialized:
            try:
                await self.downlink_client.connect()
                self._connection_initialized = True
            except Exception as e:
                debug_print(f"❌ Downlink连接初始化失败: {e}")
                # 连接失败不抛出异常，让后续操作自行处理
    async def _send_control_command(
        self, user_id: str, control_data: Dict[str, Any]
    ) -> bool:
        """使用新Downlink客户端发送控制命令到设备"""
        try:
            # 确保连接已初始化
            #await self.ensure_connection()

            # 生成任务ID
            task_id = f"device_control_{user_id}_{int(time.time())}"

            # 构造MQTT主题
            topic = f"doll/control/{user_id}"
            
            # 使用新的send_mqtt_task接口
            result = await self.downlink_client.send_mqtt_task(
                device_id=user_id,
                user_id=user_id,
                topic=topic,
                payload=json.dumps(control_data),
                task_id=task_id,
                priority="PRIORITY_HIGH",
                qos=1,
                retained=False,
            )

            if result["success"]:
                debug_print(f"✅ 命令发送成功: {control_data}")
                debug_print(f"✅ 控制命令发送成功: {result}")
                return True
            else:
                debug_print(f"❌ 控制命令发送失败: {result['error_message']}")
                return False

        except Exception as e:
            debug_print(f"❌ 发送控制命令异常: {e}")
            debug_print(f"❌ 异常类型: {type(e).__name__}")
            debug_print(f"❌ 异常详情: {str(e)}")
            debug_print(f"❌ 异常堆栈:\n{traceback.format_exc()}")
            return False

    async def tts_downlink(
        self,
        text: str,
        user_id: str,
        voice_id: str = "1000",
        language: str = "zh",
        device_id: str = "537971606083520000",
        device_type: str = "doll",
        is_final: int = 2,  # 1=开始任务, 2=发送语音, 3=结束任务
        mp3_id: str = "0",
        play_mp3: str = "0",
        task_id: str = None,
        progress_callback=None,
    ):
        """
        TTS 下行接口 (带 TaskId 版本)
        """
        if not task_id:
            task_id = f"tts_task_{int(time.time()*1000)}"

        async with self.tts_client as service:
            request = TTSRequestWithTaskId(
                text=text,
                user_id=user_id,
                device_id=user_id,
                task_id=task_id,
                voice_id=voice_id,
                language=language,
                device_type=device_type,
                is_final=is_final,
                mp3_id=mp3_id,
                play_mp3=play_mp3,
            )

            result = await service.process_tts_with_task_id(request, progress_callback)

            if result.success:
                print(
                    f"[TTS] task={task_id} is_final={is_final} 成功, 耗时: {result.processing_time:.2f}s, 音频块: {result.chunk_count}"
                )
            else:
                print(
                    f"[TTS] ❌ task={task_id} is_final={is_final} 失败: {result.error_message}"
                )

        return task_id  # 返回 task_id，方便连续调用

    async def tts_downlink_quick(
        self,
        text: str,
        user_id: str,
        voice_id: str = "1000",
        user_data: dict = None,
        params: Dict[str, Any] = {},
    ):
        await self.ensure_connection()
        task_id = f"tts_task_{int(time.time()*1000)}"
        device_id = params.get("device_id", self.DEFAULT_DEVICE_ID)
        await self.tts_downlink(
            text="",
            user_id=user_id,
            voice_id=voice_id,
            language=self.language,
            device_id=user_id,
            is_final=1,
            task_id=task_id,
        )
        await self.tts_downlink(
            text=text,
            user_id=user_id,
            voice_id=voice_id,
            language=user_data.get("user_language", self.language),
            device_id=user_id,
            is_final=2,
            task_id=task_id,
        )
        await self.tts_downlink(
            text="",
            user_id=user_id,
            voice_id=voice_id,
            language=self.language,
            device_id=user_id,
            is_final=3,
            task_id=task_id,
        )

    # ========= 推荐系统相关方法 =========
    
    async def _learn_user_preferences(self, user_input: str, user_id: str):
        """学习用户偏好（后台任务，不阻塞主线程）"""
        try:
            # 创建后台任务，不阻塞主线程
            task = asyncio.create_task(self._learn_user_preferences_async(user_input, user_id))
            debug_print(f"[推荐系统] 用户 {user_id} 偏好学习任务已启动（后台执行）")
            
            # 将任务存储到实例变量中，防止被垃圾回收
            if not hasattr(self, '_background_tasks'):
                self._background_tasks = set()
            self._background_tasks.add(task)
            
            # 添加任务完成回调
            def task_done_callback(future):
                try:
                    result = future.result()
                    debug_print(f"[推荐系统] 用户 {user_id} 偏好学习任务已完成")
                except Exception as e:
                    debug_print(f"[推荐系统] 用户 {user_id} 偏好学习任务异常: {e}")
                finally:
                    # 从任务集合中移除已完成的任务
                    self._background_tasks.discard(future)
            
            task.add_done_callback(task_done_callback)
            
        except Exception as e:
            debug_print(f"[推荐系统] 偏好学习任务启动异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")
    
    async def _learn_user_preferences_async(self, user_input: str, user_id: str):
        """异步学习用户偏好（后台任务）"""
        # 1. 尝试学习用户偏好
        try:
            debug_print(f"[推荐系统] 开始学习用户 {user_id} 偏好")
            result = await recommendation_system.process_user_input(user_input, user_id)
            debug_print(f"[推荐系统] 用户 {user_id} 偏好学习完成")
        except Exception as e:
            debug_print(f"[推荐系统] 偏好学习异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")
        
        # 2. 无论偏好学习是否成功，都尝试生成推荐
        try:
            debug_print(f"[推荐系统] 开始生成主动推荐 - 用户: {user_id}")
            recs = await recommendation_system.get_active_recommendations(user_id, user_input)
            
            # 重新获取最新的用户数据，因为推荐系统可能已经更新了推荐上下文
            user_data = get_user_data(user_id) or {}
            debug_print(f"[推荐系统] 获取到的最新用户数据中的推荐上下文: {recs}")

            # 使用统一的推荐处理方法
            self._process_recommendations_for_user(user_id, recs, user_data)
            
            # 验证数据是否保存成功
            await self._verify_data_saved(user_id)
            
        except Exception as e:
            debug_print(f"[推荐系统] 实时主动推荐异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")
    
    def _process_recommendations_for_user(self, user_id: str, recommendations: List[Dict[str, Any]], user_data: Dict[str, Any]):
        """
        统一的推荐处理方法，处理推荐内容提取、上下文更新和历史记录
        
        Args:
            user_id: 用户ID
            recommendations: 推荐列表
            user_data: 用户数据字典
        """
        try:           
            if recommendations:
                # 1. 更新推荐上下文
                self._update_recommendation_context(recommendations, user_data, user_id)
                # 2. 记录推荐历史（便于连贯与去重）
                history = user_data.get("recommendation_history", [])
                history.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "recommendations": recommendations,
                    "count": len(recommendations)
                })
                user_data["recommendation_history"] = history[-20:]
                # 3. 保存用户数据
                save_result = save_user_data(user_id, user_data)
                if save_result:
                    debug_print(f"[推荐系统] 用户数据保存成功: {user_id}")
                else:
                    debug_print(f"[推荐系统] 用户数据保存失败: {user_id}")
        except Exception as e:
            debug_print(f"[推荐系统] 处理推荐内容异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")
    
    async def _verify_data_saved(self, user_id: str, max_retries: int = 3):
        """验证数据是否保存成功，带重试机制"""
        for attempt in range(max_retries):
            try:
                # 等待一小段时间让数据保存完成
                await asyncio.sleep(0.5)
                
                # 检查数据是否保存成功
                user_data = get_user_data(user_id)
                recommendation_context = user_data.get("recommendation_context", {})
                recommendation_history = user_data.get("recommendation_history", [])
                
                if recommendation_context and recommendation_history:
                    debug_print(f"[推荐系统] 数据保存验证成功: {user_id} (尝试 {attempt + 1}/{max_retries})")
                    return True
                else:
                    debug_print(f"[推荐系统] 数据保存验证失败: {user_id} (尝试 {attempt + 1}/{max_retries})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1)  # 等待1秒后重试
                    
            except Exception as e:
                debug_print(f"[推荐系统] 数据保存验证异常: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)
        
        debug_print(f"[推荐系统] 数据保存验证最终失败: {user_id}")
        return False


    def _update_recommendation_context(self, recommendations: List[Dict[str, Any]], user_data: Dict[str, Any], user_id: str):
        """
        更新推荐上下文，记录首要推荐和次要推荐信息
        
        Args:
            recommendations: 推荐列表
            user_data: 用户数据字典
        """
        try:
            if recommendations:
                # 获取首要推荐和次要推荐
                first = recommendations[0]  # 获取第一个推荐
                second = recommendations[1] if len(recommendations) > 1 else {}  # 获取第二个推荐（可能为空）

                ctx = user_data.get("recommendation_context", {})  # 确保上下文是一个可修改的字典

                # 拼接内容到首要推荐的 intro 中
                primary_intro = (first.get("intro", "") or (first.get("content", {}) or {}).get("content", ""))
                primary_intro = f"首要推荐: {primary_intro}"

                # 拼接内容到次要推荐的 intro 中（如果有次要推荐）
                secondary_intro = ""
                if second:
                    secondary_intro = (second.get("intro", "") or (second.get("content", {}) or {}).get("content", ""))
                    secondary_intro = f"次要推荐: {secondary_intro}"

                # 更新上下文，记录首要推荐和次要推荐的信息
                ctx = {               
                    "primary_recommendation": primary_intro,
                    "secondary_recommendation": secondary_intro if second else None,
                }
                # 写回用户数据
                user_data["recommendation_context"] = ctx
                debug_print(f"[推荐系统]{user_id} 已更新推荐上下文: {ctx}")

        except Exception as e:
            debug_print(f"[推荐系统]{user_id} 更新推荐上下文异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")

    # ========= 其他对外接口 =========

    async def Tooluse(
        self,
        user_input: str,
        user_id: str,
        request_id: str,
        input_parameters: Dict[str, Any],
    ):
        pass

    async def _escalate_via_http(self, user_id: str, reason: str, severity: str, params: Dict[str, Any]):
        """通过HTTP向家属推送摔倒通知"""
        url = get_setting("fall_down.url","http://192.168.124.7:8081/sendPush")
        payload = {
            "userId": user_id,
            "title": "摔倒",
            "content": "检测到老人可能摔倒"
        }
        try:
            timeout = aiohttp.ClientTimeout(total=5)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload) as resp:
                    status = resp.status
                    text = await resp.text()
                    debug_print(f"[摔倒通知] HTTP推送 status={status}, body={text[:200]}")
                    return {"success": 200 <= status < 300, "status": status, "body": text}
        except Exception as e:
            debug_print(f"[摔倒通知] HTTP推送失败: {e}")
            return {"success": False, "error": str(e)}

    async def CancelRequest(self, request, context):
        """
        取消请求
        """
        request_id = request.request_id
        user_id = request.user_id

        debug_print(
            f"[gRPC服务端] 接收到取消请求 - user_id: {user_id}, request_id: {request_id}"
        )

        try:
            if request_id in self.active_requests:
                task = self.active_requests[request_id]
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=1.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass  # 预期

                debug_print(f"[gRPC服务端] 请求取消成功 - request_id: {request_id}")
                return ai_service_pb2.CancelRequestResponse(
                    result=1, message="请求取消成功", request_id=request_id
                )
            else:
                debug_print(
                    f"[gRPC服务端] 未找到要取消的请求 - request_id: {request_id}"
                )
                return ai_service_pb2.CancelRequestResponse(
                    result=0, message="未找到要取消的请求", request_id=request_id
                )

        except Exception as e:
            debug_print(f"[gRPC服务端] 取消请求异常: {e}")
            debug_print(f"[gRPC服务端] 异常类型: {type(e).__name__}")
            debug_print(f"[gRPC服务端] 异常详情: {str(e)}")
            debug_print(f"[gRPC服务端] 异常堆栈:\n{traceback.format_exc()}")
            return ai_service_pb2.CancelRequestResponse(
                result=0, message=f"取消请求异常: {str(e)}", request_id=request_id
            )

    """    
    async def daily_chat_summary_task(self):
        debug_print("[自动总结] 后台每日总结任务已启动")
        while True:
            debug_print(f"[自动总结] 距离下次总结还有 20.0 分钟")
            await asyncio.sleep(50 * 60)  # 等待 20 分钟

            try:
                await self.summarize_all_users_daily_chat()
            except Exception as e:
                debug_print(f"[自动总结] 执行每日总结任务异常: {e}")
                debug_print(f"[自动总结] 异常类型: {type(e).__name__}")
                debug_print(f"[自动总结] 异常详情: {str(e)}")
                debug_print(f"[自动总结] 异常堆栈:\n{traceback.format_exc()}")"""
    async def daily_chat_summary_task(self):
        debug_print("[自动总结] 后台每日总结任务已启动")
        while True:
            now = datetime.now()
            next_run = (now + timedelta(days=1)).replace(
                hour=1, minute=0, second=0, microsecond=0
            )
            wait_seconds = (next_run - now).total_seconds()
            debug_print(f"[自动总结] 距离下次总结还有 {wait_seconds/60:.1f} 分钟")
            await asyncio.sleep(wait_seconds)

            try:
                await self.summarize_all_users_daily_chat()
            except Exception as e:
                debug_print(f"[自动总结] 执行每日总结任务异常: {e}")
                debug_print(f"[自动总结] 异常类型: {type(e).__name__}")
                debug_print(f"[自动总结] 异常详情: {str(e)}")
                debug_print(f"[自动总结] 异常堆栈:\n{traceback.format_exc()}")


    async def summarize_all_users_daily_chat(self):
        """
        遍历所有用户，自动总结daily_chat
        """
        current_date = datetime.now()
        previous_date = current_date - timedelta(days=1)
        date = f"{previous_date.year}-{previous_date.month:02d}-{previous_date.day:02d}"
        r = get_redis_client()

        user_ids = r.smembers("user_ids")  # 返回set，元素是bytes
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if not user_data:
                debug_print(f"[自动总结] 用户 {user_id} 数据不存在，跳过")
                continue


            daily_chat = user_data.get("chat", [])
            user_data["chat"] = []
            if not daily_chat:
                debug_print(f"[自动总结] 用户 {user_id} 没有聊天记录，跳过")
                continue
            if len(daily_chat) <=100:
                continue

            daily_interactions = [
                f"{msg['role']}: {msg['content']}" for msg in daily_chat
            ]
            try:
                result = await self.react_processor.summarize_daily_content(
                    user_id, daily_interactions, user_data
                )
                
                # 检查结果是否有效
                if not result or not result.ai_response:
                    debug_print(f"[自动总结] 用户 {user_id} 总结失败，跳过处理")
                    continue
                
                # 尝试解析JSON
                try:
                    summary = json.loads(result.ai_response)
                except json.JSONDecodeError as e:
                    debug_print(f"[自动总结] 用户 {user_id} JSON解析失败: {e}")
                    debug_print(f"[自动总结] 原始响应: {result.ai_response[:200]}...")
                    continue

                user_data["daily_summary"] = summary["daily_summary"]
                user_data["daily_mood"] = summary["daily_mood"]
                user_data["character"] = {
                    "Normal_personality": summary["character"].get(
                        "Normal_personality", []
                    ),
                    "Abnormal_personality": summary["character"].get(
                        "Abnormal_personality", []
                    ),
                }
                # 归一化 preference：仅保留 short_/long_ 两组数组
                like_raw = summary.get("preference", {}).get("like", [])
                dislike_raw = summary.get("preference", {}).get("dislike", [])

                like_norm = {"short_like_preference": [], "long_like_preference": []}
                dislike_norm = {"short_dislike_preference": [], "long_dislike_preference": []}

                if isinstance(like_raw, dict):
                    like_norm["short_like_preference"] = like_raw.get("short_like_preference", [])
                    like_norm["long_like_preference"] = like_raw.get("long_like_preference", [])
                else:
                    like_norm["short_like_preference"] = like_raw

                if isinstance(dislike_raw, dict):
                    dislike_norm["short_dislike_preference"] = dislike_raw.get("short_dislike_preference", [])
                    dislike_norm["long_dislike_preference"] = dislike_raw.get("long_dislike_preference", [])
                else:
                    dislike_norm["short_dislike_preference"] = dislike_raw

                user_data["preference"] = {
                    "like": like_norm,
                    "dislike": dislike_norm
                }
                user_data["favorite_songs"] = summary.get("favorite_songs", "")
                dialogue_style = user_data.get("dialogue_style", {"like": {}, "dislike": {}})
                dialogue_style["like"]["long_chat_like"] = summary.get("dialogue_style", {}).get("like", {}).get("long_chat_like", dialogue_style["like"].get("long_chat_like", ""))
                dialogue_style["dislike"]["long_chat_dislike"] = summary.get("dialogue_style", {}).get("dislike", {}).get("long_chat_dislike", dialogue_style["dislike"].get("long_chat_dislike", ""))
                user_data["dialogue_style"] = dialogue_style


                # 兼容你当前的偏好结构（无 items，只有 short_* 与 long_* 列表）
                preference = user_data.get("preference", {
                    "like": {"short_like_preference": [], "long_like_preference": []},
                    "dislike": {"short_dislike_preference": [], "long_dislike_preference": []}
                })

                # 规范化结构键
                if "like" not in preference:
                    preference["like"] = {"short_like_preference": [], "long_like_preference": []}
                if "dislike" not in preference:
                    preference["dislike"] = {"short_dislike_preference": [], "long_dislike_preference": []}
                if "short_like_preference" not in preference["like"]:
                    preference["like"]["short_like_preference"] = []
                if "long_like_preference" not in preference["like"]:
                    preference["like"]["long_like_preference"] = []
                if "short_dislike_preference" not in preference["dislike"]:
                    preference["dislike"]["short_dislike_preference"] = []
                if "long_dislike_preference" not in preference["dislike"]:
                    preference["dislike"]["long_dislike_preference"] = []

                # 更新长期偏好（summary 里 like/dislike 若为列表则写入 long_* 列）
                like_long = summary.get("preference", {}).get("like", [])
                dislike_long = summary.get("preference", {}).get("dislike", [])
                if isinstance(like_long, list):
                    preference["like"]["long_like_preference"] = like_long or preference["like"]["long_like_preference"]
                if isinstance(dislike_long, list):
                    preference["dislike"]["long_dislike_preference"] = dislike_long or preference["dislike"]["long_dislike_preference"]

                user_data["preference"] = preference
                long_term_memory = user_data.get(
                    "long_term_memory", {"daily_memories": {}, "keyword_index": {}}
                )

                long_term_memory["daily_memories"][date] = {
                    "events": summary["daily_event"],
                    "keywords": summary["keyword"],
                    "summary": summary["daily_summary"],
                }
                
                for keyword in summary["keyword"]:
                    if keyword in long_term_memory["keyword_index"]:
                        if date not in long_term_memory["keyword_index"][keyword]:
                            long_term_memory["keyword_index"][keyword].append(date)
                    else:
                        long_term_memory["keyword_index"][keyword] = [date]

                user_data["long_term_memory"] = long_term_memory

                dynamic_memory = user_data.get("dynamic_memory", {})
                dynamic_memory[date] = {
                    "daily_summary": summary.get("daily_summary", ""),
                    "daily_mood": summary.get("daily_mood", ""),
                    "daily_event": summary.get("daily_event", []),
                }
                # 只保留最近7天
                all_times = sorted(dynamic_memory.keys(), reverse=True)
                for old_time in all_times[7:]:
                    dynamic_memory.pop(old_time)
                user_data["dynamic_memory"] = dynamic_memory
                save_user_data(user_id, user_data)
                debug_print(f"[自动总结] 用户 {user_id} 总结完成")
            except Exception as e:
                debug_print(f"[自动总结] 用户 {user_id} 总结异常: {e}")
                debug_print(f"[自动总结] 异常类型: {type(e).__name__}")
                debug_print(f"[自动总结] 异常详情: {str(e)}")
                debug_print(f"[自动总结] 异常堆栈:\n{traceback.format_exc()}")


    async def _summarize_autobiography(
        self, user_id: str, user_data: dict, messages: list, date: Optional[str] = None
    ):
        """
        根据当次 messages（[{role, content, turn_id?, timestamp?}, ...]），
        进行【结构化抽取】→ 保存原始快照 → 合并进规范化自传总库（canonical）。
        兼容旧逻辑：同时写入 dynamic_memory_autobiography（仅做简短汇总）。
        """

        # 1) 规范化对话 turns
        turns = []
        for i, msg in enumerate(messages, 1):
            turns.append({
                "role": "user" if msg.get("role") == "user" else "assistant",
                "content": msg.get("content", ""),
            })

        # 2) 结构化抽取
        try:

            summary = await self.react_processor.extract_dynamic_memory_autobiography(user_id, messages, user_data)
            
            summary = summary.ai_response if summary and summary.ai_response else ""
            summary = json.loads(summary)
            debug_print(f"[自动总结] 用户 {user_id} 自传结构化抽取成功")
            if not summary:
                debug_print(f"[自动总结] 用户 {user_id} 自传短期记忆总结为空")
                return
        except Exception as e:
            error_detail = traceback.format_exc()
            debug_print(f"[自动总结] 用户 {user_id} 结构化抽取解析异常:\n{error_detail}")
            return


        # 5) 写入短期，长期自传记忆
        # 将用户数据中的long_term_memory_autobiography转为字典格式
        long_term_memory_autobiography = user_data.get("long_term_memory_autobiography", [])
        
        long_term_dict = {entry["event"]: entry for entry in long_term_memory_autobiography}

        # 循环处理 summary 中的每条记录
        for record in summary:
            event = record.get("event")
            if not event:
                continue  # 跳过没有事件名称的记录

            # 只处理 "is_ok" 为 "yes" 的记录
            if record.get("is_ok") == "yes":
                if event in long_term_dict:
                    # 已存在，更新记录
                    existing_entry = long_term_dict[event]
                    for key in ["what", "who", "where", "when", "why", "how", "summary"]:
                        new_value = record.get(key, "")
                        if new_value and existing_entry.get(key, "") != new_value:
                            existing_entry[key] = new_value
                else:
                    # 新事件，直接添加
                    long_term_memory_autobiography.append(record)

        # 更新用户数据
        user_data["long_term_memory_autobiography"] = long_term_memory_autobiography
        print("long_term_memory_autobiography:", long_term_memory_autobiography)

        # 筛选并保存 "is_ok": "no" 的记录
        user_data["dynamic_memory_autobiography"] = [
            item for item in summary if item.get("is_ok") == "no"
        ]
        print("dynamic_memory_autobiography:", user_data["dynamic_memory_autobiography"])
        user_data["finish_autobiography"] = [
            {"event": ev, "summary": summ}
            for ev, summ in {
                **{item["event"]: item["summary"] for item in user_data.get("finish_autobiography", []) if "event" in item},
                **{item["event"]: item.get("summary", "") for item in summary if item.get("is_ok") == "yes" and "event" in item}
            }.items()
        ]
        print("finish_autobiography:", user_data["finish_autobiography"])
        save_user_data(user_id, user_data)
        debug_print(f"[自动总结] 用户 {user_id} 结构化合并完成（date={summary}，=={len(summary)}条）")

    async def _auto_summarize_intent(self, user_data: dict, dialog_history: list):
        result = await self.react_processor.intention_recognition_last(user_data, dialog_history)
        debug_print(f"[自动总结] 用户历史意图识别结果: {result.ai_response}")
        def ensure_dict(obj):
            if isinstance(obj, dict):
                return obj
            elif isinstance(obj, str):
                try:
                    return json.loads(obj)
                except Exception:
                    return user_data["last_intent"] or {}
            elif hasattr(obj, "to_dict"):
                try:
                    return obj.to_dict()
                except Exception:
                    return user_data["last_intent"] or {}
            elif hasattr(obj, "__dict__"):
                return dict(obj.__dict__)
            else:
                return user_data["last_intent"] or {}

        user_data["last_intent"] = ensure_dict(getattr(result, "ai_response", None)) if result and getattr(result, "ai_response", None) else {}
        save_user_data(user_data.get("user_id"), user_data)

    async def _auto_summarize_now(
        self, user_id: str, user_data: dict, prefer_autobiography: bool = True
    ):
        """
        立即进行一次自动总结：
        - 优先用 chat_autobiography（若 prefer_autobiography=True 且非空）
        - 否则用 chat
        完成后清空对应源，避免重复总结。
        """
        source_used = None
        messages = []

        if prefer_autobiography:
            messages = user_data.get("chat_autobiography", [])
            if messages:
                source_used = "chat_autobiography"

        """if not messages:
            messages = user_data.get("chat", [])
            if messages and source_used is None:
                source_used = "chat"
        """

        if not messages:
            debug_print(f"[自动总结] 用户 {user_id} 无内容可总结（两个源都为空），跳过")
            return

        try:
            await self._summarize_autobiography(user_id, user_data, messages)
        except Exception as e:
            # 这里你可以选择打印日志或忽略
            debug_print(f"Summarize autobiography failed: {e}")
            debug_print(f"异常类型: {type(e).__name__}")
            debug_print(f"异常详情: {str(e)}")
            debug_print(f"异常堆栈:\n{traceback.format_exc()}")
            return  # 出错直接返回，不清空
        else:
            # 只有没有异常时，才会执行这里
            user_data["chat_autobiography"] = []
            save_user_data(user_id, user_data)
            debug_print(f"[自动自传总结] 用户 {user_id} 已清空 {source_used} （避免重复）")

    async def idle_autosummary_task(
        self, idle_seconds: int = 1800, tick_seconds: int = 60
    ):
        """
        守护任务：用户超过 idle_seconds 未对话则自动总结一次。
        每 tick_seconds 检查一轮。
        规则：
          - 优先总结 chat_autobiography（若有）
          - 否则总结 chat（若有）
          - 完成后清空对应源，避免重复
        """
        debug_print("[自动自传总结] 空闲守护任务已启动")
        r = get_redis_client()
        while True:
            try:
                await asyncio.sleep(tick_seconds)
                now_ts = int(time.time())
                user_ids = r.smembers("user_ids")  # set[bytes]
                for uidb in user_ids:
                    user_id = uidb.decode()
                    user_data = get_user_data(user_id)
                    if not user_data:
                        continue

                    last_active = int(user_data.get("last_active_time", 0))
                    idle = now_ts - last_active

                    # 仅当真的有内容可总结时才触发，避免空跑
                    has_auto = bool(user_data.get("chat_autobiography"))
                    

                    if idle >= idle_seconds and has_auto:
                        debug_print(
                            f"[自动自传总结] 用户 {user_id} 空闲 {idle}s，触发自动总结"
                        )
                        await self._auto_summarize_now(
                            user_id, user_data, prefer_autobiography=True
                        )

            except Exception as e:
                debug_print(f"[自动自传总结] 空闲守护任务异常: {e}")
                debug_print(f"[自动自传总结] 异常类型: {type(e).__name__}")
                debug_print(f"[自动自传总结] 异常详情: {str(e)}")
                debug_print(f"[自动自传总结] 异常堆栈:\n{traceback.format_exc()}")

    def _init_mqtt_client(self):
        """初始化MQTT客户端"""
        try:
            # ✅ 关键修改1: 显式指定使用 Callback API v2
            self.mqtt_client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id="ai_service_mqtt_client"
            )
            self.mqtt_client.username_pw_set("app", "12345678")
            self.mqtt_client.on_connect = self._on_mqtt_connect
            self.mqtt_client.on_message = self._on_mqtt_message
            url = get_setting("mqtt.url","47.104.167.241")
            self.mqtt_client.connect(url, 1883, 60)
            self.mqtt_client.loop_start()
            debug_print("[MQTT] MQTT客户端初始化成功")
        except Exception as e:
            debug_print(f"[MQTT] MQTT客户端初始化失败: {e}")
            debug_print(f"[MQTT] 异常类型: {type(e).__name__}")
            debug_print(f"[MQTT] 异常详情: {str(e)}")
            debug_print(f"[MQTT] 异常堆栈:\n{traceback.format_exc()}")

    def _on_mqtt_connect(self, client, userdata, flags, reason_code, properties=None):
        """MQTT连接回调（✅ 关键修改2: 使用新版签名）"""
        if reason_code == 0:
            debug_print("[MQTT] MQTT连接成功")
            # 订阅tts/cancel主题
            client.subscribe("tts/cancel")
            debug_print("[MQTT] 已订阅主题: tts/cancel")
        else:
            debug_print(f"[MQTT] MQTT连接失败，错误代码: {reason_code}")

    def _on_mqtt_message(self, client, userdata, msg):
        """MQTT消息回调（签名未变，无需修改）"""
        try:
            if msg.topic == "tts/cancel":
                # 解析JSON消息
                payload = json.loads(msg.payload.decode())
                user_id = payload.get("user_id")
                action = payload.get("action")
                
                if user_id and action == "stop":
                    debug_print(f"[MQTT] 收到停止播放指令，用户ID: {user_id}")
                    # 更新Redis数据库
                    user_data = get_user_data(user_id)
                    if user_data:
                        if "song_state" not in user_data:
                            user_data["song_state"] = {}
                        user_data["song_state"]["is_song"] = 0
                        save_user_data(user_id, user_data)
                        debug_print(f"[MQTT] 已更新用户 {user_id} 的song_state状态为0")
                    else:
                        debug_print(f"[MQTT] 未找到用户 {user_id} 的数据")
        except json.JSONDecodeError:
            debug_print(f"[MQTT] 无法解析JSON消息: {msg.payload}")
        except Exception as e:
            debug_print(f"[MQTT] 处理消息时发生异常: {e}")
            debug_print(f"[MQTT] 异常类型: {type(e).__name__}")
            debug_print(f"[MQTT] 异常详情: {str(e)}")
            debug_print(f"[MQTT] 异常堆栈:\n{traceback.format_exc()}")
    async def autobiography_auto_generate_task(
        self, check_interval: int = 600, inactivity_threshold: int = 1500
    ):
        """
        守护任务：定期检查用户活跃状态并自动生成自传
        规则：
          - 每 check_interval 秒（默认10分钟）检查一次
          - 仅针对角色为 "autobiography_assistant" 的用户
          - 如果用户活跃（chat_autobiography的turn_id变化超过60），则运行自传生成
          - 如果用户25分钟(inactivity_threshold秒)没有活跃，也自动运行一次
        """
        debug_print("[自动自传生成] 守护任务已启动")
        r = get_redis_client()
     
        while True:
            try:
                await asyncio.sleep(check_interval)
                now_ts = int(time.time())
                user_ids = r.smembers("user_ids")  # set[bytes]
                debug_print("[自动自传生成] 定时自传总结开始")
                for uidb in user_ids:
                    user_id = uidb.decode()
                    user_data = get_user_data(user_id)
                    
                    if not user_data:
                        continue
                    

                    
                    # 获取用户的chat_autobiography信息
                    chat_autobiography = user_data.get("chat_autobiography", [])
                   
                    # 从最后一条记录中获取turn_id，而不是使用列表长度
                    current_turn_id = 0
                    if isinstance(chat_autobiography, list) and chat_autobiography:
                        last_message = chat_autobiography[-1]
                        if isinstance(last_message, dict) and 'turn_id' in last_message:
                            current_turn_id = last_message['turn_id']
                    last_active_time = int(user_data.get("last_active_time", 0))
                    

                    # 判断是否需要生成自传
                    should_generate = True
                    
                    # 条件2：用户25分钟没有活跃
                    if now_ts - last_active_time >= inactivity_threshold:
                        debug_print(f"[自动自传生成] 用户 {user_id} 25分钟未活跃，停止自传生成")
                        should_generate = False
                    
                    # 如果需要生成自传
                    if should_generate:
                        try:
                            # 确保用户有规范化自传总库
                            if user_data.get("long_term_memory_autobiography"):
                                # 先进行自动总结，把最近的对话内容添加到autobio_canonical中
                                debug_print(f"[自动自传生成] 用户 {user_id} 开始进行自动总结")
                                await self._auto_summarize_now(
                                    user_id, user_data, prefer_autobiography=True
                                )
                                # 重新获取用户数据，确保包含最新的总结结果
                                user_data = get_user_data(user_id)
                                
                                # 然后生成自传
                                debug_print(f"[自动自传生成] 用户 {user_id} 开始生成自传")
                                await self.generate_and_save_autobiography(
                                    user_id, 
                                    user_data, 
                                    params={
                                        "max_chapters": 20,
                                        "target_tokens_per_chapter": 900,
                                    },
                                )
                                debug_print(f"[自动自传生成] 用户 {user_id} 自传生成成功")
                            else:
                                debug_print(f"[自动自传生成] 用户 {user_id} 没有long_term_memory_autobiography，跳过")
                        except Exception as e:
                            debug_print(f"[自动自传生成] 用户 {user_id} 自传生成异常: {e}")
                            debug_print(f"[自动自传生成] 异常类型: {type(e).__name__}")
                            debug_print(f"[自动自传生成] 异常详情: {str(e)}")
                            debug_print(f"[自动自传生成] 异常堆栈:\n{traceback.format_exc()}")
                    
                    
            except Exception as e:
                debug_print(f"[自动自传生成] 守护任务异常: {e}")
                debug_print(f"[自动自传生成] 异常类型: {type(e).__name__}")
                debug_print(f"[自动自传生成] 异常详情: {str(e)}")
                debug_print(f"[自动自传生成] 异常堆栈:\n{traceback.format_exc()}")

    async def generate_and_save_autobiography(self, user_id: str, user_data: Dict[str, Any], params: Optional[Dict[str, Any]] = None):
        """
        生成并保存用户自传
        
        这个函数可以被手动调用，也可以被 autobiography_auto_generate_task 守护任务自动调用
        
        参数:
        - user_id: 用户ID
        - user_data: 用户数据字典
        - params: 可选的自传生成参数
        - should_read_aloud: 是否朗读自传内容，默认为True
        
        返回:
        - 包含自传生成结果信息的字符串
        """
        long_term_memory_autobiography = user_data.get("long_term_memory_autobiography", [])
        dynamic_memory_autobiography = user_data.get("dynamic_memory_autobiography", [])
        
        last_update_autobiography_time = user_data.get("autobio_outputs", {}).get("last_generated_ts", "")
        
        # 转换last_update_autobiography_time为datetime对象
        if not last_update_autobiography_time:
            last_update_autobiography_time = datetime.now()
        else:
            try:
                # 尝试将字符串转换为datetime对象
                last_update_autobiography_time = datetime.strptime(str(last_update_autobiography_time), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                try:
                    # 尝试将整数时间戳转换为datetime对象
                    last_update_autobiography_time = datetime.fromtimestamp(int(last_update_autobiography_time))
                except (ValueError, TypeError):
                    # 如果都失败，使用当前时间
                    last_update_autobiography_time = datetime.now()
        
        # 检查是否有数据
        if not long_term_memory_autobiography and not dynamic_memory_autobiography:
            debug_print(f"[自动自传生成] 用户 {user_id} 没有规范化的自传总库，跳过")
            return "还没有规范化的自传总库，暂时无法生成。"        
        # 检查数据格式是否正确
        valid_data = False
        for memory_list in [long_term_memory_autobiography, dynamic_memory_autobiography]:
            if memory_list and isinstance(memory_list, list):
                valid_data = True
                break
        
        if not valid_data:
            debug_print(f"[自动自传生成] 用户 {user_id} 自传数据格式不正确，跳过")
            return "自传数据格式不正确，无法生成自传。"
        
        # 收集更新时间大于last_update_autobiography_time的时间点和事件
        updated_times = []
        filtered_long_term_events = []
        filtered_dynamic_events = []
        
        # 遍历long_term_memory_autobiography中的事件
        for event in long_term_memory_autobiography:
            event_updated = False
            if isinstance(event.get("updated"), list):
                for update_item in event["updated"]:
                    # 处理集合类型的更新记录（用户数据格式）
                    if isinstance(update_item, dict):
                        for item in update_item:
                            try:
                                # 尝试解析时间格式
                                update_time = datetime.strptime(str(item), "%Y-%m-%d %H:%M:%S")
                                if not last_update_autobiography_time or update_time > last_update_autobiography_time:
                                    updated_times.append(str(item))
                                    event_updated = True
                            except ValueError:
                                continue
            # 如果事件有更新，则添加到过滤列表
            if event_updated:
                filtered_long_term_events.append(event)
                debug_print(f"[自动自传生成] 用户 {user_id} 自传事件长期记忆更新时间")
        
        # 遍历dynamic_memory_autobiography中的事件
        for event in dynamic_memory_autobiography:
            event_updated = False
            if isinstance(event.get("updated"), list):
                for update_item in event["updated"]:
                    # 处理集合类型的更新记录（用户数据格式）
                    if isinstance(update_item, dict):
                        for item in update_item:
                            try:
                                # 尝试解析时间格式
                                update_time = datetime.strptime(str(item), "%Y-%m-%d %H:%M:%S")
                                if not last_update_autobiography_time or update_time > last_update_autobiography_time:
                                    updated_times.append(str(item))
                                    event_updated = True
                            except ValueError:
                                continue
            # 如果事件有更新，则添加到过滤列表
            if event_updated:
                debug_print(f"[自动自传生成] 用户 {user_id} 自传事件动态记忆更新时间")
                filtered_dynamic_events.append(event)
        
        # 检查是否有章节内容，如果没有，则使用完整的记忆列表
        has_existing_chapters = False
        existing_outputs = user_data.get("autobio_outputs", {})
        if existing_outputs and "chapters_md" in existing_outputs and existing_outputs["chapters_md"]:
            has_existing_chapters = True
        
        # 如果没有符合条件的更新时间且已有章节内容，则跳过自传生成
        if not updated_times and has_existing_chapters:
            debug_print(f"[自动自传生成] 用户 {user_id} 没有新的自传数据更新，跳过自传生成")
            return "没有新的自传数据更新，本次跳过自传生成。"
            
          
        # 决定使用过滤后的事件列表还是完整的记忆列表
        events_to_use = (filtered_long_term_events, filtered_dynamic_events) if has_existing_chapters else (long_term_memory_autobiography, dynamic_memory_autobiography)
        
        result = await self.react_processor.generate_autobiography_book(user_id, user_data, events_to_use[0], events_to_use[1], params or {}, has_existing_chapters)
        
        if not result or not result.ai_response:
            err = getattr(result, "error", "生成失败")
            debug_print(f"[自动自传生成] 用户 {user_id} 生成自传失败：{err}")
            return f"生成自传失败：{err}"

        payload = json.loads(result.ai_response)

        # 1) 先存进 user_data（内存或 Redis）
        out = user_data.get("autobio_outputs", {})
        # 使用当前时间作为生成时间戳
        out["last_generated_ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        out["outline"] = payload.get("outline", {})
        out["chapters_md"] = payload.get("chapters_md", "")
        out["timeline_and_checklist_md"] = payload.get("timeline_and_checklist_md", "")
        user_data["autobio_outputs"] = out
        user_data["last_update_autobiography_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_user_data(user_id, user_data)

        # 2) 同步落地到"当前目录"
        paths = self._persist_autobio_outputs_local(user_id, payload)  # <- 就是这里


        return (
            "自传大纲与正文已生成并保存：\n"
            f"- 根目录: {paths['root_dir']}\n"
            f"- 大纲: {paths['outline_path']}\n"
            f"- 正文: {paths['chapters_path']}\n"
            f"- 年表与核对: {paths['timeline_path']}"
            )
    async def read_autobiography(self, user_data:dict, user_input:str):
        return await self.read_autobiography_async(user_data, user_input)

    def _safe_name(self, name: str) -> str:
        """把 user_id 等转为安全的文件夹名。"""
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(name))[:64] or "user"

    def _write_text_file(self, path: str, content: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content or "")

    def _write_json_file(self, path: str, obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj if obj is not None else {}, f, ensure_ascii=False, indent=2)

    def _persist_autobio_outputs_local(self, user_id: str, payload: Dict[str, Any], base_dir: Optional[str] = None) -> dict:
        """
        把生成的自传结果落到本地当前目录：
        ./autobio_outputs/<user_id>/<YYYYMMDD_HHMMSS>/{outline.json,chapters.md,timeline_and_checklist.md}
        返回各文件的绝对路径字典。
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = base_dir or os.path.join(os.getcwd(), "data", "autobio_outputs", self._safe_name(user_id), ts)
        outline_path = os.path.join(root, "outline.json")
        chapters_path = os.path.join(root, "chapters.md")
        timeline_path = os.path.join(root, "timeline_and_checklist.md")

        self._write_json_file(outline_path, payload.get("outline"))
        self._write_text_file(chapters_path, payload.get("chapters_md", ""))
        self._write_text_file(timeline_path, payload.get("timeline_and_checklist_md", ""))

        return {
            "root_dir": root,
            "outline_path": outline_path,
            "chapters_path": chapters_path,
            "timeline_path": timeline_path,
        }

    async def daily_psych_eval_task(self, run_hour: int = 2, run_minute: int = 0,
                                    max_concurrency: int = 20, skip_if_no_turns: bool = True):
        """
        每天固定时间，为每个 user_id 生成一份心理状态报告（LLM 被动评测并本地落盘）。
        - run_hour/run_minute: 每天生成的时间（服务器本地时间）
        - max_concurrency: 并发限流，保护 Redis/LLM
        - skip_if_no_turns: 若近30天没对话则跳过（可改为 False 强制每天都有一份）
        """

        def seconds_until_next_run() -> float:
            now = datetime.now()
            tgt = now.replace(hour=run_hour, minute=run_minute, second=0, microsecond=0)
            if tgt <= now:
                tgt += timedelta(days=1)
            return (tgt - now).total_seconds()

        debug_print(f"[心理日报] 任务已启动（每天 {run_hour:02d}:{run_minute:02d}）")
        sem = asyncio.Semaphore(max_concurrency)

        async def handle_one(uid: str):
            async with sem:
                try:
                    u = get_user_data(uid) or {}
                    if skip_if_no_turns and u.get("ema", {}).get("passive", {}).get("turns", 0) == 0:
                        return
                    await self.mental.llm_passive_evaluate(uid, u)
                except Exception as e:
                    debug_print(f"[心理日报] {uid} 生成失败: {e}")
                    debug_print(f"[心理日报] 异常类型: {type(e).__name__}")
                    debug_print(f"[心理日报] 异常详情: {str(e)}")
                    debug_print(f"[心理日报] 异常堆栈:\n{traceback.format_exc()}")

        while True:
            # 计算距离下次任务开始的秒数（每天固定时间）
            sleep_s = seconds_until_next_run()
            await asyncio.sleep(sleep_s)

            # 执行任务
            try:
                r = get_redis_client()
                user_ids = [x.decode() for x in r.smembers("user_ids")]
                if not user_ids:
                    debug_print("[心理日报] 无用户可生成")
                else:
                    debug_print(f"[心理日报] 开始为 {len(user_ids)} 个用户生成……")
                    tasks = [handle_one(uid) for uid in user_ids]
                    await asyncio.gather(*tasks)
                    debug_print("[心理日报] 全部生成完成")
            except Exception as e:
                debug_print(f"[心理日报] 任务异常: {e}")
                debug_print(f"[心理日报] 异常类型: {type(e).__name__}")
                debug_print(f"[心理日报] 异常详情: {str(e)}")
                debug_print(f"[心理日报] 异常堆栈:\n{traceback.format_exc()}")

            # 完成后，等待下一天的同一时间点
            # 这里用一个循环等待，直到日程到点
            # 也可以直接用sleep(s)继续等待到第二天
            # 但为了简洁，直接调用下一次计算
    # 格式化自传内容（第二段代码）
    

async def start_flask_api_server(flask_script_path="app_api.py", flask_port=5000, use_uvicorn=True,url="localhost" ):
    """异步启动 Flask API 服务器"""
    try:
        # 获取Python可执行文件路径
        python_executable = sys.executable
        
        if use_uvicorn:
            # 使用 uvicorn 启动 ASGI 应用
            # app_api:asgi_app 指向 app_api.py 文件中的 asgi_app 对象
            module_name = flask_script_path.replace('.py', '') + ':asgi_app'
            process = await asyncio.create_subprocess_exec(
                python_executable, "-m", "uvicorn",
                module_name,
                "--host", url,
                "--port", str(flask_port),
                "--log-level", "info",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=os.getcwd()  # 设置工作目录
            )
            debug_print(f"Flask API服务已通过uvicorn启动，端口: {flask_port}")
        else:
            # 传统方式直接运行Python脚本
            process = await asyncio.create_subprocess_exec(
                python_executable,
                flask_script_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=os.getcwd()  # 设置工作目录
            )
            debug_print(f"Flask API服务已直接启动，端口: {flask_port}")
        
        # 监听 Flask API 的标准输出和错误输出
        asyncio.create_task(log_subprocess_output(process.stdout, "Flask-API-stdout"))
        asyncio.create_task(log_subprocess_output(process.stderr, "Flask-API-stderr"))
        
        # 返回进程对象以便后续管理
        return process
    except Exception as e:
        debug_print(f"启动 Flask API 服务失败: {e}")
        debug_print(f"异常类型: {type(e).__name__}")
        debug_print(f"异常详情: {str(e)}")
        debug_print(f"异常堆栈:\n{traceback.format_exc()}")
        return None


async def start_redis_server(redis_executable="redis-server", redis_port=6379, url="localhost", redis_password=None):
    """异步启动 Redis 服务器"""

    # 当前目录下的 data/redis 文件夹路径
    redis_data_dir = os.path.join(os.getcwd(), 'data/redis')

    # 确保目录存在
    os.makedirs(redis_data_dir, exist_ok=True)

    cmd = [
        redis_executable,
        "--port", str(redis_port),                # 设置 Redis 端口
        "--bind", url,                           # 设置 Redis 监听地址
        "--save", "60", "1",                     # RDB 快照: 每 60 秒有 1 次变更保存一次
        "--dir", redis_data_dir,                 # 数据文件路径
        "--dbfilename", "dump.rdb",              # RDB 文件名
        "--appendonly", "yes",                   # 启用 AOF 持久化
        "--appendfilename", "appendonly.aof",   # AOF 文件名
        "--maxmemory", "256mb",                  # 最大内存限制
        "--maxmemory-policy", "allkeys-lfu",    # LFU 策略
    ]

    if redis_password:
        # 设置访问密码, 启用 requirepass 选项
        cmd += ["--requirepass", redis_password]

    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # 监听 Redis 的标准输出和错误输出
        asyncio.create_task(log_subprocess_output(process.stdout, "Redis-stdout"))
        asyncio.create_task(log_subprocess_output(process.stderr, "Redis-stderr"))

        return process
    except Exception as e:
        print(f"启动 Redis 服务失败: {e}")
        print(f"异常类型: {type(e).__name__}")
        print(f"异常详情: {str(e)}")
        print(f"异常堆栈:\n{traceback.format_exc()}")
        return None


async def log_subprocess_output(pipe, label):
    """异步记录子进程的输出"""
    while True:
        line = await pipe.readline()
        if line:
            print(f"[{label}] {line.decode().strip()}")
        else:
            break

async def start_ai_service(
    host="localhost", port=50052, use_tls=False, max_workers=60, servicer_instance=None
):
    """启动AI服务服务器 - 异步版本"""
    try:
        server = grpc.aio.server(
            options=[
                ("grpc.max_send_message_length", 10 * 1024 * 1024),
                ("grpc.max_receive_message_length", 10 * 1024 * 1024),
            ]
        )

        if servicer_instance is None:
            servicer_instance = AIServiceImpl()
        ai_service_pb2_grpc.add_AIServiceServicer_to_server(servicer_instance, server)

        server_address = f"{host}:{port}"

        if use_tls:
            debug_print("TLS支持尚未实现")
        else:
            server.add_insecure_port(server_address)

        await server.start()
        debug_print(f"AI服务已启动于 {server_address}")

        return server
    except Exception as e:
        debug_print(f"启动AI服务失败: {e}")
        debug_print(f"异常类型: {type(e).__name__}")
        debug_print(f"异常详情: {str(e)}")
        debug_print(f"异常堆栈:\n{traceback.format_exc()}")
        return None

async def main():
    # 获取配置
    host = get_setting("grpc_ai.host", "localhost")
    port = get_setting("grpc_ai.port", 60052)
    use_tls = get_setting("grpc_ai.use_tls", False)
    redis_port = get_setting("redis.port", 6380)  # Redis 端口
    flask_port = get_setting("flask_api.port",60053)  # Flask API 端口
    

    # Redis 已经在端口 6380 运行，跳过启动
    print(f"使用现有的 Redis 服务，端口: {redis_port}")
    redis_process = None  # 不启动新的 Redis
    
    # 启动 Flask API 服务（异步）
    # 可以通过环境变量或配置文件控制是否使用uvicorn
    use_uvicorn = get_setting("flask_api.use_uvicorn", True)  # 默认使用uvicorn
    url =  get_setting("flask_api.url", "localhost")
    flask_process = await start_flask_api_server(
        flask_script_path="app_api.py", 
        flask_port=flask_port,
        use_uvicorn=use_uvicorn,
        url = url
    )
    
    if flask_process is None:
        print("Flask API 服务启动失败，但继续启动主服务")

    # 启动 AI 服务
    ai_service_impl = AIServiceImpl()

    # 启动任务，比如数据汇总等
    asyncio.create_task(ai_service_impl.daily_chat_summary_task())
    #asyncio.create_task(ai_service_impl.idle_autosummary_task())
    asyncio.create_task(ai_service_impl.autobiography_auto_generate_task())

    # 启动 gRPC 服务
    server = await start_ai_service(
        host=host, port=port, use_tls=use_tls, servicer_instance=ai_service_impl
    )

    if server:
        try:
            await server.wait_for_termination()
        except KeyboardInterrupt:
            print("接收到中断信号，正在停止服务...")
            await server.stop(0)
            print("AI服务已停止")
        finally:
            # 停止 Flask API 服务
            if flask_process:
                print("正在停止 Flask API 服务...")
                flask_process.terminate()
                try:
                    await asyncio.wait_for(flask_process.wait(), timeout=5.0)
                    print("Flask API 服务已停止")
                except asyncio.TimeoutError:
                    print("Flask API 服务停止超时，强制终止")
                    flask_process.kill()
                    await flask_process.wait()
            

    else:
        print("gRPC 服务器启动失败，正在停止其他服务...")
        
        # 停止 Flask API 服务
        if flask_process:
            print("正在停止 Flask API 服务...")
            flask_process.terminate()
            await flask_process.wait()
            print("Flask API 服务已停止")
        

if __name__ == "__main__":
    asyncio.run(main())