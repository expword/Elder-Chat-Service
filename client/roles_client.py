import asyncio
import traceback
from typing import Dict, Any, Optional
import logging
import re
import json
from client.llm_client import MultiModelClient
from client.prompt import PROMPTS
from datetime import datetime
import jieba

# 配置日志（你可以根据需要调整日志输出位置与格式）
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s"
)
logger = logging.getLogger("ReActProcessor")


class ProcessingResult:
    def __init__(
        self,
        ai_response: Optional[str] = None,
        is_tool_call: bool = False,
        tool_name: str = "",
        tool_params: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        self.ai_response = ai_response
        self.is_tool_call = is_tool_call
        self.tool_name = tool_name
        self.tool_params = tool_params or {}
        self.error = error


class ReActProcessor:

    def __init__(self):
        self.client = MultiModelClient()

    async def process_user_input(
            self,
            user_input: str,
            user_id: str,
            input_parameters: Dict[str, Any],
            dialog_history: Optional[list] = None,
            user_data: Optional[dict] = None,
            tts_stream_callback=None,
            predicted_label = None,
        ) -> ProcessingResult:
            # ==== system / user 分离：规则进 system；画像/上下文+本轮输入进 user ====
            user_type = input_parameters.get("user_type")
            role = {   
                    17: "family_assistant",
                    18: "alz_companion_assistant",
                    19: "autobiography_assistant",
                }
            role_key = role.get(predicted_label, "") or (user_data or {}).get("user_role_name", "")
            final_prompt = []
            week_days = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
            now = datetime.now()
            now_ts = int(now.timestamp())

            final_prompt = []

            # 摔倒关怀提示（近30天且需要通知家属）
            def _build_fall_notice(u: dict) -> str:
                try:
                    fall_session = (u or {}).get("fall_session", {}) or {}
                    if not isinstance(fall_session, dict):
                        return ""
                    if fall_session.get("final_decision") != "escalate_family":
                        return ""
                    created_ts = int(fall_session.get("created_ts", 0))
                    if created_ts <= 0:
                        return ""
                    diff = now_ts - created_ts
                    if diff < 0:
                        return ""
                    if diff > 30 * 24 * 3600:
                        return ""
                    days = max(1, diff // (24 * 3600))
                    return f"提醒：老人于{days}天前有摔倒报警记录，请适当关注其身体状况。"
                except Exception:
                    return ""
            fall_notice = _build_fall_notice(user_data)

            # ---------- system ----------
            need_default_logic = True  # 标记是否需要执行默认逻辑
            if user_data.get("fall_session",{}).get("state", "") == "COLLECT" and user_data.get("fall_session",{}).get("fall_detected", ""):
                logger.info(f"进入摔倒分支")
                final_prompt.append({"role": "system", "content": user_input})
                need_default_logic = False  # 摔倒急救只需要 system 消息
            elif role_key and user_input == "device startup":
                print("[DEBUG] 进入 device startup 分支")
                # 保持原有开机逻辑（只注入 system）
                prompt_prefix = PROMPTS.get("boot_greeting", "family_assistant").format(
                    preference=(user_data or {}).get("preference", ""),
                    character=(user_data or {}).get("character", ""),
                    dynamic_memory=(user_data or {}).get("dynamic_memory", ""),
                    now_mood=(user_data or {}).get("now_mood", ""),
                    disease=(user_data or {}).get("disease", []),
                    user_gender=(user_data or {}).get("user_gender", ""),
                    time=now.strftime("%Y-%m-%d %H:%M:%S") + " " + week_days[now.weekday()],  # weekday() 返回 0-6 表示星期几
                    dialogue_style=(user_data or {}).get("dialogue_style", {}),
                    dialogue_history=dialog_history[-10:],
                    name = (user_data or {}).get("user_name", ""),
                )
                if fall_notice:
                    prompt_prefix = f"{prompt_prefix}\n{fall_notice}"
                final_prompt.append({"role": "system", "content": prompt_prefix})
                need_default_logic = False  # 开机问候只需要 system 消息
            elif user_input == "*****救命，老人摔倒了*****":
                print("[DEBUG] 进入摔倒急救分支")
                prompt_prefix = PROMPTS.get("shuaidao", "").format(name = user_data.get("user_name", ""))
                final_prompt.append({"role": "system", "content": prompt_prefix})
                need_default_logic = False  # 摔倒急救只需要 system 消息
            elif isinstance(user_data.get("chat_repeat", {}), dict):
                chat_repeat_matched = False
                for key, value in user_data.get("chat_repeat", {}).items():
                    if predicted_label == 8 and value > 0 :
                        print(f"[DEBUG] 进入 chat_repeat 阅读自传分支: Key={key}, Value={value}")
                        # 结合你的业务逻辑处理
                        prompt_prefix = PROMPTS.get("read_autio", "")
                        final_prompt.append({"role": "system", "content": prompt_prefix})
                        text=f'自传内容\n{user_data.get("autobio_outputs",{}).get("chapters_md","")}\n历史记录{user_data.get("chat",[0,0,0,0,0,0,0])[-6]}\n用户输入：{user_input}'
                        final_prompt.append({"role": "user", "content": text})
                        chat_repeat_matched = True
                        need_default_logic = False  # 自传阅读已完整构建了 prompt
                        break
                
                if not chat_repeat_matched:
                    print("[DEBUG] chat_repeat 检查完毕，没有匹配项，需要执行默认逻辑")
                    # need_default_logic 保持 True
            else:
                print("[DEBUG] 进入默认处理分支")
                # need_default_logic 保持 True
            
            # 如果需要执行默认逻辑，构建标准的 system + history + user prompt
            if need_default_logic:
                # 规则模板优先取 ，不存在则回退到原 role_key
                system_key = f"{role_key}" if role_key else ""
                def _combine_reco(rc: dict) -> str:
                    try:
                        primary = rc.get("primary_recommendation") or ""
                        secondary = rc.get("secondary_recommendation") or ""
                        return f"{primary}{secondary}"
                    except Exception:
                        return ""
                if role_key == "family_assistant":
                    last_intent = (user_data or {}).get("last_intent", {})
                    description = last_intent.get("description", "")
                    new_topic = last_intent.get("new_topic", "")
                    
                    # 收集对话历史中的背景信息
                    background_info = []
                    if dialog_history and isinstance(dialog_history, list):
                        recent_history = dialog_history[-20:]  # 取最近20条消息
                        for turn in recent_history:
                            if turn.get("role") == "system":
                                background_info.append(turn.get("content", ""))
                    
                    background_text = "\n".join(background_info) if background_info else "无"
                    
                    system_msg = PROMPTS.get(role_key, "family_assistant").format(
                        new_topic=f"{description}" + f"{new_topic}",
                        dynamic_memory=(user_data or {}).get("dynamic_memory", ""),
                        recommendation_context=_combine_reco((user_data or {}).get("recommendation_context", {})),
                        background_info=background_text,
                        user_gender=(user_data or {}).get("user_gender", ""),
                        character=(user_data or {}).get("character", {}),
                        now_mood=(user_data or {}).get("now_mood", ""),
                        preference=(user_data or {}).get("preference", {}),
                        dislike=(user_data or {}).get("preference", {}).get("dislike", []),
                        disease=(user_data or {}).get("disease", []),
                        time=now.strftime("%Y-%m-%d %H:%M:%S") + " " + week_days[now.weekday()],  # weekday() 返回 0-6 表示星期几
                        dialogue_style=(user_data or {}).get("dialogue_style", {}),
                        name = (user_data or {}).get("user_name", ""),
                        birthday=(user_data or {}).get("user_birthday", ""),
                        age=(user_data or {}).get("user_age", ""),
                        city=(user_data or {}).get("user_city", ""),
                    )
                elif role_key == "autobiography_assistant":
                    system_msg = PROMPTS.get(role_key, "autobiography_assistant").format(
                        dynamic_memory_autobiography=(user_data or {}).get("dynamic_memory_autobiography", ""),
                        long_term_memory_autobiography=[event.get("event") for event in (user_data or {}).get("finish_autobiography", []) if isinstance(event, dict)],
                        # 通用画像
                        user_gender=(user_data or {}).get("user_gender", ""),
                        character=(user_data or {}).get("character", {}),
                        now_mood=(user_data or {}).get("now_mood", ""),
                        preference=(user_data or {}).get("preference", {}),
                        dislike=(user_data or {}).get("preference", {}).get("dislike", []),
                        disease=(user_data or {}).get("disease", []),
                        time=now.strftime("%Y-%m-%d %H:%M:%S") + " " + week_days[now.weekday()],  # weekday() 返回 0-6 表示星期几
                        dialogue_style=(user_data or {}).get("dialogue_style", {}),
                        name = (user_data or {}).get("user_name", "")
                    )
                else:
                    system_msg = PROMPTS.get(role_key, "family_assistant").format(
                        dynamic_memory=(user_data or {}).get("dynamic_memory", ""),
                        # 通用画像
                        user_gender=(user_data or {}).get("user_gender", ""),
                        character=(user_data or {}).get("character", {}),
                        now_mood=(user_data or {}).get("now_mood", ""),
                        preference=(user_data or {}).get("preference", {}),
                        dislike=(user_data or {}).get("preference", {}).get("dislike", []),
                        disease=(user_data or {}).get("disease", []),
                        time=now.strftime("%Y-%m-%d %H:%M:%S") + " " + week_days[now.weekday()],  # weekday() 返回 0-6 表示星期几
                        dialogue_style=(user_data or {}).get("dialogue_style", {}),
                        # 可选：推荐/话题
                        recommendation_context=_combine_reco((user_data or {}).get("recommendation_context", {})),
                        new_topic=(user_data or {}).get("last_intent", {}).get("new_topic", ""),
                        name=(user_data or {}).get("user_name", "")
                    )
                
                print(f"[DEBUG] system_key: {system_key}, system_msg长度: {len(system_msg)}")
                final_prompt.append({"role": "system", "content": system_msg})

                # ---------- 最近对话（仅保留 user/assistant，跳过 system） ----------
                rounds, turns_per_round = 10, 2
                take_n = rounds * turns_per_round
                
                if dialog_history and isinstance(dialog_history, list):
                    recent_history = dialog_history[-take_n:]
                    for turn in recent_history:
                        role = turn.get("role", "user")
                        if role in ("user", "assistant"):
                            final_prompt.append({"role": role, "content": turn.get("content", "")})

                # ---------- user ----------
                user_key = f"{role_key}__user" if role_key else ""
                # 自传角色动态记忆字段不同
                dynamic_field = (
                    (user_data or {}).get("dynamic_memory_autobiography", "")
                    if role_key == "autobiography_assistant"
                    else (user_data or {}).get("dynamic_memory", "")
                )

                
                
                user_ctx_template = PROMPTS.get(user_key, "{user_input}")
                #print(f"[DEBUG] user_ctx_template: {user_ctx_template[:50]}...")
                try:
                    user_context = user_ctx_template.format(
                        preference=(user_data or {}).get("preference", {}).get("like", "未提供"),
                        dislike=(user_data or {}).get("preference", {}).get("dislike", "未提供"),
                        character=(user_data or {}).get("character", "未提供"),
                        #dynamic_memory=dynamic_field,
                        #long_term_memory=(user_data or {}).get("finish_autobiography", "未提供"),
                        #dynamic_memory=(user_data or {}).get("dynamic_memory", "未提供"),
                        now_mood=(user_data or {}).get("now_mood", "未提供"),
                        disease=(user_data or {}).get("disease", "未提供"),
                        user_gender=(user_data or {}).get("user_gender", "未提供"),
                        time=now.strftime("%Y-%m-%d %H:%M:%S") + " " + week_days[now.weekday()],  # weekday() 返回 0-6 表示星期几
                        dialogue_style=(user_data or {}).get("dialogue_style", "未提供"),
                        user_input=user_input,
                        name=(user_data or {}).get("user_name", ""),
                    )
                    print(f"[DEBUG] user_context格式化成功: {len(user_context)} 个字符")
                except Exception as format_error:
                    print(f"[DEBUG] user_context格式化失败: {format_error}")
                    # 使用简化版本作为备用
                    user_context = f"【用户输入】\n{user_input}"
                    print(f"[DEBUG] 使用简化版本: {user_context}")
                final_prompt.append({"role": "user", "content": user_input})

            voice_id = (user_data or {}).get("voice_id")
            logger.info(
                f"[ReActProcessor] user_id={user_id} voice_id={voice_id} role={role_key} predicted_label={predicted_label} 输入: {user_input} "
            )
            
            # 检查 final_prompt 是否为空
            if not final_prompt:
                print("[ERROR] final_prompt 为空！使用默认配置")
                final_prompt = [
                    {"role": "system", "content": PROMPTS.get("family_assistant", "默认助手")},
                    {"role": "user", "content": f"用户输入：{user_input}"}
                ]
            
            
            #logger.info(f"[ReActProcessor] {final_prompt} ")
            # ==== 流式推理 + 自动降级（保留原逻辑） ====
            async def _stream_infer(model_name: str) -> str:
                content_list = []
                async for piece in self.client.chat_stream(model_name, message=final_prompt,timeout=10):
                    content_list.append(piece)
                    if tts_stream_callback:
                        await tts_stream_callback(piece)
                return "".join(content_list)

            try:
                ai_response = await _stream_infer("doubao")
            except Exception as e:
                logger.warning(
                    f"[ReActProcessor] user_id={user_id} role={role_key} "
                    f"doubao 失败，将切换 gpt-4.1-mini。异常: {e}"
                )
                logger.warning(f"[ReActProcessor] 异常类型: {type(e).__name__}")
                logger.warning(f"[ReActProcessor] 异常详情: {str(e)}")
                logger.warning(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
                try:
                    ai_response = await _stream_infer("gpt-4.1-mini")
                except Exception as e2:
                    logger.error(
                        f"[ReActProcessor] user_id={user_id} role={role_key} 两路模型都失败: {e2}",
                        exc_info=True,
                    )
                    return ProcessingResult(
                        ai_response=None,
                        is_tool_call=False,
                        tool_name="",
                        tool_params={},
                        error=str(e2),
                    )

            logger.info(
                f"[ReActProcessor] user_id={user_id} role={role_key} voice_id={voice_id} AI回复: {ai_response[:100]}"
            )
            return ProcessingResult(
                ai_response=ai_response,
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

    async def summarize_daily_content(
        self, user_id: str, daily_interactions: list, user_data: Optional[dict] = None,
        ) -> ProcessingResult:
        """
        总结用户当天的交互内容。
        :param user_id: 用户的ID。
        :param daily_interactions: 当天交互的文本列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始每日内容总结")

        if not daily_interactions:
            return ProcessingResult(
                ai_response="今天没有记录到任何交互。",
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        try:
            
            prompt_prefix = PROMPTS.get("daily_summary", "").format(
                preference = user_data.get("preference","") if user_data else "",
                character = user_data.get("character","") if user_data else "",
                favorite_songs = user_data.get("favorite_songs","") if user_data else "",
                user_gender = user_data.get("user_gender","") if user_data else "",
                dialogue_style = user_data.get("dialogue_style",{}) if user_data else "",
                
            )

            interaction_text = "\n".join(daily_interactions)
            summary_prompt = prompt_prefix + interaction_text
            print(f"[DEBUG] summary_prompt: {summary_prompt}")
            # 添加JSON格式要求的提示
            json_format_prompt = "\n\n请严格按照上述JSON格式示例输出，确保：1) 所有字段都存在；2) 键名完全一致；3) 只输出JSON，不要任何其他文字。"
            summary_prompt_with_json = summary_prompt + json_format_prompt

            max_retries = 3
            for attempt in range(max_retries):
                # 使用AI模型生成总结
                current_prompt = summary_prompt_with_json if attempt > 0 else summary_prompt
                summary_response = await self.client.chat("doubao", message=[{"role": "user", "content": current_prompt}],timeout=300)

                # 尝试解析为JSON
                try:
                    import json
                    json_response = json.loads(summary_response)
                    
                    # 验证必要字段是否存在
                    required_fields = ["daily_summary", "daily_event", "character", "preference", "favorite_songs", "daily_mood", "dialogue_style", "keyword"]
                    missing_fields = [field for field in required_fields if field not in json_response]
                    
                    if not missing_fields and json_response:
                        logger.info(
                            f"[ReActProcessor] user_id={user_id} 每日总结成功 (尝试 {attempt+1}/{max_retries}): {summary_response[:100]}"
                        )
                        return ProcessingResult(
                            ai_response=summary_response,
                            is_tool_call=False,
                            tool_name="",
                            tool_params={},
                        )
                    else:
                        logger.warning(
                            f"[ReActProcessor] user_id={user_id} 每日总结响应缺少字段 (尝试 {attempt+1}/{max_retries}): 缺少 {missing_fields}"
                        )
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"[ReActProcessor] user_id={user_id} 每日总结响应不是有效JSON (尝试 {attempt+1}/{max_retries}): {e}"
                    )
                    logger.warning(f"[ReActProcessor] 原始响应: {summary_response[:200]}...")

                # 如果不是最后一次尝试，添加更明确的格式提示
                if attempt < max_retries - 1:
                    summary_prompt_with_json = summary_prompt + json_format_prompt + f"\n\n重试要求：请严格按照JSON格式输出，确保所有字段都存在。这是第{attempt+2}次尝试。"

            # 所有重试都失败
            logger.error(
                f"[ReActProcessor] user_id={user_id} 每日总结多次尝试失败，返回非JSON格式"
            )
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error="生成的总结不是有效的JSON格式",
            )

        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 每日内容总结出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )

    async def summarize_mental_content(
        self, user_id: str, daily_interactions: list
        ) -> ProcessingResult:
        """
        总结用户当天的交互内容。
        :param user_id: 用户的ID。
        :param daily_interactions: 当天交互的文本列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始每日/日常心理风险总结")

        if not daily_interactions:
            return ProcessingResult(
                ai_response="今天没有记录到任何交互。",
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        try:
            

            max_retries = 3
            for attempt in range(max_retries):
                # 使用AI模型生成总结
                
                summary_response = await self.client.chat("gpt-4.1-mini", message=daily_interactions,timeout=300)
                summary_response = summary_response.strip("```").strip()
                
                # 尝试解析为JSON
                try:
                    json_response = json.loads(summary_response)
                    
                    # 检查是否包含必要的字段
                    if json_response:
                        logger.info(
                            f"[ReActProcessor] user_id={user_id} 每日/日常心理风险总结成功 (尝试 {attempt+1}/{max_retries}): {summary_response[:100]}"
                        )
                        return ProcessingResult(
                            ai_response=summary_response,
                            is_tool_call=False,
                            tool_name="",
                            tool_params={},
                        )
                    else:
                        logger.warning(
                            f"[ReActProcessor] user_id={user_id} 每日心理风险总结失败 (尝试 {attempt+1}/{max_retries})"
                        )
                except json.JSONDecodeError:
                    logger.warning(
                        f"[ReActProcessor] user_id={user_id} 每日心理风险总结响应不是有效JSON (尝试 {attempt+1}/{max_retries})"
                    )

                # 如果不是最后一次尝试，添加更明确的格式提示
                if attempt < max_retries - 1:
                    summary_prompt_with_json += "\n\n仅JSON格式返回，不要额外的任何内容。"

            # 所有重试都失败
            logger.error(
                f"[ReActProcessor] user_id={user_id} 每日心理风险总结多次尝试失败，返回非JSON格式"
            )
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error="生成的每日心理风险总结不是有效的JSON格式",
            )

        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 每日心理风险总结出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )
    async def extract_dynamic_memory_autobiography(
        self, user_id: str, message: list, user_data: dict
        ) -> ProcessingResult:
        """
        从【用户↔助手】对话 message 中抽取结构化自传信息，返回 JSON（字符串）。
       
        约定：模型若未返回严格 JSON，则提示"格式错误，要重新请求"，最多重试 3 次。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 自传短期记忆抽取 begin, message={len(message)}")

        # 空输入：直接返回空壳 JSON
        if not message:
            return ProcessingResult(
                ai_response=json.dumps(empty, ensure_ascii=False),
                is_tool_call=False, tool_name="", tool_params={}
            )

        # 渲染对话（只有 turn_id / speaker / text）
        dialog_lines = []        
        dialog_text = f"{message}"
        #logger.info(f"{dialog_text}")
        

        # 取提示词模板（你的 key）
        base_prompt = PROMPTS.get("dynamic_memory_autobiography", "").format( history = dialog_text, 
        dynamic_memory_autobiography = user_data.get("dynamic_memory_autobiography",[]) + user_data.get("long_term_memory_autobiography",[]),
        time = datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        logger.info(f"[prompt] {base_prompt}")
        
        # 重试逻辑（最多 3 次）
        max_retries = 3
        last_error = None
        for attempt in range(1, max_retries + 1):
            # 每次都强调"只输出 JSON"
            
            try:
                resp = await self.client.chat("gpt-4.1-mini", message =[{"role": "user", "content": base_prompt}],timeout=300)

                logger.info(f"[ReActProcessor] user_id={user_id} 结构化抽取短期记忆原始输出: {resp}")
                data = self._safe_json_parse(resp)
                if not isinstance(data, list):
                    # 非 JSON：记录并准备重试
                    last_error = f"格式错误，要重新请求（attempt={attempt})"

                    logger.warning(f"[ReActProcessor] user_id={user_id} 非JSON返回，第{attempt}次重试")
                    # 给模型一个简短"ncorrect请求"，再次发送
                    if attempt < max_retries:
                        correction = (
                            "上面的内容不是合法 JSON。请检查并严格只输出JSON，例如[{},{}]，不要用额外自然语言解释。"
                        )
                        resp = await self.client.chat("gpt-4.1-mini", message=[{"role": "user", "content": resp+correction}],timeout=300)
                        # 再次尝试解析
                        data = self._safe_json_parse(resp)
                        if isinstance(data, list):
                            # JSON格式正确，继续验证内容
                            pass
                        else:
                            continue  # 进入下一轮 attempt
                    else:
                        break  # 达到最大次数
                
                # 验证JSON内容是否符合格式要求
                is_valid, validation_error = self._validate_autobiography_json(data)
                if not is_valid:
                    last_error = f"JSON内容格式验证失败: {validation_error}"
                    logger.warning(f"[ReActProcessor] user_id={user_id} {last_error}")
                    if attempt < max_retries:
                        correction = (
                            f"上面的JSON格式不符合要求：{validation_error}。请按照示例格式重新输出JSON。"
                        )
                        resp = await self.client.chat("gpt-4.1-mini", message=[{"role": "user", "content": resp+correction}],timeout=300)
                        # 再次尝试解析和验证
                        data = self._safe_json_parse(resp)
                        if isinstance(data, list):
                            is_valid, validation_error = self._validate_autobiography_json(data)
                            if is_valid:
                                # 验证成功，继续落盘
                                pass
                            else:
                                continue  # 进入下一轮 attempt
                        else:
                            continue  # 进入下一轮 attempt
                    else:
                        break  # 达到最大次数
                
                # 走到这里：data 是有效的 list 并且通过验证
                payload = json.dumps(data, ensure_ascii=False)
                logger.info(f"[ReActProcessor] user_id={user_id} 自传短期结构化抽取OK，格式验证通过, bytes={len(payload.encode('utf-8'))}")
                return ProcessingResult(
                    ai_response=payload,
                    is_tool_call=False,
                    tool_name="",
                    tool_params={},
                )
            except Exception as e:
                last_error = str(e)
                logger.error(f"[ReActProcessor] user_id={user_id} 结构化抽取异常: {e}", exc_info=True)
                # 继续下一次重试

        # 到这里说明 3 次都失败
        err_msg = f"格式错误：模型未返回合法 JSON，已重试{max_retries}次"
        if last_error:
            err_msg += f"；最后一次错误：{last_error}"
        return ProcessingResult(
            ai_response=None,
            is_tool_call=False,
            tool_name="",
            tool_params={},
            error=err_msg,
        )


    @staticmethod
    def _validate_autobiography_json(data) -> tuple[bool, str]:
        """
        验证自传JSON数据格式是否符合要求
        返回: (is_valid, error_message)
        """
        if not isinstance(data, list):
            return False, "返回数据必须是数组格式"
        
        if len(data) == 0:
            return True, ""  # 空数组是有效的
        
        # 必需的字段
        required_fields = {
            "event": str,      # 事件名字（简洁）
            "what": str,       # 事件内容（一句话说明发生了什么）
            "who": str,        # 相关人员（用逗号分隔）
            "where": str,      # 地点
            "when": str,       # 时间
            "why": str,        # 原因
            "how": str,        # 操作/经过
            "summary": str,    # 事件简短总结
            "is_ok": str,      # 是否完整（"yes" 或 "no"）
            "created_time": str, # 创建时间
            "updated": list    # 更新记录数组
        }
        
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                return False, f"数组第{i+1}个元素必须是对象"
            
            # 检查必需字段
            for field, field_type in required_fields.items():
                if field not in item:
                    return False, f"第{i+1}个事件缺少必需字段: {field}"
                
                if not isinstance(item[field], field_type):
                    return False, f"第{i+1}个事件的字段 {field} 类型错误，期望 {field_type.__name__}，实际 {type(item[field]).__name__}"
            
            # 验证 is_ok 字段值
            if item["is_ok"] not in ["yes", "no"]:
                return False, f"第{i+1}个事件的 is_ok 字段值必须是 'yes' 或 'no'，实际值: {item['is_ok']}"
            
            # 验证 created_time 时间格式
            try:
                from datetime import datetime
                datetime.strptime(item["created_time"], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return False, f"第{i+1}个事件的 created_time 格式错误，应为 {{YYYY-MM-DD HH:MM:SS,更新的内容}}"
            
            # 验证 updated 数组
            if not isinstance(item["updated"], list):
                return False, f"第{i+1}个事件的 updated 字段必须是数组"
            
            for j, update_item in enumerate(item["updated"]):
                if not isinstance(update_item, dict):
                    return False, f"第{i+1}个事件的 updated 数组第{j+1}个元素必须是对象"
                
                # updated 对象应该只有一个键值对：时间->描述
                if len(update_item) != 1:
                    return False, f"第{i+1}个事件的 updated 数组第{j+1}个元素应只包含一个时间-描述键值对"
                
                # 验证时间格式
                for time_key in update_item.keys():
                    try:
                        datetime.strptime(time_key, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        return False, f"第{i+1}个事件的 updated 时间格式错误: {time_key}，应为 YYYY-MM-DD HH:MM:SS"
        
        return True, ""

    @staticmethod
    def _safe_json_parse(s: str):
        import json
        s = s.strip("```").strip()
        # 先全量尝试
        try:
            return json.loads(s)
        except Exception:
            pass
        # 尝试brace计数法
        first = s.find('{')
        if first == -1:
            return None
        stack = []
        for i, c in enumerate(s[first:]):
            if c == '{':
                stack.append('{')
            elif c == '}':
                stack.pop()
                if not stack:
                    json_candidate = s[first:first + i + 1]
                    try:
                        return json.loads(json_candidate)
                    except Exception:
                        return None
        return None


    async def summarize_chat_content(
        self, user_id: str, daily_interactions: list, user_data: dict = {}
    ) -> ProcessingResult:
        """
        总结用户当天的交互内容。
        :param user_id: 用户的ID。
        :param daily_interactions: 当天交互的文本列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始日常内容总结")

        if not daily_interactions:
            return ProcessingResult(
                ai_response="今天没有记录到任何交互。",
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        try:
            # 使用每日总结提示词
            prompt_prefix = PROMPTS.get("short_chat", "")
            interaction_text = "\n".join(daily_interactions)
            summary_prompt = prompt_prefix.format(
                disease=user_data.get("disease", []), 
                short_chat=user_data.get("short_chat"),
                dialogue_style=user_data.get("dialogue_style", ""),
                preference=user_data.get("preference", ""),
                name = user_data.get("user_name", ""),
                city = user_data.get("user_city", ""),
                birthday = user_data.get("user_birthday", ""),
                age = user_data.get("user_age", ""),
                gender = user_data.get("user_gender", ""),
            )
            

          # 使用AI模型生成总结 - 添加重试机制
            max_retries = 3
            last_error = None
            summary_response = None

            for attempt in range(1, max_retries + 1):
                try:
                    response = await self.client.chat("gpt-4.1",message = [{"role": "user", "content": summary_prompt}],timeout=300)
                    # 尝试解析为JSON，验证格式
                    data = self._safe_json_parse(response)
                    if isinstance(data, dict):
                        summary_response = response
                        break
                    else:
                        last_error = f"返回内容不是有效的JSON格式（第{attempt}次尝试）"
                        logger.warning(f"[ReActProcessor] user_id={user_id} {last_error}")
                        # 第二次尝试时添加格式提示
                        if attempt < max_retries:
                            summary_prompt += "\n\n仅返回json格式，不需要任何额外输出。"
                except Exception as e:
                    last_error = f"请求出错: {str(e)}（第{attempt}次尝试）"
                    logger.warning(f"[ReActProcessor] user_id={user_id} {last_error}")
                    logger.warning(f"[ReActProcessor] 异常类型: {type(e).__name__}")
                    logger.warning(f"[ReActProcessor] 异常详情: {str(e)}")
                    logger.warning(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")

            if summary_response:
                logger.info(
                    f"[ReActProcessor] user_id={user_id} 日常内容总结: {summary_response}"
                )
                return ProcessingResult(
                    ai_response=summary_response,
                    is_tool_call=False,
                    tool_name="",
                    tool_params={},
                )
            else:
                error_msg = f"多次尝试后仍无法获取有效JSON响应: {last_error}"
                logger.error(f"[ReActProcessor] user_id={user_id} {error_msg}")
                return ProcessingResult(
                    ai_response=None,
                    is_tool_call=False,
                    tool_name="",
                    tool_params={},
                    error=error_msg,
                )
        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 日常内容总结出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )

    async def greet(
        self,
        user_input: str,
        user_id: str,
        input_parameters: dict,
        user_data: dict = {},
    ) -> ProcessingResult:
        """
        总结用户当天的交互内容。
        :param user_id: 用户的ID。
        :param daily_interactions: 当天交互的文本列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始问候")

        try:
            # 使用AI模型生成总结
            summary_response = await self.client.chat("doubao",message = [{"role": "user", "content": user_input}],timeout=300,temperature=1.3)

            logger.info(
                f"[ReActProcessor] user_id={user_id} 日常问候: {summary_response[:100]}"
            )
            return ProcessingResult(
                ai_response=summary_response,
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )
        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 日常问候出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )

    async def summarize_user_content(
        self,
        user_id: str,
        chat_content: list
    ) -> ProcessingResult:
        """
        总结用户对话内容，仅记录用户内容，返回特定格式的JSON数组。
        :param user_id: 用户的ID。
        :param chat_content: 对话内容列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始总结记忆内容")

        if not chat_content:
            return ProcessingResult(
                ai_response="[]",
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        try:
            # 提取用户内容
            user_messages = [msg for msg in chat_content if msg.get("role") == "user"]
            user_content = "\n".join([msg.get("content", "") for msg in user_messages])

            # 准备总结提示词
            prompt = f"""
            请你阅读以下对话内容，并总结其中**与用户本人直接相关**的信息。
            只保留能反映用户的行为、状态、计划、问题、需求、偏好、意图、经验或决定等内容。
            忽略与用户无关的叙述、系统提示、闲聊、重复性语句或他人信息。

            输出格式必须是一个JSON数组，仅包含一组元素，格式如下：
            [
                {{"role": "user", "content": "与用户有关的信息总结"}}
            ]

            不要输出任何解释、注释或额外内容。
            \n\n用户对话内容：\n{user_content}
            """


            # 使用AI模型生成总结
            max_retries = 3
            for attempt in range(max_retries):
                summary_response = await self.client.chat("gpt-4.1-mini", message=[{"role": "user", "content": prompt}], timeout=300)
                summary_response = summary_response.strip().strip("```json").strip("```")

                # 尝试解析为JSON
                try:
                    json_response = json.loads(summary_response)
                    # 检查是否为有效的JSON数组
                    if isinstance(json_response, list) and all(isinstance(item, dict) for item in json_response):
                        logger.info(
                            f"[ReActProcessor] user_id={user_id} 用户内容总结成功 (尝试 {attempt+1}/{max_retries}): {summary_response[:100]}"
                        )
                        return ProcessingResult(
                            ai_response=summary_response,
                            is_tool_call=False,
                            tool_name="",
                            tool_params={},
                        )
                    else:
                        logger.warning(
                            f"[ReActProcessor] user_id={user_id} 用户内容总结响应不是有效的JSON数组 (尝试 {attempt+1}/{max_retries})"
                        )
                except json.JSONDecodeError:
                    logger.warning(
                        f"[ReActProcessor] user_id={user_id} 用户内容总结响应不是有效JSON (尝试 {attempt+1}/{max_retries})"
                    )

                # 如果不是最后一次尝试，添加更明确的格式提示
                if attempt < max_retries - 1:
                    prompt += "\n\n请严格按照要求的JSON格式输出，不要包含任何额外的内容。"

            # 所有重试都失败
            logger.error(
                f"[ReActProcessor] user_id={user_id} 用户内容总结多次尝试失败，返回原始用户内容"
            )
            # 构造原始用户内容的JSON数组
            fallback_result = json.dumps([{"role": "user", "content": msg.get("content", "")} for msg in user_messages])
            return ProcessingResult(
                ai_response=fallback_result,
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 用户内容总结出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            # 发生异常时返回原始用户内容
            fallback_result = json.dumps([{"role": "user", "content": msg.get("content", "")} for msg in user_messages])
            return ProcessingResult(
                ai_response=fallback_result,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )

    async def audio_control(
        self,
        user_id: str,
        user_input: str,
        dialog_history: [dict],
        user_data: dict = {},
    ) -> ProcessingResult:
        """
        总结用户当天的交互内容。
        :param user_id: 用户的ID。
        :param daily_interactions: 当天交互的文本列表。
        :return: 包含总结的 ProcessingResult。
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始音乐控制")

        try:
            prompt = PROMPTS.get("audio_control","")
            message = prompt.format(user_input = user_input)
            logger.info(message)
            # 使用AI模型生成总结
            summary_response = await self.client.chat("doubao",message = [{"role": "user", "content": message}],timeout=300)

            logger.info(
                f"[ReActProcessor] user_id={user_id} 音乐识别: {summary_response}"
            )
            return ProcessingResult(
                ai_response=int(summary_response),
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )
        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 音乐控制出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )    

    async def intention_recognition(
        self, user_id: str, dialog_history: str, user_input: str, user_data: dict
        ) -> ProcessingResult:

        """
        识别用户当前的意图标签（0-29），支持结合最近两轮对话历史。
        :param user_id: 用户ID
        :param dialog_history: 最近的对话历史（str 格式，已拼接好）
        :param user_input: 当前用户输入
        :return: ProcessingResult，ai_response 只包含数字标签 X
        """
        logger.info(f"[ReActProcessor] user_id={user_id} 开始意图识别")
        user_role_name = user_data.get("user_role_name", "用户")
        intent_dict = {
            "0": "播放音频（故事/音乐/戏曲/相声等）",
            "1": "医疗咨询（用药/就医等；仅倾诉自身病情/询问自身病情=10）",
            "2": "暂无",
            "3": "搜索（仅限天气/新闻）",
            "4": "做菜（菜谱/烹饪指导）",
            "5": "食品安全/营养（变质可食性、搭配、建议）",
            "6": "法律咨询（政策/遗嘱/继承等）",
            "7": "闹钟提醒",
            "8": "生成自传（明确提出生成/撰写/整理）",
            "9": "乱七八糟（结合上下文仍完全不可理解）",
            "10": "闲聊（可理解但不属0–8/11–29，或混杂/模糊/情绪/调侃等）",
            "11": "音量增加",
            "12": "音量减少",
            "13": "音量最大",
            "14": "音量最小",
            "15": "暂无",
            "16": "关机/关闭设备/停止运行",
            "17": "家人型助手",
            "18": "安抚型助手",
            "19": "自传型助手",
            "20": "暂无",
            "21": "暂无",
            "22": "中文",
            "23": "英语",
            "24": "德语",
            "25": "西班牙语",
            "26": "法语",
            "27": "日语",
            "28": "韩语",
            "29": "葡萄牙语",
            "-1": "无"
        }


        try:
            roles ={
                    "family_assistant":"家人型助手",
                    "alz_companion_assistant":"安抚型助手",
                    "oral_history_guide_chatty":"自传型助手",    
                }
            # 从 PROMPTS 获取意图识别模板
            

            rounds = 2                      # 需要的轮数
            turns_per_round = 2              # 每轮包含 user+assistant 两条
            take_n = rounds * turns_per_round
            history = []

            if dialog_history and isinstance(dialog_history, list) and user_input != "device startup":
                # 只保留最近 take_n 条记录
                recent_history = dialog_history[-take_n:]

                
                for turn in recent_history:
                    role = turn.get("role", "user")
                    if role == "system":
                        role = "assistant"
                    content = turn.get("content", "")
                    history.append({"role": role, "content": content})

            prompt_template = PROMPTS.get("intention_recognition", "")
            intent_prompt = prompt_template.format(
                assistant_type=roles.get(user_role_name,""),
                dialog_history=f"{history}",
                user_input=user_input,
                last_intent = f'主要意图：{user_data.get("last_intent",{}).get("primary_intent","")}次要意图：{user_data.get("last_intent",{}).get("secondary_intent","")}'
            )
            #print(intent_prompt)

            # 调用大模型进行识别
            try:
                intent_response = await self.client.chat("doubao", message = [{"role": "user", "content": intent_prompt}],timeout=10)
            except Exception as e:
                logger.warning(
                    f"[ReActProcessor] user_id={user_id} intention_recognition doubao 失败，将切换 gpt-4.1-mini。异常: {e}"
                )
                logger.warning(f"[ReActProcessor] 异常类型: {type(e).__name__}")
                logger.warning(f"[ReActProcessor] 异常详情: {str(e)}")
                logger.warning(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
                try:
                    intent_response = await self.client.chat("doubao", message = [{"role": "user", "content": intent_prompt}],timeout=10)
                except Exception as e2:
                    logger.error(
                        f"[ReActProcessor] user_id={user_id} intention_recognition 两路模型都失败: {e2}",
                        exc_info=True,
                    )
                    # 如果两路都失败，返回默认值
                    return ProcessingResult(
                        ai_response=10,  # 默认标签
                        is_tool_call=False,
                        tool_name="",
                        tool_params={},
                        error=str(e2),
                    )
            

            # 提取数字标签（只保留 0-29）
            match = re.search(r"\b([0-9]|1\d|2\d)\b", intent_response)
            if match:
                label_num = match.group(1)
            else:
                label_num = "10"  # 识别失败时返回 -1

            cont = intent_dict[label_num]
            logger.info(
                f"[ReActProcessor] user_id={user_id} 模型原始输出: {cont}"
            )
            try:
                label_num = int(label_num)
            except (ValueError, TypeError):
                label_num = 10

            return ProcessingResult(
                ai_response=label_num,
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 意图识别出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )


    async def intention_recognition_last(
        self, user_data: dict, dialog_history: list
        ) -> ProcessingResult:
        """
        识别用户之前的意图标签并提问，支持结合最近两轮对话历史。
        :param user_id: 用户ID
        :param dialog_history: 最近的对话历史（str 格式，已拼接好）
        :param user_input: 当前用户输入
        :return: ProcessingResult，ai_response 只包含数字标签 X
        """
        user_id = user_data.get("user_id","")
        logger.info(f"[ReActProcessor] user_id={user_id} 开始对话历史意图识别")

        try:
            user_prompt = PROMPTS.get("intent_and_questions_v1", "").format(dialog_history = dialog_history)           
            # 调用大模型进行识别
            messages = [
                {"role": "user", "content": user_prompt}
            ]
            
            intent_response = await self.client.chat("gpt-4.1-mini", message=messages,timeout=30)
            return ProcessingResult(
                ai_response=intent_response.strip("```").strip(),
                is_tool_call=False,
                tool_name="",
                tool_params={},
            )

        except Exception as e:
            logger.error(
                f"[ReActProcessor] user_id={user_id} 意图识别出错: {e}",
                exc_info=True,
            )
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(
                ai_response=None,
                is_tool_call=False,
                tool_name="",
                tool_params={},
                error=str(e),
            )



    # ---------- 公共入口：一键生成 ----------
    async def generate_autobiography_book(
        self,
        user_id: str,
        user_data: dict,
        long_term_memory_autobiography: list,
        dynamic_memory_autobiography: list,
        params: Optional[Dict[str, Any]] = None,
        has_existing_chapters: bool = False,
        
    ) -> "ProcessingResult":
        """
        根据规范化自传总库，生成：
        - chapters_md: 章节体 Markdown（全文）
        - outline: 章节大纲 JSON
        - timeline_and_checklist_md: 年表 + 核对清单 Markdown
        - final_md: 经过后编辑的终稿（自动加开篇/结尾/段落标题/一致性修订）
        - toc: 自动提取的目录（JSON）
        - issues_report_md: 后编辑的核对报告（时间/冲突/缺口）
        结果以 JSON 字符串返回（ai_response 字段）。
        """
        existing_chapters_md = user_data.get("autobio_outputs", {}).get("chapters_md", "")
        try:
            if not long_term_memory_autobiography or not isinstance(long_term_memory_autobiography, list) or not dynamic_memory_autobiography or not isinstance(dynamic_memory_autobiography, list):
                return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error="long_term_memory_autobiography 为空")

            # 根据has_existing_chapters决定生成策略
            if has_existing_chapters and existing_chapters_md:
                # 已有章节内容，进行小范围更新
                print("++++++++++++++[开始进行自传小范围更新]++++++++++++++\n\n\n\n")
                
                # 1) 合并长期记忆和动态记忆中的事件
                all_new_events = []
                all_new_events.extend(long_term_memory_autobiography)
                all_new_events.extend(dynamic_memory_autobiography)
                
                # 2) 生成年表 + 核对清单
                timeline_and_checklist_md = await self._write_timeline_and_checklist(user_id, long_term_memory_autobiography, dynamic_memory_autobiography)
                print("++++++++++++++[年表 + 核对清单已完成]++++++++++++++\n\n\n\n")
                
                # 3) 执行自传更新
                updated_result = await self._update_existing_autobiography(
                    user_id=user_id,
                    existing_chapters_md=existing_chapters_md,
                    new_events=all_new_events,
                    timeline_md=timeline_and_checklist_md,
                    params=params or {}
                )
                
                # 4) 准备返回结果
                final_md = updated_result.get("final_md", existing_chapters_md)
                issues_report_md = updated_result.get("issues_report_md", "")
                toc = updated_result.get("toc", [])
                
                payload = {
                    "chapters_md": final_md,      # 更新后的终稿
                    "timeline_and_checklist_md": timeline_and_checklist_md, 
                    "toc": toc,                                  # 目录（JSON）
                    "issues_report_md": issues_report_md         # 核对报告（MD）
                }
            else:
                # 没有已有章节内容，执行完整自传生成
                print("++++++++++++++[开始进行自传完整生成]++++++++++++++\n\n\n\n")
                
                # 1) 大纲
                outline = await self._build_outline_from_canonical(user_id, long_term_memory_autobiography, dynamic_memory_autobiography, params or {})
                print("++++++++++++++[大纲已生成]++++++++++++++\n\n\n\n")

                if not outline or not isinstance(outline, dict) or not outline.get("chapters"):
                    return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error="生成大纲失败")

                # 2) 逐章写作 —— 并发版（最大并发=10，失败重试2次，并保持章节顺序）
                max_concurrency = 10
                sem = asyncio.Semaphore(max_concurrency)
                total_chapters = len(outline["chapters"])
                chapters_md_list: List[Optional[str]] = [None] * total_chapters  # 用索引保持顺序
                
                async def _gen_one(idx: int):
                    async with sem:
                        retry_count = 0
                        max_retries = 2
                        while True:
                            try:
                                chap_md = await self._write_chapter_by_index(
                                    user_id, long_term_memory_autobiography, dynamic_memory_autobiography, outline, idx, params or {}
                                )
                                chapters_md_list[idx] = (chap_md or "").strip()
                                return
                            except Exception as e:
                                retry_count += 1
                                print(f"第{idx+1}章生成失败，重试第 {retry_count} 次。错误信息：{e}")
                                print(f"异常类型: {type(e).__name__}")
                                print(f"异常详情: {str(e)}")
                                print(f"异常堆栈:\n{traceback.format_exc()}")
                                if retry_count >= max_retries:
                                    print(f"第{idx+1}章生成失败，已重试{max_retries}次，跳过该章。")
                                    chapters_md_list[idx] = f"第{idx+1}章生成失败。"
                                    return
                                # 指数级短暂退避，避免瞬间压满
                                await asyncio.sleep(min(0.5 * (2 ** (retry_count - 1)), 3.0))

                # 并发跑所有章节
                await asyncio.gather(*[asyncio.create_task(_gen_one(i)) for i in range(total_chapters)])
                # 组装为整本章节体
                chapters_md = "\n\n".join(
                    chapters_md_list[i] if chapters_md_list[i] is not None else f"第{i+1}章生成失败。"
                    for i in range(total_chapters)
                )
                print("++++++++++++++[逐章写作已完成]++++++++++++++\n\n\n\n")
                # 3) 年表 + 核对清单
                timeline_and_checklist_md = await self._write_timeline_and_checklist(user_id, long_term_memory_autobiography, dynamic_memory_autobiography)
                print("++++++++++++++[年表 + 核对清单已完成]++++++++++++++\n\n\n\n")
                # 4) ⭐ 成书后编辑（统一时间表述、加开头/结尾、小标题、一致性修订）
                post = await self._post_edit_book(
                    user_id=user_id,
                    long_term_memory_autobiography=long_term_memory_autobiography,
                    dynamic_memory_autobiography=dynamic_memory_autobiography,
                    outline=outline,
                    raw_chapters_md=chapters_md,
                    timeline_md=timeline_and_checklist_md,
                    params=params or {},
                )
                print("++++++++++++++[成书后编辑已完成]++++++++++++++\n\n\n\n")
                final_md = post.get("final_md", chapters_md)
                issues_report_md = post.get("issues_report_md", "")
                toc = post.get("toc", [])
                outline = post.get("outline", outline)

                payload = {
                    "outline": outline,
                    "chapters_md": final_md,      # 终稿（带开篇/结尾/小标题）
                    "timeline_and_checklist_md": timeline_and_checklist_md, 
                    "toc": toc,                                  # 目录（JSON）
                    "issues_report_md": issues_report_md         # 核对报告（MD）
                }

            #print(payload)
            return ProcessingResult(
                ai_response=json.dumps(payload, ensure_ascii=False),
                is_tool_call=False, tool_name="", tool_params={}
            )
        except Exception as e:
            logger.error(f"[ReActProcessor] 生成自传异常: {e}", exc_info=True)
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error=str(e))


    # ---------- 公共入口：一键生成 ----------
    async def generate_autobiography_book(
        self,
        user_id: str,
        user_data: dict,
        long_term_memory_autobiography: list,
        dynamic_memory_autobiography: list,
        params: Optional[Dict[str, Any]] = None,
        has_existing_chapters: bool = False,
        
    ) -> "ProcessingResult":
        """
        根据规范化自传总库，生成：
        - chapters_md: 章节体 Markdown（全文）
        - outline: 章节大纲 JSON
        - timeline_and_checklist_md: 年表 + 核对清单 Markdown
        - final_md: 经过后编辑的终稿（自动加开篇/结尾/段落标题/一致性修订）
        - toc: 自动提取的目录（JSON）
        - issues_report_md: 后编辑的核对报告（时间/冲突/缺口）
        结果以 JSON 字符串返回（ai_response 字段）。
        """
        existing_chapters_md = user_data.get("autobio_outputs", {}).get("chapters_md", "")
        try:
            if not long_term_memory_autobiography and not dynamic_memory_autobiography:
                return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error="long_term_memory_autobiography 为空")

            # 根据has_existing_chapters决定生成策略
            if has_existing_chapters and existing_chapters_md:
                # 已有章节内容，进行小范围更新
                print("++++++++++++++[开始进行自传小范围更新]++++++++++++++\n\n\n\n")

                # 1) 合并长期记忆和动态记忆中的事件
                all_new_events = []
                all_new_events.extend(long_term_memory_autobiography)
                all_new_events.extend(dynamic_memory_autobiography)

                outline = await self._build_outline_from_canonical(user_id, long_term_memory_autobiography, dynamic_memory_autobiography, params or {},user_data.get("autobio_outputs", {}).get("outline", {}))
                print("++++++++++++++[大纲已生成]++++++++++++++\n\n\n\n")
                # 2) 生成年表 + 核对清单
                timeline_and_checklist_md = await self._write_timeline_and_checklist(user_id, long_term_memory_autobiography, dynamic_memory_autobiography)
                print("++++++++++++++[年表 + 核对清单已完成]++++++++++++++\n\n\n\n")
                
                # 3) 执行自传更新
                updated_result = await self._update_existing_autobiography(
                    user_id=user_id,
                    existing_chapters_md=existing_chapters_md,
                    new_events=all_new_events,
                    timeline_md=timeline_and_checklist_md,
                    params=params or {},
                    outline=outline,
                )
                
                # 4) 准备返回结果
                final_md = updated_result.get("final_md", existing_chapters_md)
                issues_report_md = updated_result.get("issues_report_md", "")
                toc = updated_result.get("toc", [])
                
                payload = {
                    "outline": outline,
                    "chapters_md": final_md,      # 更新后的终稿
                    "timeline_and_checklist_md": timeline_and_checklist_md, 
                    "toc": toc,                                  # 目录（JSON）
                    "issues_report_md": issues_report_md         # 核对报告（MD）
                }
            else:
                # 没有已有章节内容，执行完整自传生成
                print("++++++++++++++[开始进行自传完整生成]++++++++++++++\n\n\n\n")
                
                # 1) 大纲
                outline = await self._build_outline_from_canonical(user_id, long_term_memory_autobiography, dynamic_memory_autobiography, params or {}, outline = user_data.get("autobio_outputs", {}).get("outline", {}))
                print("++++++++++++++[大纲已生成]++++++++++++++\n\n\n\n")

                if not outline or not isinstance(outline, dict) or not outline.get("chapters"):
                    return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error="生成大纲失败")

                # 2) 逐章写作 —— 并发版（最大并发=10，失败重试2次，并保持章节顺序）
                max_concurrency = 10
                sem = asyncio.Semaphore(max_concurrency)
                total_chapters = len(outline["chapters"])
                chapters_md_list: List[Optional[str]] = [None] * total_chapters  # 用索引保持顺序
                
                async def _gen_one(idx: int):
                    async with sem:
                        retry_count = 0
                        max_retries = 2
                        while True:
                            try:
                                chap_md = await self._write_chapter_by_index(
                                    user_id, long_term_memory_autobiography, dynamic_memory_autobiography, outline, idx, params or {}
                                )
                                chapters_md_list[idx] = (chap_md or "").strip()
                                return
                            except Exception as e:
                                retry_count += 1
                                print(f"第{idx+1}章生成失败，重试第 {retry_count} 次。错误信息：{e}")
                                print(f"异常类型: {type(e).__name__}")
                                print(f"异常详情: {str(e)}")
                                print(f"异常堆栈:\n{traceback.format_exc()}")
                                if retry_count >= max_retries:
                                    print(f"第{idx+1}章生成失败，已重试{max_retries}次，跳过该章。")
                                    chapters_md_list[idx] = f"第{idx+1}章生成失败。"
                                    return
                                # 指数级短暂退避，避免瞬间压满
                                await asyncio.sleep(min(0.5 * (2 ** (retry_count - 1)), 3.0))

                # 并发跑所有章节
                await asyncio.gather(*[asyncio.create_task(_gen_one(i)) for i in range(total_chapters)])
                # 组装为整本章节体
                chapters_md = "\n\n".join(
                    chapters_md_list[i] if chapters_md_list[i] is not None else f"第{i+1}章生成失败。"
                    for i in range(total_chapters)
                )
                print("++++++++++++++[逐章写作已完成]++++++++++++++\n\n\n\n")
                # 3) 年表 + 核对清单
                timeline_and_checklist_md = await self._write_timeline_and_checklist(user_id, long_term_memory_autobiography, dynamic_memory_autobiography)
                print("++++++++++++++[年表 + 核对清单已完成]++++++++++++++\n\n\n\n")
                # 4) ⭐ 成书后编辑（统一时间表述、加开头/结尾、小标题、一致性修订）
                post = await self._post_edit_book(
                    user_id=user_id,
                    long_term_memory_autobiography=long_term_memory_autobiography,
                    dynamic_memory_autobiography=dynamic_memory_autobiography,
                    outline=outline,
                    raw_chapters_md=chapters_md,
                    timeline_md=timeline_and_checklist_md,
                    params=params or {},
                )
                print("++++++++++++++[成书后编辑已完成]++++++++++++++\n\n\n\n")
                final_md = post.get("final_md", chapters_md)
                issues_report_md = post.get("issues_report_md", "")
                toc = post.get("toc", [])
                outline = post.get("outline", outline)

                payload = {
                    "outline": outline,
                    "chapters_md": final_md,      # 终稿（带开篇/结尾/小标题）
                    "timeline_and_checklist_md": timeline_and_checklist_md, 
                    "toc": toc,                                  # 目录（JSON）
                    "issues_report_md": issues_report_md         # 核对报告（MD）
                }

            #print(payload)
            return ProcessingResult(
                ai_response=json.dumps(payload, ensure_ascii=False),
                is_tool_call=False, tool_name="", tool_params={}
            )
        except Exception as e:
            logger.error(f"[ReActProcessor] 生成自传异常: {e}", exc_info=True)
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            return ProcessingResult(ai_response=None, is_tool_call=False, tool_name="", tool_params={}, error=str(e))



    # ---------- 子步骤：生成大纲 ----------
    async def _build_outline_from_canonical(self, user_id: str, long_term_memory_autobiography: list, dynamic_memory_autobiography: list, params: dict,outline: dict = {}) -> dict:
        """
        向大模型要章节大纲（JSON）。最多重试 3 次。
        产出结构示例：
        {"chapters":[{"title":"青年·初识社会","stage":"青年","sections":[{"title":"第一次工作","event_ids":["evt_0003","evt_0004"]}, ...]}]}
        """
        max_chapters = int(params.get("max_chapters", 10))
        prompt_tmpl = PROMPTS.get("build_outline_from_canonical","")
        if not prompt_tmpl:
            logger.error("[ReActProcessor] 未找到 build_outline_from_canonical 提示词")
            return {}


        base_prompt = prompt_tmpl.replace("{MAX_CHAPTERS}", str(max_chapters)).replace("{long_term_memory_autobiography}", f"{long_term_memory_autobiography}").replace("{dynamic_memory_autobiography}", f"{dynamic_memory_autobiography}")
        for attempt in range(1, 4):
            msg = base_prompt +f"如果有旧的自传大纲，则需要更新{outline}"+ "\n\n注意：必须只输出一个对象 JSON。"
            resp = await self.client.chat("doubao",message = [{"role": "user", "content": msg}],timeout=300)
            data = self._safe_json_parse(resp)
            if isinstance(data, dict) and "chapters" in data:
                return data
            # 纠错再试
            corr = "上次未返回合法 JSON 或缺少 chapters 字段。请严格只输出 JSON：{\"chapters\":[...]}"
            resp = await self.client.chat("doubao",message =[{"role": "user", "content": corr}],timeout=300)
            data = self._safe_json_parse(resp)
            if isinstance(data, dict) and "chapters" in data:
                return data
            logger.warning(f"[ReActProcessor] 大纲 JSON 第{attempt}次失败")
        return {}

    # ---------- 子步骤：逐章写作 ----------
    async def _write_chapter_by_index(
        self, user_id: str, long_term_memory_autobiography: list, dynamic_memory_autobiography: list, outline: dict, chapter_index: int, params: dict
    ) -> str:
        """
        取 outline 第 chapter_index 章的事件，组织 JSON，走"章节写作 Prompt"。
        """
        # 合并长期记忆和动态记忆中的事件
        all_events = []
        all_events.extend(long_term_memory_autobiography)
        all_events.extend(dynamic_memory_autobiography)

        # 构造事件映射表
        ev_map = {e.get("event"): e for e in all_events}

        # 获取章节列表和指定章节
        chapters = outline.get("chapters", [])
        if not chapters or chapter_index >= len(chapters):
            return ""
        chapter = chapters[chapter_index]

        # 用于存储处理过的事件信息
        used_events = set()
        chapter_events = []
        
        # 遍历章节中的每个部分
        sections = chapter.get("sections", []) or []
        for sec in sections:
            for event_name in (sec.get("event") or []):
                if event_name in ev_map and event_name not in used_events:
                    used_events.add(event_name)
                    chapter_events.append(ev_map[event_name])


        # 写作参数
        target_tokens = int(params.get("target_tokens_per_chapter", 2000))

        ch_prompt_tmpl = PROMPTS.get("autobio_chapter", "")
        if not ch_prompt_tmpl:
            logger.error("[ReActProcessor] 未找到 autobio_chapter 提示词")
            return ""

        
        user_prompt = (
            ch_prompt_tmpl
            .replace("{CHAPTER_TITLE}", chapter.get("title") or (chapter.get("stage") or "这一章"))
            .replace("{EVENTS}", f"{chapter_events}")
            .replace("{VALUES}", "{}")  # 价值观信息暂时为空
        )
        print(f"+++++++++++++++++++++++++++++{user_prompt}")
        md = await self.client.chat("gpt-4.1",message = [{"role": "user", "content": user_prompt}],timeout=300)
        return md
    # ---------- 子步骤：年表 + 核对清单 ----------
    async def _write_timeline_and_checklist(self, user_id: str, long_term_memory_autobiography: list, dynamic_memory_autobiography: list) -> str:
        """
        让模型基于长期记忆和动态记忆出一份简明年表 + 核对清单（只 Markdown）。
        """
        # 合并长期记忆和动态记忆中的事件
        all_events = long_term_memory_autobiography + dynamic_memory_autobiography
       
        tl_prompt = PROMPTS.get("autobio_timeline_checklist", "")
        if not tl_prompt:
            logger.error("[ReActProcessor] 未找到 autobio_timeline_checklist 提示词")
            return ""
        msg = tl_prompt.replace("{CANON}",f"{all_events}")
        print(msg)
        return await self.client.chat("doubao",message= [{"role": "user", "content": msg}],timeout=300)

    # ---------- 写作用事件投影（只保留写作必需字段） ----------
    def _project_event_for_writing(self, e: dict) -> dict:
        """
        只取写作需要的字段，避免把冗余噪声喂给模型。
        """
        keep = ["id","stage","title","time","location","people","cause","process","result","impact","emotion","keywords","source_turn_ids","confidence","missing_fields","conflict_notes"]
        out = {k: e.get(k) for k in keep if k in e}
        # 规范 turn_ids（升序、整型）
        ids = []
        for x in (out.get("source_turn_ids") or []):
            try:
                ids.append(int(x))
            except Exception:
                pass
        out["source_turn_ids"] = sorted(set(ids))
        return out

    async def _post_edit_book(
        self,
        user_id: str,
        long_term_memory_autobiography: list,
        dynamic_memory_autobiography: list,
        outline: dict,
        raw_chapters_md: str,
        timeline_md: str,
        params: dict,
    ) -> Dict[str, Any]:
        """
        成书后编辑：
        - 轻量校对时间线（只做表述统一与排序建议，不补不存在事实）
        - 自动生成开篇（序）与结尾（后记）
        - 为每一段添加标题（### 小标题，来自大纲/事件标题/时间地点拼接）
        - 保留原有 [turn#..] 脚注，不移除、不伪造
        - 输出 JSON：{"final_md": "...", "issues_report_md": "...", "toc": [...]}
        """
        # 可切换模型

        post_prompt_tmpl = PROMPTS.get("autobio_post_edit", "")
        if not post_prompt_tmpl:
            logger.error("[ReActProcessor] 未找到 autobio_post_edit 提示词")
            return {"final_md": raw_chapters_md, "issues_report_md": "", "toc": []}

        # 合并长期记忆和动态记忆中的事件
        all_events = []
        all_events.extend(long_term_memory_autobiography)
        all_events.extend(dynamic_memory_autobiography)
        
        prompt = (
            post_prompt_tmpl
            .replace("{OUTLINE}", f"{outline}")
            .replace("{TIMELINE}", timeline_md)
            .replace("{CANON}", f"{all_events}")
            .replace("{CHAPTERS}", raw_chapters_md)
        )

        #print(prompt)
        model_for_post = "gpt-4.1"

        # 最多重试3次拿合规JSON
        for attempt in range(1, 4):
            resp = await self.client.chat(model_for_post, message = [{"role": "user", "content": prompt}],timeout =300)
            data = self._safe_json_parse(resp)
            if isinstance(data, dict) and "final_md" in data and "toc" in data and "issues_report_md" in data:
                return data
            # 简短纠错提示再试
            resp = await self.client.chat(model_for_post, message=[{"role": "user", "content": f"{prompt}只输出一个对象JSON，键包含 final_md、issues_report_md、toc。不要输出其他文字。"}],timeout =300)
            data = self._safe_json_parse(resp)
            if isinstance(data, dict) and "final_md" in data and "toc" in data and "issues_report_md" in data:
                return data
            logger.warning(f"[ReActProcessor] 后编辑 JSON 第{attempt}次失败")

        # 兜底：返回原文与空报告
        return {"final_md": raw_chapters_md, "issues_report_md": "", "toc": []}
    
    async def _update_existing_autobiography(
        self,
        user_id: str,
        existing_chapters_md: str,
        new_events: list,
        timeline_md: str,
        params: dict,
        outline: dict = {},
    ) -> Dict[str, Any]:
        """
        对已有自传进行小范围更新：
        - 基于新的事件信息，对现有自传进行局部修改
        - 保持整体结构和大部分内容不变
        - 仅更新与新事件相关的部分
        - 输出 JSON：{"final_md": "...", "issues_report_md": "...", "toc": [...], "updated_sections": [...], "added_events": [...]}
        """
        try:
            print("++++++++++++++[开始小范围更新自传内容]++++++++++++++\n\n\n\n")
            
            # 准备更新提示词
            update_prompt_tmpl = PROMPTS.get("autobio_update", "")
            if not update_prompt_tmpl:
                logger.error("[ReActProcessor] 未找到 autobio_update 提示词")
                return {"final_md": existing_chapters_md, "issues_report_md": "未找到更新提示词", "toc": [], "updated_sections": [], "added_events": []}
            
            # 构建更新提示词
            prompt = (
                update_prompt_tmpl
                .replace("{EXISTING_AUTOBIO}", existing_chapters_md)
                .replace("{NEW_EVENTS}", f"{new_events}")
                .replace("{NEW_TIMELINE}", timeline_md)
                .replace("{OUTLINE}", f"{outline}")
            )
            print(prompt)
            
            # 调用大模型进行更新
            model_for_update = "gpt-4.1"
            updated_md = await self.client.chat(model_for_update, message=[{"role": "user", "content": prompt}], timeout=300)
            
            # 提取更新后的内容和元数据
            final_md = (updated_md or "").strip()
            
            # 生成更新后的目录
            toc = []
            if final_md:
                # 简单解析 H2 和 H3 标题生成目录
                lines = final_md.split("\n")
                current_stage = ""
                for line in lines:
                    line = line.strip()
                    if line.startswith("## "):
                        stage = line[3:].strip()
                        current_stage = stage
                        toc.append(stage)
                    elif line.startswith("### ") and current_stage:
                        section = line[4:].strip()
                        toc.append(f"{current_stage} / {section}")
            
            # 生成简单的更新报告
            issues_report_md = """# 自传更新报告\n\n"""
            issues_report_md += "## 更新概览\n\n" if new_events else "## 更新概览\n\n本次更新无新事件。\n\n"
            
            if new_events:
                issues_report_md += f"- 更新了 {len(new_events)} 个新事件\n"
                issues_report_md += "- 保持了原自传的整体结构和风格\n"
                issues_report_md += "- 在新增内容处添加了[新增]标记\n\n"
            
            issues_report_md += "## 时间线一致性\n\n"
            issues_report_md += "- 已根据新的年表更新了相关时间表述\n\n"
            
            # 返回更新结果
            return {
                "final_md": final_md,
                "issues_report_md": issues_report_md,
                "toc": toc,
                "updated_sections": toc if toc else [],  # 标记有更新的章节
                "added_events": [e.get("title", "") for e in new_events if e.get("title")]  # 记录新增的事件标题
            }
        except Exception as e:
            logger.error(f"[ReActProcessor] 更新自传异常: {e}", exc_info=True)
            logger.error(f"[ReActProcessor] 异常类型: {type(e).__name__}")
            logger.error(f"[ReActProcessor] 异常详情: {str(e)}")
            logger.error(f"[ReActProcessor] 异常堆栈:\n{traceback.format_exc()}")
            # 出错时返回原文，避免丢失已有内容
            return {
                "final_md": existing_chapters_md,
                "issues_report_md": f"更新过程中出现错误：{str(e)}",
                "toc": [],
                "updated_sections": [],
                "added_events": []
            }


    # ---------- 已有的 JSON 容错解析工具 ----------
    @staticmethod
    def _safe_json_parse(s: str):
        if not s:
            return None
        s = s.strip()
        try:
            return json.loads(s)
        except Exception:
            pass
        l = s.find("{"); r = s.rfind("}")
        if l != -1 and r != -1 and r > l:
            try:
                return json.loads(s[l:r+1])
            except Exception:
                return None
        return None
