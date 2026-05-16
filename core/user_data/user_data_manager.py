import json
from typing import Dict, Any, Optional
from core.redis_utils import get_redis_client, save_user_data as redis_save_user_data, get_user_data as redis_get_user_data
from core.debug_control import debug_print

class UserDataManager:
    """用户数据管理类"""

    def __init__(self):
        self.redis_client = get_redis_client()

    def get_user_data(self, user_id: str) -> dict:
        """获取用户全部数据"""
        data = redis_get_user_data(user_id)
        debug_print(f"[用户数据] 获取用户 {user_id} 数据: {data}")
        return data

    def save_user_data(self, user_id: str, data: dict, expire: int = 7 * 24 * 3600):
        """存储用户全部数据"""
        redis_save_user_data(user_id, data, expire)
        debug_print(f"[用户数据] 保存用户 {user_id} 数据")

    def get_or_init_user_data(self, user_id: str) -> dict:
        """获取或初始化用户数据"""
        user_data = self.get_user_data(user_id)
        if not user_data:
            debug_print(f"[用户数据] 用户 {user_id} 数据不存在，初始化新数据")
            user_data = self._init_user_data()
            self.save_user_data(user_id, user_data)
        return user_data

    def _init_user_data(self) -> dict:
        """初始化用户数据结构"""
        return {
            "chat": [],
            "chat_autobiography": [],
            "autobio_canonical": {
                "profile": {},
                "events": [],
                "unique_experiences": [],
                "long_term_interests": [],
                "personality_traits": [],
                "timeline_index": []
            },
            "autobio_outputs": {},
            "last_active_time": int(time.time()),
            "current_role": "family_assistant",
            "current_language": "zh"
        }

    def update_user_data_with_user_input(self, user_id: str, user_input: str, turn_id: str):
        """更新用户数据中的用户输入"""
        user_data = self.get_or_init_user_data(user_id)
        user_data["chat"].append({
            "role": "user",
            "content": user_input,
            "turn_id": turn_id,
            "timestamp": int(time.time())
        })
        user_data["last_active_time"] = int(time.time())
        self.save_user_data(user_id, user_data)
        return user_data

    def update_user_data_with_ai_response(self, user_id: str, ai_response: str, turn_id: str, is_autobiography: bool = False):
        """更新用户数据中的AI响应"""
        user_data = self.get_or_init_user_data(user_id)
        response_entry = {
            "role": "assistant",
            "content": ai_response,
            "turn_id": turn_id,
            "timestamp": int(time.time())
        }
        user_data["chat"].append(response_entry)
        
        if is_autobiography:
            user_data["chat_autobiography"].append(response_entry)
            # 检查是否需要触发自动总结
            if len(user_data["chat_autobiography"]) >= 5:
                debug_print(f"[用户数据] 用户 {user_id} 的自传对话已达 5 条，建议触发自动总结")
                # 这里不直接触发总结，而是返回标记让调用者处理
                return user_data, True
        
        user_data["last_active_time"] = int(time.time())
        self.save_user_data(user_id, user_data)
        return user_data, False

    def update_user_role(self, user_id: str, role: str):
        """更新用户当前角色"""
        user_data = self.get_or_init_user_data(user_id)
        user_data["current_role"] = role
        self.save_user_data(user_id, user_data)
        debug_print(f"[用户数据] 更新用户 {user_id} 角色为: {role}")
        return user_data

    def update_user_language(self, user_id: str, language: str):
        """更新用户当前语言"""
        user_data = self.get_or_init_user_data(user_id)
        user_data["current_language"] = language
        self.save_user_data(user_id, user_data)
        debug_print(f"[用户数据] 更新用户 {user_id} 语言为: {language}")
        return user_data

    def clear_chat_history(self, user_id: str, clear_autobiography: bool = False):
        """清除用户聊天历史"""
        user_data = self.get_or_init_user_data(user_id)
        user_data["chat"] = []
        if clear_autobiography:
            user_data["chat_autobiography"] = []
        self.save_user_data(user_id, user_data)
        debug_print(f"[用户数据] 清除用户 {user_id} 聊天历史")
        return user_data