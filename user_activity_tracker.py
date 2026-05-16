#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
用户设备使用情况统计程序
用于记录和分析用户活跃度指标，如DAU、WAU、MAU等
数据保存在Redis数据库中
"""

import time
import json
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List, Set
from core.redis_utils import get_redis_client, get_user_data, save_user_data


class UserActivityTracker:
    """
    用户活动追踪器
    负责统计和分析用户设备使用情况
    """

    def __init__(self):
        self.redis_client = get_redis_client()
        # 指标键名
        self.metrics_key = "user_activity_metrics"
        self.user_stats_key = "user_statistics"
        # 用户使用数据保存目录
        self.user_data_dir = "/home/bysx/zengnianbo/old_llm2/data/user_use"
        # 确保目录存在
        os.makedirs(self.user_data_dir, exist_ok=True)

    def track_user_activity(self, user_id: str, current_time: int = None):
        """
        记录用户活动
        
        Args:
            user_id: 用户ID
            current_time: 当前时间戳（秒），如果为None则使用当前时间
        """
        if current_time is None:
            current_time = int(time.time())
            
        # 获取用户数据
        user_data = get_user_data(user_id)
        
        # 初始化user_use字典
        if "user_use" not in user_data:
            user_data["user_use"] = {}
            
        user_use = user_data["user_use"]
        
        # 初始化各项统计数据
        if "first_active_time" not in user_use:
            user_use["first_active_time"] = current_time
            
        if "last_active_time" not in user_use:
            user_use["last_active_time"] = current_time
            
        if "daily_interactions" not in user_use:
            user_use["daily_interactions"] = {}
            
        if "session_segments" not in user_use:
            user_use["session_segments"] = []
            
        if "interruption_count" not in user_use:
            user_use["interruption_count"] = 0
            
        # 更新最后活跃时间
        previous_active_time = user_use.get("last_active_time", current_time)
        user_use["last_active_time"] = current_time
        
        # 记录每日交互次数
        today = datetime.fromtimestamp(current_time).strftime('%Y-%m-%d')
        if today not in user_use["daily_interactions"]:
            user_use["daily_interactions"][today] = 0
        user_use["daily_interactions"][today] += 1
        print(f"用户{user_id}在活跃{user_use['daily_interactions'][today]}\n")
        
        # 检查是否为新用户（当天首次活跃）
        first_active_date = datetime.fromtimestamp(user_use["first_active_time"]).strftime('%Y-%m-%d')
        if first_active_date == today and user_use["first_active_time"] == user_use["last_active_time"]:
            user_use["is_new_user"] = True
        else:
            user_use["is_new_user"] = False
            
        # 更新对话时长相关数据
        if "conversation_start_time" not in user_use:
            user_use["conversation_start_time"] = current_time
            
        if "total_conversation_duration" not in user_use:
            user_use["total_conversation_duration"] = 0
            
        if "conversation_count" not in user_use:
            user_use["conversation_count"] = 0
            
        # 检查对话是否被打断（超过10分钟无响应）
        time_gap = current_time - previous_active_time
        if time_gap > 600:  # 10分钟 = 600秒
            user_use["interruption_count"] += 1
            # 结束当前会话段，开始新的会话段
            if user_use["conversation_start_time"] < previous_active_time:
                segment_duration = previous_active_time - user_use["conversation_start_time"]
                user_use["session_segments"].append({
                    "start_time": user_use["conversation_start_time"],
                    "end_time": previous_active_time,
                    "duration": segment_duration
                })
                user_use["total_conversation_duration"] += segment_duration
                user_use["conversation_count"] += 1
            # 开始新的会话
            user_use["conversation_start_time"] = current_time
        # 如果是同一次会话，则更新会话时间
        
        # 更新用户数据
        save_user_data(user_id, user_data)
        
        # 保存每日用户数据到文件
        self._save_daily_user_data(user_id, user_use, current_time)
        
        # 更新全局统计
        self._update_global_metrics(user_id, current_time)

    def _save_daily_user_data(self, user_id: str, user_use: dict, current_time: int):
        """
        保存每日用户数据到文件
        
        Args:
            user_id: 用户ID
            user_use: 用户使用数据
            current_time: 当前时间戳
        """
        try:
            # 创建每日数据副本
            today = datetime.fromtimestamp(current_time).strftime('%Y-%m-%d')
            daily_data = {
                "user_id": user_id,
                "date": today,
                "first_active_time": user_use.get("first_active_time"),
                "last_active_time": user_use.get("last_active_time"),
                "daily_interactions": user_use.get("daily_interactions", {}).get(today, 0),
                "is_new_user": user_use.get("is_new_user", False),
                "session_segments": user_use.get("session_segments", []),
                "interruption_count": user_use.get("interruption_count", 0),
                "total_conversation_duration": user_use.get("total_conversation_duration", 0),
                "conversation_count": user_use.get("conversation_count", 0)
            }
            
            # 计算当前会话段的持续时间
            if "conversation_start_time" in user_use:
                current_segment_duration = current_time - user_use["conversation_start_time"]
                daily_data["current_session_duration"] = current_segment_duration
            
            # 保存到文件
            filename = f"{user_id}.json"
            filepath = os.path.join(self.user_data_dir, filename)
            
            # 如果文件存在，读取现有数据
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                except:
                    existing_data = {}
            else:
                existing_data = {}
            
            # 更新当天数据
            existing_data[today] = daily_data
            
            # 保存数据
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[用户活动跟踪] 保存用户 {user_id} 的每日数据时出错: {e}")

    def _update_global_metrics(self, user_id: str, current_time: int):
        """
        更新全局指标数据
        
        Args:
            user_id: 用户ID
            current_time: 当前时间戳
        """
        # 获取当前全局指标
        metrics = self._get_global_metrics()
        
        today = datetime.fromtimestamp(current_time).strftime('%Y-%m-%d')
        week_ago = (datetime.fromtimestamp(current_time) - timedelta(days=7)).strftime('%Y-%m-%d')
        month_ago = (datetime.fromtimestamp(current_time) - timedelta(days=30)).strftime('%Y-%m-%d')
        
        # 更新活跃用户列表
        if "daily_active_users" not in metrics:
            metrics["daily_active_users"] = {}
        if today not in metrics["daily_active_users"]:
            metrics["daily_active_users"][today] = set()
        metrics["daily_active_users"][today].add(user_id)
        
        # 更新WAU（近7天活跃用户）
        if "weekly_active_users" not in metrics:
            metrics["weekly_active_users"] = {}
        for date_str in list(metrics["daily_active_users"].keys()):
            date_obj = datetime.strptime(date_str, '%Y-%m-%d')
            if date_obj >= datetime.fromtimestamp(current_time) - timedelta(days=7):
                if date_str not in metrics["weekly_active_users"]:
                    metrics["weekly_active_users"][date_str] = set()
                metrics["weekly_active_users"][date_str].update(metrics["daily_active_users"][date_str])
            # 清理过期数据
            elif date_obj < datetime.fromtimestamp(current_time) - timedelta(days=30):
                del metrics["daily_active_users"][date_str]
        
        # 更新MAU（近30天活跃用户）
        if "monthly_active_users" not in metrics:
            metrics["monthly_active_users"] = {}
        for date_str in list(metrics["daily_active_users"].keys()):
            date_obj = datetime.strptime(date_str, '%Y-%m-%d')
            if date_obj >= datetime.fromtimestamp(current_time) - timedelta(days=30):
                if date_str not in metrics["monthly_active_users"]:
                    metrics["monthly_active_users"][date_str] = set()
                metrics["monthly_active_users"][date_str].update(metrics["daily_active_users"][date_str])
            # 清理过期数据
            elif date_obj < datetime.fromtimestamp(current_time) - timedelta(days=60):
                if date_str in metrics["monthly_active_users"]:
                    del metrics["monthly_active_users"][date_str]
        
        # 保存更新后的指标
        self._save_global_metrics(metrics)

    def _get_global_metrics(self) -> Dict[str, Any]:
        """
        获取全局指标数据
        
        Returns:
            全局指标数据
        """
        metrics_data = self.redis_client.get(self.metrics_key)
        if metrics_data:
            metrics = json.loads(metrics_data)
            # 将字符串集合转换回集合类型
            for key in metrics:
                if isinstance(metrics[key], dict):
                    for sub_key in metrics[key]:
                        if isinstance(metrics[key][sub_key], list):
                            metrics[key][sub_key] = set(metrics[key][sub_key])
            return metrics
        return {}

    def _save_global_metrics(self, metrics: Dict[str, Any]):
        """
        保存全局指标数据
        
        Args:
            metrics: 全局指标数据
        """
        # 将集合转换为列表以便序列化
        metrics_to_save = {}
        for key in metrics:
            if isinstance(metrics[key], dict):
                metrics_to_save[key] = {}
                for sub_key in metrics[key]:
                    if isinstance(metrics[key][sub_key], set):
                        metrics_to_save[key][sub_key] = list(metrics[key][sub_key])
                    else:
                        metrics_to_save[key][sub_key] = metrics[key][sub_key]
            else:
                metrics_to_save[key] = metrics[key]
                
        self.redis_client.set(self.metrics_key, json.dumps(metrics_to_save, ensure_ascii=False))

    def calculate_dau(self, date_str: str = None) -> int:
        """
        计算日活跃用户数(DAU)
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            日活跃用户数
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
            
        metrics = self._get_global_metrics()
        if "daily_active_users" in metrics and date_str in metrics["daily_active_users"]:
            return len(metrics["daily_active_users"][date_str])
        return 0

    def calculate_wau(self, date_str: str = None) -> int:
        """
        计算周活跃用户数(WAU)
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            周活跃用户数
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
            
        metrics = self._get_global_metrics()
        count = 0
        target_date = datetime.strptime(date_str, '%Y-%m-%d')
        
        if "weekly_active_users" in metrics:
            for date_key in metrics["weekly_active_users"]:
                date_obj = datetime.strptime(date_key, '%Y-%m-%d')
                if target_date - timedelta(days=7) <= date_obj <= target_date:
                    count += len(metrics["weekly_active_users"][date_key])
                    
        return count

    def calculate_mau(self, date_str: str = None) -> int:
        """
        计算月活跃用户数(MAU)
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            月活跃用户数
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
            
        metrics = self._get_global_metrics()
        count = 0
        target_date = datetime.strptime(date_str, '%Y-%m-%d')
        
        if "monthly_active_users" in metrics:
            for date_key in metrics["monthly_active_users"]:
                date_obj = datetime.strptime(date_key, '%Y-%m-%d')
                if target_date - timedelta(days=30) <= date_obj <= target_date:
                    count += len(metrics["monthly_active_users"][date_key])
                    
        return count

    def calculate_dau_mau_ratio(self, date_str: str = None) -> float:
        """
        计算DAU/MAU比值
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            DAU/MAU比值
        """
        mau = self.calculate_mau(date_str)
        if mau == 0:
            return 0
        return self.calculate_dau(date_str) / mau

    def calculate_new_devices(self, date_str: str = None) -> int:
        """
        计算新增设备数
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            新增设备数
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
            
        count = 0
        user_ids = self.redis_client.smembers("user_ids")
        
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data:
                first_active_time = user_data["user_use"].get("first_active_time")
                if first_active_time:
                    first_active_date = datetime.fromtimestamp(first_active_time).strftime('%Y-%m-%d')
                    if first_active_date == date_str:
                        count += 1
                        
        return count

    def calculate_active_device_rate(self) -> float:
        """
        计算活跃设备率（活跃设备数/总激活设备数）
        
        Returns:
            活跃设备率
        """
        total_devices = self.redis_client.scard("user_ids")
        if total_devices == 0:
            return 0
            
        # 获取今天的活跃设备数
        dau = self.calculate_dau()
        return dau / total_devices

    def calculate_avg_daily_conversations(self) -> float:
        """
        计算平均每日对话次数
        
        Returns:
            每个活跃设备每天的平均对话轮数
        """
        dau = self.calculate_dau()
        if dau == 0:
            return 0
            
        total_conversations = 0
        user_ids = self.redis_client.smembers("user_ids")
        
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data and "daily_interactions" in user_data["user_use"]:
                today = datetime.now().strftime('%Y-%m-%d')
                if today in user_data["user_use"]["daily_interactions"]:
                    total_conversations += user_data["user_use"]["daily_interactions"][today]
                    
        return total_conversations / dau if dau > 0 else 0

    def calculate_avg_conversation_duration(self) -> float:
        """
        计算平均连续对话时长（分钟）
        
        Returns:
            一次聊天的平均持续时间（分钟）
        """
        total_duration = 0
        total_conversations = 0
        user_ids = self.redis_client.smembers("user_ids")
        
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data:
                user_use = user_data["user_use"]
                if "total_conversation_duration" in user_use and "conversation_count" in user_use:
                    total_duration += user_use["total_conversation_duration"]
                    total_conversations += user_use["conversation_count"]
                    
        if total_conversations == 0:
            return 0
        return (total_duration / total_conversations) / 60  # 转换为分钟

    def calculate_interruption_rate(self) -> float:
        """
        计算对话中断率
        
        Returns:
            用户主动结束对话/系统中断比率
        """
        interrupted_count = 0
        total_count = 0
        user_ids = self.redis_client.smembers("user_ids")
        
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data:
                user_use = user_data["user_use"]
                if "interruption_count" in user_use:
                    total_count += 1
                    interrupted_count += user_use["interruption_count"]
                        
        if total_count == 0:
            return 0
        return interrupted_count / total_count

    def calculate_next_day_retention(self) -> float:
        """
        计算次日留存率
        
        Returns:
            新用户第二天仍活跃比例
        """
        retained_users = 0
        total_new_users = 0
        yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        
        user_ids = self.redis_client.smembers("user_ids")
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data:
                user_use = user_data["user_use"]
                # 检查是否是昨天的新用户
                if "first_active_time" in user_use:
                    first_active_date = datetime.fromtimestamp(user_use["first_active_time"]).strftime('%Y-%m-%d')
                    if first_active_date == yesterday:
                        total_new_users += 1
                        # 检查昨天是否活跃
                        if "daily_interactions" in user_use and yesterday in user_use["daily_interactions"]:
                            retained_users += 1
                            
        if total_new_users == 0:
            return 0
        return retained_users / total_new_users

    def calculate_n_day_retention(self, n: int) -> float:
        """
        计算N日留存率
        
        Args:
            n: 天数（如7天或30天）
            
        Returns:
            新用户N天内仍活跃比例
        """
        retained_users = 0
        total_new_users = 0
        n_days_ago = (datetime.now() - timedelta(days=n)).strftime('%Y-%m-%d')
        
        user_ids = self.redis_client.smembers("user_ids")
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data:
                user_use = user_data["user_use"]
                # 检查是否是n天前的新用户
                if "first_active_time" in user_use:
                    first_active_date = datetime.fromtimestamp(user_use["first_active_time"]).strftime('%Y-%m-%d')
                    if first_active_date == n_days_ago:
                        total_new_users += 1
                        # 检查在过去n天内是否有活跃记录
                        if "daily_interactions" in user_use:
                            has_activity = False
                            for i in range(n):
                                check_date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
                                if check_date in user_use["daily_interactions"]:
                                    has_activity = True
                                    break
                            if has_activity:
                                retained_users += 1
                            
        if total_new_users == 0:
            return 0
        return retained_users / total_new_users

    def calculate_avg_usage_days(self) -> float:
        """
        计算平均使用天数
        
        Returns:
            一个用户平均使用天数
        """
        total_usage_days = 0
        total_users = 0
        
        user_ids = self.redis_client.smembers("user_ids")
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data and "daily_interactions" in user_data["user_use"]:
                total_users += 1
                total_usage_days += len(user_data["user_use"]["daily_interactions"])
                
        if total_users == 0:
            return 0
        return total_usage_days / total_users

    def calculate_silent_device_rate(self, days: int = 7) -> float:
        """
        计算沉默设备率
        
        Args:
            days: 连续未使用的天数
            
        Returns:
            连续N天未使用的设备比例
        """
        silent_devices = 0
        total_devices = 0
        threshold_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        user_ids = self.redis_client.smembers("user_ids")
        for user_id_bytes in user_ids:
            user_id = user_id_bytes.decode()
            user_data = get_user_data(user_id)
            if "user_use" in user_data and "last_active_time" in user_data["user_use"]:
                total_devices += 1
                last_active_time = user_data["user_use"]["last_active_time"]
                last_active_date = datetime.fromtimestamp(last_active_time).strftime('%Y-%m-%d')
                
                # 检查最后一次活跃时间是否在阈值日期之前
                if last_active_date < threshold_date:
                    silent_devices += 1
                    
        if total_devices == 0:
            return 0
        return silent_devices / total_devices

    def get_all_metrics(self, date_str: str = None) -> Dict[str, Any]:
        """
        获取所有指标数据
        
        Args:
            date_str: 日期字符串，格式为'YYYY-MM-DD'，如果为None则使用今天
            
        Returns:
            包含所有指标的字典
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
            
        return {
            "DAU": self.calculate_dau(date_str),
            "WAU": self.calculate_wau(date_str),
            "MAU": self.calculate_mau(date_str),
            "DAU/MAU Ratio": self.calculate_dau_mau_ratio(date_str),
            "New Devices": self.calculate_new_devices(date_str),
            "Active Device Rate": self.calculate_active_device_rate(),
            "Avg Daily Conversations": self.calculate_avg_daily_conversations(),
            "Avg Conversation Duration (min)": self.calculate_avg_conversation_duration(),
            "Interruption Rate": self.calculate_interruption_rate(),
            "Next Day Retention": self.calculate_next_day_retention(),
            "7 Day Retention": self.calculate_n_day_retention(7),
            "30 Day Retention": self.calculate_n_day_retention(30),
            "Avg Usage Days": self.calculate_avg_usage_days(),
            "Silent Device Rate (7 days)": self.calculate_silent_device_rate(7)
        }


def main():
    """
    主函数，用于测试用户活动追踪器
    """
    tracker = UserActivityTracker()
    
    # 示例：记录用户活动
    # tracker.track_user_activity("user123")
    
    # 示例：获取所有指标
    metrics = tracker.get_all_metrics()
    print("用户活动指标:")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()