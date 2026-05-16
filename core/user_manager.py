#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用户信息管理工具
- 获取用户信息
- 删除用户信息
- 批量操作功能
"""

import os
import sys
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 设置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("user_manager")

# 尝试导入必要的库
try:
    from main import MemoryClient  # 导入项目中的MemoryClient
    MEMORY_CLIENT_AVAILABLE = True
    logger.info("MemoryClient导入成功")
except ImportError as e:
    MEMORY_CLIENT_AVAILABLE = False
    logger.warning(f"无法导入MemoryClient: {e}，将使用模拟模式")


class UserManager:
    """用户信息管理类，提供获取和删除用户信息的功能"""
    
    def __init__(self):
        """初始化UserManager，创建MemoryClient实例"""
        self.memory_client = None
        if MEMORY_CLIENT_AVAILABLE:
            try:
                # 尝试使用环境变量或默认值初始化MemoryClient
                api_key = os.getenv("MEM0_API_KEY")
                host = os.getenv("MEM0_HOST", "https://api.mem0.ai")
                
                # 如果没有提供API key，尝试使用内存模式
                if not api_key:
                    logger.warning("未提供API key，尝试使用内存模式")
                    from mem0 import Memory
                    self.memory = Memory.from_config({"vector_store": {"type": "memory"}})
                else:
                    self.memory_client = MemoryClient(api_key=api_key, host=host)
                
                logger.info("UserManager初始化成功")
            except Exception as e:
                logger.error(f"初始化MemoryClient时出错: {e}")
        else:
            logger.warning("MemoryClient不可用，使用模拟数据")
            # 创建模拟数据
            self.mock_users = [
                {"type": "user", "name": "user_1", "memories_count": 10},
                {"type": "user", "name": "user_2", "memories_count": 5},
                {"type": "user", "name": "user_3", "memories_count": 15}
            ]
    
    def get_all_users(self) -> List[Dict[str, Any]]:
        """
        获取所有用户信息
        
        Returns:
            List[Dict[str, Any]]: 用户信息列表，每个用户包含type、name和memories_count等字段
        """
        try:
            if self.memory_client:
                # 调用MemoryClient的users方法获取用户信息
                entities = self.memory_client.users()
                # 筛选出用户类型的实体
                users = [entity for entity in entities.get("results", []) 
                         if entity.get("type") == "user"]
                logger.info(f"成功获取到 {len(users)} 个用户信息")
                return users
            elif hasattr(self, 'mock_users'):
                logger.info(f"返回模拟数据，共 {len(self.mock_users)} 个用户")
                return self.mock_users
            else:
                logger.warning("无法获取用户信息，返回空列表")
                return []
        except Exception as e:
            logger.error(f"获取用户信息时出错: {e}")
            # 出错时返回空列表
            return []
    
    def delete_users(self, user_ids: List[str]) -> Dict[str, Any]:
        """
        删除指定的用户
        
        Args:
            user_ids: 要删除的用户ID列表
        
        Returns:
            Dict[str, Any]: 删除结果，包含成功和失败的用户信息
        """
        result = {
            "success": [],
            "failed": []
        }
        
        if not user_ids:
            logger.warning("没有提供要删除的用户ID")
            return result
        
        try:
            if self.memory_client:
                for user_id in user_ids:
                    try:
                        # 调用MemoryClient的delete_users方法删除指定用户
                        response = self.memory_client.delete_users(user_id=user_id)
                        logger.info(f"成功删除用户: {user_id}")
                        result["success"].append({
                            "user_id": user_id,
                            "message": response.get("message", "删除成功")
                        })
                    except Exception as e:
                        logger.error(f"删除用户 {user_id} 时出错: {e}")
                        result["failed"].append({
                            "user_id": user_id,
                            "error": str(e)
                        })
            elif hasattr(self, 'mock_users'):
                # 模拟删除
                original_count = len(self.mock_users)
                self.mock_users = [user for user in self.mock_users 
                                 if user["name"] not in user_ids]
                deleted_count = original_count - len(self.mock_users)
                logger.info(f"模拟删除了 {deleted_count} 个用户")
                for user_id in user_ids:
                    if user_id in [user["name"] for user in self.mock_users]:
                        result["failed"].append({
                            "user_id": user_id,
                            "error": "用户不存在"
                        })
                    else:
                        result["success"].append({
                            "user_id": user_id,
                            "message": "模拟删除成功"
                        })
            else:
                logger.warning("无法删除用户，MemoryClient不可用")
                for user_id in user_ids:
                    result["failed"].append({
                        "user_id": user_id,
                        "error": "MemoryClient不可用"
                    })
        except Exception as e:
            logger.error(f"批量删除用户时出错: {e}")
            result["error"] = str(e)
        
        return result
    
    def delete_all(self) -> Dict[str, Any]:
        """
        删除所有用户
        
        Returns:
            Dict[str, Any]: 删除结果信息
        """
        try:
            if self.memory_client:
                # 调用MemoryClient的delete_users方法删除所有用户
                response = self.memory_client.delete_users()
                logger.info("成功删除所有用户")
                return {
                    "success": True,
                    "message": response.get("message", "所有用户已删除")
                }
            elif hasattr(self, 'mock_users'):
                # 模拟删除所有用户
                count = len(self.mock_users)
                self.mock_users = []
                logger.info(f"模拟删除了所有 {count} 个用户")
                return {
                    "success": True,
                    "message": f"模拟删除了所有 {count} 个用户"
                }
            else:
                logger.warning("无法删除所有用户，MemoryClient不可用")
                return {
                    "success": False,
                    "error": "MemoryClient不可用"
                }
        except Exception as e:
            logger.error(f"删除所有用户时出错: {e}")
            return {
                "success": False,
                "error": str(e)
            }


# 示例用法
def main():
    """示例用法，展示如何使用UserManager类"""
    user_manager = UserManager()
    
    # 获取所有用户
    print("获取所有用户:")
    users = user_manager.get_all_users()
    for user in users:
        print(f"  - {user['name']} (记忆数量: {user.get('memories_count', '未知')})")
    
    # 如果有用户，尝试删除第一个用户
    if users:
        first_user_id = users[0]['name']
        print(f"\n删除用户: {first_user_id}")
        result = user_manager.delete_users([first_user_id])
        print(f"删除结果: {result}")
    
    # 重新获取用户列表
    print("\n重新获取用户列表:")
    users = user_manager.get_all_users()
    for user in users:
        print(f"  - {user['name']}")


if __name__ == "__main__":
    main()