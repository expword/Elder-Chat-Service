#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Memory类实现 - 支持记忆的增删改查等核心功能
"""
import json
import os
import uuid
from datetime import datetime
import logging
from typing import Dict, List, Any, Optional, Union

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("memory_impl")

class Memory:
    """
    Memory类 - 提供记忆数据的增删改查等核心功能
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化Memory实例
        
        Args:
            config: 配置字典，包含LLM、embedding和向量存储的配置
        """
        self.config = config or {}
        self.memories = {}
        self.history = {}
        self.users = set()
        logger.info("Memory实例初始化成功")
        
    @classmethod
    def from_config(cls, config: Dict) -> 'Memory':
        """
        从配置创建Memory实例
        
        Args:
            config: 配置字典
        
        Returns:
            Memory实例
        """
        return cls(config)
    
    def add(self, content: str, user_id: str, metadata: Optional[Dict] = None) -> Dict:
        """
        添加一条记忆
        
        Args:
            content: 记忆内容
            user_id: 用户ID
            metadata: 元数据字典
        
        Returns:
            包含记忆ID和创建信息的字典
        """
        try:
            memory_id = str(uuid.uuid4())
            created_at = datetime.now().isoformat()
            
            # 确保用户ID在用户集合中
            self.users.add(user_id)
            
            # 创建记忆对象
            memory = {
                'id': memory_id,
                'content': content,
                'user_id': user_id,
                'metadata': metadata or {},
                'created_at': created_at,
                'updated_at': created_at
            }
            
            # 存储记忆
            if user_id not in self.memories:
                self.memories[user_id] = {}
            self.memories[user_id][memory_id] = memory
            
            # 记录历史
            if memory_id not in self.history:
                self.history[memory_id] = []
            self.history[memory_id].append(memory.copy())
            
            logger.info(f"成功添加记忆，用户ID: {user_id}, 记忆ID: {memory_id}")
            return memory
        except Exception as e:
            logger.error(f"添加记忆失败: {e}")
            raise
    
    def get(self, memory_id: str, user_id: Optional[str] = None) -> Optional[Dict]:
        """
        根据记忆ID获取具体的记忆内容
        
        Args:
            memory_id: 记忆ID
            user_id: 用户ID（可选，用于验证权限）
        
        Returns:
            记忆对象或None
        """
        try:
            # 如果提供了user_id，直接在该用户的记忆中查找
            if user_id and user_id in self.memories:
                return self.memories[user_id].get(memory_id)
            
            # 否则遍历所有用户查找
            for u_id, user_memories in self.memories.items():
                if memory_id in user_memories:
                    return user_memories[memory_id]
            
            logger.warning(f"未找到记忆ID: {memory_id}")
            return None
        except Exception as e:
            logger.error(f"获取记忆失败: {e}")
            raise
    
    def get_all(self, user_id: Optional[str] = None, filters: Optional[Dict] = None, limit: int = 1000) -> List[Dict]:
        """
        获取所有记忆，可添加过滤条件
        
        Args:
            user_id: 用户ID（可选，过滤特定用户的记忆）
            filters: 过滤条件字典
            limit: 返回结果的最大数量
        
        Returns:
            记忆对象列表
        """
        try:
            results = []
            
            # 如果提供了user_id，只获取该用户的记忆
            if user_id:
                if user_id in self.memories:
                    results = list(self.memories[user_id].values())
            else:
                # 否则获取所有用户的记忆
                for user_memories in self.memories.values():
                    results.extend(user_memories.values())
            
            # 应用过滤条件
            if filters:
                filtered_results = []
                for memory in results:
                    match = True
                    for key, value in filters.items():
                        if key not in memory or memory[key] != value:
                            match = False
                            break
                    if match:
                        filtered_results.append(memory)
                results = filtered_results
            
            # 限制返回数量
            if len(results) > limit:
                results = results[:limit]
            
            logger.info(f"成功获取{len(results)}条记忆")
            return {'results': results}
        except Exception as e:
            logger.error(f"获取所有记忆失败: {e}")
            raise
    
    def search(self, query: str, user_id: Optional[str] = None, limit: int = 100) -> Dict:
        """
        全文本/向量/关键词检索记忆
        
        Args:
            query: 搜索查询字符串
            user_id: 用户ID（可选，过滤特定用户的记忆）
            limit: 返回结果的最大数量
        
        Returns:
            包含搜索结果的字典
        """
        try:
            results = []
            query_lower = query.lower() if query else ""
            
            # 如果提供了user_id，只搜索该用户的记忆
            if user_id:
                if user_id in self.memories:
                    for memory in self.memories[user_id].values():
                        if query_lower in memory['content'].lower() or \
                           any(query_lower in str(v).lower() for v in memory['metadata'].values()):
                            results.append(memory)
            else:
                # 否则搜索所有用户的记忆
                for user_memories in self.memories.values():
                    for memory in user_memories.values():
                        if query_lower in memory['content'].lower() or \
                           any(query_lower in str(v).lower() for v in memory['metadata'].values()):
                            results.append(memory)
            
            # 限制返回数量
            if len(results) > limit:
                results = results[:limit]
            
            logger.info(f"搜索 '{query}' 找到{len(results)}条结果")
            return {'results': results}
        except Exception as e:
            logger.error(f"搜索记忆失败: {e}")
            raise
    
    def update(self, memory_id: str, content: Optional[str] = None, 
               metadata: Optional[Dict] = None, user_id: Optional[str] = None) -> Dict:
        """
        更新某条记忆内容
        
        Args:
            memory_id: 记忆ID
            content: 新的记忆内容（可选）
            metadata: 新的元数据（可选）
            user_id: 用户ID（可选，用于验证权限）
        
        Returns:
            更新后的记忆对象
        """
        try:
            # 查找记忆
            memory = None
            found_user_id = None
            
            if user_id and user_id in self.memories:
                if memory_id in self.memories[user_id]:
                    memory = self.memories[user_id][memory_id]
                    found_user_id = user_id
            else:
                for u_id, user_memories in self.memories.items():
                    if memory_id in user_memories:
                        memory = user_memories[memory_id]
                        found_user_id = u_id
                        break
            
            if not memory:
                raise ValueError(f"未找到记忆ID: {memory_id}")
            
            # 记录历史
            if memory_id not in self.history:
                self.history[memory_id] = []
            self.history[memory_id].append(memory.copy())
            
            # 更新记忆
            updated_at = datetime.now().isoformat()
            memory['updated_at'] = updated_at
            
            if content is not None:
                memory['content'] = content
            
            if metadata is not None:
                memory['metadata'].update(metadata)
            
            logger.info(f"成功更新记忆ID: {memory_id}")
            return memory
        except Exception as e:
            logger.error(f"更新记忆失败: {e}")
            raise
    
    def delete(self, memory_id: str, user_id: Optional[str] = None) -> Dict:
        """
        删除一条指定的记忆
        
        Args:
            memory_id: 记忆ID
            user_id: 用户ID（可选，用于验证权限）
        
        Returns:
            包含删除结果的字典
        """
        try:
            # 查找记忆
            deleted = False
            
            if user_id and user_id in self.memories:
                if memory_id in self.memories[user_id]:
                    del self.memories[user_id][memory_id]
                    deleted = True
                    # 如果用户没有记忆了，从用户集合中移除
                    if not self.memories[user_id]:
                        del self.memories[user_id]
                        self.users.discard(user_id)
            else:
                for u_id, user_memories in list(self.memories.items()):
                    if memory_id in user_memories:
                        del user_memories[memory_id]
                        deleted = True
                        # 如果用户没有记忆了，从用户集合中移除
                        if not user_memories:
                            del self.memories[u_id]
                            self.users.discard(u_id)
                        break
            
            logger.info(f"记忆ID: {memory_id} {'已删除' if deleted else '未找到'}")
            return {'success': deleted}
        except Exception as e:
            logger.error(f"删除记忆失败: {e}")
            raise
    
    def delete_all(self, user_id: Optional[str] = None, filters: Optional[Dict] = None) -> Dict:
        """
        批量删除记忆
        
        Args:
            user_id: 用户ID（按用户清理）
            filters: 过滤条件（按条件清理）
        
        Returns:
            包含删除结果的字典
        """
        try:
            deleted_count = 0
            
            # 按用户ID删除
            if user_id:
                if user_id in self.memories:
                    deleted_count = len(self.memories[user_id])
                    del self.memories[user_id]
                    self.users.discard(user_id)
            # 按过滤条件删除
            elif filters:
                for u_id, user_memories in list(self.memories.items()):
                    for memory_id, memory in list(user_memories.items()):
                        match = True
                        for key, value in filters.items():
                            if key not in memory or memory[key] != value:
                                match = False
                                break
                        if match:
                            del user_memories[memory_id]
                            deleted_count += 1
                    # 如果用户没有记忆了，从用户集合中移除
                    if not user_memories:
                        del self.memories[u_id]
                        self.users.discard(u_id)
            # 删除所有记忆
            else:
                for user_memories in self.memories.values():
                    deleted_count += len(user_memories)
                self.memories.clear()
                self.users.clear()
            
            logger.info(f"成功删除{deleted_count}条记忆")
            return {'success': True, 'deleted_count': deleted_count}
        except Exception as e:
            logger.error(f"批量删除记忆失败: {e}")
            raise
    
    def history(self, memory_id: str) -> List[Dict]:
        """
        获取一条记忆的历史版本
        
        Args:
            memory_id: 记忆ID
        
        Returns:
            历史版本列表
        """
        try:
            if memory_id in self.history:
                logger.info(f"获取记忆ID: {memory_id} 的历史版本")
                return self.history[memory_id]
            return []
        except Exception as e:
            logger.error(f"获取记忆历史失败: {e}")
            raise
    
    def users(self) -> List[str]:
        """
        获取所有存储有记忆的用户/agent/run等主体ID列表
        
        Returns:
            用户ID列表
        """
        try:
            logger.info(f"获取所有用户列表，共{len(self.users)}个用户")
            return list(self.users)
        except Exception as e:
            logger.error(f"获取用户列表失败: {e}")
            raise
    
    def delete_users(self, user_type: str = 'user', user_ids: Optional[List[str]] = None) -> Dict:
        """
        按类型批量删除用户及其记忆
        
        Args:
            user_type: 用户类型（user/agent/app/run）
            user_ids: 用户ID列表（可选，指定要删除的用户）
        
        Returns:
            包含删除结果的字典
        """
        try:
            deleted_count = 0
            r = get_redis_client()
            
            if user_ids:
                # 删除指定的用户
                for user_id in user_ids:
                    # 删除用户的记忆
                    if user_id in self.memories:
                        del self.memories[user_id]
                        deleted_count += 1
                    # 从Redis中删除用户ID
                    r.srem("user_ids", user_id)
            else:
                # 从Redis获取所有用户ID
                all_user_ids_set = r.smembers("user_ids")
                all_user_ids = [user_id.decode('utf-8') for user_id in all_user_ids_set]
                
                # 按类型过滤
                users_to_delete = [user_id for user_id in all_user_ids if user_type.lower() in user_id.lower()]
                for user_id in users_to_delete:
                    # 删除用户的记忆
                    if user_id in self.memories:
                        del self.memories[user_id]
                        deleted_count += 1
                    # 从Redis中删除用户ID
                    r.srem("user_ids", user_id)
            
            logger.info(f"成功删除{deleted_count}个{user_type}类型的用户")
            return {'success': True, 'deleted_count': deleted_count}
        except Exception as e:
            logger.error(f"批量删除用户失败: {e}")
            return {'success': False, 'error': str(e)}
    
    def reset(self) -> Dict:
        """
        全项目数据重置（所有用户记忆、主体一键清理）
        
        Returns:
            包含重置结果的字典
        """
        try:
            users_count = len(self.users)
            memories_count = sum(len(user_memories) for user_memories in self.memories.values())
            
            # 清空所有数据
            self.memories.clear()
            self.users.clear()
            self.history.clear()
            
            logger.info(f"成功重置所有数据，共删除{users_count}个用户的{memories_count}条记忆")
            return {
                'success': True,
                'deleted_users_count': users_count,
                'deleted_memories_count': memories_count
            }
        except Exception as e:
            logger.error(f"重置数据失败: {e}")
            raise
    
    def clear(self, user_id: Optional[str] = None) -> Dict:
        """
        清理特定用户的所有记忆（兼容方法）
        
        Args:
            user_id: 用户ID（可选，不提供则清空所有）
        
        Returns:
            包含清理结果的字典
        """
        try:
            if user_id:
                result = self.delete_all(user_id=user_id)
                logger.info(f"成功清理用户{user_id}的所有记忆")
            else:
                result = self.reset()
                logger.info("成功清理所有记忆")
            
            return result
        except Exception as e:
            logger.error(f"清理记忆失败: {e}")
            raise

if __name__ == "__main__":
    # 测试Memory类的基本功能
    try:
        # 创建Memory实例
        memory = Memory()
        
        # 添加记忆
        print("添加记忆...")
        memory.add("这是第一条测试记忆", "user_1", {"source": "test"})
        memory.add("这是第二条测试记忆", "user_1", {"source": "test"})
        memory.add("这是用户2的测试记忆", "user_2", {"source": "test"})
        
        # 获取用户列表
        print("\n用户列表:")
        print(memory.users())
        
        # 获取所有记忆
        print("\n所有记忆:")
        all_memories = memory.get_all()
        for mem in all_memories['results']:
            print(f"ID: {mem['id']}, 用户: {mem['user_id']}, 内容: {mem['content']}")
        
        # 搜索记忆
        print("\n搜索'测试':")
        search_results = memory.search("测试")
        for mem in search_results['results']:
            print(f"ID: {mem['id']}, 用户: {mem['user_id']}, 内容: {mem['content']}")
        
        # 删除特定用户的所有记忆
        print("\n删除user_1的所有记忆...")
        memory.delete_all(user_id="user_1")
        
        # 再次获取所有记忆
        print("\n删除后剩余的记忆:")
        remaining_memories = memory.get_all()
        for mem in remaining_memories['results']:
            print(f"ID: {mem['id']}, 用户: {mem['user_id']}, 内容: {mem['content']}")
            
        print("\n测试完成!")
    except Exception as e:
        print(f"测试失败: {e}")