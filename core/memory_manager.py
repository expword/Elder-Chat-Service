#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
记忆数据可视化管理工具（硬编码版）
- 统一实体查询/搜索/分页：/api/entities
- 真实用户列表：/api/users （基于 Redis 数据库）
- 记忆信息统计：/api/memory/info（实体统计 + 向量库体积）
- 用户记忆查询：/api/users/<user_id>/memories
- 删除用户记忆（或手动提示）：DELETE /api/users/<user_id>/memories
- 统一实体删除：DELETE /api/entities （支持 user/agent/app/run）
"""

import os
import sys
import json
from typing import Dict, List, Any, Optional
from flask import Flask, render_template, request, jsonify
from datetime import datetime
import logging
from functools import lru_cache

# 只移除 socks 代理，保留 http/https 代理
for proxy_var in ['all_proxy', 'ALL_PROXY']:
    if proxy_var in os.environ and 'socks' in os.environ[proxy_var].lower():
        print(f"移除不兼容的 {proxy_var}: {os.environ[proxy_var]}")
        os.environ.pop(proxy_var)

# 若你的项目结构不同，请按需调整
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ====== 依赖导入 ======
try:
    # 优先使用本地实现的Memory类
    from core.memory_impl import Memory
    
    MEMORY_AVAILABLE = True
    print("本地Memory实现和Redis工具导入成功")
except ImportError as e:
    # 降级使用mem0库
    try:
        from mem0 import Memory
        MEMORY_AVAILABLE = True
        print("降级使用mem0库")
    except ImportError:
        MEMORY_AVAILABLE = False
        print(f"警告: 无法导入必要的库: {e}，将使用模拟/降级逻辑")

# ====== 日志配置 ======
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("memory_manager")
import redis
import json

redis_pool = redis.ConnectionPool(host="localhost", port=6380, db=0)


def get_redis_client():
    return redis.Redis(connection_pool=redis_pool)


def get_user_data(user_id: str) -> dict:
    """
    读取用户全部数据，返回字典
    """
    r = get_redis_client()
    val = r.get(f"user:{user_id}")
    if val:
        try:
            data = json.loads(val)
            if isinstance(data, dict):
                return data
            else:
                return {}
        except Exception:
            return {}
    return {}


def save_user_data(user_id: str, data: dict, expire: int = 7 * 24 * 3600):
    """
    存储用户全部数据，默认过期7天，并将user_id加入user_ids集合
    """
    r = get_redis_client()
    r.set(f"user:{user_id}", json.dumps(data, ensure_ascii=False), ex=expire)
    # 加入user_ids集合
    r.sadd("user_ids", user_id)


def get_user_chat(user_id: str, max_history: int = 10) -> list:
    """
    获取用户最近的对话记录
    """
    user_data = get_user_data(user_id)
    chat = user_data.get("chat", [])
    return chat[-2 * max_history :]


def save_user_chat(user_id: str, new_chat: list, expire: int = 7 * 24 * 3600):
    """
    更新用户对话记录（会自动合并到原有user数据里存储）
    """
    user_data = get_user_data(user_id)
    user_data["chat"] = new_chat
    save_user_data(user_id, user_data, expire=expire)

# ====== 工具函数 ======
def _now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def _paginate(items, page: int, limit: int):
    total = len(items)
    start = (page - 1) * limit
    end = start + limit
    return items[start:end], total, (total + limit - 1) // limit

def _str_contains(hay: str, needle: str) -> bool:
    return needle.lower() in (hay or "").lower()

@lru_cache(maxsize=1)
def _mem0_available():
    return MEMORY_AVAILABLE and (memory is not None)

def _to_dt_str(ts) -> str:
    if ts is None:
        return "未知"
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            return str(ts)
    s = str(ts)
    try:
        return datetime.strptime(s[:19], '%Y-%m-%d %H:%M:%S').strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        return s

# 从Redis获取所有用户ID
def _get_all_user_ids_from_redis():
    """从Redis的user_ids集合获取所有用户ID
    
    注意：user_ids集合由save_user_data函数在存储用户数据时自动维护
    所有用户的user_id都是从这个集合中获取的
    
    Returns:
        List[str]: 用户ID列表
    """
    try:
        # 获取Redis客户端连接
        r = get_redis_client()
        # 获取user_ids集合中的所有成员
        user_ids_set = r.smembers("user_ids")
        
        # 健壮性处理：检查是否获取到有效数据
        if not user_ids_set:
            logger.info("Redis中的user_ids集合为空")
            return []
        
        # 将bytes类型的用户ID转换为字符串并返回列表
        user_ids = []
        for user_id in user_ids_set:
            try:
                if isinstance(user_id, bytes):
                    user_ids.append(user_id.decode('utf-8'))
                elif isinstance(user_id, str):
                    user_ids.append(user_id)
            except UnicodeDecodeError:
                logger.warning(f"用户ID解码失败，跳过: {user_id}")
        
        logger.info(f"成功从Redis获取{len(user_ids)}个用户ID")
        return user_ids
    except Exception as e:
        logger.error(f"从Redis获取用户ID失败: {str(e)}")
        return []

# ====== 硬编码配置 ======
def get_memory_config():
    """
    直接写死所有配置；如需改动，直接修改下面的常量。
    """
    
    # Memory系统配置
    config = {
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
                    "default_headers": {"CustomHeader": "your-custom-header"}
                }
            }
        },
        "embedder": {  # 文本嵌入配置
            "provider": "azure_openai",
            "config": {
                "model": "text-embedding-3-large",
                "azure_kwargs": {
                    "dimensions": 3072,
                    "api_version": "2023-05-15",
                    "azure_deployment": "text-embedding-3-large",
                    "azure_endpoint": "https://ai-box-ttt.openai.azure.com",
                    "api_key": os.getenv("AZURE_EMBEDDING_API_KEY", ""),
                    "default_headers": {"CustomHeader": "your-custom-header"}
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
    
    return config

# ====== 初始化 Flask & Mem0 ======
app = Flask(__name__, template_folder='templates')
app.config['SECRET_KEY'] = "memory_manager_secret_key"  # 如需修改，自行替换

memory = None

if MEMORY_AVAILABLE:
    try:
        memory_config = get_memory_config()
        memory = Memory.from_config(memory_config)
        logger.info("记忆模块初始化成功")
    except Exception as e:
        logger.error(f"记忆模块初始化失败: {e}")
        memory = None

# ====== 路由实现 ======
@app.route('/api/memory/info', methods=['GET'])
def get_memory_info():
    """获取记忆数据库的基本信息（实体统计 + 本地向量库体积）"""
    try:
        users_count = agents_count = apps_count = runs_count = 0
        all_memories_count = 0
        db_path = get_memory_config()['vector_store']['config']['path']
        memory_size = 0

        # 统计本地向量库体积
        if os.path.exists(db_path):
            for root, _, files in os.walk(db_path):
                for f in files:
                    memory_size += os.path.getsize(os.path.join(root, f))

        # 从Redis获取用户数量
        if MEMORY_AVAILABLE:
            try:
                user_ids = _get_all_user_ids_from_redis()
                users_count = len(user_ids)
                # agents_count, apps_count, runs_count 暂时设置为0，因为没有对应的Redis集合
            except Exception as e:
                logger.warning(f"获取用户数量失败，降级为0: {e}")

        return jsonify({
            'success': True,
            'info': {
                'users_count': users_count,
                'agents_count': agents_count,
                'apps_count': apps_count,
                'runs_count': runs_count,
                'memories_count': all_memories_count,
                'memory_size': memory_size,
                'db_path': db_path,
                'is_available': _mem0_available(),
                'last_updated': _now_str()
            }
        })
    except Exception as e:
        logger.error(f"获取记忆信息失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/entities', methods=['GET'])
def list_entities():
    """
    获取实体列表（仅支持user类型）
    支持:
      - type: 限定 'user'
      - query: 名称/ID 模糊搜索
      - page, limit: 分页
    """
    try:
        if not MEMORY_AVAILABLE:
            return jsonify({'success': False, 'error': 'mem0库未初始化或不可用'}), 400

        ent_type = request.args.get('type', 'user')  # 默认返回用户
        query = request.args.get('query', '').strip()
        page = max(1, int(request.args.get('page', 1)))
        limit = max(1, int(request.args.get('limit', 20)))

        normalized = []
        
        # 只支持user类型
        if ent_type == 'user':
            try:
                user_ids = _get_all_user_ids_from_redis()
                for user_id in user_ids:
                    user_data = get_user_data(user_id)
                    name = user_data.get('name', user_id)  # 从用户数据中获取名称
                    created_at = user_data.get('created_at', _now_str())  # 使用用户数据中的创建时间或当前时间
                    
                    # 搜索过滤
                    if query and not (_str_contains(name, query) or _str_contains(user_id, query)):
                        continue
                    
                    normalized.append({
                        'id': user_id,
                        'name': name,
                        'type': 'user',
                        'created_at': _to_dt_str(created_at)
                    })
            except Exception as e:
                logger.error(f"获取用户列表时出错: {e}")
        else:
            # 对于其他类型的实体，返回空列表
            pass

        paginated, total, pages = _paginate(normalized, page, limit)
        return jsonify({
            'success': True,
            'entities': paginated,
            'total': total,
            'page': page,
            'limit': limit,
            'pages': pages
        })
    except Exception as e:
        logger.error(f"获取实体列表失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/entities', methods=['DELETE'])
def delete_entities():
    """
    统一删除实体：
      支持传入user_id，使用mem0库的clear方法删除用户记忆
    """
    try:
        if not _mem0_available():
            return jsonify({'success': False, 'error': 'mem0库未初始化或不可用'}), 400

        data = request.get_json(force=True, silent=True) or {}
        user_id = data.get('user_id')

        if not user_id:
            return jsonify({'success': False, 'error': '缺少 user_id'}), 400

        deleted = []
        try:
            if user_id and memory and hasattr(memory, 'clear'):
                memory.clear(user_id=user_id)
                logger.info(f"成功删除用户 {user_id} 的所有记忆")
                deleted.append({'type': 'user', 'id': user_id})
            else:
                db_path = get_memory_config()['vector_store']['config']['path']
                logger.warning(f"当前版本的mem0库不支持直接删除特定用户记忆，请手动清理: {db_path}")
                return jsonify({
                    'success': False,
                    'error': '当前版本的mem0库不支持直接删除特定用户记忆',
                    'manual_action': f'请手动清理记忆数据库文件: {db_path}'
                }), 400
        except Exception as de:
            logger.error(f"删除实体失败: {de}")
            return jsonify({'success': False, 'error': str(de)}), 500

        return jsonify({'success': True, 'deleted': deleted})
    except Exception as e:
        logger.error(f"统一删除实体失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/users', methods=['GET'])
def get_users():
    """获取所有用户列表（从Redis数据库获取），支持 query/page/limit"""
    try:
        page = max(1, int(request.args.get('page', 1)))
        limit = max(1, int(request.args.get('limit', 20)))
        query = request.args.get('query', '').strip()

        user_info = []

        if MEMORY_AVAILABLE:
            try:
                # 从Redis获取所有用户ID
                user_ids = _get_all_user_ids_from_redis()
                
                # 为每个用户ID获取详细信息
                for user_id in user_ids:
                    user_data = get_user_data(user_id)
                    name = user_data.get('name', user_id)  # 使用用户名或用户ID作为名称
                    created_at = user_data.get('created_at', _now_str())  # 使用创建时间或当前时间
                    
                    # 搜索过滤
                    if query and not (_str_contains(name, query) or _str_contains(user_id, query)):
                        continue
                    
                    # 尝试估算用户的记忆数量（通过搜索用户的记忆）
                    memories_count = None
                    if memory:
                        try:
                            # 避免传递空查询，使用默认查询词
                            result = memory.search(query="获取所有记忆", user_id=user_id, limit=10000)
                            if result and 'results' in result:
                                memories_count = len(result['results'])
                        except Exception as e:
                            logger.warning(f"估算用户记忆数量失败: {e}")
                            # 估算失败时不影响主要功能
                            pass
                    
                    user_info.append({
                        'user_id': user_id,
                        'name': name,
                        'memories_count': memories_count,
                        'created_at': _to_dt_str(created_at)
                    })
            except Exception as e:
                logger.error(f"获取用户列表时出错: {e}")
        else:
            user_info = []

        paginated, total, pages = _paginate(user_info, page, limit)
        return jsonify({
            'success': True,
            'users': paginated,
            'total': total,
            'page': page,
            'limit': limit,
            'pages': pages
        })
    except Exception as e:
        logger.error(f"获取用户列表失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/users/<user_id>/memories', methods=['GET'])
def get_user_memories(user_id):
    """获取特定用户的记忆列表，支持 query/page/limit"""
    try:
        page = max(1, int(request.args.get('page', 1)))
        limit = max(1, int(request.args.get('limit', 20)))
        search_query = request.args.get('query', '')

        memories = []
        total = 0

        if _mem0_available() and memory:
            try:
                # 避免传递空查询，使用默认查询词
                query_value = search_query or "获取所有记忆"  # 提供默认值避免空输入
                result = memory.search(query=query_value, user_id=user_id, limit=10000)
                if result and 'results' in result:
                    all_memories = result['results']
                    total = len(all_memories)
                    page_items, _, _ = _paginate(all_memories, page, limit)
                    for item in page_items:
                        content = item.get('memory') or item.get('content') or str(item)
                        timestamp = _to_dt_str(item.get('created_at') or item.get('timestamp'))
                        memories.append({
                            'id': item.get('id') or str(item.get('_id', '')),
                            'content': content,
                            'timestamp': timestamp,
                            'metadata': item.get('metadata', {})
                        })
            except Exception as e:
                logger.error(f"获取用户记忆时出错: {e}")
                # 尝试不使用搜索查询的备用方法
                try:
                    # 直接尝试获取所有记忆，如果search方法失败
                    if hasattr(memory, 'get_all'):
                        all_memories = memory.get_all(user_id=user_id)
                        if isinstance(all_memories, dict) and 'results' in all_memories:
                            all_memories = all_memories['results']
                        total = len(all_memories)
                        page_items, _, _ = _paginate(all_memories, page, limit)
                        for item in page_items:
                            content = item.get('memory') or item.get('content') or str(item)
                            timestamp = _to_dt_str(item.get('created_at') or item.get('timestamp'))
                            memories.append({
                                'id': item.get('id') or str(item.get('_id', '')),
                                'content': content,
                                'timestamp': timestamp,
                                'metadata': item.get('metadata', {})
                            })
                        logger.info(f"使用备用方法获取用户记忆成功")
                except Exception as backup_e:
                    logger.error(f"备用方法获取用户记忆也失败: {backup_e}")

        return jsonify({
            'success': True,
            'memories': memories,
            'total': total,
            'page': page,
            'limit': limit,
            'pages': (total + limit - 1) // limit if limit else 0
        })
    except Exception as e:
        logger.error(f"获取用户记忆失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/users/<user_id>/memories', methods=['DELETE'])
def delete_user_memories(user_id):
    """删除特定用户的所有记忆，利用mem0库提供的功能"""
    try:
        if _mem0_available() and memory:
            try:
                # 优先尝试使用clear方法（如果支持按用户ID删除）
                if hasattr(memory, 'clear'):
                    # 检查clear方法是否接受user_id参数
                    import inspect
                    sig = inspect.signature(memory.clear)
                    if 'user_id' in sig.parameters:
                        memory.clear(user_id=user_id)
                        logger.info(f"成功使用clear方法删除用户 {user_id} 的所有记忆")
                        return jsonify({'success': True, 'message': f'成功删除用户 {user_id} 的所有记忆'})
                    else:
                        logger.warning("clear方法不支持user_id参数")
                
                # 如果clear方法不可用或不支持user_id参数，尝试另一种方法
                logger.info(f"尝试使用其他方法删除用户 {user_id} 的记忆")
                
                # 获取所有记忆，然后逐个删除
                # 使用默认查询词避免空查询字符串导致的400错误
                result = memory.search(query="获取所有记忆", user_id=user_id, limit=10000)
                if result and 'results' in result:
                    memories = result['results']
                    deleted_count = 0
                    for mem in memories:
                        mem_id = mem.get('id') or str(mem.get('_id', ''))
                        if mem_id:
                            try:
                                    # delete方法只接受memory_id参数，不接受user_id参数
                                    memory.delete(mem_id)
                                    deleted_count += 1
                            except Exception as del_e:
                                logger.warning(f"删除单个记忆失败 (ID: {mem_id}): {del_e}")
                    logger.info(f"成功删除用户 {user_id} 的 {deleted_count} 条记忆")
                    return jsonify({
                        'success': True,
                        'message': f'成功删除用户 {user_id} 的 {deleted_count} 条记忆',
                        'deleted_count': deleted_count
                    })
                else:
                    logger.info(f"未找到用户 {user_id} 的记忆或无法获取记忆列表")
                    return jsonify({
                        'success': True,
                        'message': f'未找到用户 {user_id} 的记忆或无需删除',
                        'deleted_count': 0
                    })
                
            except Exception as e:
                logger.error(f"删除用户记忆时出错: {e}")
                return jsonify({'success': False, 'error': str(e)}), 500
        else:
            return jsonify({'success': False, 'error': 'mem0库未初始化或不可用'}), 400
    except Exception as e:
        logger.error(f"删除用户记忆失败: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/users', methods=['DELETE'])
def delete_users():
    """批量删除用户及其记忆"""
    try:
        data = request.get_json() or {}
        user_type = data.get('user_type', 'user')
        user_ids = data.get('user_ids')
        
        result = memory.delete_users(user_type=user_type, user_ids=user_ids)
        
        if result.get('success'):
            logger.info(f"成功删除{result.get('deleted_count', 0)}个{user_type}类型的用户")
            return jsonify(result), 200
        else:
            logger.error(f"批量删除用户失败: {result.get('error')}")
            return jsonify(result), 500
    except Exception as e:
        logger.error(f"批量删除用户异常: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/memories', methods=['DELETE'])
def delete_all_memories():
    """批量删除记忆"""
    try:
        data = request.get_json() or {}
        user_id = data.get('user_id')
        filters = data.get('filters')
        
        result = memory.delete_all(user_id=user_id, filters=filters)
        
        logger.info(f"成功删除{result.get('deleted_count', 0)}条记忆")
        return jsonify(result), 200
    except Exception as e:
        logger.error(f"批量删除记忆失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset_all_data():
    """全项目数据重置（所有用户记忆、主体一键清理）"""
    try:
        # 验证请求，防止误操作
        data = request.get_json() or {}
        confirm = data.get('confirm', False)
        
        if not confirm:
            return jsonify({'error': '必须确认重置操作，请在请求体中添加confirm=true'}), 400
        
        result = memory.reset()
        
        logger.info(f"成功重置所有数据，共删除{result.get('deleted_users_count', 0)}个用户的{result.get('deleted_memories_count', 0)}条记忆")
        return jsonify(result), 200
    except Exception as e:
        logger.error(f"重置数据失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/')
def index():
    return render_template('memory_manager.html')

# ====== 入口 ======
if __name__ == '__main__':
    HOST = "0.0.0.0"
    PORT = 60055
    print(f"记忆管理工具启动成功! 访问 http://{HOST}:{PORT} 进行管理")
    app.run(host=HOST, port=PORT, debug=True)
