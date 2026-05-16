import redis
import json

redis_pool = redis.ConnectionPool(host="localhost",socket_timeout=5, port=6380, db=0,max_connections = 500, password="456852")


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


def save_user_data(user_id: str, data: dict, expire: int = None):
    """
    存储用户全部数据，默认永久保存，并将 user_id 加入 user_ids 集合。
    """
    try:
        r = get_redis_client()

        # 确保数据可序列化，并限制大小
        serialized_data = json.dumps(data, ensure_ascii=False)
        if len(serialized_data) > 10 * 1024 * 1024:  # 限制为 10 MB
            raise ValueError(f"数据太大，无法存储到 Redis（{len(serialized_data)} 字节）")

        # 使用 pipeline 事务保障操作的逻辑一致性
        pipeline = r.pipeline()
        pipeline.set(f"user:{user_id}", serialized_data, ex=expire)
        pipeline.sadd("user_ids", user_id)
        result = pipeline.execute()

        if not result[0]:  # 检查 "set" 操作是否成功
            raise Exception(f"Failed to save user data for {user_id}")

        #print(f"[Redis] 成功保存用户数据: {user_id}")
        return True
    except redis.RedisError as e:
        print(f"[Redis错误] Redis 操作失败（用户 ID: {user_id}）: {e}")
    except ValueError as e:
        print(f"[数据错误] 保存用户数据失败: {e}")
    except Exception as e:
        print(f"[未知错误] 保存用户数据失败，用户 ID: {user_id}, 错误: {e}")
    return False



def get_user_chat(user_id: str, max_history: int = 10) -> list:
    """
    获取用户最近的对话记录
    """
    user_data = get_user_data(user_id)
    chat = user_data.get("chat", [])
    return chat[-2 * max_history :]


def save_user_chat(user_id: str, new_chat: list, expire: int = None):
    """
    更新用户对话记录（会自动合并到原有user数据里存储）
    """
    user_data = get_user_data(user_id)
    user_data["chat"] = new_chat
    user_data["chat"] = new_chat
    save_user_data(user_id, user_data, expire=expire)
