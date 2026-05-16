from flask import Flask, jsonify, render_template, request
import redis
import json
from datetime import datetime

app = Flask(__name__)

# 配置 Redis 数据库连接信息
REDIS_HOST = "192.168.2.119"
REDIS_PORT = 6380
REDIS_DB = 0

# 连接到 Redis 数据库
def connect_to_redis():
    try:
        client = redis.StrictRedis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True, password="456852")
        client.ping()  # 测试连接
        print("Connected to Redis")  # 成功提示
        return client
    except redis.ConnectionError as e:
        print(f"Failed to connect to Redis: {str(e)}")  # 失败时打印错误原因
        return None

# 初始化 Redis 客户端
redis_client = connect_to_redis()

@app.route('/api/redis/info', methods=['GET'])
def get_redis_info():
    """
    获取Redis服务器信息
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        info = redis_client.info()
        return jsonify({
            "version": info.get("redis_version"),
            "used_memory": info.get("used_memory_human"),
            "connected_clients": info.get("connected_clients"),
            "total_keys": redis_client.dbsize(),
            "uptime": info.get("uptime_in_days"),
            "last_save": datetime.fromtimestamp(info.get("rdb_last_save_time")).strftime('%Y-%m-%d %H:%M:%S') if info.get("rdb_last_save_time") else "N/A"
        })
    except Exception as e:
        return jsonify({"error": f"Failed to fetch Redis info: {str(e)}"}), 500

@app.route('/api/redis/keys', methods=['GET'])
def get_keys():
    """
    获取所有Redis键，支持过滤和分页
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        pattern = request.args.get('pattern', '*')
        cursor = int(request.args.get('cursor', 0))
        count = int(request.args.get('count', 100))
        
        # 使用SCAN命令避免阻塞
        cursor, keys = redis_client.scan(cursor=cursor, match=pattern, count=count)
        
        keys_info = []
        for key in keys:
            key_type = redis_client.type(key)
            ttl = redis_client.ttl(key)
            size = 0
            
            # 根据数据类型获取大小信息
            if key_type == 'string':
                size = len(redis_client.get(key) or '')
            elif key_type == 'list':
                size = redis_client.llen(key)
            elif key_type == 'set':
                size = redis_client.scard(key)
            elif key_type == 'hash':
                size = len(redis_client.hgetall(key))
            elif key_type == 'zset':
                size = redis_client.zcard(key)
            
            keys_info.append({
                "key": key,
                "type": key_type,
                "ttl": ttl,
                "size": size
            })
        
        return jsonify({
            "cursor": cursor,
            "keys": keys_info,
            "total": redis_client.dbsize()
        })
    except Exception as e:
        return jsonify({"error": f"Failed to fetch keys: {str(e)}"}), 500

@app.route('/api/redis/key/<key>', methods=['GET'])
def get_key_value(key):
    """
    获取指定键的值
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        key_type = redis_client.type(key)
        value = None
        
        if key_type == 'string':
            value = redis_client.get(key)
        elif key_type == 'list':
            value = redis_client.lrange(key, 0, -1)
        elif key_type == 'set':
            value = list(redis_client.smembers(key))
        elif key_type == 'hash':
            value = redis_client.hgetall(key)
        elif key_type == 'zset':
            value = redis_client.zrange(key, 0, -1, withscores=True)
        
        return jsonify({
            "key": key,
            "type": key_type,
            "value": value,
            "ttl": redis_client.ttl(key)
        })
    except Exception as e:
        return jsonify({"error": f"Failed to fetch key value: {str(e)}"}), 500

@app.route('/api/redis/key/<key>', methods=['PUT'])
def update_key_value(key):
    """
    更新键值
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        data = request.get_json()
        value = data.get('value')
        key_type = data.get('type', 'string')
        
        if key_type == 'string':
            redis_client.set(key, value)
        elif key_type == 'list':
            redis_client.delete(key)
            if isinstance(value, list):
                for item in value:
                    redis_client.rpush(key, item)
        elif key_type == 'set':
            redis_client.delete(key)
            if isinstance(value, list):
                for item in value:
                    redis_client.sadd(key, item)
        elif key_type == 'hash':
            redis_client.delete(key)
            if isinstance(value, dict):
                for k, v in value.items():
                    redis_client.hset(key, k, v)
        
        # 设置TTL
        ttl = data.get('ttl')
        if ttl is not None and ttl >= 0:
            redis_client.expire(key, ttl)
        
        return jsonify({"success": f"Key {key} updated successfully!"}), 200
    except Exception as e:
        return jsonify({"error": f"Failed to update key: {str(e)}"}), 500

@app.route('/api/redis/key/<key>', methods=['DELETE'])
def delete_key(key):
    """
    删除键
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        result = redis_client.delete(key)
        if result == 1:
            return jsonify({"success": f"Key {key} deleted successfully!"}), 200
        else:
            return jsonify({"error": f"Key {key} not found"}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to delete key: {str(e)}"}), 500

@app.route('/api/users', methods=['GET'])
def get_users():
    """
    获取所有 Redis 中的用户信息（兼容旧版本）
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    try:
        user_keys = redis_client.keys('user:*')  # 获取所有用户键
        user_data = {}
        for user_key in user_keys:
            data = redis_client.get(user_key)  # 获取键值
            try:
                # 尝试解析JSON数据
                parsed_data = json.loads(data) if data else {}
                user_data[user_key] = parsed_data
            except:
                # 如果不是JSON，直接返回字符串
                user_data[user_key] = data
        return jsonify(user_data)
    except Exception as e:
        return jsonify({"error": f"Failed to fetch user data: {str(e)}"}), 500

@app.route('/api/users/<user_id>', methods=['PUT'])
def update_user(user_id):
    """
    更新用户数据（兼容旧版本）
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    user_key = f"user:{user_id}"
    request_data = request.get_json()

    if "data" not in request_data:
        return jsonify({"error": "Missing 'data' in request body"}), 400

    new_data = request_data["data"]

    try:
        # 如果数据是dict或list，转换为JSON字符串
        if isinstance(new_data, (dict, list)):
            new_data = json.dumps(new_data, ensure_ascii=False)
        
        redis_client.set(user_key, new_data)  # 更新数据
        return jsonify({"success": f"User {user_id} data updated successfully!"}), 200
    except Exception as e:
        return jsonify({"error": f"Failed to update user data: {str(e)}"}), 500

@app.route('/api/users/<user_id>', methods=['DELETE'])
def delete_user(user_id):
    """
    删除用户数据（兼容旧版本）
    """
    if not redis_client:
        return jsonify({"error": "Failed to connect to Redis"}), 500

    user_key = f"user:{user_id}"

    try:
        result = redis_client.delete(user_key)
        if result == 1:
            return jsonify({"success": f"User {user_id} deleted successfully!"}), 200
        else:
            return jsonify({"error": f"User {user_id} not found"}), 404
    except Exception as e:
        return jsonify({"error": f"Failed to delete user data: {str(e)}"}), 500

@app.route('/')
def index():
    """
    渲染首页，展示当前 Redis 数据。
    """
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
