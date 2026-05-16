import redis
import json

redis_pool = redis.ConnectionPool(host="localhost", port=6380, db=0, password="456852")


def get_redis_client():
    return redis.Redis(connection_pool=redis_pool)


def get_user_data(user_id: str) -> dict:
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
    r = get_redis_client()
    r.set(f"user:{user_id}", json.dumps(data, ensure_ascii=False), ex=expire)
    r.sadd("user_ids", user_id)


def update_user_preferences():
    r = get_redis_client()
    user_ids = r.smembers("user_ids")

    default_preference = {
        "like": {
            "short_like_preference": [],
            "long_like_preference": []
        },
        "dislike": {
            "short_dislike_preference": [],
            "long_dislike_preference": []
        }
    }

    for user_id in user_ids:
        user_id_str = user_id.decode("utf-8")  # Redis returns bytes, decode them to string
        user_data = get_user_data(user_id_str)
        user_data["preference"] = default_preference
        save_user_data(user_id_str, user_data)


if __name__ == "__main__":
    update_user_preferences()
