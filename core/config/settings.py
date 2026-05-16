import os
from typing import Any

# 去掉对环境变量的依赖，直接在字典中定义所有配置项的默认值
settings = {
    "grpc_ai": {
        "host": "0.0.0.0",        # gRPC服务器监听地址
        "port": 60052,              # 端口号
        "use_tls": False            # 是否启用TLS
    },
    "redis": {
        "host": "localhost",        # Redis监听地址
        "port": 6380,               # Redis服务端口
        "password": None,           # Redis密码
        "db": 0,                     # 默认数据库
        "redis_password": "456852"
    },
    "tts": {
        "endpoint": "192.168.2.119:50051",          # TTS服务端点
        "downlink_endpoint": "192.168.2.119:50055"      # Downlink服务端点
    },
    "external_services": {
        "alarm_service": "192.168.2.119:50054",     # 闹钟服务
        "consult_service": "192.168.2.119:50053",   # 咨询服务
        "cooking_service": "192.168.2.119:50057",   # 烹饪服务
        "food_safe_service": "192.168.2.119:50056"  # 食品安全服务
    },
    "mental": {
        "report_dir": "./data/mental_reports"       # 心理健康报告目录
    },
    "memory": {
        "openai_api_key": os.getenv("DOUBAO_API_KEY", ""),  # Memory模块OpenAI API密钥（从环境变量读取）
        "openai_base_url": "https://ark.cn-beijing.volces.com/api/v3",                    # Memory模块OpenAI API基础URL
        "collection_name": "old_llm",                              # 向量数据库集合名
        "db_path": "./data/memory_db",                                       # 记忆数据库存储路径
        "enabled": True                                                      # 是否启用记忆功能
    },
    "flask_api": {
        "port": 60053, 
        "url":"0.0.0.0",
        "use_uvicorn": True
        },
    # 其他配置项可以继续添加
    "fall_down": {
        "url":"http://192.168.2.119:8082/sendPush",
        },
    "mqtt":{
        "url":"47.104.167.241",
    },
}

def get_setting(key_path, default=None):
    """
    根据key路径获取配置值，key路径格式：'section.key'
    例如：'grpc_ai.host'
    """
    keys = key_path.split('.')
    value = settings
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    return value
