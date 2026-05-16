# Elder Chat 老人陪伴智能体服务

本项目是一个面向老人陪伴、健康关怀与家庭提醒场景的 Python 后端服务。系统以 gRPC 对外提供对话处理接口，结合大模型、Redis 用户数据、长期记忆、TTS 下行、心理健康筛查、摔倒检测、主动问候和主动推荐等模块，为智能音箱、陪伴设备或 App 提供服务能力。

## 功能概览

- 智能陪伴对话：根据用户角色、画像、历史对话和长期记忆生成回复。
- 多角色支持：家庭陪伴、阿尔茨海默症陪伴、自传助手等角色逻辑。
- 工具调用：支持闹钟、咨询、做饭建议、食品安全等外部 gRPC 工具服务。
- 语音播报：通过 TTS 服务和 Downlink 服务将回复下发到设备端。
- 用户数据管理：使用 Redis 存储用户画像、聊天记录、风险等级等数据。
- 长期记忆：集成 mem0 / 本地 Memory 实现，支持记忆检索、实体管理和可视化管理。
- 心理筛查：根据对话内容进行被动心理健康评估，生成日报、周报和风险提示。
- 摔倒检测：处理设备 IMU / 触摸等状态，触发摔倒关怀流程和家属通知。
- 主动服务：支持主动问候、久未互动提醒、内容推荐和关怀推送。
- 自传生成：支持生成、保存和读取用户自传章节内容。

## 技术栈

- Python 3.10
- gRPC / grpcio
- Flask / Flask-CORS / ASGI 适配
- Redis
- aiohttp / asyncio
- mem0 / Chroma 向量库
- paho-mqtt
- pandas / numpy
- 大模型接口：火山方舟豆包、Azure OpenAI 等

## 目录结构

```text
elder_chat-main/
├── ai_service_server.py              # gRPC 主服务入口，整合对话、TTS、记忆、心理筛查、摔倒检测等
├── ai_service.proto                  # AIService gRPC 接口定义
├── app_api.py                        # Flask 辅助 API，风险等级、自传和用户数据更新接口
├── fall_down.py                      # 摔倒检测与应急关怀流程
├── mental_screening.py               # 心理健康筛查与报告生成
├── proactive_greeting_service.py     # 主动问候服务
├── proactive_recommendation_system.py# 主动推荐系统
├── user_activity_tracker.py          # 用户活跃度追踪
├── recommendation_api.py             # 推送接口调用示例
├── test_server.py                    # gRPC 客户端测试脚本
├── old_llmenvironment.yml            # Conda 环境依赖文件
├── client/
│   ├── llm_client.py                 # 多模型调用客户端
│   ├── roles_client.py               # ReAct 对话处理与角色逻辑
│   ├── prompt.py                     # 角色 Prompt 模板
│   └── redis_dataset.json            # 示例/初始化数据
├── core/
│   ├── config/settings.py            # 服务端口、Redis、TTS、外部服务等配置
│   ├── redis_utils.py                # Redis 用户数据读写工具
│   ├── memory_impl.py                # 本地 Memory 实现
│   ├── memory_manager.py             # 记忆管理 Web 工具
│   ├── redis_ksh.py                  # Redis 可视化管理工具
│   ├── ai_service_pb2/               # AIService 生成的 gRPC Python 文件
│   ├── templates/                    # 管理页面模板
│   └── tools/                        # TTS / Downlink 相关工具和 proto 文件
├── tools/                            # 外部工具服务的 proto / pb2 文件
└── 附属工具/
    └── dataset.py                    # 附属数据处理工具
```

## 环境准备

### 1. 创建 Conda 环境

```bash
conda env create -f old_llmenvironment.yml
conda activate TTT_old
```

如果运行时报缺少依赖，可按提示补装，例如：

```bash
pip install aiohttp flask-cors pypinyin jieba
```

### 2. 启动 Redis

项目默认连接本机 Redis：

```text
host: localhost
port: 6380
password: 456852
db: 0
```

请确保 Redis 已经在 `6380` 端口启动，并且密码与 [core/config/settings.py](core/config/settings.py) 和 [core/redis_utils.py](core/redis_utils.py) 中的配置一致。

### 3. 检查外部服务

主服务会尝试连接多个外部 gRPC / HTTP 服务，默认配置位于 [core/config/settings.py](core/config/settings.py)：

- TTS 服务：`tts.endpoint`
- Downlink 服务：`tts.downlink_endpoint`
- 闹钟服务：`external_services.alarm_service`
- 咨询服务：`external_services.consult_service`
- 做饭建议服务：`external_services.cooking_service`
- 食品安全服务：`external_services.food_safe_service`
- 摔倒推送服务：`fall_down.url`
- MQTT 地址：`mqtt.url`

如果只做本地开发，可以先保证 Redis 和主对话链路可用；外部工具服务不可用时，相关工具调用可能失败。

## 配置说明

主要配置文件是 [core/config/settings.py](core/config/settings.py)。

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `grpc_ai.host` | gRPC 服务监听地址 | `0.0.0.0` |
| `grpc_ai.port` | gRPC 服务端口 | `60052` |
| `redis.host` | Redis 地址 | `localhost` |
| `redis.port` | Redis 端口 | `6380` |
| `flask_api.port` | 辅助 Flask API 端口 | `60053` |
| `memory.db_path` | 记忆向量库目录 | `./data/memory_db` |
| `mental.report_dir` | 心理报告输出目录 | `./data/mental_reports` |

注意：当前仓库中存在硬编码 API Key、服务 IP 和 Redis 密码。正式部署前建议迁移到环境变量或密钥管理系统，并避免将真实密钥提交到代码仓库。

## 启动服务

### 启动主服务

```bash
python ai_service_server.py
```

启动后会执行以下逻辑：

1. 使用现有 Redis 服务。
2. 启动 Flask 辅助 API，默认端口 `60053`。
3. 初始化 AIService gRPC 服务，默认监听 `0.0.0.0:60052`。
4. 启动心理筛查、每日心理评估、对话总结、自传自动生成等后台任务。

### 单独启动 Flask 辅助 API

```bash
python app_api.py
```

直接运行时默认监听：

```text
http://0.0.0.0:5000
```

主服务拉起该 API 时，默认使用 [core/config/settings.py](core/config/settings.py) 中的 `flask_api.port`，即 `60053`。

### 启动记忆管理页面

```bash
python core/memory_manager.py
```

访问：

```text
http://localhost:60055
```

### 启动 Redis 管理页面

```bash
python core/redis_ksh.py
```

访问：

```text
http://localhost:5001
```

## gRPC 接口

接口定义见 [ai_service.proto](ai_service.proto)。

### AIService

| 方法 | 说明 |
| --- | --- |
| `HealthCheck` | 服务健康检查 |
| `ProcessUserMessage` | 处理用户输入并返回 AI 回复或工具调用结果 |
| `CancelRequest` | 取消指定请求 |

### ProcessUserMessage 请求字段

| 字段 | 说明 |
| --- | --- |
| `user_input` | 用户输入内容 |
| `user_id` | 用户 ID |
| `user_language` | 用户语言 |
| `user_type` | 用户类型 |
| `user_country` | 用户国家 |
| `box_imu_value` | 设备 IMU 数据 |
| `box_touch_value` | 设备触摸状态 |
| `box_battery_value` | 设备电量 |
| `box_cancel` | 是否取消当前设备任务 |
| `request_id` | 请求 ID |
| `timestamp` | 请求时间戳 |

### 客户端测试

修改 [test_server.py](test_server.py) 中的服务地址和 `user_id` 后运行：

```bash
python test_server.py
```

## Flask 辅助 API

### 获取用户风险等级

```http
GET /get_risk_level?user_id=<user_id>
```

返回示例：

```json
{
  "user_id": "10001",
  "current_risk_level": "green",
  "timestamp": 1760000000
}
```

### 设置用户风险等级

```http
POST /set_risk_level
Content-Type: application/json

{
  "user_id": "10001",
  "risk_level": "yellow"
}
```

`risk_level` 可选值：

- `green`
- `yellow`
- `orange`
- `red`

### 获取用户自传内容

```http
GET /get_autobio?user_id=<user_id>
```

接口会读取：

```text
data/autobio_outputs/<user_id>/<最新日期目录>/chapters.md
```

### 更新用户数据字段

```http
POST /update_user_data
Content-Type: application/json

{
  "user_id": "10001",
  "key": "current_risk_level",
  "value": "green"
}
```

## Redis 数据结构

项目主要使用以下 Redis Key：

| Key | 类型 | 说明 |
| --- | --- | --- |
| `user:<user_id>` | String(JSON) | 单个用户完整数据 |
| `user_ids` | Set | 已保存用户 ID 集合 |

用户数据中常见字段包括：

- `chat`：历史对话记录
- `current_risk_level`：当前风险等级
- `user_role_name`：用户当前角色
- `user_name` / `user_age` / `user_gender`：用户基础画像
- `preference` / `disease` / `character`：偏好、疾病和性格信息
- `dynamic_memory`：动态记忆
- `fall_session`：摔倒检测流程状态
- `recommendation_context`：主动推荐上下文
- `autobio_outputs`：自传生成内容

## 生成 gRPC 代码

如果修改了 `ai_service.proto`，可重新生成 Python gRPC 文件：

```bash
python -m grpc_tools.protoc -I. --python_out=core/ai_service_pb2 --grpc_python_out=core/ai_service_pb2 ai_service.proto
```

外部工具服务的 proto 文件位于 [tools](tools) 和 [core/tools](core/tools)，修改后也需要用 `grpc_tools.protoc` 重新生成对应 `*_pb2.py` 和 `*_pb2_grpc.py`。

## 开发建议

- 将硬编码密钥、IP、端口迁移到 `.env` 或部署平台配置。
- 为开发、测试、生产分别维护配置，避免误连真实服务。
- Redis 密码、模型 API Key、Azure Endpoint 等敏感信息不要提交到公开仓库。
- 运行前确认外部 gRPC 服务和 TTS 服务是否可达。
- 修改 Prompt 或角色逻辑时，重点检查 [client/prompt.py](client/prompt.py) 和 [client/roles_client.py](client/roles_client.py)。
- 修改用户数据结构时，同步检查 Redis 管理、记忆管理、心理筛查和推荐模块。

## 常见问题

### 1. Redis 连接失败

检查 Redis 是否运行在 `localhost:6380`，密码是否为 `456852`，以及 [core/config/settings.py](core/config/settings.py)、[core/redis_utils.py](core/redis_utils.py) 的配置是否一致。

### 2. gRPC 客户端连不上

检查服务是否已通过 `python ai_service_server.py` 启动，并确认客户端地址与 `grpc_ai.host` / `grpc_ai.port` 一致。远程连接时不要使用 `localhost`。

### 3. 模型调用失败

检查模型 API Key、Endpoint、网络访问和模型部署名称。相关配置目前主要在 [client/llm_client.py](client/llm_client.py)、[ai_service_server.py](ai_service_server.py) 和 [core/memory_manager.py](core/memory_manager.py) 中。

### 4. TTS 或工具调用失败

检查 [core/config/settings.py](core/config/settings.py) 中的 TTS、Downlink、闹钟、咨询、做饭建议、食品安全等服务地址是否可达。

### 5. 中文注释显示乱码

部分源码注释可能存在历史编码问题。建议统一使用 UTF-8 保存文件，并在编辑器中检查文件编码。

## 许可证

仓库当前未声明许可证。如需开源或交付，请补充明确的 License 文件。
