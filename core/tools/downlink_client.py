#!/usr/bin/env python3
"""
Downlink客户端模块
实现音频消息发送、流式传输和文本消息发送功能
"""

import asyncio
import grpc
import logging
import time
import base64
from typing import Optional, List, AsyncIterator, Dict, Any

from .downlink import downlink_pb2 as downlink_pb2
from .downlink import downlink_pb2_grpc as downlink_pb2_grpc

logger = logging.getLogger(__name__)


class DownlinkClient:
    """Downlink gRPC客户端"""

    def __init__(self, endpoint: str = "192.168.2.119:50055", timeout: int = 30):
        """
        初始化Downlink客户端

        Args:
            endpoint: Downlink服务端地址
            timeout: 超时时间（秒）
        """
        self.endpoint = endpoint
        self.timeout = timeout
        self.channel: Optional[grpc.aio.Channel] = None
        self.stub: Optional[downlink_pb2_grpc.DownlinkServiceStub] = None
        self._connected = False

    async def connect(self):
        """建立gRPC连接"""
        try:
            if self.channel:
                await self.channel.close()

            self.channel = grpc.aio.insecure_channel(self.endpoint)
            self.stub = downlink_pb2_grpc.DownlinkServiceStub(self.channel)
            self._connected = True
            logger.info(f"✅ Downlink连接建立成功: {self.endpoint}")

        except Exception as e:
            logger.error(f"❌ Downlink连接失败: {e}")
            self._connected = False
            raise

    async def disconnect(self):
        """断开连接"""
        try:
            if self.channel:
                await self.channel.close()
                self.channel = None
                self.stub = None
                self._connected = False
                logger.info("Downlink连接已断开")
        except Exception as e:
            logger.error(f"断开Downlink连接时发生错误: {e}")

    def is_connected(self) -> bool:
        """检查连接状态"""
        return self._connected and self.stub is not None

    async def ensure_connected(self):
        """确保连接状态"""
        if not self.is_connected():
            await self.connect()

    async def send_audio_message(
        self,
        device_id: str,
        user_id: str,
        audio_data: bytes,
        task_id: str,
        sample_rate: int = 16000,
        channels: int = 1,
        bit_depth: int = 16,
        priority: str = "PRIORITY_MEDIUM",
        is_end: bool = True,
    ) -> Dict[str, Any]:
        """
        发送单个音频消息

        Args:
            device_id: 设备ID
            user_id: 用户ID
            audio_data: PCM音频数据
            task_id: 任务ID
            sample_rate: 采样率，默认16000
            channels: 通道数，默认1
            bit_depth: 位深度，默认16
            priority: 优先级，默认PRIORITY_MEDIUM
            is_end: 是否为结束标志，默认True

        Returns:
            包含响应信息的字典
        """
        await self.ensure_connected()

        # 转换优先级
        priority_enum = self._get_priority_enum(priority)

        request = downlink_pb2.AudioMessageRequest(
            device_id=device_id,
            user_id=user_id,
            audio_data=audio_data,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            task_id=task_id,
            priority=priority_enum,
            is_end=is_end,
        )

        try:
            logger.info(
                f"📤 发送音频消息: user_id={user_id}, task_id={task_id}, size={len(audio_data)}bytes, is_end={is_end}"
            )

            response = await asyncio.wait_for(
                self.stub.SendAudioMessage(request), timeout=self.timeout
            )

            result = {
                "success": response.success,
                "error_message": response.error_message,
                "message": response.message,
            }

            if response.success:
                logger.info(f"✅ 音频消息发送成功: {response.message}")
            else:
                logger.error(f"❌ 音频消息发送失败: {response.error_message}")

            return result

        except asyncio.TimeoutError:
            logger.error(f"❌ 发送音频消息超时: task_id={task_id}")
            return {"success": False, "error_message": "请求超时", "message": ""}
        except Exception as e:
            logger.error(f"❌ 发送音频消息异常: {e}")
            return {"success": False, "error_message": str(e), "message": ""}

    async def stream_audio_messages(
        self,
        device_id: str,
        user_id: str,
        audio_chunks: List[bytes],
        task_id: str,
        stream_session_id: str,
        sample_rate: int = 16000,
        channels: int = 1,
        bit_depth: int = 16,
        priority: str = "PRIORITY_MEDIUM",
    ) -> Dict[str, Any]:
        """
        流式发送音频消息

        Args:
            device_id: 设备ID
            user_id: 用户ID
            audio_chunks: 音频数据块列表
            task_id: 任务ID
            stream_session_id: 流式会话ID
            sample_rate: 采样率，默认16000
            channels: 通道数，默认1
            bit_depth: 位深度，默认16
            priority: 优先级，默认PRIORITY_MEDIUM

        Returns:
            包含响应信息的字典
        """
        await self.ensure_connected()

        if not audio_chunks:
            return {"success": False, "error_message": "音频数据为空", "message": ""}

        # 转换优先级
        priority_enum = self._get_priority_enum(priority)

        async def generate_requests():
            """生成流式请求"""
            for i, chunk in enumerate(audio_chunks):
                is_end = i == len(audio_chunks) - 1  # 最后一个块标记为结束

                request = downlink_pb2.StreamAudioMessageRequest(
                    device_id=device_id,
                    user_id=user_id,
                    audio_data=chunk,
                    sample_rate=sample_rate,
                    channels=channels,
                    bit_depth=bit_depth,
                    task_id=task_id,
                    priority=priority_enum,
                    sequence_number=i,
                    is_end=is_end,
                    stream_session_id=stream_session_id,
                )

                logger.debug(
                    f"📦 流式音频块: seq={i}, size={len(chunk)}bytes, is_end={is_end}"
                )
                yield request

        try:
            logger.info(
                f"📤 开始流式发送音频: user_id={user_id}, task_id={task_id}, chunks={len(audio_chunks)}"
            )

            response = await asyncio.wait_for(
                self.stub.StreamAudioMessage(generate_requests()), timeout=self.timeout
            )

            result = {
                "success": response.success,
                "error_message": response.error_message,
                "message": response.message,
            }

            if response.success:
                logger.info(f"✅ 流式音频发送成功: {response.message}")
            else:
                logger.error(f"❌ 流式音频发送失败: {response.error_message}")

            return result

        except asyncio.TimeoutError:
            logger.error(f"❌ 流式音频发送超时: task_id={task_id}")
            return {"success": False, "error_message": "请求超时", "message": ""}
        except Exception as e:
            logger.error(f"❌ 流式音频发送异常: {e}")
            return {"success": False, "error_message": str(e), "message": ""}

    async def send_text_message(
        self,
        device_id: str,
        user_id: str,
        text_content: str,
        task_id: str,
        priority: str = "PRIORITY_HIGH",
    ) -> Dict[str, Any]:
        """
        发送文本消息

        Args:
            device_id: 设备ID
            user_id: 用户ID
            text_content: 文本内容（JSON格式控制消息）
            task_id: 任务ID
            priority: 优先级，默认PRIORITY_HIGH

        Returns:
            包含响应信息的字典
        """
        await self.ensure_connected()

        # 转换优先级
        priority_enum = self._get_priority_enum(priority)

        request = downlink_pb2.TextMessageRequest(
            device_id=device_id,
            user_id=user_id,
            text_content=text_content,
            task_id=task_id,
            priority=priority_enum,
        )




        try:
            logger.info(f"📤 发送文本消息: user_id={user_id}, task_id={task_id}")
            logger.debug(f"文本内容: {text_content}")

            response = await asyncio.wait_for(
                self.stub.SendMqttTask(request), timeout=self.timeout
            )

            result = {
                "success": response.success,
                "error_message": response.error_message,
                "message": response.message,
            }

            if response.success:
                logger.info(f"✅ 文本消息发送成功: {response.message}")
            else:
                logger.error(f"❌ 文本消息发送失败: {response.error_message}")

            return result

        except asyncio.TimeoutError:
            logger.error(f"❌ 发送文本消息超时: task_id={task_id}")
            return {"success": False, "error_message": "请求超时", "message": ""}
        except Exception as e:
            logger.error(f"❌ 发送文本消息异常: {e}")
            return {"success": False, "error_message": str(e), "message": ""}

    def _get_priority_enum(self, priority_str: str) -> downlink_pb2.TaskPriority:
        """转换优先级字符串为枚举值"""
        priority_map = {
            "PRIORITY_UNSPECIFIED": downlink_pb2.PRIORITY_UNSPECIFIED,
            "PRIORITY_HIGHEST": downlink_pb2.PRIORITY_HIGHEST,
            "PRIORITY_HIGH": downlink_pb2.PRIORITY_HIGH,
            "PRIORITY_MEDIUM_HIGH": downlink_pb2.PRIORITY_MEDIUM_HIGH,
            "PRIORITY_MEDIUM": downlink_pb2.PRIORITY_MEDIUM,
            "PRIORITY_MEDIUM_LOW": downlink_pb2.PRIORITY_MEDIUM_LOW,
            "PRIORITY_LOW": downlink_pb2.PRIORITY_LOW,
            "PRIORITY_LOWEST": downlink_pb2.PRIORITY_LOWEST,
        }

        return priority_map.get(priority_str, downlink_pb2.PRIORITY_MEDIUM)

    async def health_check(self, client_id: str = "default_client") -> Dict[str, Any]:
        """
        健康检查

        Args:
            client_id: 客户端标识

        Returns:
            健康检查结果
        """
        await self.ensure_connected()

        request = downlink_pb2.HealthCheckRequest(client_id=client_id)

        try:
            response = await asyncio.wait_for(
                self.stub.HealthCheck(request),
                timeout=5,  # 健康检查使用较短超时
            )

            logger.info("✅ Downlink服务健康检查成功")
            return {"success": True, "status": "healthy"}

        except Exception as e:
            logger.error(f"❌ Downlink健康检查失败: {e}")
            return {"success": False, "status": "unhealthy", "error": str(e)}

    async def send_mqtt_task(
        self,
        device_id: str,
        user_id: str,
        topic: str,
        payload: str,
        task_id: str,
        priority: str = "PRIORITY_MEDIUM",
        qos: int = 1,
        retained: bool = False,
    ) -> Dict[str, Any]:
        """
        发送MQTT任务

        Args:
            device_id: 设备ID
            user_id: 用户ID
            topic: MQTT主题
            payload: 消息载荷
            task_id: 任务ID
            priority: 优先级，默认PRIORITY_MEDIUM
            qos: QoS级别（0, 1, 2），默认1
            retained: 是否保留消息，默认False

        Returns:
            包含响应信息的字典
        """
        await self.ensure_connected()

        # 转换优先级
        priority_enum = self._get_priority_enum(priority)

        request = downlink_pb2.MqttTaskRequest(
            device_id=device_id,
            user_id=user_id,
            topic=topic,
            payload=payload,
            task_id=task_id,
            priority=priority_enum,
            qos=qos,
            retained=retained,
        )

        try:
            logger.info(f"📤 发送MQTT任务: user_id={user_id}, task_id={task_id}")
            logger.debug(f"MQTT主题: {topic}, 载荷: {payload}")

            response = await asyncio.wait_for(
                self.stub.SendMqttTask(request), timeout=self.timeout
            )

            result = {
                "success": response.success,
                "error_message": response.error_message,
                "message": response.message,
            }

            if response.success:
                logger.info(f"✅ MQTT任务发送成功: {response.message}")
            else:
                logger.error(f"❌ MQTT任务发送失败: {response.error_message}")

            return result

        except asyncio.TimeoutError:
            logger.error(f"❌ 发送MQTT任务超时: task_id={task_id}")
            return {"success": False, "error_message": "请求超时", "message": ""}
        except Exception as e:
            logger.error(f"❌ 发送MQTT任务异常: {e}")
            return {"success": False, "error_message": str(e), "message": ""}


# 全局单例实例
_downlink_client_instance: Optional[DownlinkClient] = None


def get_downlink_client(endpoint: str = "192.168.2.88:50055") -> DownlinkClient:
    """获取Downlink客户端单例"""
    global _downlink_client_instance

    if (
        _downlink_client_instance is None
        or _downlink_client_instance.endpoint != endpoint
    ):
        _downlink_client_instance = DownlinkClient(endpoint)

    return _downlink_client_instance


async def cleanup_downlink_client():
    """清理Downlink客户端连接"""
    global _downlink_client_instance

    if _downlink_client_instance:
        await _downlink_client_instance.disconnect()
        _downlink_client_instance = None
