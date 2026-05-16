#!/usr/bin/env python3
"""
TTS流式服务
提供TTS文本转语音的流式处理服务，自动调用Downlink服务进行音频传输
"""

import asyncio
import logging
import uuid
import time
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 导入gRPC模块
import grpc
from . import tts_service_pb2 as tts_pb2
from . import tts_service_pb2_grpc as tts_grpc
from .downlink import downlink_pb2
from .downlink import downlink_pb2_grpc as downlink_grpc


@dataclass
class TTSConfig:
    """TTS配置参数"""

    tts_endpoint: str = "192.168.2.130:50051"
    downlink_endpoint: str = "192.168.2.119:50055"
    voice_id: str = "1"
    language: str = "zh"
    device_type: str = "doll"
    sample_rate: int = 16000
    channels: int = 1
    bit_depth: int = 16
    priority: int = downlink_pb2.PRIORITY_MEDIUM
    grpc_timeout: int = 30  # gRPC连接超时时间（秒）


@dataclass
class TTSRequest:
    """TTS请求参数"""

    text: str
    user_id: str
    device_id: str
    voice_id: str = "1"
    language: str = "zh"
    device_type: str = "doll"
    topic: Optional[str] = None
    is_final: int = 2
    mp3_id: str = "0"
    play_mp3: str = "0"


@dataclass
class TTSRequestWithTaskId:
    """带TaskId的TTS请求参数"""

    text: str
    user_id: str
    device_id: str
    task_id: str  # 新增taskId字段
    voice_id: str = "1"
    language: str = "zh"
    device_type: str = "doll"
    topic: Optional[str] = None
    is_final: int = 2
    mp3_id: str = "0"
    play_mp3: str = "0"


@dataclass
class TTSResponse:
    """TTS响应结果"""

    success: bool
    message: str
    task_id: str
    stream_session_id: str
    chunk_count: int
    total_bytes: int
    processing_time: float
    audio_time: float = 0.0  # 音频持续时间（秒）
    error_message: Optional[str] = None


class TTSDownlinkService:
    """TTS流式服务类"""

    def __init__(self, config: TTSConfig):
        """
        初始化TTS流式服务

        Args:
            config: TTS配置参数
        """
        self.config = config
        self.tts_channel = None
        self.downlink_channel = None
        self.tts_stub = None
        self.downlink_stub = None
        self._request_sent = False  # 🔥 新增：实例级别的请求发送标志

        # 🔥 新增：维护taskID和sequenceNumber的映射
        self._task_sequence_map: Dict[str, int] = {}

    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.disconnect()

    async def connect(self):
        """建立gRPC连接"""
        try:
            # 设置gRPC连接选项，包括超时时间
            grpc_options = [
                ('grpc.max_connection_age_ms', 3600000),  # 1小时
                ('grpc.max_connection_attempts', 5),
                ('grpc.connect_timeout_ms', self.config.grpc_timeout * 1000)  # 转换为毫秒
            ]
            
            # 建立TTS连接
            self.tts_channel = grpc.aio.insecure_channel(
                self.config.tts_endpoint,
                options=grpc_options
            )
            self.tts_stub = tts_grpc.TTSServiceStub(self.tts_channel)

            # 建立Downlink连接
            self.downlink_channel = grpc.aio.insecure_channel(
                self.config.downlink_endpoint,
                options=grpc_options
            )
            self.downlink_stub = downlink_grpc.DownlinkServiceStub(
                self.downlink_channel
            )

            logger.info(f"✅ gRPC连接建立成功")
            logger.info(f"   TTS服务: {self.config.tts_endpoint}")
            logger.info(f"   Downlink服务: {self.config.downlink_endpoint}")
            logger.info(f"   gRPC连接超时: {self.config.grpc_timeout}秒")

        except Exception as e:
            logger.error(f"❌ gRPC连接失败: {e}")
            raise

    async def disconnect(self):
        """关闭gRPC连接"""
        try:
            if self.tts_channel:
                await self.tts_channel.close()
            if self.downlink_channel:
                await self.downlink_channel.close()
            logger.info("🔌 gRPC连接已关闭")
        except Exception as e:
            logger.error(f"❌ 关闭连接异常: {e}")

    def _get_next_sequence_number(self, task_id: str) -> int:
        """
        获取指定taskId的下一个序列号

        Args:
            task_id: 任务ID

        Returns:
            int: 下一个序列号
        """
        if task_id not in self._task_sequence_map:
            self._task_sequence_map[task_id] = 0
        else:
            self._task_sequence_map[task_id] += 1

        return self._task_sequence_map[task_id]

    def _remove_task_sequence(self, task_id: str):
        """
        移除指定taskId的序列号映射

        Args:
            task_id: 任务ID
        """
        if task_id in self._task_sequence_map:
            del self._task_sequence_map[task_id]
            logger.info(f"🗑️ 已移除taskId的序列号映射: {task_id}")

    async def process_tts_with_task_id(
        self,
        request: TTSRequestWithTaskId,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> TTSResponse:
        """
        处理带TaskId的TTS请求，支持三个级别的消息处理

        Args:
            request: 带TaskId的TTS请求参数
            progress_callback: 进度回调函数，参数为(当前块数, 总块数, 当前字节数)

        Returns:
            TTSResponse: 处理结果
        """
        start_time = time.time()

        # 生成唯一标识
        stream_session_id = str(uuid.uuid4())
        uuid_str = f"tts_{int(time.time() * 1000)}"

        logger.info("🚀 开始TTS TaskId处理")
        logger.info(f"📋 请求信息:")
        logger.info(f"   文本: {request.text}")
        logger.info(f"   用户ID: {request.user_id}")
        logger.info(f"   设备ID: {request.device_id}")
        logger.info(f"   任务ID: {request.task_id}")
        logger.info(f"   流会话ID: {stream_session_id}")
        logger.info(f"   is_final: {request.is_final}")

        try:
            # 根据is_final的值进行不同处理
            if request.is_final == 1:
                return await self._handle_tts_start(
                    request, uuid_str, stream_session_id, start_time
                )
            elif request.is_final == 2:
                return await self._handle_tts_process(
                    request, uuid_str, stream_session_id, start_time, progress_callback
                )
            elif request.is_final == 3:
                return await self._handle_tts_end(
                    request, uuid_str, stream_session_id, start_time
                )
            else:
                error_msg = f"不支持的is_final值: {request.is_final}"
                logger.error(f"❌ {error_msg}")
                return TTSResponse(
                    success=False,
                    message=error_msg,
                    task_id=request.task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=0,
                    total_bytes=0,
                    processing_time=time.time() - start_time,
                    error_message=error_msg,
                )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS TaskId处理异常: {e}")
            return TTSResponse(
                success=False,
                message="TTS TaskId处理异常",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=0,
                total_bytes=0,
                processing_time=processing_time,
                error_message=str(e),
            )

    async def _handle_tts_start(
        self,
        request: TTSRequestWithTaskId,
        uuid_str: str,
        stream_session_id: str,
        start_time: float,
    ) -> TTSResponse:
        """
        处理TTS开始请求 (is_final=1)

        Args:
            request: TTS请求参数
            uuid_str: UUID字符串
            stream_session_id: 流会话ID
            start_time: 开始时间

        Returns:
            TTSResponse: 处理结果
        """
        logger.info(f"🎯 处理TTS开始请求: taskId={request.task_id}")

        try:
            # 创建TTS请求
            tts_request = tts_pb2.TTSRequest(
                user_id=request.user_id,
                text=request.text,  # 通常为空字符串
                voice_id=request.voice_id,
                language=request.language,
                device_type=request.device_type,
                is_final=request.is_final,
                mp3_id=request.mp3_id,
                play_mp3=request.play_mp3,
                uuid=uuid_str,
                topic=request.topic or f"tts/{request.device_type}/{request.user_id}",
            )

            service_request = tts_pb2.TTSServiceRequest(tts_request=tts_request)

            # 调用TTS服务，但不期望音频响应
            logger.info(f"📤 发送TTS开始请求到TTS服务")
            response_stream = self.tts_stub.ProcessTTS(service_request)

            # 处理响应，但不发送音频到downlink
            chunk_count = 0
            total_bytes = 0

            async for response in response_stream:
                if response.HasField("audio_response"):
                    # 记录但不发送音频
                    audio_data = response.audio_response.audio_data
                    if audio_data:
                        chunk_count += 1
                        total_bytes += len(audio_data)
                        logger.debug(
                            f"📦 收到音频块 {chunk_count}: {len(audio_data)} 字节 (不发送到downlink)"
                        )

                elif response.HasField("status_response"):
                    status = response.status_response
                    logger.info(f"📊 TTS开始状态: {status.state}")

            processing_time = time.time() - start_time

            logger.info(f"✅ TTS开始请求处理完成: taskId={request.task_id}")
            # 计算音频持续时间 (秒) = 总字节数 / (采样率 * 声道数 * (位深度/8))
            audio_time = total_bytes / (self.config.sample_rate * self.config.channels * (self.config.bit_depth / 8)) if total_bytes > 0 else 0.0

            return TTSResponse(
                success=True,
                message="TTS开始请求处理完成",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=chunk_count,
                total_bytes=total_bytes,
                processing_time=processing_time,
                audio_time=audio_time
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS开始请求处理异常: {e}")
            return TTSResponse(
                success=False,
                message="TTS开始请求处理异常",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=0,
                total_bytes=0,
                processing_time=processing_time,
                error_message=str(e),
            )

    async def _handle_tts_process(
        self,
        request: TTSRequestWithTaskId,
        uuid_str: str,
        stream_session_id: str,
        start_time: float,
        progress_callback: Optional[Callable[[int, int, int], None]],
    ) -> TTSResponse:
        """
        处理TTS处理请求 (is_final=2) - 流式生成和发送，但不发送结束帧

        Args:
            request: TTS请求参数
            uuid_str: UUID字符串
            stream_session_id: 流会话ID
            start_time: 开始时间
            progress_callback: 进度回调函数

        Returns:
            TTSResponse: 处理结果
        """
        logger.info(f"🔄 处理TTS处理请求: taskId={request.task_id}")

        try:
            # 创建TTS请求
            tts_request = tts_pb2.TTSRequest(
                user_id=request.user_id,
                text=request.text,
                voice_id=request.voice_id,
                language=request.language,
                device_type=request.device_type,
                is_final=request.is_final,
                mp3_id=request.mp3_id,
                play_mp3=request.play_mp3,
                uuid=uuid_str,
                topic=request.topic or f"tts/{request.device_type}/{request.user_id}",
            )

            service_request = tts_pb2.TTSServiceRequest(tts_request=tts_request)

            # 流式处理音频
            chunk_count = 0
            total_bytes = 0

            logger.info(f"📤 开始流式处理TTS音频")
            response_stream = self.tts_stub.ProcessTTS(service_request)

            async for response in response_stream:
                if response.HasField("audio_response"):
                    audio_data = response.audio_response.audio_data
                    if audio_data:
                        chunk_count += 1
                        total_bytes += len(audio_data)

                        # 获取当前序列号
                        sequence_number = self._get_next_sequence_number(
                            request.task_id
                        )

                        logger.debug(
                            f"📦 音频块 {chunk_count}: {len(audio_data)} 字节, 序列号: {sequence_number}"
                        )

                        # 发送音频到downlink，但不标记为结束
                        stream_request = downlink_pb2.StreamAudioMessageRequest(
                            device_id=request.device_id,
                            user_id=request.user_id,
                            audio_data=audio_data,
                            sample_rate=self.config.sample_rate,
                            channels=self.config.channels,
                            bit_depth=self.config.bit_depth,
                            task_id=request.task_id,
                            priority=self.config.priority,
                            sequence_number=sequence_number,
                            is_end=False,  # 不发送结束帧
                            stream_session_id=stream_session_id,
                        )

                        # 发送到downlink
                        response = await self.downlink_stub.StreamAudioMessage(
                            [stream_request]
                        )

                        if not response.success:
                            logger.error(f"❌ 发送音频块失败: {response.error_message}")

                        # 调用进度回调
                        if progress_callback:
                            progress_callback(chunk_count, 0, total_bytes)

                elif response.HasField("status_response"):
                    status = response.status_response
                    logger.info(f"📊 TTS处理状态: {status.state}")

                    if status.state in ["error", "failed", "cancelled"]:
                        logger.error(f"❌ TTS处理失败，状态: {status.state}")
                        break

            processing_time = time.time() - start_time

            logger.info(
                f"✅ TTS处理请求完成: taskId={request.task_id}, 音频块数={chunk_count}"
            )
            # 计算音频持续时间 (秒) = 总字节数 / (采样率 * 声道数 * (位深度/8))
            audio_time = total_bytes / (self.config.sample_rate * self.config.channels * (self.config.bit_depth / 8)) if total_bytes > 0 else 0.0

            return TTSResponse(
                success=True,
                message="TTS处理请求完成",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=chunk_count,
                total_bytes=total_bytes,
                processing_time=processing_time,
                audio_time=audio_time
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS处理请求异常: {e}")
            return TTSResponse(
                success=False,
                message="TTS处理请求异常",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=chunk_count if "chunk_count" in locals() else 0,
                total_bytes=total_bytes if "total_bytes" in locals() else 0,
                processing_time=processing_time,
                error_message=str(e),
            )

    async def _handle_tts_end(
        self,
        request: TTSRequestWithTaskId,
        uuid_str: str,
        stream_session_id: str,
        start_time: float,
    ) -> TTSResponse:
        """
        处理TTS结束请求 (is_final=3) - 发送给TTS，并发送结束帧到downlink

        Args:
            request: TTS请求参数
            uuid_str: UUID字符串
            stream_session_id: 流会话ID
            start_time: 开始时间

        Returns:
            TTSResponse: 处理结果
        """
        logger.info(f"🏁 处理TTS结束请求: taskId={request.task_id}")

        try:
            # 1. 发送TTS结束请求
            tts_request = tts_pb2.TTSRequest(
                user_id=request.user_id,
                text=request.text,  # 通常为空字符串
                voice_id=request.voice_id,
                language=request.language,
                device_type=request.device_type,
                is_final=request.is_final,
                mp3_id=request.mp3_id,
                play_mp3=request.play_mp3,
                uuid=uuid_str,
                topic=request.topic or f"tts/{request.device_type}/{request.user_id}",
            )

            service_request = tts_pb2.TTSServiceRequest(tts_request=tts_request)

            # 调用TTS服务
            logger.info(f"📤 发送TTS结束请求到TTS服务")
            response_stream = self.tts_stub.ProcessTTS(service_request)

            # 处理TTS响应
            chunk_count = 0
            total_bytes = 0

            async for response in response_stream:
                if response.HasField("audio_response"):
                    audio_data = response.audio_response.audio_data
                    if audio_data:
                        chunk_count += 1
                        total_bytes += len(audio_data)
                        logger.debug(
                            f"📦 收到音频块 {chunk_count}: {len(audio_data)} 字节"
                        )

                elif response.HasField("status_response"):
                    status = response.status_response
                    logger.info(f"📊 TTS结束状态: {status.state}")

            # 2. 发送结束帧到downlink
            logger.info(f"📤 发送结束帧到downlink")
            end_sequence_number = self._get_next_sequence_number(request.task_id)

            end_request = downlink_pb2.StreamAudioMessageRequest(
                device_id=request.device_id,
                user_id=request.user_id,
                audio_data=b"",  # 空音频数据
                sample_rate=self.config.sample_rate,
                channels=self.config.channels,
                bit_depth=self.config.bit_depth,
                task_id=request.task_id,
                priority=self.config.priority,
                sequence_number=end_sequence_number,
                is_end=True,  # 标记为结束
                stream_session_id=stream_session_id,
            )

            # 发送结束帧
            response = await self.downlink_stub.StreamAudioMessage([end_request])

            if response.success:
                logger.info(
                    f"✅ 结束帧发送成功: taskId={request.task_id}, 序列号={end_sequence_number}"
                )
            else:
                logger.error(f"❌ 结束帧发送失败: {response.error_message}")

            # 3. 移除taskId的序列号映射
            self._remove_task_sequence(request.task_id)

            processing_time = time.time() - start_time

            logger.info(f"✅ TTS结束请求处理完成: taskId={request.task_id}")
            return TTSResponse(
                success=True,
                message="TTS结束请求处理完成",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=chunk_count,
                total_bytes=total_bytes,
                processing_time=processing_time,
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS结束请求处理异常: {e}")
            return TTSResponse(
                success=False,
                message="TTS结束请求处理异常",
                task_id=request.task_id,
                stream_session_id=stream_session_id,
                chunk_count=chunk_count if "chunk_count" in locals() else 0,
                total_bytes=total_bytes if "total_bytes" in locals() else 0,
                processing_time=processing_time,
                error_message=str(e),
            )

    def get_task_sequence_info(self) -> Dict[str, int]:
        """
        获取当前taskId和sequenceNumber的映射信息

        Returns:
            Dict[str, int]: taskId到sequenceNumber的映射
        """
        return self._task_sequence_map.copy()

    async def process_text_to_speech(
        self,
        request: TTSRequest,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> TTSResponse:
        """
        处理文本转语音的流式传输

        Args:
            request: TTS请求参数
            progress_callback: 进度回调函数，参数为(当前块数, 总块数, 当前字节数)

        Returns:
            TTSResponse: 处理结果
        """
        start_time = time.time()

        # 生成唯一标识
        task_id = str(uuid.uuid4())
        stream_session_id = str(uuid.uuid4())
        uuid_str = f"tts_{int(time.time() * 1000)}"

        logger.info("🚀 开始TTS流式处理")
        logger.info(f"📋 请求信息:")
        logger.info(f"   文本: {request.text}")
        logger.info(f"   用户ID: {request.user_id}")
        logger.info(f"   设备ID: {request.device_id}")
        logger.info(f"   任务ID: {task_id}")
        logger.info(f"   流会话ID: {stream_session_id}")

        try:
            # 创建TTS请求
            tts_request = tts_pb2.TTSRequest(
                user_id=request.user_id,
                text=request.text,
                voice_id=request.voice_id,
                language=request.language,
                device_type=request.device_type,
                is_final=request.is_final,
                mp3_id=request.mp3_id,
                play_mp3=request.play_mp3,
                uuid=uuid_str,
                topic=request.topic or f"tts/{request.device_type}/{request.user_id}",
            )

            service_request = tts_pb2.TTSServiceRequest(tts_request=tts_request)

            # 创建流式生成器
            stream_generator = self._create_stream_generator(
                service_request, request, task_id, stream_session_id, progress_callback
            )

            # 调用Downlink流式接口
            response = await self.downlink_stub.StreamAudioMessage(stream_generator)

            processing_time = time.time() - start_time

            if response.success:
                logger.info(f"✅ TTS流式处理成功: {response.message}")
                # 计算音频持续时间 (秒) = 总字节数 / (采样率 * 声道数 * (位深度/8))
                audio_time = self._total_bytes / (self.config.sample_rate * self.config.channels * (self.config.bit_depth / 8)) if self._total_bytes > 0 else 0.0

                return TTSResponse(
                    success=True,
                    message=response.message,
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=self._chunk_count,
                    total_bytes=self._total_bytes,
                    processing_time=processing_time,
                    audio_time=audio_time
                )
            else:
                logger.error(f"❌ TTS流式处理失败: {response.error_message}")
                return TTSResponse(
                    success=False,
                    message="TTS流式处理失败",
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=self._chunk_count,
                    total_bytes=self._total_bytes,
                    processing_time=processing_time,
                    error_message=response.error_message,
                )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS处理异常: {e}")
            # 计算音频持续时间 (秒) = 总字节数 / (采样率 * 声道数 * (位深度/8))
            audio_time = getattr(self, "_total_bytes", 0) / (self.config.sample_rate * self.config.channels * (self.config.bit_depth / 8)) if getattr(self, "_total_bytes", 0) > 0 else 0.0

            return TTSResponse(
                success=False,
                message="TTS处理异常",
                task_id=task_id,
                stream_session_id=stream_session_id,
                chunk_count=getattr(self, "_chunk_count", 0),
                total_bytes=getattr(self, "_total_bytes", 0),
                processing_time=processing_time,
                audio_time=audio_time,
                error_message=str(e),
            )

    def _create_stream_generator(
        self,
        service_request: tts_pb2.TTSServiceRequest,
        request: TTSRequest,
        task_id: str,
        stream_session_id: str,
        progress_callback: Optional[Callable[[int, int, int], None]],
    ):
        """创建流式生成器"""
        sequence_number = 0
        self._chunk_count = 0
        self._total_bytes = 0
        end_frame_sent = False
        last_audio_time = time.time()
        stream_started = False

        async def generator():
            nonlocal sequence_number, end_frame_sent, last_audio_time, stream_started

            try:
                async for response in self.tts_stub.ProcessTTS(service_request):
                    stream_started = True

                    if response.HasField("audio_response"):
                        audio_data = response.audio_response.audio_data
                        if audio_data:
                            self._chunk_count += 1
                            self._total_bytes += len(audio_data)
                            last_audio_time = time.time()  # 更新最后音频时间

                            logger.debug(
                                f"📦 音频块 {sequence_number}: {len(audio_data)} 字节"
                            )

                            # 创建Downlink流式请求
                            stream_request = downlink_pb2.StreamAudioMessageRequest(
                                device_id=request.device_id,
                                user_id=request.user_id,
                                audio_data=audio_data,
                                sample_rate=self.config.sample_rate,
                                channels=self.config.channels,
                                bit_depth=self.config.bit_depth,
                                task_id=task_id,
                                priority=self.config.priority,
                                sequence_number=sequence_number,
                                is_end=False,
                                stream_session_id=stream_session_id,
                            )

                            yield stream_request
                            sequence_number += 1

                            # 调用进度回调
                            if progress_callback:
                                progress_callback(
                                    self._chunk_count, 0, self._total_bytes
                                )

                    elif response.HasField("status_response"):
                        status = response.status_response
                        logger.info(f"📊 TTS状态: {status.state}")
                        logger.info(
                            f"📋 TTS状态详情: state={status.state}, 完整响应={response}"
                        )

                        # 检查结束状态
                        if status.state in ["completed", "finished", "done", "end"]:
                            logger.info(f"🎯 TTS完成，状态: {status.state}，发送结束帧")
                            logger.info(
                                f"📊 当前序列号: {sequence_number}, 已处理音频块数: {self._chunk_count}"
                            )

                            # 🔥 修复：结束帧的序列号应该是最后一个音频帧的序列号+1
                            end_sequence_number = sequence_number
                            end_request = downlink_pb2.StreamAudioMessageRequest(
                                device_id=request.device_id,
                                user_id=request.user_id,
                                audio_data=b"",
                                sample_rate=self.config.sample_rate,
                                channels=self.config.channels,
                                bit_depth=self.config.bit_depth,
                                task_id=task_id,
                                priority=self.config.priority,
                                sequence_number=end_sequence_number,
                                is_end=True,
                                stream_session_id=stream_session_id,
                            )
                            yield end_request
                            end_frame_sent = True
                            # 🔥 修复：结束帧也应该计入总帧数
                            self._chunk_count += 1
                            logger.info("✅ 结束帧已发送，TTS流处理完成")
                            break

                        elif status.state in ["error", "failed", "cancelled"]:
                            logger.error(f"❌ TTS处理失败，状态: {status.state}")
                            # 即使失败也要发送结束帧
                            end_sequence_number = sequence_number
                            end_request = downlink_pb2.StreamAudioMessageRequest(
                                device_id=request.device_id,
                                user_id=request.user_id,
                                audio_data=b"",
                                sample_rate=self.config.sample_rate,
                                channels=self.config.channels,
                                bit_depth=self.config.bit_depth,
                                task_id=task_id,
                                priority=self.config.priority,
                                sequence_number=end_sequence_number,
                                is_end=True,
                                stream_session_id=stream_session_id,
                            )
                            yield end_request
                            end_frame_sent = True
                            # 🔥 修复：结束帧也应该计入总帧数
                            self._chunk_count += 1
                            logger.info("✅ 结束帧已发送，TTS流处理失败")
                            break

            except Exception as e:
                logger.error(f"❌ TTS流处理异常: {e}")
                # 即使发生异常，也要发送结束帧
                logger.info("🎯 异常情况下发送结束帧")
                end_sequence_number = sequence_number
                end_request = downlink_pb2.StreamAudioMessageRequest(
                    device_id=request.device_id,
                    user_id=request.user_id,
                    audio_data=b"",
                    sample_rate=self.config.sample_rate,
                    channels=self.config.channels,
                    bit_depth=self.config.bit_depth,
                    task_id=task_id,
                    priority=self.config.priority,
                    sequence_number=end_sequence_number,
                    is_end=True,
                    stream_session_id=stream_session_id,
                )
                yield end_request
                end_frame_sent = True
                # 🔥 修复：结束帧也应该计入总帧数
                self._chunk_count += 1
                logger.info("✅ 异常情况下结束帧已发送")
                raise

            finally:
                # 确保在流结束时发送结束帧（如果还没有发送的话）
                if stream_started and self._chunk_count > 0 and not end_frame_sent:
                    logger.warning("⚠️ 检测到音频流结束但未发送结束帧，强制发送")
                    logger.info(
                        f"📊 强制发送详情: 序列号={sequence_number}, 音频块数={self._chunk_count}, 最后音频时间={time.time() - last_audio_time:.2f}秒前"
                    )

                    # 等待一小段时间，确保所有音频数据都已处理
                    await asyncio.sleep(0.1)

                    end_sequence_number = sequence_number
                    end_request = downlink_pb2.StreamAudioMessageRequest(
                        device_id=request.device_id,
                        user_id=request.user_id,
                        audio_data=b"",
                        sample_rate=self.config.sample_rate,
                        channels=self.config.channels,
                        bit_depth=self.config.bit_depth,
                        task_id=task_id,
                        priority=self.config.priority,
                        sequence_number=end_sequence_number,
                        is_end=True,
                        stream_session_id=stream_session_id,
                    )
                    yield end_request
                    # 🔥 修复：结束帧也应该计入总帧数
                    self._chunk_count += 1
                    logger.info("✅ 强制发送结束帧完成")
                elif stream_started and self._chunk_count > 0:
                    logger.info("🔍 检查流是否正常结束...")
                    # 这里可以添加额外的检查逻辑，确保结束帧被正确发送
                elif not stream_started:
                    logger.warning("⚠️ TTS流未开始，可能连接有问题")
                else:
                    logger.info("ℹ️ 流正常结束，无需强制发送结束帧")

        return generator()

    async def process_text_to_speech_non_streaming(
        self,
        request: TTSRequest,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> TTSResponse:
        """
        处理文本转语音的非流式传输（收集所有音频后一次性发送）

        Args:
            request: TTS请求参数
            progress_callback: 进度回调函数，参数为(当前块数, 总块数, 当前字节数)

        Returns:
            TTSResponse: 处理结果
        """
        start_time = time.time()

        # 🔥 检查实例级别的请求发送标志
        if self._request_sent:
            logger.warning("⚠️ 检测到实例级别的重复请求，跳过本次处理")
            return TTSResponse(
                success=False,
                message="检测到实例级别的重复请求",
                task_id="",
                stream_session_id="",
                chunk_count=0,
                total_bytes=0,
                processing_time=0,
                error_message="检测到实例级别的重复请求",
            )

        # 生成唯一标识
        task_id = str(uuid.uuid4())
        stream_session_id = str(uuid.uuid4())
        uuid_str = f"tts_{int(time.time() * 1000)}"

        logger.info("🚀 开始TTS非流式处理")
        logger.info(f"📋 请求信息:")
        logger.info(f"   文本: {request.text}")
        logger.info(f"   用户ID: {request.user_id}")
        logger.info(f"   设备ID: {request.device_id}")
        logger.info(f"   任务ID: {task_id}")
        logger.info(f"   流会话ID: {stream_session_id}")

        try:
            # 创建TTS请求
            tts_request = tts_pb2.TTSRequest(
                user_id=request.user_id,
                text=request.text,
                voice_id=request.voice_id,
                language=request.language,
                device_type=request.device_type,
                is_final=request.is_final,
                mp3_id=request.mp3_id,
                play_mp3=request.play_mp3,
                uuid=uuid_str,
                topic=request.topic or f"tts/{request.device_type}/{request.user_id}",
            )

            service_request = tts_pb2.TTSServiceRequest(tts_request=tts_request)

            # 收集所有音频数据
            audio_chunks = []
            self._chunk_count = 0
            self._total_bytes = 0
            end_received = False
            request_sent = False  # 🔥 新增：防止重复发送请求的标志
            response_count = 0  # 🔥 新增：调试用，统计响应数量

            logger.info("📦 开始收集音频数据...")

            async for response in self.tts_stub.ProcessTTS(service_request):
                response_count += 1
                logger.info(f"🔍 收到第{response_count}个TTS响应: {type(response)}")

                if response.HasField("audio_response"):
                    # 🔥 修复：如果已经收到完成状态，忽略后续的音频数据
                    if end_received:
                        logger.warning(
                            f"⚠️ 已收到完成状态，忽略后续音频数据 #{response_count}"
                        )
                        continue

                    audio_data = response.audio_response.audio_data
                    if audio_data:
                        audio_chunks.append(audio_data)
                        self._chunk_count += 1
                        self._total_bytes += len(audio_data)

                        logger.info(
                            f"📦 收集音频块 {self._chunk_count}: {len(audio_data)} 字节"
                        )

                        # 调用进度回调
                        if progress_callback:
                            progress_callback(self._chunk_count, 0, self._total_bytes)

                elif response.HasField("status_response"):
                    status = response.status_response
                    logger.info(f"📊 TTS状态响应 #{response_count}: {status.state}")

                    # 🔥 修复：对于状态响应，只记录日志，不进行任何处理
                    # 只有音频响应才需要发送到downlink服务
                    if status.state in ["completed", "finished", "done", "end"]:
                        logger.info(
                            f"🎯 TTS完成，状态: {status.state}，响应计数: {response_count}"
                        )
                        end_received = True
                        # 继续处理，等待流自然结束
                        continue

                    elif status.state in ["error", "failed", "cancelled"]:
                        logger.error(
                            f"❌ TTS处理失败，状态: {status.state}，响应计数: {response_count}"
                        )
                        # 对于错误状态，也继续处理，不立即返回
                        continue
                    else:
                        # 其他状态，只记录日志
                        logger.info(f"📊 其他TTS状态: {status.state}")
                        continue
                else:
                    logger.warning(f"⚠️ 未知响应类型 #{response_count}: {response}")
                    continue

            # 合并所有音频数据
            logger.info(
                f"🔗 合并 {len(audio_chunks)} 个音频块，总大小: {self._total_bytes} 字节"
            )
            combined_audio = b"".join(audio_chunks)

            # 🔥 防止重复发送请求
            if request_sent:
                logger.warning("⚠️ 检测到重复发送请求，跳过本次发送")
                return TTSResponse(
                    success=False,
                    message="检测到重复发送请求",
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=self._chunk_count,
                    total_bytes=self._total_bytes,
                    processing_time=time.time() - start_time,
                    error_message="检测到重复发送请求",
                )

            # 🔥 只有收集到音频数据才发送请求
            if not audio_chunks:
                logger.warning("⚠️ 未收集到任何音频数据，不发送请求")
                return TTSResponse(
                    success=False,
                    message="未收集到音频数据",
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=0,
                    total_bytes=0,
                    processing_time=time.time() - start_time,
                    error_message="未收集到音频数据",
                )

            # 使用非流式接口发送音频
            logger.info(
                f"📤 使用非流式接口发送音频数据... (响应计数: {response_count}, 音频块数: {len(audio_chunks)})"
            )
            request_sent = True  # 🔥 标记请求已发送
            self._request_sent = True  # 🔥 标记实例级别的请求已发送

            audio_request = downlink_pb2.AudioMessageRequest(
                device_id=request.device_id,
                user_id=request.user_id,
                audio_data=combined_audio,
                sample_rate=self.config.sample_rate,
                channels=self.config.channels,
                bit_depth=self.config.bit_depth,
                task_id=task_id,
                priority=self.config.priority,
                is_end=True,  # 非流式接口一次性发送所有数据，标记为结束
            )

            response = await self.downlink_stub.SendAudioMessage(audio_request)

            processing_time = time.time() - start_time

            if response.success:
                logger.info(f"✅ TTS非流式处理成功: {response.message}")
                return TTSResponse(
                    success=True,
                    message=response.message,
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=self._chunk_count,
                    total_bytes=self._total_bytes,
                    processing_time=processing_time,
                )
            else:
                logger.error(f"❌ TTS非流式处理失败: {response.error_message}")
                return TTSResponse(
                    success=False,
                    message="TTS非流式处理失败",
                    task_id=task_id,
                    stream_session_id=stream_session_id,
                    chunk_count=self._chunk_count,
                    total_bytes=self._total_bytes,
                    processing_time=processing_time,
                    error_message=response.error_message,
                )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ TTS非流式处理异常: {e}")
            # 计算音频持续时间 (秒) = 总字节数 / (采样率 * 声道数 * (位深度/8))
            audio_time = getattr(self, "_total_bytes", 0) / (self.config.sample_rate * self.config.channels * (self.config.bit_depth / 8)) if getattr(self, "_total_bytes", 0) > 0 else 0.0

            return TTSResponse(
                success=False,
                message="TTS非流式处理异常",
                task_id=task_id,
                stream_session_id=stream_session_id,
                chunk_count=getattr(self, "_chunk_count", 0),
                total_bytes=getattr(self, "_total_bytes", 0),
                processing_time=processing_time,
                audio_time=audio_time,
                error_message=str(e),
            )


# 便捷函数
async def process_text_to_speech_simple(
    text: str,
    user_id: str,
    device_id: str,
    voice_id: str = "1",
    language: str = "zh",
    device_type: str = "doll",
    topic: Optional[str] = None,
    is_final: int = 2,
    mp3_id: str = "0",
    play_mp3: str = "0",
    config: Optional[TTSConfig] = None,
) -> TTSResponse:
    """
    便捷的文本转语音处理函数

    Args:
        text: 要转换的文本
        user_id: 用户ID
        device_id: 设备ID
        voice_id: 声音ID
        language: 语言
        device_type: 设备类型
        topic: 主题（可选）
        is_final: 是否最终
        mp3_id: MP3 ID
        play_mp3: 是否播放MP3
        config: TTS配置（可选）

    Returns:
        TTSResponse: 处理结果
    """
    if config is None:
        config = TTSConfig()

    request = TTSRequest(
        text=text,
        user_id=user_id,
        device_id=device_id,
        voice_id=voice_id,
        language=language,
        device_type=device_type,
        topic=topic,
        is_final=is_final,
        mp3_id=mp3_id,
        play_mp3=play_mp3,
    )

    async with TTSDownlinkService(config) as service:
        return await service.process_text_to_speech(request)


async def process_text_to_speech_non_streaming_simple(
    text: str,
    user_id: str,
    device_id: str,
    voice_id: str = "1",
    language: str = "zh",
    device_type: str = "doll",
    topic: Optional[str] = None,
    is_final: int = 2,
    mp3_id: str = "0",
    play_mp3: str = "0",
    config: Optional[TTSConfig] = None,
) -> TTSResponse:
    """
    便捷的文本转语音非流式处理函数

    Args:
        text: 要转换的文本
        user_id: 用户ID
        device_id: 设备ID
        voice_id: 声音ID
        language: 语言
        device_type: 设备类型
        topic: 主题（可选）
        is_final: 是否最终
        mp3_id: MP3 ID
        play_mp3: 是否播放MP3
        config: TTS配置（可选）

    Returns:
        TTSResponse: 处理结果
    """
    if config is None:
        config = TTSConfig()

    request = TTSRequest(
        text=text,
        user_id=user_id,
        device_id=device_id,
        voice_id=voice_id,
        language=language,
        device_type=device_type,
        topic=topic,
        is_final=is_final,
        mp3_id=mp3_id,
        play_mp3=play_mp3,
    )

    async with TTSDownlinkService(config) as service:
        return await service.process_text_to_speech_non_streaming(request)


async def process_tts_with_task_id_simple(
    text: str,
    user_id: str,
    device_id: str,
    task_id: str,
    voice_id: str = "1",
    language: str = "zh",
    device_type: str = "doll",
    topic: Optional[str] = None,
    is_final: int = 2,
    mp3_id: str = "0",
    play_mp3: str = "0",
    config: Optional[TTSConfig] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> TTSResponse:
    """
    便捷的带TaskId的TTS处理函数

    Args:
        text: 要转换的文本
        user_id: 用户ID
        device_id: 设备ID
        task_id: 任务ID
        voice_id: 声音ID
        language: 语言
        device_type: 设备类型
        topic: 主题（可选）
        is_final: 是否最终 (1=开始, 2=中间, 3=结束)
        mp3_id: MP3 ID
        play_mp3: 是否播放MP3
        config: TTS配置（可选）
        progress_callback: 进度回调函数（可选）

    Returns:
        TTSResponse: 处理结果
    """
    if config is None:
        config = TTSConfig()

    request = TTSRequestWithTaskId(
        text=text,
        user_id=user_id,
        device_id=device_id,
        task_id=task_id,
        voice_id=voice_id,
        language=language,
        device_type=device_type,
        topic=topic,
        is_final=is_final,
        mp3_id=mp3_id,
        play_mp3=play_mp3,
    )

    async with TTSDownlinkService(config) as service:
        return await service.process_tts_with_task_id(request, progress_callback)


# 使用示例
async def example_usage():
    """使用示例"""
    # 创建配置
    config = TTSConfig(
        tts_endpoint="192.168.2.130:50051", downlink_endpoint="192.168.2.88:50055"
    )

    # 创建请求
    request = TTSRequest(
        text="你好，这是一个TTS流式服务测试。",
        user_id="179437604591560000",
        device_id="179437604591560000",
        voice_id="1",
        language="zh",
        device_type="doll",
        is_final=2,
        mp3_id="0",
        play_mp3="0",
    )

    # 定义进度回调
    def progress_callback(chunk_count, total_chunks, total_bytes):
        print(f"进度: 第{chunk_count}块, 总字节数: {total_bytes}")

    # 使用服务
    async with TTSDownlinkService(config) as service:
        result = await service.process_text_to_speech(request, progress_callback)

        if result.success:
            print(f"✅ 处理成功!")
            print(f"   任务ID: {result.task_id}")
            print(f"   处理时间: {result.processing_time:.2f}秒")
            print(f"   音频块数: {result.chunk_count}")
            print(f"   总字节数: {result.total_bytes}")
        else:
            print(f"❌ 处理失败: {result.error_message}")


async def example_usage_with_task_id():
    """带TaskId的使用示例"""
    # 创建配置
    config = TTSConfig(
        tts_endpoint="192.168.2.130:50051", downlink_endpoint="192.168.2.88:50055"
    )

    # 定义进度回调
    def progress_callback(chunk_count, total_chunks, total_bytes):
        print(f"进度: 第{chunk_count}块, 总字节数: {total_bytes}")

    # 使用带TaskId的服务
    async with TTSDownlinkService(config) as service:
        task_id = "test_task_001"

        # 1. 发送开始请求 (is_final=1)
        print("🎯 步骤1: 发送TTS开始请求")
        start_result = await service.process_tts_with_task_id(
            TTSRequestWithTaskId(
                text="",  # 空文本
                user_id="179437604591560000",
                device_id="179437604591560000",
                task_id=task_id,
                is_final=1,
            )
        )
        print(f"开始结果: {start_result.success}")

        # 2. 发送处理请求 (is_final=2)
        print("🔄 步骤2: 发送TTS处理请求")
        process_result = await service.process_tts_with_task_id(
            TTSRequestWithTaskId(
                text="你好，这是一个带TaskId的TTS测试。",
                user_id="179437604591560000",
                device_id="179437604591560000",
                task_id=task_id,
                is_final=2,
            ),
            progress_callback,
        )
        print(
            f"处理结果: {process_result.success}, 音频块数: {process_result.chunk_count}"
        )

        # 3. 发送结束请求 (is_final=3)
        print("🏁 步骤3: 发送TTS结束请求")
        end_result = await service.process_tts_with_task_id(
            TTSRequestWithTaskId(
                text="",  # 空文本
                user_id="179437604591560000",
                device_id="179437604591560000",
                task_id=task_id,
                is_final=3,
            )
        )
        print(f"结束结果: {end_result.success}")

        # 4. 查看序列号映射信息
        sequence_info = service.get_task_sequence_info()
        print(f"序列号映射信息: {sequence_info}")


if __name__ == "__main__":
    # 运行示例
    asyncio.run(example_usage())
    # 运行带TaskId的示例
    # asyncio.run(example_usage_with_task_id())
