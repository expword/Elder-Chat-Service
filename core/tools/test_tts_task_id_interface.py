#!/usr/bin/env python3
"""
测试带TaskId的TTS接口功能
支持分步确认：start -> process(多个文本) -> end
"""

import asyncio
import logging
import time
from .tts_downlink_manager import (
    TTSDownlinkService,
    TTSConfig,
    TTSRequestWithTaskId,
    process_tts_with_task_id_simple,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def test_tts_task_id_interface():
    """测试带TaskId的TTS接口 - 分步确认"""

    # 创建配置 - 参照test_tts_service.py
    config = TTSConfig(
        tts_endpoint="192.168.2.130:50051", downlink_endpoint="192.168.2.88:50055"
    )

    # 定义进度回调
    def progress_callback(chunk_count, total_chunks, total_bytes):
        logger.info(f"📊 进度: 第{chunk_count}块, 总字节数: {total_bytes}")

    # 使用带TaskId的服务
    async with TTSDownlinkService(config) as service:
        task_id = f"test_task_{int(time.time())}"
        user_id = "537971606083520000"
        device_id = "537971606083520000"

        logger.info(f"🚀 开始测试带TaskId的TTS接口: taskId={task_id}")
        logger.info(f"📋 用户ID: {user_id}, 设备ID: {device_id}")

        # 1. 发送开始请求 (is_final=1)
        logger.info("\n" + "=" * 50)
        logger.info("🎯 步骤1: 准备发送TTS开始请求")
        logger.info("=" * 50)
        input("按回车键发送TTS开始请求...")

        start_result = await service.process_tts_with_task_id(
            TTSRequestWithTaskId(
                text="",  # 空文本
                user_id=user_id,
                device_id=device_id,
                task_id=task_id,
                voice_id="1",  # 指定音色ID为1
                is_final=1,
            )
        )

        if start_result.success:
            logger.info(f"✅ TTS开始请求成功: {start_result.message}")
        else:
            logger.error(f"❌ TTS开始请求失败: {start_result.error_message}")
            return

        # 查看序列号映射
        sequence_info = service.get_task_sequence_info()
        logger.info(f"📋 序列号映射信息: {sequence_info}")

        # 2. 发送处理请求 (is_final=2) - 连续处理多个文本
        logger.info("\n" + "=" * 50)
        logger.info("🔄 步骤2: 准备发送TTS处理请求")
        logger.info("=" * 50)

        # 准备多个测试文本
        test_texts = [
            "你好，这是第一个测试文本。我们正在验证带TaskId的TTS接口功能。",
            "这是第二个测试文本，用来测试连续处理多个文本的能力。",
            "第三个测试文本，这是一个更长的句子，包含了更多的内容，用来测试长文本的处理能力。",
            "第四个测试文本，验证系统在处理多个文本时的稳定性。",
            "最后一个测试文本，即将完成所有的处理步骤。",
        ]

        logger.info(f"📝 准备处理 {len(test_texts)} 个文本:")
        for i, text in enumerate(test_texts, 1):
            logger.info(f"   {i}. {text[:30]}...")

        input("按回车键开始处理多个文本...")

        total_chunks = 0
        total_bytes = 0

        for i, text in enumerate(test_texts, 1):
            logger.info(f"\n📝 处理第{i}个文本: {text[:30]}...")

            process_result = await service.process_tts_with_task_id(
                TTSRequestWithTaskId(
                    text=text,
                    user_id=user_id,
                    device_id=device_id,
                    task_id=task_id,
                    voice_id="1",  # 指定音色ID为1
                    is_final=2,
                ),
                progress_callback,
            )

            if process_result.success:
                logger.info(f"✅ 第{i}个文本处理成功: {process_result.message}")
                logger.info(
                    f"📊 第{i}个文本统计: 音频块数={process_result.chunk_count}, 总字节数={process_result.total_bytes}"
                )
                total_chunks += process_result.chunk_count
                total_bytes += process_result.total_bytes
            else:
                logger.error(f"❌ 第{i}个文本处理失败: {process_result.error_message}")
                return

            # 查看序列号映射
            sequence_info = service.get_task_sequence_info()
            logger.info(f"📋 当前序列号映射信息: {sequence_info}")

            # 如果不是最后一个文本，询问是否继续
            if i < len(test_texts):
                logger.info(f"\n⏸️ 第{i}个文本处理完成，准备处理第{i+1}个文本...")
                input("按回车键继续处理下一个文本...")

        logger.info(f"\n📊 所有文本处理完成!")
        logger.info(f"   总音频块数: {total_chunks}")
        logger.info(f"   总字节数: {total_bytes}")

        # 3. 发送结束请求 (is_final=3)
        logger.info("\n" + "=" * 50)
        logger.info("🏁 步骤3: 准备发送TTS结束请求")
        logger.info("=" * 50)
        input("按回车键发送TTS结束请求...")

        end_result = await service.process_tts_with_task_id(
            TTSRequestWithTaskId(
                text="",  # 空文本
                user_id=user_id,
                device_id=device_id,
                task_id=task_id,
                voice_id="1",  # 指定音色ID为1
                is_final=3,
            )
        )

        if end_result.success:
            logger.info(f"✅ TTS结束请求成功: {end_result.message}")
        else:
            logger.error(f"❌ TTS结束请求失败: {end_result.error_message}")

        # 查看序列号映射（应该已被移除）
        sequence_info = service.get_task_sequence_info()
        logger.info(f"📋 最终序列号映射信息: {sequence_info}")

        logger.info("\n🎉 带TaskId的TTS接口测试完成!")


async def main():
    """主函数"""
    logger.info("🚀 开始测试带TaskId的TTS接口")
    logger.info("=" * 60)

    try:
        # 测试1: 基本功能测试
        logger.info("\n" + "=" * 50)
        logger.info("测试1: 基本功能测试")
        logger.info("=" * 50)
        input("按回车键开始测试1...")
        await test_tts_task_id_interface()

        logger.info("\n" + "=" * 60)
        logger.info("🎉 测试完成!")

    except Exception as e:
        logger.error(f"❌ 测试过程中发生异常: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
