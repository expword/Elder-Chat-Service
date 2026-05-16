#!/usr/bin/env python3
import asyncio
import logging
from your_module_name import TTSDownlinkManager, TTSFlowMode

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_tts_stepped():
    # 配置参数
    tts_server = '192.168.2.109:50051'
    downlink_server = '192.168.2.109:50070'
    text = "这是一个测试，使用分步模式。"
    user_id = "test_user_001"
    voice_id = "1"
    language = "zh"
    
    # 创建管理器实例
    manager = TTSDownlinkManager(tts_server, downlink_server)
    
    # 建立连接
    connected = await manager.setup_connections()
    if not connected:
        logger.error("连接失败，退出测试")
        return
    
    try:
        # 调用分步模式
        await manager.process_tts_request(
            text=text,
            user_id=user_id,
            mode=TTSFlowMode.STEPPED,
            voice_id=voice_id,
            language=language
        )
        # 打印统计信息
        stats = manager.get_stats()
        logger.info("测试完成，统计信息：")
        logger.info(f"TTS调用次数: {stats['tts_calls']}")
        logger.info(f"发送音频块数: {stats['audio_chunks_sent']}")
        logger.info(f"PCM总大小: {stats['total_pcm_bytes']} 字节")
    finally:
        await manager.close_connections()

if __name__ == "__main__":
    asyncio.run(test_tts_stepped())
