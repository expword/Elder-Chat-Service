#!/usr/bin/env python3
"""
TTS流式服务测试脚本
演示如何使用TTSDownlinkService进行文本转语音的流式处理
"""

import asyncio
import logging
from tts_downlink_service import TTSDownlinkService, TTSConfig, TTSRequest, process_text_to_speech_simple

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_basic_usage():
    """测试基本用法"""
    print("=" * 50)
    print("🧪 测试1: 基本用法")
    print("=" * 50)
    
    # 使用便捷函数
    result = await process_text_to_speech_simple(
        text="你好，这是一个TTS流式服务的基本测试。",
        user_id="179437604591560000",
        device_id="179437604591560000",
        voice_id="1",
        language="zh",
        device_type="doll",
        is_final=2,
        mp3_id="0",
        play_mp3="0"
    )
    
    if result.success:
        print(f"✅ 基本测试成功!")
        print(f"   任务ID: {result.task_id}")
        print(f"   处理时间: {result.processing_time:.2f}秒")
        print(f"   音频块数: {result.chunk_count}")
        print(f"   总字节数: {result.total_bytes}")
    else:
        print(f"❌ 基本测试失败: {result.error_message}")
    
    print("\n" + "-" * 50)
    input("测试1完成，按回车键继续...")

async def test_with_custom_config():
    """测试自定义配置"""
    print("\n" + "=" * 50)
    print("🧪 测试2: 自定义配置")
    print("=" * 50)
    
    # 创建自定义配置
    config = TTSConfig(
        tts_endpoint='192.168.2.130:50051',
        downlink_endpoint='192.168.2.88:50055',
        voice_id="2",  # 使用不同的声音
        language="zh",
        device_type="doll",
        sample_rate=16000,
        channels=1,
        bit_depth=16
    )
    
    # 创建请求
    request = TTSRequest(
        text="这是使用自定义配置的TTS测试，使用了不同的声音设置。",
        user_id="179437604591560000",
        device_id="179437604591560000",
        voice_id="2",  # 可以在这里覆盖配置
        language="zh",
        device_type="doll",
        topic="tts/doll/custom_test",
        is_final=2,
        mp3_id="0",
        play_mp3="0"
    )
    
    # 定义进度回调
    def progress_callback(chunk_count, total_chunks, total_bytes):
        print(f"📊 进度: 第{chunk_count}块, 总字节数: {total_bytes}")
    
    # 使用服务
    async with TTSDownlinkService(config) as service:
        result = await service.process_text_to_speech(request, progress_callback)
        
        if result.success:
            print(f"✅ 自定义配置测试成功!")
            print(f"   任务ID: {result.task_id}")
            print(f"   流会话ID: {result.stream_session_id}")
            print(f"   处理时间: {result.processing_time:.2f}秒")
            print(f"   音频块数: {result.chunk_count}")
            print(f"   总字节数: {result.total_bytes}")
        else:
            print(f"❌ 自定义配置测试失败: {result.error_message}")
    
    print("\n" + "-" * 50)
    input("测试2完成，按回车键继续...")

async def test_multiple_requests():
    """测试多个请求"""
    print("\n" + "=" * 50)
    print("🧪 测试3: 多个请求")
    print("=" * 50)
    
    config = TTSConfig(
        tts_endpoint='192.168.2.130:50051',
        downlink_endpoint='192.168.2.88:50055'
    )
    
    texts = [
        "第一个测试文本，简短的一句话。",
        "第二个测试文本，稍微长一点的句子，用来测试不同的文本长度。",
        "第三个测试文本，这是一个更长的句子，包含了更多的内容，用来测试长文本的处理能力。"
    ]
    
    async with TTSDownlinkService(config) as service:
        for i, text in enumerate(texts, 1):
            print(f"\n📝 处理第{i}个文本: {text[:30]}...")
            
            request = TTSRequest(
                text=text,
                user_id="179437604591560000",
                device_id="179437604591560000",
                voice_id="1",
                language="zh",
                device_type="doll",
                is_final=2,
                mp3_id="0",
                play_mp3="0"
            )
            
            result = await service.process_text_to_speech(request)
            
            if result.success:
                print(f"✅ 第{i}个文本处理成功!")
                print(f"   处理时间: {result.processing_time:.2f}秒")
                print(f"   音频块数: {result.chunk_count}")
            else:
                print(f"❌ 第{i}个文本处理失败: {result.error_message}")
    
    print("\n" + "-" * 50)
    input("测试3完成，按回车键继续...")

async def test_error_handling():
    """测试错误处理"""
    print("\n" + "=" * 50)
    print("🧪 测试4: 错误处理")
    print("=" * 50)
    
    # 测试空文本
    print("📝 测试空文本...")
    result = await process_text_to_speech_simple(
        text="",
        user_id="test_user",
        device_id="test_device",
        voice_id="1",
        language="zh",
        device_type="doll",
        is_final=2,
        mp3_id="0",
        play_mp3="0"
    )
    
    if result.success:
        print("✅ 空文本处理成功")
    else:
        print(f"❌ 空文本处理失败: {result.error_message}")
    
    # 测试特殊字符
    print("\n📝 测试特殊字符...")
    result = await process_text_to_speech_simple(
        text="测试特殊字符：!@#$%^&*()_+-=[]{}|;':\",./<>?",
        user_id="test_user",
        device_id="test_device",
        voice_id="1",
        language="zh",
        device_type="doll",
        is_final=2,
        mp3_id="0",
        play_mp3="0"
    )
    
    if result.success:
        print("✅ 特殊字符处理成功")
    else:
        print(f"❌ 特殊字符处理失败: {result.error_message}")
    
    print("\n" + "-" * 50)
    input("测试4完成，按回车键继续...")

async def main():
    """主函数"""
    print("🚀 开始TTS流式服务测试")
    print("=" * 60)
    
    try:
        # # 逐个运行测试，每个测试后等待用户确认
        # print("\n🧪 准备开始测试1: 基本用法")
        # input("按回车键开始测试1...")
        # await test_basic_usage()
        
        # print("\n" + "=" * 60)
        # print("✅ 测试1完成!")
        # input("按回车键继续下一个测试...")
        
        # print("\n🧪 准备开始测试2: 自定义配置")
        # input("按回车键开始测试2...")
        # await test_with_custom_config()
        
        # print("\n" + "=" * 60)
        # print("✅ 测试2完成!")
        # input("按回车键继续下一个测试...")
        
        print("\n🧪 准备开始测试3: 多个请求")
        input("按回车键开始测试3...")
        await test_multiple_requests()
        
        # print("\n" + "=" * 60)
        # print("✅ 测试3完成!")
        # input("按回车键继续下一个测试...")
        
        # print("\n🧪 准备开始测试4: 错误处理")
        # input("按回车键开始测试4...")
        # await test_error_handling()
        
        print("\n" + "=" * 60)
        print("🎉 所有测试完成!")
        
    except Exception as e:
        print(f"\n💥 测试过程中发生异常: {e}")
        logger.exception("测试异常详情")

if __name__ == "__main__":
    asyncio.run(main()) 