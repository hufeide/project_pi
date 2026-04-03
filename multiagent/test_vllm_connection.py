"""
vLLM 连接测试脚本
用于验证 vLLM 服务是否正常工作
"""

import asyncio
import sys
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from llm_adapter import create_llm_client


async def test_vllm_connection(base_url: str = "http://localhost:8000", model: str = "Qwen/Qwen2-7B-Instruct"):
    """测试 vLLM 连接"""
    print("="*60)
    print("vLLM 连接测试")
    print("="*60)
    print(f"\n服务地址: {base_url}")
    print(f"模型名称: {model}")
    
    try:
        # 创建客户端
        print("\n1️⃣  创建 vLLM 客户端...")
        client = create_llm_client(
            provider="vllm",
            base_url=base_url,
            model=model,
            timeout=30,
            max_new_tokens=100,
            temperature=0.7
        )
        print("   ✓ 客户端创建成功")
        
        # 测试简单对话
        print("\n2️⃣  测试简单对话...")
        system_prompt = "你是一个友好的助手。"
        user_message = "你好，请用一句话介绍你自己。"
        
        print(f"   发送消息: {user_message}")
        response = await client.chat(system_prompt, user_message)
        
        print(f"   ✓ 收到响应:")
        print(f"   {response}")
        
        # 测试作文评分相关
        print("\n3️⃣  测试作文评分场景...")
        system_prompt = """你是一位资深的语文教育专家。请评价以下作文片段。"""
        user_message = """作文片段：
成长是一个漫长而又充满挑战的过程。在这个过程中，我们会遇到各种困难和挫折。

请简要评价这段文字的优缺点。"""
        
        print(f"   发送评分请求...")
        response = await client.chat(system_prompt, user_message, temperature=0.3)
        
        print(f"   ✓ 收到评价:")
        print(f"   {response}")
        
        # 测试 JSON 输出
        print("\n4️⃣  测试 JSON 格式输出...")
        system_prompt = """你是一个评分专家。请以 JSON 格式输出评分结果。

输出格式：
{
    "score": 分数,
    "comments": "评语"
}"""
        user_message = "请给这段文字打分（满分10分）：成长是一个漫长的过程。"
        
        print(f"   发送 JSON 请求...")
        response = await client.chat(system_prompt, user_message, temperature=0.1)
        
        print(f"   ✓ 收到 JSON 响应:")
        print(f"   {response}")
        
        # 测试完成
        print("\n" + "="*60)
        print("✅ 所有测试通过！vLLM 服务工作正常")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        print("\n可能的原因：")
        print("1. vLLM 服务未启动")
        print("2. 服务地址或端口错误")
        print("3. 模型名称不匹配")
        print("4. 网络连接问题")
        print("\n请检查：")
        print(f"- 服务是否在 {base_url} 运行")
        print(f"- 模型 {model} 是否已加载")
        print("- 使用 'curl http://localhost:8000/v1/models' 检查服务状态")
        
        import traceback
        traceback.print_exc()
        
        return False


async def test_multiple_services():
    """测试多个 vLLM 服务"""
    print("\n" + "="*60)
    print("测试多服务配置（双主考官模式）")
    print("="*60)
    
    services = [
        ("http://localhost:8000", "主评分服务"),
        ("http://localhost:8001", "第二主考官服务"),
        ("http://localhost:8002", "OCR 服务")
    ]
    
    results = []
    for base_url, name in services:
        print(f"\n测试 {name} ({base_url})...")
        try:
            client = create_llm_client(
                provider="vllm",
                base_url=base_url,
                model="test-model",
                timeout=10
            )
            response = await client.chat("你是助手", "你好", temperature=0.7)
            print(f"  ✓ {name} 正常")
            results.append(True)
        except Exception as e:
            print(f"  ✗ {name} 不可用: {str(e)}")
            results.append(False)
    
    available = sum(results)
    print(f"\n可用服务: {available}/{len(services)}")
    
    if available >= 1:
        print("✓ 至少有一个服务可用，可以进行单主考官评分")
    if available >= 2:
        print("✓ 有两个服务可用，可以进行双主考官辩论")
    if available >= 3:
        print("✓ 所有服务可用，可以进行完整的 OCR + 双主考官评分")


async def test_performance():
    """测试性能"""
    print("\n" + "="*60)
    print("性能测试")
    print("="*60)
    
    import time
    
    client = create_llm_client(
        provider="vllm",
        base_url="http://localhost:8000",
        model="Qwen/Qwen2-7B-Instruct",
        timeout=60
    )
    
    # 测试短文本
    print("\n测试 1: 短文本生成")
    start = time.time()
    response = await client.chat("你是助手", "你好", temperature=0.7)
    elapsed = time.time() - start
    print(f"  响应时间: {elapsed:.2f}秒")
    print(f"  响应长度: {len(response)} 字符")
    
    # 测试长文本
    print("\n测试 2: 长文本评分")
    long_text = "成长是一个漫长的过程。" * 100
    start = time.time()
    response = await client.chat(
        "你是评分专家",
        f"请评价这篇作文：{long_text}",
        temperature=0.3
    )
    elapsed = time.time() - start
    print(f"  响应时间: {elapsed:.2f}秒")
    print(f"  响应长度: {len(response)} 字符")


async def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="vLLM 连接测试")
    parser.add_argument("--url", default="http://localhost:8000", help="vLLM 服务地址")
    parser.add_argument("--model", default="Qwen/Qwen2-7B-Instruct", help="模型名称")
    parser.add_argument("--test-all", action="store_true", help="测试所有服务")
    parser.add_argument("--performance", action="store_true", help="运行性能测试")
    
    args = parser.parse_args()
    
    print("\n🚀 开始 vLLM 测试\n")
    
    # 基础连接测试
    success = await test_vllm_connection(args.url, args.model)
    
    if not success:
        print("\n提示：请先启动 vLLM 服务")
        print("\n启动命令示例：")
        print("python -m vllm.entrypoints.openai.api_server \\")
        print("    --model Qwen/Qwen2-7B-Instruct \\")
        print("    --host 0.0.0.0 \\")
        print("    --port 8000")
        return
    
    # 测试多服务
    if args.test_all:
        await test_multiple_services()
    
    # 性能测试
    if args.performance:
        try:
            await test_performance()
        except Exception as e:
            print(f"\n性能测试失败: {e}")
    
    print("\n✅ 测试完成！")
    print("\n下一步：")
    print("1. 编辑 config.yaml 配置文件")
    print("2. 运行 python run_example.py 进行作文评分")


if __name__ == "__main__":
    asyncio.run(main())
