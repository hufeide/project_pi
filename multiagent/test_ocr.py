"""
OCR Agent 测试脚本
用于测试 OCR 识别功能
"""

import asyncio
import sys
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from essay_scoring_agents import OCRAgent


async def test_ocr_single_image():
    """测试单张图片识别"""
    print("="*60)
    print("测试 1：单张图片识别")
    print("="*60)
    
    # 配置 OCR Agent
    ocr_agent = OCRAgent(
        vllm_url="http://localhost:8000/v1/chat/completions",
        model="your-ocr-model"
    )
    
    # 测试图片路径（请替换为实际路径）
    image_path = "test_essay.jpg"
    
    print(f"\n正在识别图片：{image_path}")
    
    try:
        result = await ocr_agent.recognize_from_file(image_path)
        
        if result["error"]:
            print(f"\n❌ 识别失败：{result['error']}")
        else:
            print(f"\n✅ 识别成功！")
            print(f"\n识别的文本：")
            print("-"*60)
            print(result["text"])
            print("-"*60)
            print(f"\n字数：{len(result['text'])} 字")
            
    except Exception as e:
        print(f"\n❌ 测试失败：{str(e)}")
        import traceback
        traceback.print_exc()


async def test_ocr_multiple_images():
    """测试多张图片识别"""
    print("\n" + "="*60)
    print("测试 2：多张图片识别")
    print("="*60)
    
    ocr_agent = OCRAgent(
        vllm_url="http://localhost:8000/v1/chat/completions",
        model="your-ocr-model"
    )
    
    # 测试图片路径列表（请替换为实际路径）
    image_paths = [
        "test_essay_page1.jpg",
        "test_essay_page2.jpg",
        "test_essay_page3.jpg"
    ]
    
    print(f"\n正在识别 {len(image_paths)} 张图片...")
    
    try:
        result = await ocr_agent.recognize_from_multiple_images(image_paths)
        
        if result["error"]:
            print(f"\n⚠️  部分识别失败：{result['error']}")
        
        if result["text"]:
            print(f"\n✅ 识别完成！")
            print(f"\n合并后的文本：")
            print("-"*60)
            print(result["text"])
            print("-"*60)
            print(f"\n总字数：{len(result['text'])} 字")
        else:
            print(f"\n❌ 所有图片识别失败")
            
    except Exception as e:
        print(f"\n❌ 测试失败：{str(e)}")
        import traceback
        traceback.print_exc()


async def test_ocr_prompt():
    """测试 OCR Prompt"""
    print("\n" + "="*60)
    print("测试 3：查看 OCR Prompt")
    print("="*60)
    
    ocr_agent = OCRAgent(
        vllm_url="http://localhost:8000/v1/chat/completions",
        model="your-ocr-model"
    )
    
    print("\nOCR 识别 Prompt：")
    print("-"*60)
    print(ocr_agent.get_ocr_prompt())
    print("-"*60)


async def main():
    """运行所有测试"""
    print("\n🚀 开始 OCR Agent 测试\n")
    
    # 测试 Prompt
    await test_ocr_prompt()
    
    # 测试单张图片（如果文件存在）
    # await test_ocr_single_image()
    
    # 测试多张图片（如果文件存在）
    # await test_ocr_multiple_images()
    
    print("\n" + "="*60)
    print("测试完成")
    print("="*60)
    print("\n提示：")
    print("1. 请将实际的图片路径替换到测试函数中")
    print("2. 确保 OCR 服务已启动")
    print("3. 取消注释相应的测试函数来运行测试")


if __name__ == "__main__":
    asyncio.run(main())
