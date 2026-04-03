# 使用示例

## 1. 基础文本作文评分

```python
import asyncio
from multiagent import MultiAgentEssayScorer, EssayPrompt
from multiagent.llm_adapter import create_llm_client

async def basic_example():
    # 创建 LLM 客户端
    llm_client = create_llm_client(
        provider="openai",
        api_key="your-api-key",
        model="gpt-4"
    )
    
    # 创建评分系统
    scorer = MultiAgentEssayScorer(llm_client)
    
    # 定义题目
    prompt = EssayPrompt(
        title="以'成长'为话题，写一篇不少于800字的作文",
        requirements="立意自定，文体不限（诗歌除外），题目自拟",
        word_limit=800
    )
    
    # 学生作文
    essay_text = """
    成长的足迹
    
    人生就像一条蜿蜒的小路...
    """
    
    # 评分
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=prompt,
        enable_debate=False  # 单主考官模式
    )
    
    print(f"最终得分：{result['final_score']}/60")

asyncio.run(basic_example())
```

## 2. 双主考官辩论模式

```python
async def debate_example():
    # 创建两个不同的 LLM 客户端
    llm_client_1 = create_llm_client(
        provider="openai",
        api_key="your-api-key",
        model="gpt-4"  # 严格的主考官
    )
    
    llm_client_2 = create_llm_client(
        provider="openai",
        api_key="your-api-key",
        model="gpt-3.5-turbo"  # 宽松的主考官
    )
    
    # 创建评分系统
    scorer = MultiAgentEssayScorer(llm_client_1, llm_client_2)
    
    # 评分（启用辩论）
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=prompt,
        enable_debate=True,
        debate_threshold=5.0,  # 分差超过5分触发辩论
        max_debate_rounds=3    # 最多辩论3轮
    )
    
    # 查看辩论历史
    if result.get('debate_history'):
        print("辩论过程：")
        for record in result['debate_history']:
            print(f"第{record['round']}轮：主考官1={record['judge1_score']}分，"
                  f"主考官2={record['judge2_score']}分")

asyncio.run(debate_example())
```

## 3. 手写作文 OCR 识别评分

```python
async def ocr_example():
    # 配置 OCR
    ocr_config = {
        "enabled": True,
        "vllm_url": "http://localhost:8000/v1/chat/completions",
        "model": "your-ocr-model"
    }
    
    # 创建评分系统
    llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
    scorer = MultiAgentEssayScorer(llm_client, ocr_config=ocr_config)
    
    # 评分手写作文（单页）
    result = await scorer.score_essay(
        essay_image="handwriting.jpg",
        prompt=prompt,
        enable_debate=True
    )
    
    # 查看识别的文本
    print("识别的文本：")
    print(result['ocr_result']['recognized_text'])
    print(f"字数：{result['ocr_result']['word_count']}")

asyncio.run(ocr_example())
```

## 4. 多页手写作文评分

```python
async def multi_page_ocr_example():
    ocr_config = {
        "enabled": True,
        "vllm_url": "http://localhost:8000/v1/chat/completions",
        "model": "your-ocr-model"
    }
    
    llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
    scorer = MultiAgentEssayScorer(llm_client, ocr_config=ocr_config)
    
    # 多页作文
    essay_images = [
        "essay_page1.jpg",
        "essay_page2.jpg",
        "essay_page3.jpg"
    ]
    
    result = await scorer.score_essay(
        essay_image=essay_images,
        prompt=prompt,
        enable_debate=True
    )
    
    print(f"最终得分：{result['final_score']}/60")

asyncio.run(multi_page_ocr_example())
```

## 5. 批量评分

```python
async def batch_example():
    llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
    scorer = MultiAgentEssayScorer(llm_client)
    
    # 多篇作文
    essays = [
        {"id": "001", "name": "张三", "text": "作文1..."},
        {"id": "002", "name": "李四", "text": "作文2..."},
        {"id": "003", "name": "王五", "text": "作文3..."}
    ]
    
    results = []
    for essay in essays:
        print(f"\n评分学生：{essay['name']}")
        result = await scorer.score_essay(
            essay_text=essay['text'],
            prompt=prompt,
            enable_debate=True
        )
        result['student_id'] = essay['id']
        result['student_name'] = essay['name']
        results.append(result)
    
    # 保存结果
    import json
    with open('batch_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

asyncio.run(batch_example())
```

## 6. 自定义评分规则

```python
async def custom_rules_example():
    llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
    scorer = MultiAgentEssayScorer(llm_client)
    
    # 自定义辩论阈值和轮次
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=prompt,
        enable_debate=True,
        debate_threshold=3.0,  # 更严格：分差超过3分就辩论
        max_debate_rounds=5    # 最多辩论5轮
    )
    
    print(f"最终得分：{result['final_score']}/60")

asyncio.run(custom_rules_example())
```

## 7. 完整的评分报告

```python
async def full_report_example():
    llm_client_1 = create_llm_client(provider="openai", api_key="key1", model="gpt-4")
    llm_client_2 = create_llm_client(provider="openai", api_key="key2", model="gpt-3.5-turbo")
    
    scorer = MultiAgentEssayScorer(llm_client_1, llm_client_2)
    
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=prompt,
        enable_debate=True
    )
    
    # 完整报告结构
    print("="*60)
    print("作文评分报告")
    print("="*60)
    
    # 总分
    print(f"\n最终得分：{result['final_score']}/{result['max_score']}")
    
    # 各维度得分
    print(f"\n维度得分：")
    print(f"  内容与立意：{result['content_score']}/24")
    print(f"  逻辑与结构：{result['structure_score']}/18")
    print(f"  语言与文采：{result['expression_score']}/18")
    
    # 辩论历史
    if result.get('debate_history'):
        print(f"\n辩论过程：")
        for record in result['debate_history']:
            print(f"  第{record['round']}轮：主考官1={record['judge1_score']}分，"
                  f"主考官2={record['judge2_score']}分，差异={record['score_diff']}分")
    
    # 调整说明
    if result['adjustment_reason'] != '无':
        print(f"\n分数调整说明：")
        print(result['adjustment_reason'])
    
    # 综合评语
    print(f"\n综合评语：")
    print(result['final_comments'])
    
    # 专家详细评分
    print(f"\n专家详细评分：")
    for agent_type, report in result['detailed_reports'].items():
        if agent_type not in ['judge1', 'judge2']:
            print(f"\n【{report['agent_name']}】{report['score']}/{report['max_score']}分")
            print(f"评语：{report['comments']}")
            if report.get('key_points'):
                print("关键点：")
                for point in report['key_points']:
                    print(f"  • {point}")

asyncio.run(full_report_example())
```

## 8. 错误处理

```python
async def error_handling_example():
    try:
        llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
        scorer = MultiAgentEssayScorer(llm_client)
        
        result = await scorer.score_essay(
            essay_text=essay_text,
            prompt=prompt,
            enable_debate=True
        )
        
        print(f"评分成功：{result['final_score']}/60")
        
    except ValueError as e:
        print(f"参数错误：{e}")
    except Exception as e:
        print(f"评分失败：{e}")
        import traceback
        traceback.print_exc()

asyncio.run(error_handling_example())
```

## 9. 使用配置文件

```python
import yaml
from pathlib import Path

async def config_file_example():
    # 加载配置
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建客户端
    primary_config = config['llm']['primary']
    llm_client_1 = create_llm_client(
        provider=primary_config['provider'],
        api_key=primary_config['api_key'],
        model=primary_config['model']
    )
    
    secondary_config = config['llm']['secondary']
    llm_client_2 = create_llm_client(
        provider=secondary_config['provider'],
        api_key=secondary_config['api_key'],
        model=secondary_config['model']
    )
    
    # 创建评分系统
    ocr_config = config.get('ocr')
    scorer = MultiAgentEssayScorer(llm_client_1, llm_client_2, ocr_config)
    
    # 使用配置中的参数
    collab_config = config['collaboration']
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=prompt,
        enable_debate=collab_config['enable_debate'],
        debate_threshold=collab_config['debate_threshold'],
        max_debate_rounds=collab_config['max_debate_rounds']
    )
    
    print(f"最终得分：{result['final_score']}/60")

asyncio.run(config_file_example())
```

## 10. 集成到 Web 应用

```python
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import base64

app = FastAPI()

# 全局评分系统
scorer = None

@app.on_event("startup")
async def startup():
    global scorer
    llm_client = create_llm_client(provider="openai", api_key="your-api-key", model="gpt-4")
    ocr_config = {
        "enabled": True,
        "vllm_url": "http://localhost:8000/v1/chat/completions",
        "model": "ocr-model"
    }
    scorer = MultiAgentEssayScorer(llm_client, ocr_config=ocr_config)

class EssayRequest(BaseModel):
    text: str
    title: str
    requirements: str

@app.post("/score/text")
async def score_text_essay(request: EssayRequest):
    prompt = EssayPrompt(
        title=request.title,
        requirements=request.requirements
    )
    
    result = await scorer.score_essay(
        essay_text=request.text,
        prompt=prompt,
        enable_debate=True
    )
    
    return result

@app.post("/score/image")
async def score_image_essay(
    file: UploadFile = File(...),
    title: str = "作文题目",
    requirements: str = "作文要求"
):
    # 读取图片
    image_data = await file.read()
    image_b64 = base64.b64encode(image_data).decode('utf-8')
    
    prompt = EssayPrompt(title=title, requirements=requirements)
    
    # 使用 OCR 识别并评分
    result = await scorer.score_essay(
        essay_image=image_b64,
        prompt=prompt,
        enable_debate=True
    )
    
    return result

# 运行：uvicorn your_app:app --reload
```
