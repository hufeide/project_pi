# 快速开始指南

## 评分流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    多 Agent 作文评分系统                      │
└─────────────────────────────────────────────────────────────┘

输入：文本作文 或 手写作文图片
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 阶段零：OCR 识别（可选）                                       │
│ 📸 OCR Agent 识别手写作文图片 → 转换为文本                    │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 阶段一：三位专家独立评分（并行）                               │
│                                                              │
│  🕵️ 内容专家    ⚖️ 结构专家    🎨 语言专家                   │
│   (24分)        (18分)         (18分)                       │
│     │             │              │                          │
│     └─────────────┴──────────────┘                          │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 阶段二：双主考官独立裁决                                       │
│                                                              │
│  👨‍⚖️ 主考官1 (GPT-4)    👩‍⚖️ 主考官2 (GPT-3.5)              │
│      52分                    58分                           │
│       │                       │                             │
│       └───────┬───────────────┘                             │
│               │                                             │
│          分差 > 5分？                                        │
│               │                                             │
│          ┌────┴────┐                                        │
│          │   是    │   否                                   │
│          ▼         ▼                                        │
│      ┌─────┐   ┌─────┐                                     │
│      │辩论 │   │取平均│                                     │
│      │机制 │   └─────┘                                     │
│      └─────┘                                                │
│          │                                                  │
│          ▼                                                  │
│    重新评分 → 达成一致                                       │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 输出：最终评分报告                                            │
│                                                              │
│ • 总分：54.5/60                                              │
│ • 各维度得分                                                 │
│ • 辩论历史                                                   │
│ • 综合评语                                                   │
│ • 专家详细报告                                               │
└─────────────────────────────────────────────────────────────┘
```

## 5分钟快速上手

### 1. 安装依赖

```bash
pip install httpx pyyaml
```

### 2. 配置 API 密钥

编辑 `config.yaml`：

```yaml
llm:
  primary:
    provider: "openai"
    api_key: "sk-your-api-key-here"  # 替换为你的 API 密钥
    model: "gpt-4"
  
  secondary:
    provider: "openai"
    api_key: "sk-your-api-key-here"
    model: "gpt-3.5-turbo"
    enabled: true

collaboration:
  enable_debate: true
  debate_threshold: 5.0
  max_debate_rounds: 3
```

### 3. 运行示例

```bash
python run_example.py
```

## 三种使用场景

### 场景 1：评分文本作文

```python
import asyncio
from multiagent import MultiAgentEssayScorer, EssayPrompt
from multiagent.llm_adapter import create_llm_client

async def main():
    # 创建客户端
    llm = create_llm_client(
        provider="openai",
        api_key="your-key",
        model="gpt-4"
    )
    
    # 创建评分系统
    scorer = MultiAgentEssayScorer(llm)
    
    # 评分
    result = await scorer.score_essay(
        essay_text="作文内容...",
        prompt=EssayPrompt(
            title="以'成长'为话题写作文",
            requirements="不少于800字"
        )
    )
    
    print(f"得分：{result['final_score']}/60")

asyncio.run(main())
```

### 场景 2：双主考官辩论模式

```python
# 创建两个不同的客户端
llm1 = create_llm_client(provider="openai", api_key="key", model="gpt-4")
llm2 = create_llm_client(provider="openai", api_key="key", model="gpt-3.5-turbo")

# 双主考官模式
scorer = MultiAgentEssayScorer(llm1, llm2)

result = await scorer.score_essay(
    essay_text="作文内容...",
    prompt=prompt,
    enable_debate=True,      # 启用辩论
    debate_threshold=5.0,    # 分差超过5分触发辩论
    max_debate_rounds=3      # 最多辩论3轮
)

# 查看辩论过程
for record in result['debate_history']:
    print(f"第{record['round']}轮：{record['judge1_score']}分 vs {record['judge2_score']}分")
```

### 场景 3：手写作文 OCR 识别

```python
# 配置 OCR
ocr_config = {
    "enabled": True,
    "vllm_url": "http://localhost:8000/v1/chat/completions",
    "model": "your-ocr-model"
}

scorer = MultiAgentEssayScorer(llm, ocr_config=ocr_config)

# 评分手写作文
result = await scorer.score_essay(
    essay_image="handwriting.jpg",  # 或 ["page1.jpg", "page2.jpg"]
    prompt=prompt,
    enable_debate=True
)

# 查看识别的文本
print(result['ocr_result']['recognized_text'])
```

## 评分报告示例

```json
{
  "final_score": 54.5,
  "max_score": 60,
  "content_score": 20,
  "structure_score": 16,
  "expression_score": 16,
  
  "debate_history": [
    {
      "round": 1,
      "judge1_score": 52,
      "judge2_score": 58,
      "score_diff": 6
    },
    {
      "round": 2,
      "judge1_score": 53,
      "judge2_score": 56,
      "score_diff": 3
    }
  ],
  
  "adjustment_reason": "经过2轮辩论，两位主考官最终评分分别为53分和56分，取平均值54.5分",
  
  "final_comments": "【主考官1评语】\n作文立意明确...\n\n【主考官2评语】\n文章结构完整...",
  
  "detailed_reports": {
    "content": {
      "score": 20,
      "max_score": 24,
      "comments": "立意明确，素材充实...",
      "key_points": ["主题切合", "素材典型"]
    },
    "logic": {...},
    "expression": {...}
  }
}
```

## 常见问题

### Q1: 如何只使用一个主考官？

```python
result = await scorer.score_essay(
    essay_text="...",
    prompt=prompt,
    enable_debate=False  # 关闭辩论，只用主考官1
)
```

### Q2: 如何调整辩论阈值？

```python
result = await scorer.score_essay(
    essay_text="...",
    prompt=prompt,
    enable_debate=True,
    debate_threshold=3.0  # 分差超过3分就辩论（更严格）
)
```

### Q3: 如何使用不同的 LLM 提供商？

```python
# 主考官1用 OpenAI
llm1 = create_llm_client(provider="openai", api_key="key1", model="gpt-4")

# 主考官2用通义千问
llm2 = create_llm_client(provider="qwen", api_key="key2", model="qwen-plus")

scorer = MultiAgentEssayScorer(llm1, llm2)
```

### Q4: OCR 识别失败怎么办？

```python
try:
    result = await scorer.score_essay(essay_image="image.jpg", prompt=prompt)
except ValueError as e:
    print(f"OCR 失败：{e}")
    # 可以手动输入文本
    result = await scorer.score_essay(essay_text="手动输入的文本", prompt=prompt)
```

### Q5: 如何批量评分？

```python
essays = ["作文1", "作文2", "作文3"]
results = []

for essay in essays:
    result = await scorer.score_essay(essay_text=essay, prompt=prompt)
    results.append(result)

# 保存结果
import json
with open('results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
```

## 下一步

- 查看 [README.md](README.md) 了解详细架构
- 查看 [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) 了解更多示例
- 修改 `config.yaml` 自定义配置
- 查看 `essay_scoring_agents.py` 了解实现细节

## 技术支持

如有问题，请查看：
1. 配置文件是否正确
2. API 密钥是否有效
3. 网络连接是否正常
4. OCR 服务是否启动（如果使用 OCR）
