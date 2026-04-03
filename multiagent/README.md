# 多 Agent 协作作文评分系统

基于"专家圆桌会议 + 主考官决策"模式的智能作文评分系统。

## 🏗️ 架构设计

### 核心理念
- **专业分工**：3个垂类专家 + 2个主考官，各司其职
- **并行评估**：三位专家同时独立评分，提高效率
- **双主考官辩论**：两位来自不同模型的主考官独立裁决，分歧时进行辩论直到达成一致

### Agent 角色

| Agent | 职责 | 满分 | 关注点 |
|-------|------|------|--------|
| 📸 OCR识别专家 | 识别手写作文 | - | 图片文字识别、多页合并 |
| 🕵️ 内容与立意专家 | 评估内容质量 | 24分 | 主题切合度、立意深度、素材质量 |
| ⚖️ 逻辑与结构专家 | 评估文章结构 | 18分 | 结构完整性、逻辑严密性、衔接连贯性 |
| 🎨 语言与文采专家 | 评估语言表达 | 18分 | 语言规范性、词汇丰富度、文采修辞 |
| 👨‍⚖️ 主考官1 | 综合裁决 | 60分 | 汇总意见、独立评分 |
| 👩‍⚖️ 主考官2 | 综合裁决 | 60分 | 汇总意见、独立评分、与主考官1辩论 |

## 📋 协作规则

### 规则1：一票否决权
如果内容专家发现**严重跑题**或**三观不正**，无论其他两项多高，总分不得超过30分。

### 规则2：短板效应
如果语言专家发现**错别字过多**或**语病严重**，需要适当下调总分（建议3-5分），因为语言差会严重影响阅读体验。

### 规则3：双主考官辩论机制（核心创新）
1. **独立评分**：两位主考官（可来自不同模型）独立评分
2. **冲突检测**：如果分数差异 > 5分，触发辩论
3. **辩论过程**：
   - 每位主考官查看对方的评分理由
   - 重新审视作文和专家意见
   - 调整自己的评分或坚持己见
4. **达成一致**：经过最多3轮辩论，直到分差 ≤ 5分
5. **最终定分**：取两位主考官的平均分

### 规则4：加权汇总
- 正常情况：总分 = (主考官1评分 + 主考官2评分) / 2
- 异常情况：根据上述规则调整

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install httpx pyyaml
```

如果需要使用 OCR 功能识别手写作文，确保你的 OCR 服务已启动。

### 2. 配置 LLM

编辑 `config.yaml`，配置你的 LLM 提供商：

```yaml
llm:
  # 主 LLM（用于三个专家和主考官1）
  primary:
    provider: "openai"
    api_key: "your-api-key-here"
    model: "gpt-4"
  
  # 第二个 LLM（用于主考官2，实现双主考官辩论）
  secondary:
    provider: "openai"
    api_key: "your-api-key-here"
    model: "gpt-3.5-turbo"  # 可以使用不同的模型
    enabled: true  # 是否启用第二个主考官

# 辩论配置
collaboration:
  enable_debate: true  # 是否启用双主考官辩论
  debate_threshold: 5.0  # 触发辩论的分数差阈值
  max_debate_rounds: 3  # 最大辩论轮次
```

支持的提供商：
- **vLLM**：本地部署的开源模型（推荐）
- **OpenAI**：GPT-4、GPT-3.5 等
- **通义千问**：qwen-plus、qwen-turbo 等
- **本地模型**：兼容 OpenAI API 格式的本地部署

**OCR 配置**（可选，用于手写作文识别）：
```yaml
ocr:
  enabled: true
  vllm_url: "http://localhost:8000/v1/chat/completions"
  model: "your-ocr-model"
  timeout: 20
```

**推荐配置**：

方案一：本地 vLLM（推荐，成本低）
- 主考官1和2都使用 Qwen2-7B-Instruct
- 部署在不同端口或使用不同的温度参数
- 详见 [VLLM_SETUP.md](VLLM_SETUP.md)

方案二：混合部署
- 主考官1使用 GPT-4（更严格）
- 主考官2使用本地 vLLM（更宽松）

方案三：纯云服务
- 主考官1使用 GPT-4
- 主考官2使用 GPT-3.5-turbo 或通义千问

### 3. 测试 vLLM 连接（如果使用 vLLM）

```bash
# 测试基础连接
python test_vllm_connection.py

# 测试所有服务
python test_vllm_connection.py --test-all

# 性能测试
python test_vllm_connection.py --performance
```

### 4. 运行示例

```bash
python run_example.py
```

## 📖 使用方法

### 单篇作文评分

```python
import asyncio
from essay_scoring_agents import EssayPrompt
from run_example import score_single_essay, load_config

async def main():
    # 加载配置
    config = load_config()
    
    # 定义题目
    prompt = EssayPrompt(
        title="以'成长'为话题，写一篇不少于800字的作文",
        requirements="立意自定，文体不限（诗歌除外），题目自拟",
        word_limit=800
    )
    
    # 学生作文
    essay_text = "作文内容..."
    
    # 评分
    result = await score_single_essay(essay_text, prompt, config)
    
    # 查看结果
    print(f"最终得分：{result['final_score']}/60")
    print(f"综合评语：{result['final_comments']}")

asyncio.run(main())
```

### 批量评分

```python
from run_example import batch_score_essays

essays = [
    {"student_id": "001", "student_name": "张三", "text": "作文1..."},
    {"student_id": "002", "student_name": "李四", "text": "作文2..."}
]

results = await batch_score_essays(essays, prompt, config)
```

### 手写作文评分（OCR）

```python
from run_example import score_single_essay

# 单页手写作文
result = await score_single_essay(
    essay_image="handwriting.jpg",
    prompt=prompt,
    config=config
)

# 多页手写作文
result = await score_single_essay(
    essay_image=["page1.jpg", "page2.jpg", "page3.jpg"],
    prompt=prompt,
    config=config
)

# 查看识别的文本
print(result['ocr_result']['recognized_text'])
```

## 📊 输出格式

```json
{
  "final_score": 52,
  "max_score": 60,
  "content_score": 20,
  "structure_score": 16,
  "expression_score": 16,
  "adjustment_reason": "无",
  "final_comments": "综合评语...",
  "detailed_reports": {
    "content": {
      "score": 20,
      "max_score": 24,
      "comments": "内容专家评语...",
      "key_points": ["立意明确", "素材充实"],
      "agent_name": "内容与立意专家"
    },
    "logic": {...},
    "expression": {...}
  }
}
```

## 🔧 高级功能

### 双主考官辩论机制

这是本系统的核心创新功能，通过两个不同模型的主考官进行辩论，提高评分的公正性和准确性。

**工作流程示例**：

```
阶段一：三位专家独立评分
  ✓ 内容专家：20/24分
  ✓ 结构专家：16/18分
  ✓ 语言专家：14/18分

阶段二：双主考官独立裁决与辩论
  📋 主考官1和主考官2独立评分中...
  • 主考官1评分：52分（GPT-4，较严格）
  • 主考官2评分：58分（GPT-3.5，较宽松）
  • 分数差异：6分

  🗣️ 分数差异超过5分，启动辩论机制...

  💬 第1轮辩论：
    • 主考官1调整后：53分
    • 主考官2调整后：56分
    • 新的分数差异：3分
  ✓ 达成一致！分数差异降至3分

  ✓ 最终得分：54.5分（取平均）
```

**配置选项**：

```yaml
collaboration:
  enable_debate: true  # 是否启用辩论
  debate_threshold: 5.0  # 触发辩论的分数差（分）
  max_debate_rounds: 3  # 最大辩论轮次
```

### 自定义评分权重

```yaml
scoring:
  weights:
    content: 1.2  # 内容权重提高
    logic: 1.0
    expression: 0.8  # 语言权重降低
```

### 调整协作规则

```yaml
collaboration:
  veto_max_score: 30  # 一票否决最高分
  language_penalty: 5  # 语言问题扣分
```

## 🎯 优势特点

1. **可解释性强**：学生清楚知道每个维度的得分和扣分原因
2. **稳定性高**：三个专家同时犯错的概率远低于单一模型
3. **公正性强**：双主考官辩论机制避免单一模型的偏见
4. **易于优化**：各专家独立，可以针对性优化某个维度
5. **解耦设计**：修改一个专家不会影响其他专家
6. **模型互补**：不同模型的优势互补，提高评分准确性

## 📁 文件结构

```
multiagent/
├── essay_scoring_agents.py  # 核心 Agent 实现
├── llm_adapter.py           # LLM 适配器
├── config.yaml              # 配置文件
├── run_example.py           # 运行示例
└── README.md                # 说明文档
```

## 🔌 集成到现有系统

如果你已有作文评分系统，可以这样集成：

```python
from multiagent.essay_scoring_agents import MultiAgentEssayScorer, EssayPrompt
from multiagent.llm_adapter import create_llm_client

# 创建客户端
llm_client = create_llm_client(
    provider="openai",
    api_key="your-key",
    model="gpt-4"
)

# 创建评分器
scorer = MultiAgentEssayScorer(llm_client)

# 评分
result = await scorer.score_essay(essay_text, prompt)
```

## 🛠️ 扩展开发

### 添加新的专家 Agent

1. 继承 `BaseLLMClient` 创建新 Agent
2. 实现 `get_system_prompt()` 方法
3. 实现 `evaluate()` 方法
4. 在 `MultiAgentEssayScorer` 中注册

### 支持新的 LLM 提供商

1. 在 `llm_adapter.py` 中继承 `BaseLLMClient`
2. 实现 `chat()` 方法
3. 在 `create_llm_client()` 中注册

## 📝 注意事项

1. **API 密钥安全**：不要将 API 密钥提交到版本控制系统
2. **并发限制**：批量评分时注意 API 调用频率限制
3. **成本控制**：GPT-4 调用成本较高，建议先用 GPT-3.5 测试
4. **Prompt 优化**：根据实际评分标准调整各 Agent 的 System Prompt

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License
