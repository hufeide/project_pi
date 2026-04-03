# 系统架构文档

## 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                   多 Agent 作文评分系统                          │
│                                                                  │
│  输入层              处理层                    输出层             │
│  ┌────────┐                                  ┌──────────┐       │
│  │文本作文│──┐                            ┌──│评分报告  │       │
│  └────────┘  │                            │  └──────────┘       │
│              │                            │                     │
│  ┌────────┐  │    ┌──────────────────┐   │  ┌──────────┐       │
│  │手写图片│──┼───→│ MultiAgent       │───┼──│辩论历史  │       │
│  └────────┘  │    │ EssayScorer      │   │  └──────────┘       │
│              │    └──────────────────┘   │                     │
│  ┌────────┐  │                            │  ┌──────────┐       │
│  │作文题目│──┘                            └──│专家报告  │       │
│  └────────┘                                  └──────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

## Agent 层次结构

```
MultiAgentEssayScorer (主控制器)
│
├── OCRAgent (可选)
│   └── 识别手写作文图片
│
├── 专家层 (并行执行)
│   ├── ContentAgent (内容与立意专家)
│   ├── LogicAgent (逻辑与结构专家)
│   └── ExpressionAgent (语言与文采专家)
│
└── 主考官层 (串行/辩论)
    ├── ChiefJudgeAgent 1 (主考官1)
    └── ChiefJudgeAgent 2 (主考官2)
```

## 数据流

### 1. 文本作文评分流程

```
essay_text (str)
    │
    ▼
┌─────────────────────────────────────┐
│ 阶段一：专家并行评分                 │
│                                     │
│  ContentAgent    LogicAgent         │
│       ↓              ↓              │
│  content_report  logic_report       │
│                                     │
│  ExpressionAgent                    │
│       ↓                             │
│  expression_report                  │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│ 阶段二：主考官评分与辩论             │
│                                     │
│  ChiefJudge1     ChiefJudge2        │
│       ↓              ↓              │
│   report1        report2            │
│       │              │              │
│       └──────┬───────┘              │
│              ▼                      │
│         分差检测                     │
│              │                      │
│         ┌────┴────┐                 │
│         │         │                 │
│      辩论机制   直接合并              │
│         │         │                 │
│         └────┬────┘                 │
│              ▼                      │
│        final_report                 │
└─────────────────────────────────────┘
```

### 2. 手写作文评分流程

```
essay_image (str/List[str])
    │
    ▼
┌─────────────────────────────────────┐
│ 阶段零：OCR 识别                     │
│                                     │
│  OCRAgent                           │
│       ↓                             │
│  essay_text                         │
└─────────────────────────────────────┘
    │
    ▼
(后续流程同文本作文)
```

## 核心类设计

### 1. OCRAgent

```python
class OCRAgent:
    """OCR 识别专家"""
    
    属性:
        - vllm_url: OCR 服务地址
        - model: OCR 模型名称
        - ocr_timeout: 超时时间
    
    方法:
        - get_ocr_prompt() -> str
          返回 OCR 识别的 Prompt
        
        - recognize_from_file(image_path) -> OCRResult
          从文件识别作文
        
        - recognize_from_base64(image_b64) -> OCRResult
          从 base64 编码识别作文
        
        - recognize_from_multiple_images(image_paths) -> OCRResult
          识别多页作文
```

### 2. ContentAgent / LogicAgent / ExpressionAgent

```python
class ContentAgent:
    """内容与立意专家"""
    
    属性:
        - llm_client: LLM 客户端
        - name: Agent 名称
        - max_score: 最高分数
    
    方法:
        - get_system_prompt() -> str
          返回专家的 System Prompt
        
        - evaluate(essay_text, prompt) -> ScoringReport
          评估作文并返回评分报告
        
        - _call_llm(message) -> str
          调用 LLM（需要子类实现）
        
        - _parse_response(response) -> ScoringReport
          解析 LLM 响应
```

### 3. ChiefJudgeAgent

```python
class ChiefJudgeAgent:
    """主考官"""
    
    属性:
        - llm_client: LLM 客户端
        - name: 主考官名称
    
    方法:
        - get_system_prompt() -> str
          返回主考官的 System Prompt（包含协作规则）
        
        - make_final_decision(...) -> FinalReport
          综合三位专家的意见，做出最终判决
        
        - _call_llm(message) -> str
          调用 LLM
        
        - _parse_response(response) -> Dict
          解析响应
```

### 4. MultiAgentEssayScorer

```python
class MultiAgentEssayScorer:
    """主控制器"""
    
    属性:
        - content_agent: 内容专家
        - logic_agent: 结构专家
        - expression_agent: 语言专家
        - chief_judge_1: 主考官1
        - chief_judge_2: 主考官2
        - ocr_agent: OCR 专家（可选）
    
    方法:
        - score_essay(...) -> FinalReport
          主评分流程
        
        - _debate_round(...) -> FinalReport
          双主考官辩论机制
        
        - _build_debate_prompt(...) -> str
          构建辩论 Prompt
        
        - _judge_with_debate(...) -> FinalReport
          主考官在辩论中重新评分
        
        - _merge_judge_reports(...) -> FinalReport
          合并两位主考官的报告
```

## 辩论机制详解

### 辩论触发条件

```python
if abs(judge1_score - judge2_score) > debate_threshold:
    # 触发辩论
    start_debate()
```

### 辩论流程

```
第 N 轮辩论:
    │
    ├─→ 主考官1 收到：
    │   - 主考官2的评分和理由
    │   - 之前的辩论历史
    │   - 重新审视作文
    │   └─→ 输出新的评分
    │
    ├─→ 主考官2 收到：
    │   - 主考官1的评分和理由
    │   - 之前的辩论历史
    │   - 重新审视作文
    │   └─→ 输出新的评分
    │
    └─→ 检查新的分差
        │
        ├─→ 分差 ≤ threshold: 结束辩论
        └─→ 分差 > threshold: 继续下一轮
```

### 辩论 Prompt 结构

```
# 辩论情况说明
你是主考官X，你之前给出的评分是 Y 分。
另一位主考官给出的评分是 Z 分。
分数差异为 |Y-Z| 分。

## 对方的评分理由
[对方的评语]

## 辩论历史
第1轮：主考官1=52分，主考官2=58分，差异=6分
第2轮：主考官1=53分，主考官2=56分，差异=3分

# 辩论任务
1. 仔细阅读对方的评分理由
2. 重新审视作文原文和三位专家的评分
3. 思考分歧点在哪里
4. 调整评分或坚持己见
5. 给出新的评分和评语
```

## 配置系统

### 配置文件结构

```yaml
llm:
  primary:          # 主 LLM（专家 + 主考官1）
    provider: "openai"
    api_key: "..."
    model: "gpt-4"
  
  secondary:        # 第二个 LLM（主考官2）
    provider: "openai"
    api_key: "..."
    model: "gpt-3.5-turbo"
    enabled: true

ocr:                # OCR 配置
  enabled: true
  vllm_url: "..."
  model: "..."
  timeout: 20

agents:             # Agent 配置
  content:
    max_score: 24
  logic:
    max_score: 18
  expression:
    max_score: 18

collaboration:      # 协作规则
  veto_max_score: 30
  language_penalty: 3
  enable_debate: true
  debate_threshold: 5.0
  max_debate_rounds: 3

scoring:            # 评分配置
  total_score: 60
  weights:
    content: 1.0
    logic: 1.0
    expression: 1.0
```

## LLM 适配器

### 支持的提供商

```python
# OpenAI
client = OpenAIClient(
    api_key="...",
    model="gpt-4",
    base_url="https://api.openai.com/v1"
)

# 通义千问
client = QwenClient(
    api_key="...",
    model="qwen-plus"
)

# 本地模型
client = LocalLLMClient(
    base_url="http://localhost:8000/v1",
    model="local-model"
)
```

### 统一接口

```python
class BaseLLMClient(ABC):
    @abstractmethod
    async def chat(self, system: str, user: str, temperature: float) -> str:
        """发送聊天请求"""
        pass
```

## 数据结构

### ScoringReport (专家报告)

```python
{
    "score": 20,              # 得分
    "max_score": 24,          # 满分
    "comments": "...",        # 评语
    "key_points": [...],      # 关键点
    "agent_name": "..."       # Agent 名称
}
```

### FinalReport (最终报告)

```python
{
    "final_score": 54.5,                    # 最终得分
    "max_score": 60,                        # 满分
    "content_score": 20,                    # 内容分
    "structure_score": 16,                  # 结构分
    "expression_score": 16,                 # 语言分
    "adjustment_reason": "...",             # 调整说明
    "final_comments": "...",                # 综合评语
    "detailed_reports": {                   # 详细报告
        "content": {...},
        "logic": {...},
        "expression": {...},
        "judge1": {...},
        "judge2": {...}
    },
    "debate_history": [...],                # 辩论历史
    "ocr_result": {                         # OCR 结果（可选）
        "recognized_text": "...",
        "word_count": 1234
    }
}
```

### OCRResult (OCR 结果)

```python
{
    "text": "...",            # 识别的文本
    "confidence": 0.95,       # 置信度（可选）
    "error": None             # 错误信息
}
```

## 扩展性设计

### 添加新的专家 Agent

1. 继承基类并实现必要方法
2. 在 `MultiAgentEssayScorer` 中注册
3. 更新配置文件

```python
class NewExpertAgent:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.name = "新专家"
        self.max_score = 10
    
    def get_system_prompt(self) -> str:
        return "..."
    
    async def evaluate(self, essay_text, prompt):
        # 实现评估逻辑
        pass
```

### 添加新的 LLM 提供商

1. 继承 `BaseLLMClient`
2. 实现 `chat()` 方法
3. 在 `create_llm_client()` 中注册

```python
class NewLLMClient(BaseLLMClient):
    async def chat(self, system: str, user: str, temperature: float) -> str:
        # 实现 LLM 调用
        pass
```

## 性能优化

### 并行执行

```python
# 三位专家并行评分
content_report, logic_report, expression_report = await asyncio.gather(
    self.content_agent.evaluate(...),
    self.logic_agent.evaluate(...),
    self.expression_agent.evaluate(...)
)

# 两位主考官并行评分
judge1_report, judge2_report = await asyncio.gather(
    self.chief_judge_1.make_final_decision(...),
    self.chief_judge_2.make_final_decision(...)
)
```

### 超时控制

```python
# OCR 超时
timeout_config = httpx.Timeout(20, connect=5.0)

# LLM 超时（在客户端实现中配置）
```

## 错误处理

### OCR 错误

```python
try:
    result = await ocr_agent.recognize_from_file(image_path)
    if result["error"]:
        # 处理 OCR 错误
        raise ValueError(f"OCR 失败: {result['error']}")
except Exception as e:
    # 回退到手动输入
    pass
```

### LLM 错误

```python
try:
    response = await llm_client.chat(...)
except httpx.TimeoutException:
    # 处理超时
    pass
except httpx.HTTPStatusError as e:
    # 处理 HTTP 错误
    pass
```

## 安全性考虑

1. **API 密钥管理**：不要硬编码，使用环境变量或配置文件
2. **输入验证**：验证作文长度、图片格式等
3. **超时控制**：防止长时间阻塞
4. **错误处理**：优雅地处理各种异常情况
5. **日志记录**：记录关键操作和错误信息

## 测试策略

1. **单元测试**：测试每个 Agent 的独立功能
2. **集成测试**：测试完整的评分流程
3. **OCR 测试**：测试图片识别功能
4. **辩论测试**：测试双主考官辩论机制
5. **性能测试**：测试并发评分能力
