# 更新日志

## v1.1.0 - 2024-12-09

### 新增功能

#### 1. OCR 识别 Agent
- ✨ 新增 `OCRAgent` 类，支持手写作文图片识别
- 📸 支持单张图片识别
- 📚 支持多页作文识别（多张图片自动合并）
- 🔧 可配置 OCR 服务 URL 和模型
- ⏱️ 支持超时配置
- 🎯 使用专门的 OCR Prompt 提高识别准确率

#### 2. 双主考官辩论机制
- 🤝 实现双主考官独立评分机制
- 💬 当分数差异超过阈值时自动触发辩论
- 🔄 支持多轮辩论直到达成一致
- 📊 记录完整的辩论历史
- ⚖️ 两位主考官可使用不同的 LLM 模型
- 🎯 通过模型互补提高评分公正性

### 改进

#### MultiAgentEssayScorer
- 支持 `essay_image` 参数，可直接传入图片路径
- 支持 `ocr_config` 参数，配置 OCR 服务
- 新增 `debate_threshold` 参数，控制辩论触发阈值
- 新增 `max_debate_rounds` 参数，控制最大辩论轮次
- 评分报告中新增 `ocr_result` 字段
- 评分报告中新增 `debate_history` 字段

#### 配置文件
- 新增 `ocr` 配置节
- LLM 配置拆分为 `primary` 和 `secondary`
- 新增 `debate_threshold` 和 `max_debate_rounds` 配置

### 文档

- 📖 新增 `QUICKSTART.md` - 快速开始指南
- 📚 新增 `USAGE_EXAMPLES.md` - 详细使用示例
- 🧪 新增 `test_ocr.py` - OCR 测试脚本
- 📝 更新 `README.md` - 添加 OCR 和辩论机制说明

### 技术细节

#### OCR 实现
```python
# 使用 httpx 异步客户端
# 支持 base64 图片编码
# 兼容 vLLM 格式的 API
# 支持自定义 Prompt
```

#### 辩论机制实现
```python
# 阶段1：两位主考官独立评分
# 阶段2：检测分数差异
# 阶段3：如果差异大，进行辩论
# 阶段4：重新评分，直到达成一致
# 阶段5：合并两位主考官的意见
```

### 使用示例

#### 手写作文评分
```python
result = await scorer.score_essay(
    essay_image="handwriting.jpg",
    prompt=prompt,
    enable_debate=True
)
```

#### 双主考官辩论
```python
llm1 = create_llm_client(provider="openai", model="gpt-4")
llm2 = create_llm_client(provider="openai", model="gpt-3.5-turbo")
scorer = MultiAgentEssayScorer(llm1, llm2)

result = await scorer.score_essay(
    essay_text=text,
    prompt=prompt,
    enable_debate=True,
    debate_threshold=5.0,
    max_debate_rounds=3
)
```

### 兼容性

- ✅ 向后兼容 v1.0.0
- ✅ 旧的配置文件格式仍然支持
- ✅ 不使用 OCR 时无需配置 OCR 服务
- ✅ 可以只使用单主考官模式

### 依赖

- httpx >= 0.24.0
- pyyaml >= 6.0
- Python >= 3.8

---

## v1.0.0 - 2024-12-09

### 初始版本

#### 核心功能
- 🕵️ 内容与立意专家 Agent
- ⚖️ 逻辑与结构专家 Agent
- 🎨 语言与文采专家 Agent
- 👨‍⚖️ 主考官 Agent
- 📊 完整的评分报告生成

#### 协作规则
- 一票否决权
- 短板效应
- 冲突检测
- 加权汇总

#### LLM 支持
- OpenAI (GPT-4, GPT-3.5)
- 通义千问 (Qwen)
- 本地模型（兼容 OpenAI API）

#### 文档
- README.md
- 配置文件示例
- 运行示例代码
