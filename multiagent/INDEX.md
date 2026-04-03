# 多 Agent 协作作文评分系统 - 文档索引

基于"专家圆桌会议 + 主考官决策"模式的智能作文评分系统。

## 📚 文档导航

### 快速开始
- **[QUICKSTART.md](QUICKSTART.md)** - 5分钟快速上手指南
- **[README.md](README.md)** - 系统概述和基础使用

### 部署指南
- **[VLLM_SETUP.md](VLLM_SETUP.md)** - vLLM 本地部署完整指南（推荐）
- **[config.yaml](config.yaml)** - 配置文件示例

### 使用教程
- **[USAGE_EXAMPLES.md](USAGE_EXAMPLES.md)** - 10个详细使用示例
- **[test_vllm_connection.py](test_vllm_connection.py)** - vLLM 连接测试脚本
- **[test_ocr.py](test_ocr.py)** - OCR 功能测试脚本
- **[run_example.py](run_example.py)** - 完整运行示例

### 技术文档
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - 系统架构详解
- **[DEBATE_MECHANISM.md](DEBATE_MECHANISM.md)** - 双主考官辩论机制说明
- **[CHANGELOG.md](CHANGELOG.md)** - 版本更新日志

### 核心代码
- **[essay_scoring_agents.py](essay_scoring_agents.py)** - Agent 实现
- **[llm_adapter.py](llm_adapter.py)** - LLM 适配器
- **[__init__.py](__init__.py)** - 包导出

## 🚀 推荐阅读路径

### 新手用户
1. [QUICKSTART.md](QUICKSTART.md) - 了解基本概念
2. [VLLM_SETUP.md](VLLM_SETUP.md) - 部署本地服务
3. [test_vllm_connection.py](test_vllm_connection.py) - 测试连接
4. [run_example.py](run_example.py) - 运行第一个示例

### 开发者
1. [README.md](README.md) - 系统概述
2. [ARCHITECTURE.md](ARCHITECTURE.md) - 理解架构
3. [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) - 学习 API
4. [essay_scoring_agents.py](essay_scoring_agents.py) - 阅读源码

### 运维人员
1. [VLLM_SETUP.md](VLLM_SETUP.md) - 部署指南
2. [config.yaml](config.yaml) - 配置说明
3. [test_vllm_connection.py](test_vllm_connection.py) - 健康检查

## 💡 常见场景

### 场景1：我想快速体验
→ [QUICKSTART.md](QUICKSTART.md) 第2节

### 场景2：我想部署到生产环境
→ [VLLM_SETUP.md](VLLM_SETUP.md) 第11节

### 场景3：我想评分手写作文
→ [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) 示例3和4

### 场景4：我想自定义评分规则
→ [essay_scoring_agents.py](essay_scoring_agents.py) 修改 Agent 的 system_prompt

### 场景5：我想添加新的 LLM 提供商
→ [llm_adapter.py](llm_adapter.py) 继承 BaseLLMClient

### 场景6：我想了解辩论机制
→ [DEBATE_MECHANISM.md](DEBATE_MECHANISM.md)

## 🔧 工具脚本

| 脚本 | 用途 | 命令 |
|------|------|------|
| test_vllm_connection.py | 测试 vLLM 连接 | `python test_vllm_connection.py` |
| test_ocr.py | 测试 OCR 功能 | `python test_ocr.py` |
| run_example.py | 运行完整示例 | `python run_example.py` |

## 📖 核心概念

- **Agent**: 独立的评分专家，负责特定维度的评估
- **OCR Agent**: 识别手写作文图片
- **Content Agent**: 评估内容与立意（24分）
- **Logic Agent**: 评估逻辑与结构（18分）
- **Expression Agent**: 评估语言与文采（18分）
- **Chief Judge**: 主考官，综合裁决（60分）
- **Debate**: 双主考官辩论机制，提高公正性

## 🎯 系统特点

1. ✅ **模块化设计** - 各 Agent 独立，易于扩展
2. ✅ **双主考官辩论** - 提高评分公正性和准确性
3. ✅ **OCR 支持** - 可识别手写作文
4. ✅ **多 LLM 支持** - vLLM、OpenAI、通义千问等
5. ✅ **本地部署** - 支持完全离线运行
6. ✅ **可解释性强** - 详细的评分报告和理由

## 📞 获取帮助

- 查看 [README.md](README.md) 的常见问题部分
- 阅读 [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) 寻找类似场景
- 运行测试脚本诊断问题
- 查看 [CHANGELOG.md](CHANGELOG.md) 了解最新更新
