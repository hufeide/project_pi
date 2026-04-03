# vLLM 本地部署指南

本文档介绍如何使用本地 vLLM 服务进行作文评分。

## 1. 安装 vLLM

### 方法一：使用 pip 安装

```bash
pip install vllm
```

### 方法二：使用 Docker

```bash
docker pull vllm/vllm-openai:latest
```

## 2. 启动 vLLM 服务

### 启动主评分服务（端口 8000）

```bash
# 使用 Qwen2-7B-Instruct 模型
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.8
```

### 启动第二个主考官服务（端口 8001，可选）

如果要使用双主考官辩论模式，可以启动第二个服务：

```bash
# 可以使用相同或不同的模型
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B-Instruct \
    --host 0.0.0.0 \
    --port 8001 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.8
```

### 启动 OCR 服务（端口 8002，可选）

如果需要识别手写作文：

```bash
# 使用支持视觉的模型
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-VL-7B-Instruct \
    --host 0.0.0.0 \
    --port 8002 \
    --max-model-len 4096
```

## 3. 配置文件设置

编辑 `config.yaml`：

```yaml
llm:
  # 主 LLM（用于三个专家和主考官1）
  primary:
    provider: "vllm"
    base_url: "http://localhost:8000"
    model: "Qwen/Qwen2-7B-Instruct"
    temperature: 0.7
    timeout: 120
    max_new_tokens: 4096
    top_k: 15
    top_p: 0.95
    num_beams: 1
    repetition_penalty: 1.0
  
  # 第二个 LLM（用于主考官2）
  secondary:
    provider: "vllm"
    base_url: "http://localhost:8001"
    model: "Qwen/Qwen2-7B-Instruct"
    temperature: 0.7
    timeout: 120
    max_new_tokens: 4096
    enabled: true

ocr:
  enabled: true
  vllm_url: "http://localhost:8002/v1/chat/completions"
  model: "Qwen/Qwen2-VL-7B-Instruct"
  timeout: 20
```

## 4. 测试连接

### 测试主服务

```bash
curl http://localhost:8000/v1/models
```

应该返回可用的模型列表。

### 测试聊天接口

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2-7B-Instruct",
    "messages": [
      {"role": "user", "content": "你好"}
    ]
  }'
```

## 5. Python 代码示例

### 基础使用

```python
import asyncio
from multiagent import create_llm_client, MultiAgentEssayScorer, EssayPrompt

async def main():
    # 创建 vLLM 客户端
    llm_client = create_llm_client(
        provider="vllm",
        base_url="http://localhost:8000",
        model="Qwen/Qwen2-7B-Instruct",
        timeout=120,
        max_new_tokens=4096,
        temperature=0.7
    )
    
    # 创建评分系统
    scorer = MultiAgentEssayScorer(llm_client)
    
    # 评分
    prompt = EssayPrompt(
        title="以'成长'为话题写作文",
        requirements="不少于800字"
    )
    
    result = await scorer.score_essay(
        essay_text="作文内容...",
        prompt=prompt,
        enable_debate=False
    )
    
    print(f"得分：{result['final_score']}/60")

asyncio.run(main())
```

### 双主考官模式

```python
# 创建两个客户端
llm_client_1 = create_llm_client(
    provider="vllm",
    base_url="http://localhost:8000",
    model="Qwen/Qwen2-7B-Instruct"
)

llm_client_2 = create_llm_client(
    provider="vllm",
    base_url="http://localhost:8001",
    model="Qwen/Qwen2-7B-Instruct"
)

# 创建评分系统
scorer = MultiAgentEssayScorer(llm_client_1, llm_client_2)

# 评分（启用辩论）
result = await scorer.score_essay(
    essay_text="作文内容...",
    prompt=prompt,
    enable_debate=True,
    debate_threshold=5.0,
    max_debate_rounds=3
)
```

### 使用配置文件

```python
import yaml
from multiagent.run_example import score_single_essay, load_config

async def main():
    # 加载配置
    config = load_config()
    
    # 评分
    result = await score_single_essay(
        essay_text="作文内容...",
        prompt=prompt,
        config=config
    )
    
    print(f"得分：{result['final_score']}/60")

asyncio.run(main())
```

## 6. 推荐模型

### 中文作文评分推荐

| 模型 | 大小 | 显存需求 | 特点 |
|------|------|----------|------|
| Qwen2-7B-Instruct | 7B | ~16GB | 平衡性能和速度 |
| Qwen2-14B-Instruct | 14B | ~32GB | 更好的理解能力 |
| Qwen2-72B-Instruct | 72B | ~150GB | 最佳性能 |
| ChatGLM3-6B | 6B | ~13GB | 轻量级选择 |

### OCR 识别推荐

| 模型 | 特点 |
|------|------|
| Qwen2-VL-7B-Instruct | 支持图文理解 |
| InternVL-Chat-V1.5 | 专业视觉模型 |

## 7. 性能优化

### GPU 内存优化

```bash
# 减少 GPU 内存使用
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B-Instruct \
    --gpu-memory-utilization 0.7 \
    --max-model-len 4096
```

### 量化加速

```bash
# 使用 INT8 量化
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B-Instruct \
    --quantization awq
```

### 批处理优化

```python
# 在配置中调整批处理大小
llm_client = create_llm_client(
    provider="vllm",
    base_url="http://localhost:8000",
    model="Qwen/Qwen2-7B-Instruct",
    max_new_tokens=2048,  # 减少生成长度
    num_beams=1  # 使用贪婪搜索而非 beam search
)
```

## 8. 常见问题

### Q1: 连接超时

```python
# 增加超时时间
llm_client = create_llm_client(
    provider="vllm",
    base_url="http://localhost:8000",
    model="Qwen/Qwen2-7B-Instruct",
    timeout=300  # 5分钟
)
```

### Q2: 显存不足

```bash
# 方案1：减少 max-model-len
--max-model-len 4096

# 方案2：使用更小的模型
--model Qwen/Qwen2-1.5B-Instruct

# 方案3：使用量化
--quantization awq
```

### Q3: 响应格式错误

检查 vLLM 版本是否支持 OpenAI 兼容 API：

```bash
pip install vllm --upgrade
```

### Q4: 多卡部署

```bash
# 使用多张 GPU
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-72B-Instruct \
    --tensor-parallel-size 4  # 使用4张GPU
```

## 9. 监控和日志

### 查看 vLLM 日志

```bash
# 启动时添加日志级别
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B-Instruct \
    --log-level debug
```

### 监控 GPU 使用

```bash
# 实时监控
watch -n 1 nvidia-smi
```

### 性能统计

```python
import time

start = time.time()
result = await scorer.score_essay(essay_text, prompt)
elapsed = time.time() - start

print(f"评分耗时：{elapsed:.2f}秒")
```

## 10. Docker 部署

### Dockerfile 示例

```dockerfile
FROM vllm/vllm-openai:latest

# 下载模型（可选）
RUN python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen2-7B-Instruct')"

# 启动服务
CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "Qwen/Qwen2-7B-Instruct", \
     "--host", "0.0.0.0", \
     "--port", "8000"]
```

### docker-compose.yml

```yaml
version: '3.8'

services:
  vllm-primary:
    image: vllm/vllm-openai:latest
    ports:
      - "8000:8000"
    command: >
      python -m vllm.entrypoints.openai.api_server
      --model Qwen/Qwen2-7B-Instruct
      --host 0.0.0.0
      --port 8000
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
  
  vllm-secondary:
    image: vllm/vllm-openai:latest
    ports:
      - "8001:8001"
    command: >
      python -m vllm.entrypoints.openai.api_server
      --model Qwen/Qwen2-7B-Instruct
      --host 0.0.0.0
      --port 8001
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

启动：

```bash
docker-compose up -d
```

## 11. 生产环境建议

1. **负载均衡**：使用 Nginx 或 HAProxy 进行负载均衡
2. **监控告警**：集成 Prometheus + Grafana
3. **日志收集**：使用 ELK 或 Loki
4. **自动重启**：使用 systemd 或 supervisor
5. **备份策略**：定期备份模型和配置

## 12. 参考资源

- [vLLM 官方文档](https://docs.vllm.ai/)
- [Qwen2 模型](https://huggingface.co/Qwen)
- [OpenAI API 规范](https://platform.openai.com/docs/api-reference)
