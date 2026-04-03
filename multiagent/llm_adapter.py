"""
LLM 适配器 - 支持多种 LLM 后端
"""

import json
from abc import ABC, abstractmethod
from typing import Optional
import httpx


class BaseLLMClient(ABC):
    """LLM 客户端基类"""
    
    @abstractmethod
    async def chat(self, system: str, user: str, temperature: float = 0.7) -> str:
        """发送聊天请求"""
        pass


class OpenAIClient(BaseLLMClient):
    """OpenAI API 客户端"""
    
    def __init__(self, api_key: str, model: str = "gpt-4", base_url: Optional[str] = None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url or "https://api.openai.com/v1"
        
    async def chat(self, system: str, user: str, temperature: float = 0.7) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user}
                    ],
                    "temperature": temperature,
                    "response_format": {"type": "json_object"}
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]


class QwenClient(BaseLLMClient):
    """通义千问 API 客户端"""
    
    def __init__(self, api_key: str, model: str = "qwen-plus"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://dashscope.aliyuncs.com/api/v1"
        
    async def chat(self, system: str, user: str, temperature: float = 0.7) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/services/aigc/text-generation/generation",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "input": {
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user}
                        ]
                    },
                    "parameters": {
                        "temperature": temperature,
                        "result_format": "message"
                    }
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["output"]["choices"][0]["message"]["content"]


class LocalLLMClient(BaseLLMClient):
    """本地 LLM 客户端（兼容 vLLM 格式）"""
    
    def __init__(
        self, 
        base_url: str = "http://localhost:8000/v1", 
        model: str = "local-model",
        timeout: int = 120,
        max_tokens: int = 4096,
        top_k: int = 15,
        top_p: float = 0.95,
        num_beams: int = 1
    ):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.top_p = top_p
        self.num_beams = num_beams
        
    async def chat(self, system: str, user: str, temperature: float = 0.7) -> str:
        """
        调用本地 vLLM 服务
        
        支持两种格式：
        1. OpenAI 兼容格式：/v1/chat/completions
        2. vLLM 原生格式：直接 POST 到根路径
        """
        # 合并 system 和 user 消息（某些模型不支持 system role）
        combined_message = f"{system}\n\n{user}"
        
        # 构建请求 payload（vLLM 格式）
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "num_beams": self.num_beams,
            "stream": False
        }
        
        timeout_config = httpx.Timeout(self.timeout, connect=10.0)
        
        try:
            async with httpx.AsyncClient(timeout=timeout_config) as client:
                # 尝试 OpenAI 兼容格式
                url = f"{self.base_url}/chat/completions"
                response = await client.post(url, json=payload)
                response.raise_for_status()
                
                data = response.json()
                
                # 解析响应
                if "choices" in data and len(data["choices"]) > 0:
                    return data["choices"][0]["message"]["content"]
                else:
                    raise ValueError("vLLM 返回格式错误：缺少 choices 字段")
                    
        except httpx.HTTPStatusError as e:
            # 如果失败，尝试简化的请求格式
            if e.response.status_code == 404:
                # 可能是不同的 API 端点
                try:
                    simple_payload = {
                        "prompt": combined_message,
                        "max_tokens": self.max_tokens,
                        "temperature": temperature,
                        "top_k": self.top_k,
                        "top_p": self.top_p
                    }
                    response = await client.post(self.base_url, json=simple_payload)
                    response.raise_for_status()
                    data = response.json()
                    return data.get("text", data.get("response", ""))
                except Exception:
                    pass
            
            raise Exception(f"vLLM API 错误: {e.response.status_code} - {e.response.text}")
        except httpx.TimeoutException:
            raise Exception(f"vLLM 请求超时（{self.timeout}秒）")
        except Exception as e:
            raise Exception(f"vLLM 调用失败: {str(e)}")


class VLLMClient(BaseLLMClient):
    """vLLM 专用客户端（针对 vLLM 服务优化）"""
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "default-model",
        timeout: int = 120,
        max_new_tokens: int = 4096,
        temperature: float = 0.7,
        top_k: int = 15,
        top_p: float = 0.95,
        num_beams: int = 1,
        repetition_penalty: float = 1.0
    ):
        """
        初始化 vLLM 客户端
        
        Args:
            base_url: vLLM 服务地址（不包含 /v1）
            model: 模型名称
            timeout: 超时时间（秒）
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数
            top_k: top_k 采样
            top_p: top_p 采样
            num_beams: beam search 数量
            repetition_penalty: 重复惩罚
        """
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.num_beams = num_beams
        self.repetition_penalty = repetition_penalty
        
    async def chat(self, system: str, user: str, temperature: Optional[float] = None) -> str:
        """
        调用 vLLM 服务
        
        Args:
            system: 系统提示词
            user: 用户消息
            temperature: 温度（可选，覆盖默认值）
        
        Returns:
            模型响应文本
        """
        # 使用传入的 temperature 或默认值
        temp = temperature if temperature is not None else self.temperature
        
        # 构建消息
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        
        # 构建 vLLM 请求 payload
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_new_tokens,
            "temperature": temp,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "num_beams": self.num_beams,
            "repetition_penalty": self.repetition_penalty,
            "stream": False
        }
        
        timeout_config = httpx.Timeout(self.timeout, connect=10.0)
        
        try:
            async with httpx.AsyncClient(timeout=timeout_config) as client:
                # vLLM 标准端点
                url = f"{self.base_url}/v1/chat/completions"
                
                response = await client.post(url, json=payload)
                response.raise_for_status()
                
                data = response.json()
                
                # 解析响应
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0]["message"]["content"]
                    return content.strip()
                else:
                    raise ValueError(f"vLLM 返回格式错误: {data}")
                    
        except httpx.TimeoutException:
            raise Exception(f"vLLM 请求超时（{self.timeout}秒），请检查服务是否正常")
        except httpx.HTTPStatusError as e:
            error_detail = e.response.text
            raise Exception(f"vLLM API 错误 [{e.response.status_code}]: {error_detail}")
        except httpx.ConnectError:
            raise Exception(f"无法连接到 vLLM 服务 ({self.base_url})，请检查服务是否启动")
        except Exception as e:
            raise Exception(f"vLLM 调用失败: {str(e)}")
    
    async def chat_with_json(self, system: str, user: str, temperature: Optional[float] = None) -> str:
        """
        调用 vLLM 并要求返回 JSON 格式
        
        某些模型支持 response_format 参数
        """
        temp = temperature if temperature is not None else self.temperature
        
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_new_tokens,
            "temperature": temp,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "num_beams": self.num_beams,
            "repetition_penalty": self.repetition_penalty,
            "stream": False,
            # 某些模型支持 JSON 模式
            # "response_format": {"type": "json_object"}
        }
        
        timeout_config = httpx.Timeout(self.timeout, connect=10.0)
        
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            url = f"{self.base_url}/v1/chat/completions"
            response = await client.post(url, json=payload)
            response.raise_for_status()
            
            data = response.json()
            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"].strip()
            else:
                raise ValueError(f"vLLM 返回格式错误: {data}")


def create_llm_client(
    provider: str = "vllm",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs
) -> BaseLLMClient:
    """
    创建 LLM 客户端工厂函数
    
    Args:
        provider: 提供商 ("openai", "qwen", "local", "vllm")
        api_key: API 密钥（vLLM 不需要）
        model: 模型名称
        base_url: API 基础 URL
        **kwargs: 其他参数（如 timeout, max_tokens 等）
    
    Returns:
        LLM 客户端实例
    
    Examples:
        # vLLM 本地服务
        client = create_llm_client(
            provider="vllm",
            base_url="http://localhost:8000",
            model="Qwen/Qwen2-7B-Instruct",
            timeout=120,
            max_new_tokens=4096
        )
        
        # OpenAI
        client = create_llm_client(
            provider="openai",
            api_key="sk-...",
            model="gpt-4"
        )
    """
    if provider == "vllm":
        return VLLMClient(
            base_url=base_url or "http://localhost:8000",
            model=model or "",
            timeout=kwargs.get("timeout", 120),
            max_new_tokens=kwargs.get("max_new_tokens", 4096),
            temperature=kwargs.get("temperature", 0.7),
            top_k=kwargs.get("top_k", 15),
            top_p=kwargs.get("top_p", 0.95),
            num_beams=kwargs.get("num_beams", 1),
            repetition_penalty=kwargs.get("repetition_penalty", 1.0)
        )
    elif provider == "openai":
        return OpenAIClient(
            api_key=api_key or "",
            model=model or "gpt-4",
            base_url=base_url
        )
    elif provider == "qwen":
        return QwenClient(
            api_key=api_key or "",
            model=model or "qwen-plus"
        )
    elif provider == "local":
        return LocalLLMClient(
            base_url=base_url or "http://localhost:8000/v1",
            model=model or "local-model",
            timeout=kwargs.get("timeout", 120),
            max_tokens=kwargs.get("max_tokens", 4096),
            top_k=kwargs.get("top_k", 15),
            top_p=kwargs.get("top_p", 0.95),
            num_beams=kwargs.get("num_beams", 1)
        )
    else:
        raise ValueError(f"不支持的 provider: {provider}。支持的选项: vllm, openai, qwen, local")
