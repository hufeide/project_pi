"""
多 Agent 协作作文评分系统
"""

from .essay_scoring_agents import (
    MultiAgentEssayScorer,
    EssayPrompt,
    OCRAgent,
    ContentAgent,
    LogicAgent,
    ExpressionAgent,
    ChiefJudgeAgent,
    ScoringReport,
    FinalReport,
    OCRResult
)

from .llm_adapter import (
    BaseLLMClient,
    OpenAIClient,
    QwenClient,
    LocalLLMClient,
    VLLMClient,
    create_llm_client
)

__version__ = "1.0.0"

__all__ = [
    # 主要类
    "MultiAgentEssayScorer",
    "EssayPrompt",
    
    # Agent 类
    "OCRAgent",
    "ContentAgent",
    "LogicAgent",
    "ExpressionAgent",
    "ChiefJudgeAgent",
    
    # 类型定义
    "ScoringReport",
    "FinalReport",
    "OCRResult",
    
    # LLM 客户端
    "BaseLLMClient",
    "OpenAIClient",
    "QwenClient",
    "LocalLLMClient",
    "VLLMClient",
    "create_llm_client",
]
