"""
LangGraph 异步多节点工作流示例：
1. 第一步：识别手写图片（OCR）—— 调用 vLLM（多模态）
2. 第二步：对识别到的文本进行作文评分（Grader 1）—— 调用 vLLM（文本）
3. 第三步：对识别到的文本进行作文评分（Grader 2）—— 调用 vLLM（文本）

工作流结构：
[ OCRNode ]  →  [ GraderNode1 ]  →  [ GraderNode2 ]  →  [ END ]

提供 FastAPI 接口：
POST /ocr_then_grade
上传 1~3 张图像，返回：
{
  "ocr_text": "识别结果",
  "grade_1": { ... 作文评分 JSON ... },
  "grade_2": { ... 作文评分 JSON ... }
}

需要：pip install langgraph fastapi uvicorn pydantic
运行：uvicorn app:app --reload
"""
from pydantic import BaseModel
from typing import List, Optional
from minio import Minio
import os
from typing import List, Optional, Dict, Any, Union
import json
import base64
import requests
import io
import re
import httpx
import math
from typing import Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import asyncio
import sys
import logging
from langgraph.graph import START
from utilty_fun import replace_marked_limits,replace_spaces_in_prefix,diff_ratio_by_alignment,replace_prefix
from prompt_fun import build_rubric_prompt_org,build_rubric_prompt_practical,build_rubric_prompt_question_integrated,build_rubric_prompt_question,build_rubric_prompt_question_judge
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# --------------------------------------------------------------------
# 导入和配置
# --------------------------------------------------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# 假设 hu_function.py 存在
try:
    from hu_function import readpng_fun, load_config,detect_end_repeats_fixed
except ImportError:
    # 模拟缺失的依赖函数
    print("Warning: hu_function.py or its functions (readpng_fun, load_config) not found. Using placeholder functions.")
    def readpng_fun(*args, **kwargs): raise NotImplementedError("Placeholder for readpng_fun")
    def load_config(path): return {'data_source': {'minio': {'endpoint': '', 'access_key': '', 'secret_key': '', 'secure': False, 'bucket_name': ''}}}


# VLLM URL 配置
# VLLM URL 配置
VLLM_URL_OCR =  "http://192.168.1.212:10020/v1/chat/completions"
DEFAULT_MODEL_OCR = "" # 示例模型名

# Grader 1 配置
VLLM_URL_GRADE_1 = "http://192.168.1.212:9401/v1/chat/completions" # 假设 Grader 1 使用此 URL
DEFAULT_MODEL_GRADE_1 = "" # 示例模型名

# Grader 2 配置 (可修改为不同的 URL 或模型)
VLLM_URL_GRADE_2 = "http://192.168.1.212:9402/v1/chat/completions" # 假设 Grader 2 使用相同 URL 或修改
DEFAULT_MODEL_GRADE_2 = "" # 示例模型名或修改

VLLM_URL_GRADE_INTEGRATED_1 ="http://192.168.1.159:7021/v1/chat/completions"#"http://192.168.1.212:7020/v1/chat/completions"# "http://192.168.1.159:7030/v1/chat/completions" # 假设 Grader 2 使用相同 URL 或修改
VLLM_URL_GRADE_INTEGRATED_2 = "http://192.168.1.159:7022/v1/chat/completions"#"http://192.168.1.159:7031/v1/chat/completions" 
DEFAULT_MODEL_GRADE_INTEGRATED = "" # 示例模型名或修改

VLLM_URL_GRADE_JUDGE =  "http://192.168.1.212:9401/v1/chat/completions" 
DEFAULT_MODEL_GRADE_JUDGE = ""


ALLOWED_TAGS = [
    "br",      # 换行 (必需)
    "p",       # 段落 (必需)
]
ALLOWED_ATTRIBUTES = [
    "class",  # 保持，可能用于区分特殊格式的段落或文本
]
PROMPT_ENDING = """
Only use these tags {ALLOWED_TAGS}, and these attributes {ALLOWED_ATTRIBUTES}.

Guidelines:
* Text: join lines together properly into paragraphs using <p>...</p> tags.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
""".strip()
OCR_PROMPT = f"""
OCR this image with plain text content.

{PROMPT_ENDING}
""".strip()

OCR_PROMPT_question = f"""
/no_think 识别图片中的中文手写内容，只输出识别结果，不要解释，不要输出其他内容。
""".strip()
# --------------------------------------------------------------------
# 并发控制配置 (新增)
# --------------------------------------------------------------------
# OCR 最大并发数：限制同时向 VLLM_OCR 发送的图片请求数
OCR_MAX_CONCURRENCY = 2

# Grader 1 最大并发数：限制同时向 VLLM_URL_GRADE_1 发送的评分请求数
GRADE_1_MAX_CONCURRENCY = 2
# Grader 2 最大并发数：限制同时向 VLLM_URL_GRADE_2 发送的评分请求数
GRADE_2_MAX_CONCURRENCY = 2
INTEGRATED_MAX_CONCURRENCY = 2
JUDGE_MAX_CONCURRENCY = 2
# 全局信号量（为每个 Grader 单独创建）
GRADE_SEMAPHORE_1 = asyncio.Semaphore(GRADE_1_MAX_CONCURRENCY)
GRADE_SEMAPHORE_2 = asyncio.Semaphore(GRADE_2_MAX_CONCURRENCY)
INTEGRATED_SEMAPHORE = asyncio.Semaphore(INTEGRATED_MAX_CONCURRENCY)
JUDGE_SEMAPHORE = asyncio.Semaphore(JUDGE_MAX_CONCURRENCY)
# --------------------------------------------------------------------
# 辅助函数（_single_image_ocr, call_vllm_ocr, call_vllm_grade, parse_string_to_json, build_rubric_prompt）
# --------------------------------------------------------------------

async def _single_image_ocr(image_b64: str, model: str = DEFAULT_MODEL_OCR, semaphore: asyncio.Semaphore = None,essay_type: str = "1") -> str:
    """ 
    异步调用 VLLM OCR 服务处理单个 Base64 图片，并使用信号量进行限流。
    """
    if semaphore:
        # 1. 尝试获取信号量，如果并发数已达上限，则在此等待
        await semaphore.acquire() 

    try:
        if essay_type=="3":
            contents = [
            {"type": "text", "text": OCR_PROMPT_question}
        ]
        else:
            contents = [
            {"type": "text", "text": OCR_PROMPT}
        ]
        contents.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}" 
                }
            }
        )

        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": contents}],
            "max_new_tokens": 4096,
            "temperature": 0.3,
            "top_k": 15,
            "top_p": 0.95, 
            "num_beams": 3 
        }
        OCR_TIMEOUT = 20
        timeout_config = httpx.Timeout(OCR_TIMEOUT, connect=5.0) 
        
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            resp = await client.post(VLLM_URL_OCR, json=payload)
        
        resp.raise_for_status()
        
        response_data = resp.json()
        return response_data["choices"][0]["message"]["content"]
        
    except httpx.TimeoutException as e:
        raise RuntimeError(f"VLLM OCR 单图片请求超时 ({OCR_TIMEOUT}s)。")
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"VLLM OCR 失败: HTTP {e.response.status_code}")
    except httpx.RequestError as e:
        raise RuntimeError(f"VLLM OCR 请求失败")
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"VLLM OCR 响应格式错误: {e}")
    finally:
        # 2. 无论成功失败，必须释放信号量
        if semaphore:
            semaphore.release()

async def call_vllm_ocr(images_b64: List[str], output_file: str, model: str = DEFAULT_MODEL_OCR ,essay_type: str = 1) -> str:
    """ 
    异步调用 VLLM OCR 服务，使用信号量限制并发数量。
    """
    output_dir = os.path.dirname(output_file)
    output_name = os.path.basename(output_file)
    ocr_file = os.path.join(output_dir, "ocr_" + output_name)
    
    # 缓存检查
    if os.path.isfile(ocr_file):
        try:
            with open(ocr_file, "r") as f:
                ocr_text = json.load(f)["ocr_text"]
            return ocr_text
        except Exception as e:
            print(f"Warning: Failed to read or parse cache file ({ocr_file}): {e}. Calling API instead.")
            
    # **创建信号量**：限制最大并发数
    semaphore = asyncio.Semaphore(OCR_MAX_CONCURRENCY)

    tasks = []
    for img_b64 in images_b64:
        # 传递信号量
        task = _single_image_ocr(img_b64, model, semaphore,essay_type)
        tasks.append(task)
        
    try:
        # 并发执行
        ordered_ocr_results = await asyncio.gather(*tasks)
        
    except RuntimeError as e:
        logger.info(f"并发 OCR 识别过程中发生错误: {e}")
        raise RuntimeError(f"并发 OCR 识别过程中发生错误")
        
    final_ocr_text = "".join(ordered_ocr_results)
    if essay_type in ["1","2"]:
        final_ocr_text = replace_marked_limits(final_ocr_text)
    if detect_end_repeats_fixed(final_ocr_text[-30:]):
        raise logger.error(f"复读机")
    try:
        with open(ocr_file, "w") as f:
            json.dump({"ocr_text": final_ocr_text}, f, ensure_ascii=False, indent=2)
            
        return final_ocr_text
    except Exception as e:
        raise RuntimeError(f"写入 OCR 缓存或拼接结果失败")



MAX_RETRIES = 2  # 设置最大重试次数为 2 (即 1 次初始尝试 + 1 次重试)

async def call_vllm_grade(vision_mode ,state, vllm_url: str, model_name: str, grader_id: int = 1 , semaphore: asyncio.Semaphore = None) -> Dict[str, Any]:
    """ 
    异步调用 VLLM 评分服务，支持失败后自动重试一次。
    """
    topic=state.topic
    essay= state.ocr_text
    target_word = state.target_word
    essay_theme=state.essay_theme
    scoring_scale=state.scoring_scale
    total_score=state.total_score
    output_file=state.output_file
    pointVoList=state.pointVoList
    ref_essay=state.ref_essay
    essay_type=state.essay_type
    question_type=state.question_type
    # 评分缓存文件名添加 grader_id
    score_file_base = os.path.basename(output_file).split(".")[0]
    score_file = os.path.join(os.path.dirname(output_file), f"score_{grader_id}_{score_file_base}.json")
    
    # --- 缓存读取逻辑 (保持不变) ---
    if os.path.isfile(score_file):
        try:
            with open(score_file, "r") as f:
                cached_data = json.load(f)
                score = cached_data#.get("score") if isinstance(cached_data, dict) and "score" in cached_data else cached_data
            return score
        except Exception as e:
            # 记录缓存错误，继续执行 API 调用
            # logger.info(f"并发评分过程中发生错误: {e}") 
            print(f"Warning: Failed to read or parse cache file ({score_file}): {e}. Calling API instead.")

    # 1. **获取信号量**
    if semaphore:
        await semaphore.acquire() 

    # --- 重试循环开始 ---
    
    for attempt in range(MAX_RETRIES):
        last_exception = None
        try:
            # 准备 Prompt 和 Payload (与原始逻辑保持一致)
            total_score = int(total_score)
            if essay_type == "1":
                # structure_score,content_score,language_score = [int(pointVo["pointScore"]) for pointVo in pointVoList]
                # total_score = sum([int(pointVo["pointScore"]) for pointVo in pointVoList])
                content_score,structure_score = int(total_score/2),int(total_score/5)
                language_score = int(total_score - content_score- structure_score)

            elif essay_type == "2":
                content_score,structure_score = int(total_score/3)+1,int(total_score/3)
                language_score = int(total_score - content_score- structure_score)

            elif essay_type == "3" :
                content_score,structure_score = int(total_score/3)+1,int(total_score/3)
                language_score = int(total_score - content_score- structure_score)
            
            if grader_id!="INTEGRATED_1" and  grader_id!="INTEGRATED_2":
                if essay_type=="1":
                    builder_func = build_rubric_prompt_org
                elif essay_type=="2":
                    builder_func = build_rubric_prompt_practical
                elif essay_type=="3":
                    builder_func = build_rubric_prompt_question

            if (grader_id=="INTEGRATED_1" or grader_id=="INTEGRATED_2") and essay_type=="3":
                builder_func = build_rubric_prompt_question_integrated
            
            if grader_id=="judge" and essay_type=="3":
                builder_func = build_rubric_prompt_question_judge


            question_type = state.question_type
            # builder_func = PROMPT_BUILDERS.get(essay_type,question_type)
            if builder_func:
                PROMPT = builder_func(
                    topic= topic,
                    essay= essay,
                    essay_theme=essay_theme,
                    target_word=target_word,
                    total_score=total_score,        # 明确指定参数名
                    content_score=content_score,    # 明确指定参数名
                    structure_score=structure_score,  # 明确指定参数名
                    language_score=language_score,   # 明确指定参数名
                    ref_essay=ref_essay,
                    scoring_scale=scoring_scale,
                    state = state
                )
            else:
                raise ValueError(f"未知的 essay_type: {essay_type}")
             
            if vision_mode:
                contents = [{"type": "text", "text": PROMPT}]
                for img_b64 in state.images_b64:
                    contents.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                    })
                payload = {
                    "model": "",
                    "messages": [{"role": "user", "content": contents}],
                    "temperature": 0.4,
                    "top_p": 0.9,
                    "max_tokens": 1000,
                    "frequency_penalty": 0.8, 
                    "response_format": {"type": "json_object"},
                    "enable_thinking": {
                        "type": "disabled"
                    }
                }
            else:
                if len(PROMPT)<1000:
                    temp_limit = 0.2
                    budget_limit = 1000
                    max_tokens_limit = 3000
                    enable_thinking_ok = True
                elif len(PROMPT)>=1000:
                    temp_limit = 0.2
                    budget_limit = 2000
                    max_tokens_limit = 3500
                    enable_thinking_ok = False

                contents = [{"type": "text", "text": PROMPT}]
                payload = {
                    "model": "",
                    "messages": [{"role": "user", "content": contents}],
                    "temperature": temp_limit,
                    "top_p": 0.8,
                    "response_format": {"type": "json_object"},
                    "max_tokens": max_tokens_limit,
                    # # 核心修改：加入思维链参数
                    "chat_template_kwargs": {
                        "enable_thinking": enable_thinking_ok,
                        "thinking_budget": budget_limit 
                    },
                }
            # 使用 httpx 确保完全异步
            # 增加超时时间以应对 VLLM 可能的长时间推理
            # headers = {
            #     "Content-Type": "application/json",
            #     "Authorization": "Bearer " # vLLM 通常不需要校验，但需要占位符
            # }

            # response = requests.post(vllm_url, json=payload, headers=headers)
            timeout_setting = httpx.Timeout(60, connect=5.0) 
            
            async with httpx.AsyncClient(timeout=timeout_setting) as client:
                # 2. **发送请求**
                resp = await client.post(vllm_url, json=payload)

            if resp.status_code != 200:
                # HTTP 错误直接抛出，由外部捕获或在下一次循环中重试
                raise RuntimeError(
                    f"vLLM score 失败: HTTP {resp.status_code}, 详情: {resp.text}"
                )

            # 3. **解析响应**
            response_data = resp.json()
            score_content = response_data["choices"][0]["message"]["content"]
            score_content_reason = response_data["choices"][0]["message"]["reasoning_content"]
            # 假设 parse_string_to_json 负责解析 JSON 字符串
            # if grader_id=="judge" and (not enable_thinking_ok):
            #     score_content = score_content_reason
            #     score_content_reason = ""
            if score_content is None:
                print("❌ 错误：输入 json_string 为 None")

            score = parse_string_to_json(score_content)
            
            if score is None:
                # 模型返回了非 JSON 格式或解析失败，抛出错误以触发重试
                raise RuntimeError(f"vLLM score 响应格式错误: 解析为空或非JSON格式，原始内容：{score_content[:100]}...")
            score['content_reason'] = score_content_reason if score_content_reason is not None else ""
            # 4. **成功：写入缓存并返回**
            with open(score_file, "w") as f:
                json.dump(score, f, ensure_ascii=False, indent=2)
                
            return score
            
        except (httpx.RequestError, httpx.TimeoutException, RuntimeError, KeyError, ValueError) as e:
            last_exception = e
            # 检查是否还有重试机会
            if attempt < MAX_RETRIES - 1:
                # logger.warning(f"第 {attempt + 1} 次调用失败，正在重试... 错误: {e}")
                print(f"Warning: Attempt {attempt + 1} failed, retrying... Error: {e}")
                await asyncio.sleep(2 ** attempt)  # 简单指数回退等待
                continue # 进入下一次循环
            else:
                # 达到最大重试次数，跳出循环，在 finally 中抛出最后一次异常
                break
        finally:
            if semaphore:
                semaphore.release()
    # 如果所有重试都失败，抛出最后一次捕获的异常
    if last_exception:
        # 抛出最后一次捕获的异常，以便外部捕获并处理失败情况
        raise last_exception
    
    # 如果既没有成功返回也没有抛出异常 (理论上不应发生)，返回一个默认失败值
    return {"error": "All retries failed and no exception was explicitly raised."}

def parse_string_to_json(json_string):
    """ 将包含转义字符的 JSON 字符串解析为 Python 字典。 (保持不变) """
    try:
        score_data = json.loads(json_string)
        return score_data
    except json.JSONDecodeError as e:
        # print(f"❌ JSON 解析错误：{e}")
        # 尝试清理和解析常见的 LLM 输出错误，如多余的前言或尾部
        try:
            if json_string.strip().startswith("```json"):
                json_string = json_string.strip().strip("```json").strip("```")
                score_data = json.loads(json_string)
                # print("✅ JSON 解析成功（清理 Markdown 后）！")
                return score_data
            # 如果是纯文本，尝试查找第一个和最后一个大括号
            start = json_string.find('{')
            end = json_string.rfind('}')
            if start != -1 and end != -1:
                cleaned_string = json_string[start:end+1]
                score_data = json.loads(cleaned_string)
                print("✅ JSON 解析成功（清理多余文本后）！")
                return score_data

        except json.JSONDecodeError:
            print("❌ 尝试清理失败，返回 None。")
            return None
        return None


# def build_rubric_prompt_org(topic: str, scoring_scale: str, essay: str, pointVoList: List[Dict[str, Any]], ref_essay = None) -> str:

# ==================== LangGraph 状态（保持不变） ====================
class State(BaseModel):
    images_b64: List[str] = []
    topic: str = ""
    target_word: int = 700
    essay_theme: str = ""
    scoring_scale: str = ""
    total_score: float = 0
    ocr_text: str = ""
    essay_type: str = ""
    ref_essay: str = ""
    question_type:  str = "",
    # 拆分为 grade_1 和 grade_2
    grade_1: Dict[str, Any] | None = None
    grade_2: Dict[str, Any] | None = None
    grade_integrated_1: Dict[str, Any] | None = None
    grade_integrated_2: Dict[str, Any] | None = None
    grade_judged: Dict[str, Any] | None = None
    pointVoList: List[Dict[str, Any]] = []
    output_file: str = ""

# OCR Node (修复: 改为 async def)
async def ocr_node(state: State):
    """异步 OCR 节点，由 LangGraph 调度到主事件循环。"""
    # OCR 节点的限流已在 call_vllm_ocr 内部实现
    text = await call_vllm_ocr(state.images_b64, state.output_file, essay_type=state.essay_type)
    return {"ocr_text": text}


# Grader Node 1 (修复: 改为 async def)
async def grade_node_1(state: State):
    """异步 Grader 1 节点，使用独立的信号量和配置。"""
    try:

        # 调用 call_vllm_grade 并传入 Grader 1 的独立配置和信号量
        res = await call_vllm_grade(
            vision_mode=False,
            state=state,
            vllm_url=VLLM_URL_GRADE_1,
            model_name=DEFAULT_MODEL_GRADE_1,
            grader_id=1,
            semaphore=GRADE_SEMAPHORE_1 # 传入 Grader 1 信号量
        )
        return {"grade_1": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader 1 (ID 1) 评分失败，但允许继续流程: {e}")
        return {"grade_1": None}
async def grade_node_integrated_1(state: State):
    """异步 Grader Integrated 节点，使用独立的信号量和配置。"""
    try:
        if state.essay_type in ["1","2"]:
            return {"grade_integrated": None}
        # 调用 call_vllm_grade 并传入 Grader Integrated 的独立配置和信号量
        res = await call_vllm_grade(
            vision_mode=True,
            state=state,
            vllm_url=VLLM_URL_GRADE_INTEGRATED_1,
            model_name=DEFAULT_MODEL_GRADE_INTEGRATED,
            grader_id="INTEGRATED_1",
            semaphore=INTEGRATED_SEMAPHORE # 传入 Grader 1 信号量
        )
        return {"grade_integrated_1": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader Integrated (ID 1) 评分失败，但允许继续流程: {e}")
        return {"grade_integrated_1": None}
async def grade_node_integrated_2(state: State):
    """异步 Grader Integrated 节点，使用独立的信号量和配置。"""
    try:
        if state.essay_type in ["1","2"]:
            return {"grade_integrated": None}
        # 调用 call_vllm_grade 并传入 Grader Integrated 的独立配置和信号量
        res = await call_vllm_grade(
            vision_mode=True,
            state=state,
            vllm_url=VLLM_URL_GRADE_INTEGRATED_2,
            model_name=DEFAULT_MODEL_GRADE_INTEGRATED,
            grader_id="INTEGRATED_2",
            semaphore=INTEGRATED_SEMAPHORE # 传入 Grader 1 信号量
        )
        return {"grade_integrated_2": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader Integrated (ID 2) 评分失败，但允许继续流程: {e}")
        return {"grade_integrated_2": None}
# Grader Node 2 (修复: 改为 async def)
async def grade_node_2(state: State):
    """异步 Grader 2 节点，使用独立的信号量和配置。"""
    try:
        if state.essay_type=="3":
            return {"grade_2": None}
        # 调用 call_vllm_grade 并传入 Grader 2 的独立配置和信号量
        res = await call_vllm_grade(
            vision_mode=False,
            state=state,
            vllm_url=VLLM_URL_GRADE_2,
            model_name=DEFAULT_MODEL_GRADE_2,
            grader_id=2,
            semaphore=GRADE_SEMAPHORE_2 # 传入 Grader 2 信号量
        )
        return {"grade_2": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader 2 (ID 2) 评分失败，但允许继续流程: {e}")
        return {"grade_2": None}


async def grade_node_judge(state: State):
    """异步 Grader judge 节点，使用独立的信号量和配置。"""
    try:
        if state.essay_type in ["1","2"]:
            return {"grade_judged": None}
        # 调用 call_vllm_grade 并传入 Grader Integrated 的独立配置和信号量
        res = await call_vllm_grade(
            vision_mode=False,
            state=state,
            vllm_url=VLLM_URL_GRADE_JUDGE,
            model_name=DEFAULT_MODEL_GRADE_JUDGE,
            grader_id="judge",
            semaphore=JUDGE_SEMAPHORE # 传入 Grader 1 信号量
        )
        return {"grade_judged": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader grade_judged 评分失败，但允许继续流程: {e}")
        return {"grade_judged": None}

# ==================== 构建工作流（并行结构，保持不变） ===================
# ==================== 构建工作流（引入条件边优化版） ===================
from langgraph.graph import StateGraph, START, END

def should_judge(state: State):
    """
    只有在必要评分结果都 ready 的情况下，才判断是否进入仲裁。
    """

    # 1️⃣ 只对 essay_type == 3 的题目考虑仲裁
    if state.essay_type not in ["3"]:
        return "end"

    # 2️⃣ 判定关键评分是否已经完成（非空 + 有分数）
    if not state.grade_integrated_1 or not state.grade_integrated_2:
        # 尚未就绪，不做判断，直接结束（等待后续节点再次触发）
        return "end"

    s1 = state.grade_integrated_1.get("total_score")
    s2 = state.grade_integrated_2.get("total_score")

    if s1 is None or s2 is None:
        return "end"

    # 3️⃣ 分差阈值判断
    threshold = math.ceil(state.total_score * 0.15 * 2) / 2
    if abs(float(s1) - float(s2)) > threshold:
        return "continue_to_judge"

    return "end"

graph = StateGraph(State)

# 2. 添加所有节点

graph.add_node("grade_integrated_1", grade_node_integrated_1) 
graph.add_node("grade_integrated_2", grade_node_integrated_2)
graph.add_node("grade_judged", grade_node_judge) 

def sync_results_node(state: State):
    return {}

graph.add_node("sync_results", sync_results_node)
# 3. 设置并行入口
graph.add_edge(START, "grade_integrated_1") 
graph.add_edge(START, "grade_integrated_2") 


# ----------------------------------------------------------------
# 核心修改：使用条件边汇聚
# ----------------------------------------------------------------

graph.add_edge("grade_integrated_1", "sync_results")
graph.add_edge("grade_integrated_2", "sync_results")

# --- 在汇聚点之后，再进行条件判断 ---
graph.add_conditional_edges(
    "sync_results",   # 只有 1 和 integrated 都跑完了，才会执行这里
    should_judge,
    {
        "continue_to_judge": "grade_judged",
        "end": END
    }
)

graph.add_edge("grade_judged", END)

workflow = graph.compile()

# ==================== FastAPI 接口（修改：增加最终结果检查） ====================
app = FastAPI(title="LangGraph OCR + Dual Essay Grader Workflow")

@app.get("/health/")
async def health_check():
    return {"status": "ok"}

class Request(BaseModel):
    img_list: Optional[List[str]] = None
    additionalAnswers: Any
    scoringScale: Any
    total_score: float
    target_word: int
    essay_theme: str
    ref_essay: Optional[str] = None
    essay_type: Any
    question_type: str
    pointVoList: Any
    # 配置与输出
    config_path: Optional[str] = None
    method: str = "minio"                 # 默认值为 "folder"
    output_dir: Optional[str] = None

@app.post("/ocr_then_grade")
async def ocr_then_grade(request: Request):
    files = request.img_list
    def sort_by_last_two_chars(item: str) -> str:
        return int(item.split(".")[0].split("_")[-1])

    files = sorted(files, key=sort_by_last_two_chars)
    if len(files) == 0:
        raise HTTPException(400, "请上传至少 1 张图片")
    if len(files) > 4:
        raise HTTPException(400, "最多 4 张图片")
    
    CONFIG_FILE_NAME = request.config_path
    minio_config = load_config(CONFIG_FILE_NAME)['data_source']['minio']

    client = Minio(
        minio_config['endpoint'],
        access_key=minio_config['access_key'],
        secret_key=minio_config['secret_key'],
        secure=minio_config['secure']
    )
    images_b64 = []
    # 使用唯一的缓存文件路径，以便在写入最终结果时使用
    base_name = files[0].split("/")[-1].split(".")[0]
    output_dir_json = os.path.join(request.output_dir, "json")
    output_file = os.path.join(output_dir_json, f"{base_name}.json")
    os.makedirs(output_dir_json, exist_ok=True)

    # ----------------------------------------------------
    # 检查整体缓存（可选：如果文件存在，则跳过整个工作流）
    # ----------------------------------------------------
    if os.path.isfile(output_file):
        try:
            with open(output_file, "r") as f:
                output = json.load(f)
            return output
        except Exception:
            # 如果缓存文件损坏，继续执行工作流
            pass 

    for image_path in files:
        try:
            if request.method == "folder":
                img = readpng_fun(method="folder", file_path=image_path)
            elif request.method == "minio":
                img = readpng_fun(method="minio", client=client , object_name = image_path, bucket_name=minio_config['bucket_name'])
                buffered = io.BytesIO()
                img.save(buffered, format="PNG") 
                img_bytes = buffered.getvalue()
                img_base64_encoded = base64.b64encode(img_bytes).decode('utf-8')
            images_b64.append(img_base64_encoded)
        except Exception as e:
            # logging.error(f"Open image failed: {image_path}, {e}")
            raise HTTPException(500, f"打开或编码图片失败: {image_path}, 详情: {e}")

    init_state = State(
        images_b64=images_b64,
        topic=request.additionalAnswers,
        target_word = request.target_word,
        essay_theme = request.essay_theme,
        scoring_scale=request.scoringScale,
        total_score=request.total_score,
        ref_essay=request.ref_essay,
        essay_type=str(request.essay_type),
        question_type=str(request.question_type),
        pointVoList=request.pointVoList,
        output_file=output_file,
    )
    
    # 使用 ainvoke 运行异步工作流
    result = await workflow.ainvoke(init_state)

    # ----------------------------------------------------
    # has_res = any([
    #     result.get('grade_1'), 
    #     result.get('grade_2'), 
    #     result.get('grade_integrated')
    # ])
    # 检查逻辑：只要有一条链路跑通就行
    res_g1 = result.get('grade_integrated_1')
    res_int = result.get('grade_integrated_2')
    res_judge = result.get('grade_judged')

    if not res_g1 or not res_int:
        raise HTTPException(status_code=500, detail="所有基础评分链路均失败")
    # 最终输出包含两个评分结果
    if init_state.essay_type in ["3"]:
        diff_ratio, diff_count = diff_ratio_by_alignment(
            replace_prefix(result['grade_integrated_1'].get('transcribed_essay', ''),type = 2),
            replace_prefix(result['grade_integrated_2'].get('transcribed_essay', ''),type = 2),
        )

        if res_judge is None:
            grade_judged_dict = {}
            grade_judged_dict['comment'] = result['grade_integrated_1']['comment']
            grade_judged_dict['total_score'] = (result['grade_integrated_1']['total_score']+result['grade_integrated_2']['total_score'])/2.0
            grade_judged_dict['final_transcribed_essay'] = result['grade_integrated_1'].get('transcribed_essay', '')
        else:
            grade_judged_dict = res_judge
        output = {
            "ocr_text": result['grade_integrated_1'].get('transcribed_essay', ''),
            "ocr_text_integrated": result['grade_integrated_2'].get('transcribed_essay', ''),
            "ocr_text_judged": grade_judged_dict['final_transcribed_essay'],
            "diff_ratio": round(diff_ratio,3),
            "diff_count": diff_count,
            "total_score": grade_judged_dict.get('total_score', ""),
            "grade_1": result['grade_integrated_1'], # 对应 State 中的 grade_1
            "grade_2": result['grade_integrated_2'], # 对应 State 中的 grade_2
            "grade_judged": grade_judged_dict, # 返回新模型结果
            "topic": request.additionalAnswers,
            "essay_theme": request.essay_theme,
            "scoring_scale": request.scoringScale,
            "output_file": output_file,
            "pointVoList": request.pointVoList,
        }
    else:
        output = {
            "ocr_text": result['ocr_text'],
            "ocr_text_integrated": result['grade_integrated'].get('transcribed_essay', ''),
            "diff_ratio": 0,
            "grade_1": result['grade_1'], # 对应 State 中的 grade_1
            "grade_2": result['grade_2'], # 对应 State 中的 grade_2
            "topic": request.additionalAnswers,
            "essay_theme": request.essay_theme,
            "scoring_scale": request.scoringScale,
            "output_file": output_file,
            "pointVoList": request.pointVoList,
        }
    
    # 写入最终结果缓存
    with open(output_file, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        
    return output

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8011)