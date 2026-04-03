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
VLLM_URL_OCR = "http://192.168.1.212:10020/v1/chat/completions"
DEFAULT_MODEL_OCR = "" # 示例模型名

# Grader 1 配置
VLLM_URL_GRADE_1 = "http://192.168.1.210:9006/v1/chat/completions" # 假设 Grader 1 使用此 URL
DEFAULT_MODEL_GRADE_1 = "phi-4" # 示例模型名

# Grader 2 配置 (可修改为不同的 URL 或模型)
VLLM_URL_GRADE_2 = "http://192.168.1.212:9401/v1/chat/completions" # 假设 Grader 2 使用相同 URL 或修改
DEFAULT_MODEL_GRADE_2 = "" # 示例模型名或修改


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
# --------------------------------------------------------------------
# 并发控制配置 (新增)
# --------------------------------------------------------------------
# OCR 最大并发数：限制同时向 VLLM_OCR 发送的图片请求数
OCR_MAX_CONCURRENCY = 1

# Grader 1 最大并发数：限制同时向 VLLM_URL_GRADE_1 发送的评分请求数
GRADE_1_MAX_CONCURRENCY = 1
# Grader 2 最大并发数：限制同时向 VLLM_URL_GRADE_2 发送的评分请求数
GRADE_2_MAX_CONCURRENCY = 1

# 全局信号量（为每个 Grader 单独创建）
GRADE_SEMAPHORE_1 = asyncio.Semaphore(GRADE_1_MAX_CONCURRENCY)
GRADE_SEMAPHORE_2 = asyncio.Semaphore(GRADE_2_MAX_CONCURRENCY)


# --------------------------------------------------------------------
# 辅助函数（_single_image_ocr, call_vllm_ocr, call_vllm_grade, parse_string_to_json, build_rubric_prompt）
# --------------------------------------------------------------------

async def _single_image_ocr(image_b64: str, model: str = DEFAULT_MODEL_OCR, semaphore: asyncio.Semaphore = None) -> str:
    """ 
    异步调用 VLLM OCR 服务处理单个 Base64 图片，并使用信号量进行限流。
    """
    if semaphore:
        # 1. 尝试获取信号量，如果并发数已达上限，则在此等待
        await semaphore.acquire() 

    try:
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

def replace_marked_limits(text):
    pattern = r"(▲100字|▲200字|▲300字|▲400字|▲500字|▲600字|▲700字|▲800字|▲900字|▲1000字|▲1100字|▲1200字|▲1300字|▲1400字|△100字|△200字|△300字|△400字|△500字|△600字|△700字|△800字|△900字|△1000字|△1100字|△1200字|△1300字|△1400字|A100字|A200字|A300字|A400字|A500字|A600字|A700字|A800字|A900字|A1000字|A1100字|A1200字|A1300字|A1400字)"
    text = re.sub(pattern, '', text) 
    text = re.sub(r'\n{2,}', '\n', text)
    lines = text.splitlines()
    if lines:
        # 只处理第一行开头的数字+点+空格
        text = lines[0]
        text = re.sub(r'^\d+\.\s*', '', lines[0])
        # lines[0] = re.sub(r'<p>\s*\d+\.\s*</p>', '', lines[0], flags=re.IGNORECASE)
        new_pattern = r'<p>\s*\d+\.\s*.*?</p>'
        text = re.sub(new_pattern, '', text, flags=re.IGNORECASE)
        lines[0] = re.sub(r'^\n+', '', text)
    text = ''.join(lines)
    text = replace_spaces_in_prefix(text)
    return text




def replace_spaces_in_prefix(text: str, prefix_length: int = 15) -> str:
    """
    根据以下规则修改字符串前缀（N 个字符）：
    1. 特殊情况：如果整个字符串长度小于 20 且不包含空格，则在末尾添加换行符 (\n)。
    2. 如果前缀中不包含空格，则将前缀中第一个逗号或句号（中英文）替换为换行符 (\n)。
    3. 如果前缀中包含空格，则将前缀中的所有空格替换为换行符 (\n)。

    Args:
        text (str): 输入的字符串。
        prefix_length (int): 要处理的前缀长度（默认为 20）。

    Returns:
        str: 替换后的字符串。
    """
    # 条件1: 长度小于20
    text = text.replace("<p></p>","")
    is_short = len(text) < 20
    # 条件2: 不包含空格
    has_no_spaces = ' ' not in text
    
    # 优先处理整个文本都短且无空格的特殊情况
    if is_short and has_no_spaces:
        # 同时满足两个条件时，在末尾添加换行符
        return text + '\n'
    
    # 1. 确保要处理的长度不超过字符串本身的长度
    N = min(prefix_length, len(text))
    
    # 2. 提取前缀和后缀
    prefix = text[:N]
    suffix = text[N:]

    PUNCTUATION_CHARS = r".!?;\"'。！？；“”‘’"

    # 安全构造字符类（转义所有 regex 特殊符号）
    punct_class = re.escape(PUNCTUATION_CHARS)

    AUX_CLEANUP_PATTERN = rf"([^\s{punct_class}])\n(\S)"

    suffix = re.sub(AUX_CLEANUP_PATTERN, r"\1\2", suffix)
    # 检查前缀中是否不包含空格
    if (' ' not in prefix) and ("\n" not in prefix):
        match = re.search(r'([,.，。])', prefix)
        if match:
            # 找到第一个匹配的标点符号的索引和长度
            first_punct_index = match.start()
            punct_length = len(match.group(1))
            
            # 使用切片技术，确保只替换第一个找到的标点符号为换行符 (\n)
            modified_prefix = prefix[:first_punct_index] + '\n' + prefix[first_punct_index + punct_length:]
        else:
            # 前缀无空格也无标点，前缀保持不变
            modified_prefix = prefix
    else:
        # 3. 在前缀中执行替换操作：将所有空格替换为换行符
        modified_prefix = prefix.replace(' ', '\n')
    
    # 4. 拼接并返回结果
    result = modified_prefix + suffix
    
    return result

async def call_vllm_ocr(images_b64: List[str], output_file: str, model: str = DEFAULT_MODEL_OCR) -> str:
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
        task = _single_image_ocr(img_b64, model, semaphore)
        tasks.append(task)
        
    try:
        # 并发执行
        ordered_ocr_results = await asyncio.gather(*tasks)
        
    except RuntimeError as e:
        logger.info(f"并发 OCR 识别过程中发生错误: {e}")
        raise RuntimeError(f"并发 OCR 识别过程中发生错误")
        
    final_ocr_text = "".join(ordered_ocr_results)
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

async def call_vllm_grade(vllm_url: str, model_name: str, topic: str, scoring_scale: str, text: str, output_file: str, pointVoList: List[Dict[str, Any]], ref_essay: str, essay_type: str, grader_id: int = 1, semaphore: asyncio.Semaphore = None) -> Dict[str, Any]:
    """ 
    异步调用 VLLM 评分服务，支持失败后自动重试一次。
    """
    
    # 评分缓存文件名添加 grader_id
    score_file_base = os.path.basename(output_file).split(".")[0]
    score_file = os.path.join(os.path.dirname(output_file), f"score_{grader_id}_{score_file_base}.json")
    
    # --- 缓存读取逻辑 (保持不变) ---
    if os.path.isfile(score_file):
        try:
            with open(score_file, "r") as f:
                cached_data = json.load(f)
                score = cached_data.get("score") if isinstance(cached_data, dict) and "score" in cached_data else cached_data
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
            if essay_type == "1":
                PROMPT = build_rubric_prompt_org(topic=topic, scoring_scale=scoring_scale, essay=text, pointVoList=pointVoList)
            elif essay_type == "2":
                PROMPT = build_rubric_prompt_practical(topic=topic, scoring_scale=scoring_scale, essay=text, pointVoList=pointVoList, ref_essay=ref_essay)
            
            payload = {
                "model": model_name, 
                "messages": [
                    {"role": "user", "content": PROMPT}
                ],
                "temperature": 0.7,
                "max_tokens": 4096
            }
            
            # 使用 httpx 确保完全异步
            # 增加超时时间以应对 VLLM 可能的长时间推理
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
            # 假设 parse_string_to_json 负责解析 JSON 字符串
            score = parse_string_to_json(score_content)
            
            if score is None:
                # 模型返回了非 JSON 格式或解析失败，抛出错误以触发重试
                raise RuntimeError(f"vLLM score 响应格式错误: 解析为空或非JSON格式，原始内容：{score_content[:100]}...")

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


def build_rubric_prompt_org(topic: str, scoring_scale: str, essay: str, pointVoList: List[Dict[str, Any]], ref_essay = None) -> str:
    """ 自动封装通用的作文评分 Rubric 提示词。(优化版：跑题熔断机制) """
    
    total_score = sum([int(pointVo["pointScore"]) for pointVo in pointVoList])
    structure_score,content_score,language_score = [int(pointVo["pointScore"]) for pointVo in pointVoList]
    off_topic_cap = int(total_score/3)
    char_count = 700
    rubric = f"""
你是一名专业的中文作文评分专家（Expert Essay Grader）。
你的核心任务是：根据提供的评分标准，评估作文并以 JSON 格式输出结果。

## 🎯 任务背景与总分分配
**作文题目：{topic}**
**总分分配：{total_score}分** (内容 $({content_score})$ + 结构 $({structure_score})$ + 语言 $({language_score})$)

---

## 🛑 第一阶段：主题相关性（CRITICAL CHECK - 优先级最高）
**执行步骤：**
1. **提炼与概括：** 深入概括待评作文与**作文题目**及**作文意图**相关的核心内容和观点。
2. **相关性判断：** 严格判断作文内容是否与主题（{topic}）相关。

### 🚨 不相关判定（Off-Topic Protocol）
如果内容与主题**完全无关**：
* **分数限制：** 总分必须**严格限制在 {off_topic_cap} 分以内**。
* **分项压分：** 必须按比例同时压低**内容、结构、语言**的单项得分，确保三者之和等于最终的总分。
* **评语要求：** 必须在 `content_comment` 和 `comment` 字段中**明确且突出地**写出：“**【题外警告】因作文与题意严重不符/无关，已触发压分机制，降低总体分数。**”
* **例外：** 除非作文为空白，不要轻易给出 0 分。

### 🟢 相关性判定
如果作文内容与主题相关，则继续执行“第二阶段：字数与上限分值确定”。

---

## 📚 第二阶段：字数与分项评分（Scoring Rubric）

### 🔢 步骤 1: 根据字数确定总分上限 (Maximum Cap)
（当前作文总字数：{len(essay)}字。请忽略作文中的HTML标签，tags仅用于格式化，不计入字数统计。）

* **标准 1：** {char_count}字及以上，总上限设置为**{total_score}分**。
* **标准 2：** {char_count*4/5}字到{char_count}字，总上限设置为**{total_score*4/5}分**。
* **标准 3：** {char_count*3/5}字到{char_count*4/5}字，总上限设置为**{total_score*3/5}分**。
* **标准 4：** {char_count*2/5}字以内，总上限设置为**{total_score*2/5}分**。

### 📝 步骤 2: 根据评分细则和上限评分
在确定了**总分上限**后，请严格对照以下评分细则进行扣分评估，确保最终总分不超过该上限。
**评分细则：**
{scoring_scale}

---

## 🖊️ 第三阶段：评语撰写与逻辑量化

### 📝 评语要求
所有评语（包括 `content_comment`, `structure_comment`, `language_comment`, `comment`）必须**专业、客观且具有高度建设性**。
**标准格式：** **【主要亮点】** + **【存在问题】** + **【具体提升建议】**。

### 📊 量化逻辑说明（MUST Include）
给出分数时，必须在对应的评语中清晰解释：
1.  **等级判断：** 解释对应的等级（如 A/B/C/D）的依据。
2.  **量化逻辑：** 解释为什么给出这个具体分数（基于上限分值和评分细则，说明**主要的扣分点和扣分依据**）。

---

## ⚙️ 第四阶段：严格 JSON 输出要求（STRICT JSON Output）
请**严格**且**仅**以 JSON 格式输出，**不得包含**任何前言、解释、注释或额外文本。
**校验公式：** 'total_score' 必须等于 'content_score' + 'structure_score' + 'language_score'

    ---
    ## 📝 待评分作文
    请对以下作文（总字数{len(essay)}字）进行评分(注意：忽略作文中的html标签，tags只用来格式化作文，不参与评分)：
    {essay}
    ---
    """
    return rubric

def build_rubric_prompt_practical(topic: str, scoring_scale: str, essay: str, pointVoList: List[Dict[str, Any]], ref_essay: str) -> str:
    """ 自动封装通用的作文评分 Rubric 提示词。(优化版：跑题熔断机制) """
    
    total_score = sum([int(pointVo["pointScore"]) for pointVo in pointVoList])
    content_score,structure_score,language_score = [int(pointVo["pointScore"]) for pointVo in pointVoList]

    rubric = f"""
    你是一名**专业、客观**的中文作文评分专家（Expert Essay Grader）。
    你的核心任务是：根据提供的评分标准，评估作文并以 JSON 格式输出结果。

    ## 🎯 任务背景
    **作文题目：{topic}**
    **总分分配：{total_score}分** (内容{content_score} + 结构{structure_score} + 语言{language_score})
    **参考范文：**
    {ref_essay}
    ##常规评分标准（Scoring Rubric）
    {scoring_scale}

    ## 🖊️ 评语撰写要求
    所有评语必须专业且具有建设性，包含：[亮点] + [问题] + [提升建议]。
    
    ***核心指令：量化逻辑说明***
    给出分数时，必须在评语中解释：
    1. **等级判断：** (如 A/B/C/D)。
    2. **量化逻辑：** 为什么给这个具体分数（需解释扣分依据）。

    ## ⚙️ 输出格式要求（STRICT JSON Output）
    请**严格**以 JSON 格式输出，不得包含任何额外文本。
    **校验公式：** 'total_score' 必须等于 'content_score' + 'structure_score' + 'language_score'
    {{
     "content_score": "分数（数字）",
     "content_comment": "详细评语...",
     "structure_score": "分数（数字）",
     "structure_comment": "详细评语...",
     "language_score": "分数（数字）",
     "language_comment": "详细评语...",
     "total_score": "总分（数字）",
     "level": "A/B/C/D（等级）",
     "comment": "总评..."
    }}

    ---
    ## 📝 待评分作文
    请对以下作文（总字数{len(essay)}字）进行评分(注意：忽略作文中的html标签，tags只用来格式化作文，不参与评分)：
    {essay}
    ---
    """
    return rubric
# ==================== LangGraph 状态（保持不变） ====================
class State(BaseModel):
    images_b64: List[str] = []
    topic: str = ""
    scoring_scale: str = ""
    ocr_text: str = ""
    essay_type: str = ""
    ref_essay: str = ""
    # 拆分为 grade_1 和 grade_2
    grade_1: Dict[str, Any] | None = None
    grade_2: Dict[str, Any] | None = None
    pointVoList: List[Dict[str, Any]] = []
    output_file: str = ""

# OCR Node (修复: 改为 async def)
async def ocr_node(state: State):
    """异步 OCR 节点，由 LangGraph 调度到主事件循环。"""
    # OCR 节点的限流已在 call_vllm_ocr 内部实现
    text = await call_vllm_ocr(state.images_b64, state.output_file)
    return {"ocr_text": text}


# Grader Node 1 (修复: 改为 async def)
async def grade_node_1(state: State):
    """异步 Grader 1 节点，使用独立的信号量和配置。"""
    try:
        # 调用 call_vllm_grade 并传入 Grader 1 的独立配置和信号量
        res = await call_vllm_grade(
            vllm_url=VLLM_URL_GRADE_1,
            model_name=DEFAULT_MODEL_GRADE_1,
            topic=state.topic,
            scoring_scale=state.scoring_scale,
            text=state.ocr_text,
            output_file=state.output_file,
            pointVoList=state.pointVoList,
            ref_essay=state.ref_essay,
            essay_type=state.essay_type,
            grader_id=1,
            semaphore=GRADE_SEMAPHORE_1 # 传入 Grader 1 信号量
        )
        return {"grade_1": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader 1 (ID 1) 评分失败，但允许继续流程: {e}")
        return {"grade_1": None}


# Grader Node 2 (修复: 改为 async def)
async def grade_node_2(state: State):
    """异步 Grader 2 节点，使用独立的信号量和配置。"""
    try:
        # 调用 call_vllm_grade 并传入 Grader 2 的独立配置和信号量
        res = await call_vllm_grade(
            vllm_url=VLLM_URL_GRADE_2,
            model_name=DEFAULT_MODEL_GRADE_2,
            topic=state.topic,
            scoring_scale=state.scoring_scale,
            text=state.ocr_text,
            output_file=state.output_file,
            pointVoList=state.pointVoList,
            ref_essay=state.ref_essay,
            essay_type=state.essay_type,
            grader_id=2,
            semaphore=GRADE_SEMAPHORE_2 # 传入 Grader 2 信号量
        )
        return {"grade_2": res}
    except RuntimeError as e:
        # 捕获运行时错误，打印警告，并返回 None 结果，允许工作流继续
        print(f"⚠️ Grader 2 (ID 2) 评分失败，但允许继续流程: {e}")
        return {"grade_2": None}


# ==================== 构建工作流（并行结构，保持不变） ===================
graph = StateGraph(State)

graph.add_node("ocr", ocr_node)
graph.add_node("grade_1", grade_node_1)
graph.add_node("grade_2", grade_node_2)

graph.set_entry_point("ocr")

# 并行分支：OCR 完成后，Grade 1 和 Grade 2 同时启动
graph.add_edge("ocr", "grade_1")
graph.add_edge("ocr", "grade_2") 

# 隐式合并点：所有路径都指向 END
graph.add_edge("grade_1", END)
graph.add_edge("grade_2", END)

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
    ref_essay: Optional[str] = None
    essay_type: Any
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
        scoring_scale=request.scoringScale,
        ref_essay=request.ref_essay,
        essay_type=request.essay_type,
        pointVoList=request.pointVoList,
        output_file=output_file,
    )
    
    # 使用 ainvoke 运行异步工作流
    result = await workflow.ainvoke(init_state)

    # ----------------------------------------------------
    # 增加最终结果检查：确保至少有一个评分成功
    # ----------------------------------------------------
    is_grade_1_successful = result.get('grade_1') is not None
    is_grade_2_successful = result.get('grade_2') is not None

    if not is_grade_1_successful and not is_grade_2_successful:
        logger.info(f"两个评分节点均失败。无法生成有效评分结果。")
        raise HTTPException(
            status_code=500,
            detail="两个评分节点均失败。无法生成有效评分结果。"
        )

    # 最终输出包含两个评分结果
    output = {
        "ocr_text": result['ocr_text'],
        "grade_1": result['grade_1'], # 对应 State 中的 grade_1
        "grade_2": result['grade_2'], # 对应 State 中的 grade_2
        "topic": request.additionalAnswers,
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