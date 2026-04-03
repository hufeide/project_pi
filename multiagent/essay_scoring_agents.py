"""
多 Agent 协作作文评分系统
架构：专家圆桌会议 + 主考官决策模式
"""

import json
import base64
from typing import Dict, List, Optional, TypedDict, Union
from dataclasses import dataclass
from pathlib import Path
import asyncio
import httpx
import os
import re
import io
from PIL import Image
from minio import Minio
from functools import partial
def readpng_fun(method: str, file_path: str = None, client: Minio = None, object_name: str = None, bucket_name: str = None) -> Image.Image:
    """
    根据method参数，从本地文件夹或MinIO服务器读取图片。

    Args:
        method (str): "folder" 或 "minio"。
        file_path (str, optional): 当method为"folder"时，图片的本地路径。
        client (Minio, optional): MinIO客户端对象。
        object_name (str, optional): 当method为"minio"时，MinIO中的对象名。
        bucket_name (str, optional): 当method为"minio"时，MinIO中的桶名。

    Returns:
        Image.Image: PIL Image对象。
    """
    if method == "folder":
        if not file_path:
            raise ValueError("file_path cannot be None when method is 'folder'")
        img = Image.open(file_path)
        return img
    elif method == "minio":
        if not all([client, object_name, bucket_name]):
            raise ValueError("client, object_name, and bucket_name cannot be None when method is 'minio'")
        try:
            response = client.get_object(bucket_name, object_name)
            img = Image.open(io.BytesIO(response.read()))  
        finally:
            response.close()
            response.release_conn()
        return img
    else:
        raise ValueError("Invalid method. Must be 'folder' or 'minio'")
def parse_llm_response(response: str, agent_name: str):
    """
    通用的 LLM 响应解析函数
    
    Args:
        response: LLM 的原始响应
        agent_name: Agent 名称
        max_score: 该 Agent 的最大分数
    
    Returns:
        解析后的评分报告，如果解析失败返回失败标记
    """
    
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass
    
    json_string = response.strip()
    try:
        # 尝试清理 Markdown 格式
        
        if json_string.startswith("```json"):
            json_string = json_string.strip("```json").strip("```")
            score_data = json.loads(json_string)
            print("✅ JSON 解析成功（清理 Markdown 后）！")
            return score_data
    
    except json.JSONDecodeError:
        pass
    try:
        # 尝试提取 JSON 部分
        start = json_string.find('{')
        end = json_string.rfind('}')
        if start != -1 and end != -1:
            cleaned_string = json_string[start:end+1]
            score_data = json.loads(cleaned_string)
            print("✅ JSON 解析成功（清理多余文本后）！")
            return score_data
        else:
            raise ValueError(f"{agent_name}解析失败，经过重试后仍无法获得有效评分")
    except Exception as e:
        raise ValueError(f"{agent_name}解析失败，经过重试后仍无法获得有效评分")
        # return {"comments": "解析失败"}


class ScoringReport(TypedDict):
    """评分报告结构"""
    score: float
    max_score: float
    comments: str
    key_points: List[str]
    agent_name: str


class FinalReport(TypedDict):
    """最终评分报告"""
    final_score: float
    max_score: float
    content_score: float
    structure_score: float
    expression_score: float
    adjustment_reason: str
    final_comments: str
    detailed_reports: Dict[str, ScoringReport]


@dataclass
class EssayPrompt:
    """作文题目"""
    title: str
    requirements: str
    word_limit: Optional[int] = None


class OCRResult(TypedDict):
    """OCR 识别结果"""
    text: str
    confidence: Optional[float]
    error: Optional[str]

def detect_end_repeats_fixed(text, N_grams=[2, 3, 4, 5, 6], min_repeats=4):
    """
    修改版：在检测前移除所有空格和标点符号，专注于内容序列的重复。
    
    参数:
        text (str): 待检测的文本，通常是模型的输出。
        N_grams (list): 要检测的 N-gram 长度列表。
        min_repeats (int): 最小连续重复次数。
    """
    if not text or min_repeats < 2:
        return {}

    results = {}
    
    # --- 关键修改：移除所有标点符号和空格 ---
    # 匹配中文标点符号和英文标点符号，并替换为空字符串
    # \s+ 匹配一个或多个空格
    cleaned_text = re.sub(r'[^\w\s]', '', text) # 移除所有非字母数字和非空白符的字符
    cleaned_text = re.sub(r'\s+', '', cleaned_text) # 移除所有空白符 (包括空格、换行等)
    # 最终结果：只保留连续的汉字/字母/数字
    
    L = len(cleaned_text)

    # 循环检测指定的 N-gram 长度
    for N in N_grams:
        min_len_required = N * min_repeats

        if L < min_len_required:
            continue

        # 1. 确定我们要检测的“重复块”
        potential_repeat_seq = cleaned_text[L - N:]

        # 2. 从末尾向前检查，看这个序列重复了多少次
        repeat_count = 0
        current_end_index = L
        
        while current_end_index >= N:
            start_index = current_end_index - N
            current_block = cleaned_text[start_index : current_end_index]
            
            if current_block == potential_repeat_seq:
                repeat_count += 1
                current_end_index -= N  # 继续向前检查
            else:
                break # 重复中断，退出检查

        # 3. 记录结果
        if repeat_count >= min_repeats:
            results[N] = {
                "重复序列": potential_repeat_seq,
                "连续次数": repeat_count,
                "出现在清理后的文本末尾": f"共 {N * repeat_count} 个字符"
            }
    if len(results) > 0:
        return True
    return False

class OCRAgent:
    """OCR 识别 Agent - 用于识别手写作文图片"""
    
    def __init__(self, vllm_url: str, model: str = "default-ocr-model",output_dir = None,method ="folder",config = None):
        self.vllm_url = vllm_url
        self.model = model
        self.name = "OCR识别专家"
        self.ocr_timeout = 20
        self.output_dir = output_dir
        self.method = method
        self.config = config
        
    def get_ocr_prompt(self) -> str:
        """获取 OCR 识别的 Prompt"""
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
        return OCR_PROMPT
#         return """请仔细识别图片中的手写作文内容。

# # 识别要求
# 1. 准确识别所有文字，包括标题、正文、标点符号
# 2. 保持原文的段落结构和换行
# 3. 对于难以辨认的字，用 [?] 标记
# 4. 如果有涂改或删除的内容，忽略不识别
# 5. 保持原文的书写顺序

# # 输出格式
# 直接输出识别的文本内容，不要添加任何说明或注释。
# """
    def replace_marked_limits(self,text):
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
        text = self.replace_spaces_in_prefix(text)
        return text

    def replace_spaces_in_prefix(self,text: str, prefix_length: int = 15) -> str:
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
    def _get_minio_client(self) -> Minio:
        """获取 Minio 客户端实例（同步）"""
        minio_config = self.config['data_source']['minio']
        client = Minio(
            minio_config['endpoint'],
            access_key=minio_config['access_key'],
            secret_key=minio_config['secret_key'],
            secure=minio_config['secure']
        )
        return client
    async def _encode_image(self, image_path: str) -> str:
        """将图片编码为 base64"""

        if self.method == "folder":
            # 1. 处理本地文件：将阻塞的文件读取操作转移到线程池
            try:
                # 使用 partial 预设参数，并使用 asyncio.to_thread 执行阻塞 I/O
                # 这种方法避免了直接在主线程中执行 open/read
                loop = asyncio.get_event_loop()
                
                # 阻塞的文件读取函数
                def blocking_file_read(path):
                    with open(path, "rb") as image_file:
                        return base64.b64encode(image_file.read()).decode('utf-8')

                return await loop.run_in_executor(None, blocking_file_read, image_path)

            except FileNotFoundError:
                raise FileNotFoundError(f"本地文件未找到：{image_path}")
            except Exception as e:
                raise IOError(f"本地文件编码失败：{e}")
                
        elif self.method == "minio":
            # 2. 处理 Minio 存储：将 Minio 客户端操作转移到线程池
            minio_config = self.config['data_source']['minio']
            
            # 使用 functools.partial 预设参数，并定义 Minio 操作的同步函数
            def blocking_minio_operation(image_obj_name, bucket_name):
                client = self._get_minio_client() # 在线程中创建客户端实例
                
                # 假设 readpng_fun 是同步的，并且返回一个 PIL Image 对象
                img = readpng_fun(method="minio", client=client, 
                                  object_name=image_obj_name, 
                                  bucket_name=bucket_name)
                                  
                buffered = io.BytesIO()
                img.save(buffered, format="PNG") 
                img_bytes = buffered.getvalue()
                return base64.b64encode(img_bytes).decode('utf-8')

            try:
                # 异步等待线程池中的同步操作结果
                func = partial(blocking_minio_operation, image_path, minio_config['bucket_name'])
                return await asyncio.to_thread(func) 
                
            except Exception as e:
                # Minio 相关的连接或读取错误
                raise ConnectionError(f"Minio 文件读取或编码失败：{e}")

        else:
            # 3. 未知的获取方法
            raise ValueError(f"不支持的图片获取方法：{self.method}。请使用 'folder' 或 'minio'。")

    async def recognize_from_file(self, image_path: str) -> OCRResult:
        """从图片文件识别作文"""
        try:
            image_b64 = await self._encode_image(image_path) 
            
            # 假设 self.recognize_from_base64 遵循返回 OCRResult 字典的约定
            result = await self.recognize_from_base64(image_b64)
            
            return result
        except Exception as e:
            raise ValueError(f"OCR 识别失败：{e}")
    
    async def recognize_from_base64(self, image_b64: str) -> OCRResult:
        """从 base64 编码的图片识别作文"""
        try:
            # 构建请求内容
            contents = [
                {"type": "text", "text": self.get_ocr_prompt()},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                }
            ]
            
            # 构建请求 payload
            payload: Dict[str, any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": contents}],
                "max_new_tokens": 4096,
                "temperature": 0.3,
                "top_k": 15,
                "top_p": 0.95,
                "num_beams": 3
            }
            # import requests
            # API_KEY = ""
            # headers = {
            #     "Content-Type": "application/json",
            #     "Authorization": f"Bearer {API_KEY}" # 某些 API 使用 Header 授权
            # }
            
            # response = requests.post(self.vllm_url, headers=headers, json=payload)
            
            # 发送请求
            timeout_config = httpx.Timeout(self.ocr_timeout, connect=5.0)
            async with httpx.AsyncClient(timeout=timeout_config) as client:
                resp = await client.post(self.vllm_url, json=payload)
                resp.raise_for_status()
                
                result = resp.json()
                
                # 提取识别文本
                if "choices" in result and len(result["choices"]) > 0:
                    text = result["choices"][0]["message"]["content"]
                    text = self.replace_marked_limits(text).strip()
                    return {
                        "text": text,
                        "confidence": None,  # 如果 API 返回置信度，可以在这里提取
                        "error": None
                    }
                else:
                    return {
                        "text": "",
                        "confidence": None,
                        "error": "OCR 返回结果格式错误"
                    }
                    
        except httpx.TimeoutException:
            return {
                "text": "",
                "confidence": None,
                "error": f"OCR 识别超时（{self.ocr_timeout}秒）"
            }
        except httpx.HTTPStatusError as e:
            return {
                "text": "",
                "confidence": None,
                "error": f"OCR API 错误: {e.response.status_code}"
            }
        except Exception as e:
            return {
                "text": "",
                "confidence": None,
                "error": f"OCR 识别失败: {str(e)}"
            }
    
    async def recognize_from_multiple_images(self, image_paths: List[str]) -> OCRResult:
        """识别多页作文（多张图片）"""

        errors = [] 

        output_name = os.path.basename(image_paths[0]).rsplit(".",1)[0] + ".json"
        ocr_file = os.path.join(self.output_dir, "ocr_" + output_name)
        
        # 缓存检查
        if os.path.isfile(ocr_file):
            try:
                with open(ocr_file, "r") as f:
                    ocr_text = json.load(f)["ocr_text"]
                return {
                    "text": ocr_text,
                    "confidence": None,
                    "error": "; ".join(errors) if errors else None
                }
            except Exception as e:
                print(f"Warning: Failed to read or parse cache file ({ocr_file}): {e}. Calling API instead.")
        
        tasks = []
        
        for i, image_path in enumerate(image_paths):
            # ❗ 关键：创建 coroutine，但不立即 await
            # 任务被添加到列表中，其顺序与 image_paths 列表的顺序一致
            print(f"   ➕ 创建任务：识别第 {i+1}/{len(image_paths)} 页...")
            tasks.append(self.recognize_from_file(image_path))

        # 2. 并发执行所有任务
        # asyncio.gather 保证返回的结果 (all_results) 顺序与 tasks 列表的顺序一致
        all_results = await asyncio.gather(*tasks)
        
        # 3. 按顺序处理结果
        results = [] # 存储成功识别的文本，顺序与 image_paths 一致
        errors = []
        
        for i, result in enumerate(all_results):
            # 因为 all_results 是按顺序返回的，所以索引 i 仍然对应第 i+1 页
            
            if result.get("error"):
                errors.append(f"第{i+1}页: {result['error']}")
            else:
                # 结果以正确的顺序被添加到 results 列表中
                results.append(result.get("text", ""))
                
        
        # 合并所有页面的文本
        combined_text = "\n\n".join(results)
        combined_text = self.replace_marked_limits(combined_text)
        if detect_end_repeats_fixed(combined_text[-30:]):
            raise logger.error(f"复读机")
        
        with open(ocr_file, "w") as f:
            json.dump({"ocr_text": combined_text}, f, ensure_ascii=False, indent=2)

        return {
            "text": combined_text,
            "confidence": None,
            "error": "; ".join(errors) if errors else None
        }


class ContentAgent:
    """内容与立意专家 Agent"""
    
    def __init__(self, llm_client, max_score,target_word):
        self.llm_client = llm_client
        self.name = "内容与立意专家"
        self.max_score = max_score # 核心分值
        self.target_word = target_word

    def get_system_prompt(self) -> str:
        # 基于 max_score 计算各档位分数
        max_score = self.max_score
        
        # 假设三个评分维度平分总分
        dim_score = max_score // 3
        
        # 评分标准比例计算 (基于 24 分制: 22-24, 18-21, 14-17, 10-13, 0-9)
        score_highest_min = int(max_score * 0.92)  # 24 * 0.92 ≈ 22
        score_high_min = int(max_score * 0.75)     # 24 * 0.75 = 18
        score_medium_min = int(max_score * 0.58)   # 24 * 0.58 ≈ 14
        score_low_min = int(max_score * 0.42)      # 24 * 0.42 ≈ 10
        score_lowest_max = score_low_min - 1       # 9
        
        # 确保 A 级最低分不会大于总分
        if score_highest_min >= max_score:
            score_highest_min = max_score - 1
        
        # 确保 dim_score 不为零（虽然在实际应用中不太可能）
        if dim_score == 0:
            dim_score = 1
            
        # 基于 dim_score 计算子维度细则的分数区间
        dim_high_min = int(dim_score * 0.875)  # 8分的7分
        dim_mid_high_min = int(dim_score * 0.625) # 8分的5分
        dim_mid_low_min = int(dim_score * 0.375) # 8分的3分
        
        return f"""# Role
你是一位资深的语文教育专家，专注于作文内容与立意评估。

# 职责
你只负责评估作文的内容质量，忽略错别字、语病和文采问题。

# 评分维度（满分{max_score}分）
1. **主题切合度**（0-{dim_score}分）：是否紧扣题目要求，有无跑题
2. **立意深度**（0-{dim_score}分）：思想是否深刻，见解是否独到
3. **素材质量**（0-{dim_score}分）：事例是否恰当，论据是否充分

# 评分标准
- {score_highest_min}-{max_score}分：立意深刻新颖，紧扣主题，素材典型充实
- {score_high_min}-{score_highest_min - 1}分：立意明确，切合题意，素材较充实
- {score_medium_min}-{score_high_min - 1}分：立意基本明确，基本切题，素材一般
- {score_low_min}-{score_medium_min - 1}分：立意不够明确，偏离题意，素材单薄
- 0-{score_lowest_max}分：严重跑题或立意不当

# 细化评分规则（帮助量化每个子维度）
## 1. 主题切合度 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 紧扣题目，观点明确，对材料的理解**精准且全面**。
- **{dim_mid_high_min}-{dim_high_min - 1}分：** 切合题意，观点清晰，对材料的理解**基本准确**。
- **{dim_mid_low_min}-{dim_mid_high_min - 1}分：** 基本切题，观点不够集中，存在**局部游离**。
- **0-{dim_mid_low_min - 1}分：** 严重偏题或跑题，与题目要求**关联性极低**。

## 2. 立意深度 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 见解深刻，超越一般认知，具有**哲学或人文高度**。
- **{dim_mid_high_min}-{dim_high_min - 1}分：** 见解较深刻，能够辩证分析，有**独立思考的价值**。
- **{dim_mid_low_min}-{dim_mid_high_min - 1}分：** 立意平泛，停留在表面或大众观点，**缺乏新意**。
- **0-{dim_mid_low_min - 1}分：** 立意消极或不当，**思想导向错误**。

## 3. 素材质量 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 素材**新颖典型**，运用贴切，论据**充分且有力**。
- **{dim_mid_high_min}-{dim_high_min - 1}分：** 素材较为**充实**，运用恰当，能够支撑观点。
- **{dim_mid_low_min}-{dim_mid_high_min - 1}分：** 素材**陈旧单薄**，论据不足，或与论点**结合生硬**。
- **0-{dim_mid_low_min - 1}分：** 几乎无素材支撑，或素材**错误百出**。

# 一票否决
- 如果作文**严重跑题**或**三观不正**，必须在评语中明确标注"【一票否决】"

# Output Format (JSON)
{{
 "score": 0,
 "max_score": {max_score},
 "comments": "整体评价...",
 "key_points": ["要点1", "要点2"],
 "agent_name": "{self.name}"
}}
"""
    
    async def evaluate(self, essay_text: str, prompt: EssayPrompt) -> ScoringReport:
        """评估作文内容"""
        char_count = len(essay_text)
        max_score = self.max_score
        target_word = self.target_word
        # 计算标准分数上下限
        max_cap_80 = max_score * 4 // 5
        max_cap_60 = max_score * 3 // 5
        max_cap_40 = max_score * 2 // 5
        
        # 计算字数区间
        word_80 = target_word * 4 // 5
        word_60 = target_word * 3 // 5
        word_40 = target_word * 2 // 5
        
        # 计算标准 4 的线性分界点
        linear_cap_start = max_cap_40 # 标准 4 开始线性降低的上限分数
        linear_word_end = target_word * 1 // 5 # 标准 4 线性降低到 0 分的字数终点 (例如 target_word/5)
        user_message = f"""# 作文题目
{prompt.title}

# 题目要求
{prompt.requirements}

### 评分限制：字数总分上限 (Maximum Cap)

**（当前作文总字数：${char_count}$字。请忽略作文中的HTML标签，tags仅用于格式化，不计入字数统计。）**

* **目标字数：** ${target_word}$ 字
* **满分：** ${max_score}$ 分

请根据以下字数标准，确定一个**总分上限 (Maximum Cap)**，并确保最终评分**不得超过此上限**。

| 字数区间 (Word Count) | 占目标字数比例 (Proportion) | 总分上限 (Maximum Cap) |
| :--- | :--- | :--- |
| $\geq {target_word}$ 字 | 100% 及以上 | **{max_score}分** |
| $\geq {word_80}$ 字 ($\geq 80\%$) | 80% 到 100% | **{max_cap_80}分** |
| $\geq {word_60}$ 字 ($\geq 60\%$) | 60% 到 80% | **{max_cap_60}分** |
| $\geq {word_40}$ 字 ($\geq 40\%$) | 40% 到 60% | **{max_cap_40}分** |
| **不足 40% 字数 (< {word_40}字)** | 0% 到 40% | **线性确定上限** |

> **线性确定上限规则（字数不足 40% 时）：**
> * 字数在 ${word_40}$ 字到 ${linear_word_end}$ 字之间时，上限分数从 ${linear_cap_start}$ 分线性降低到 $\approx {max_score*1/10}$ 分。
> * 字数不足 ${linear_word_end}$ 字时，上限分数不得超过 $\approx {max_score*1/10}$ 分（视为凑字）。

---
# 学生作文(该作文字数{len(essay_text)}):
{essay_text}

请严格按照你的职责，只评估内容与立意，输出 JSON 格式的评分报告。
"""
        
        # 第一次尝试
        # response = await self._call_llm(user_message)
        # result = self._parse_response(response)
        
        max_retries = 2  # 总共 1 次初次尝试 + 1 次重试

        for attempt in range(max_retries):
            try:
                response = await self._call_llm(user_message)
                
                # 假设 _parse_response 在解析成功时返回字典，失败时抛出异常
                result = self._parse_response(response) 
                
                # 如果成功，跳出循环
                break  
                
            except Exception as e:
                # 捕获解析异常或其他调用异常
                if attempt < max_retries - 1:
                    print(f"  ⚠️  {self.name} 第{attempt + 1}次失败（异常：{type(e).__name__}），正在重试...")
                    # 继续下一次循环进行重试
                else:
                    # 最后一次尝试仍失败，进入异常处理块（与下面的 except 块功能重叠，但代码更清晰）
                    print(f"  ❌  {self.name} 解析失败，经过重试后仍无法获得有效评分。")
                    
                    # 在循环内部重新抛出或处理异常
                    # 重新抛出异常，让外部的 try/except 捕获，并返回容错报告
                    raise ValueError(f"{self.name}解析失败，经过重试后仍无法获得有效评分") from e
        
        return result
    
    async def _call_llm(self, message: str) -> str:
        """调用 LLM（需要根据实际 LLM 客户端实现）"""
        # 这里需要替换为实际的 LLM 调用
        # 示例：response = await self.llm_client.chat(system=self.get_system_prompt(), user=message)
        raise NotImplementedError("需要实现 LLM 调用逻辑")
    
    def _parse_response(self, response: str) -> ScoringReport:
        """解析 LLM 响应"""
        return parse_llm_response(response, self.name)


class LogicAgent:
    """逻辑与结构专家 Agent"""
    
    def __init__(self, llm_client, max_score,target_word):
        self.llm_client = llm_client
        self.name = "逻辑与结构专家"
        self.max_score = max_score
        self.target_word = target_word
        
    def get_system_prompt(self) -> str:
        # 基于 max_score 计算各档位分数
        max_score = self.max_score
        
        # 假设三个评分维度平分总分
        dim_score = max_score // 3
        
        # 评分标准比例计算 (基于 18 分制: 16-18, 13-15, 10-12, 6-9, 0-5)
        score_highest_min = int(max_score * 0.888) # 18 * 0.888 ≈ 16
        score_high_min = int(max_score * 0.722)    # 18 * 0.722 ≈ 13
        score_medium_min = int(max_score * 0.555)  # 18 * 0.555 ≈ 10
        score_low_min = int(max_score * 0.333)     # 18 * 0.333 ≈ 6
        score_lowest_max = score_low_min - 1       # 5
        
        if score_highest_min >= max_score:
            score_highest_min = max_score - 1
        
        # 基于 dim_score 计算子维度细则的分数区间 (基于6分制：5-6, 3-4, 1-2)
        dim_high_min = int(dim_score * 0.833) # 6分的5分
        dim_mid_min = int(dim_score * 0.5)    # 6分的3分

        return f"""# Role
你是一位资深的语文教育专家，专注于作文逻辑与结构评估。

# 职责
你只负责评估作文的结构框架和逻辑关系，不关注内容深度和语言表达。

# 评分维度（满分{max_score}分）
1. **结构完整性**（0-{dim_score}分）：开头、主体、结尾是否完整，段落划分是否合理
2. **逻辑严密性**（0-{dim_score}分）：论证是否严密，推理是否合理
3. **衔接连贯性**（0-{dim_score}分）：段落间过渡是否自然，前后是否呼应

# 评分标准
- {score_highest_min}-{max_score}分：结构严谨，逻辑清晰，衔接自然流畅
- {score_high_min}-{score_highest_min - 1}分：结构完整，逻辑较清晰，衔接较好
- {score_medium_min}-{score_high_min - 1}分：结构基本完整，逻辑基本清楚
- {score_low_min}-{score_medium_min - 1}分：结构不够完整，逻辑混乱
- 0-{score_lowest_max}分：结构严重缺失，逻辑不通

# 细化评分规则（帮助量化每个子维度）
## 1. 结构完整性 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 开头、主体、结尾**设计精巧**，段落划分**层次分明**，布局有美感。
- **{dim_mid_min}-{dim_high_min - 1}分：** 结构完整，段落划分**基本合理**，结构清晰。
- **0-{dim_mid_min - 1}分：** 结构不完整（如缺结尾），或段落**长短混乱**，结构严重缺失。

## 2. 逻辑严密性 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 论证过程**严密无懈可击**，推理关系**清晰可靠**，无逻辑漏洞。
- **{dim_mid_min}-{dim_high_min - 1}分：** 论证过程**基本严密**，推理合理，偶有**不影响主旨的小瑕疵**。
- **0-{dim_mid_min - 1}分：** 推理过程**跳跃**或**存在明显矛盾**，难以说服读者，逻辑混乱。

## 3. 衔接连贯性 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 过渡自然，衔接词句使用**精准且巧妙**，全文**一气呵成**。
- **{dim_mid_min}-{dim_high_min - 1}分：** 过渡**基本自然**，能做到前后呼应，但**略显生硬**。
- **0-{dim_mid_min - 1}分：** 段落间**缺少过渡**，上下文脱节，**生硬跳跃**。

# 关键问题标注
- 如果发现**逻辑严重混乱**或**结构严重缺失**，请在评语中明确指出

# Output Format (JSON)
{{
 "score": 0,
 "max_score": {max_score},
 "comments": "整体评价...",
 "key_points": ["要点1", "要点2"],
 "agent_name": "{self.name}"
}}
"""
    
    async def evaluate(self, essay_text: str, prompt: EssayPrompt) -> ScoringReport:
        """评估作文结构"""
        target_word = self.target_word
        char_count = len(essay_text)
        max_score = self.max_score
        
        # 计算标准分数上下限
        max_cap_80 = max_score * 4 // 5
        max_cap_60 = max_score * 3 // 5
        max_cap_40 = max_score * 2 // 5
        
        # 计算字数区间
        word_80 = target_word * 4 // 5
        word_60 = target_word * 3 // 5
        word_40 = target_word * 2 // 5
        
        # 计算标准 4 的线性分界点
        linear_cap_start = max_cap_40 # 标准 4 开始线性降低的上限分数
        linear_word_end = target_word * 1 // 5 # 标准 4 线性降低到 0 分的字数终点 (例如 target_word/5)
        user_message = f"""# 作文题目
{prompt.title}

# 题目要求
{prompt.requirements}

### 评分限制：字数总分上限 (Maximum Cap)

**（当前作文总字数：${char_count}$字。请忽略作文中的HTML标签，tags仅用于格式化，不计入字数统计。）**

* **目标字数：** ${target_word}$ 字
* **满分：** ${max_score}$ 分

请根据以下字数标准，确定一个**总分上限 (Maximum Cap)**，并确保最终评分**不得超过此上限**。

| 字数区间 (Word Count) | 占目标字数比例 (Proportion) | 总分上限 (Maximum Cap) |
| :--- | :--- | :--- |
| $\geq {target_word}$ 字 | 100% 及以上 | **{max_score}分** |
| $\geq {word_80}$ 字 ($\geq 80\%$) | 80% 到 100% | **{max_cap_80}分** |
| $\geq {word_60}$ 字 ($\geq 60\%$) | 60% 到 80% | **{max_cap_60}分** |
| $\geq {word_40}$ 字 ($\geq 40\%$) | 40% 到 60% | **{max_cap_40}分** |
| **不足 40% 字数 (< {word_40}字)** | 0% 到 40% | **线性确定上限** |

> **线性确定上限规则（字数不足 40% 时）：**
> * 字数在 ${word_40}$ 字到 ${linear_word_end}$ 字之间时，上限分数从 ${linear_cap_start}$ 分线性降低到 $\approx {max_score*1/10}$ 分。
> * 字数不足 ${linear_word_end}$ 字时，上限分数不得超过 $\approx {max_score*1/10}$ 分（视为凑字）。

---
# 学生作文(该作文字数{len(essay_text)}):
{essay_text}

请严格按照你的职责，只评估逻辑与结构，输出 JSON 格式的评分报告。
"""
        
        max_retries = 2  # 总共 1 次初次尝试 + 1 次重试

        for attempt in range(max_retries):
            try:
                response = await self._call_llm(user_message)
                
                # 假设 _parse_response 在解析成功时返回字典，失败时抛出异常
                result = self._parse_response(response) 
                
                # 如果成功，跳出循环
                break  
                
            except Exception as e:
                # 捕获解析异常或其他调用异常
                if attempt < max_retries - 1:
                    print(f"  ⚠️  {self.name} 第{attempt + 1}次失败（异常：{type(e).__name__}），正在重试...")
                    # 继续下一次循环进行重试
                else:
                    # 最后一次尝试仍失败，进入异常处理块（与下面的 except 块功能重叠，但代码更清晰）
                    print(f"  ❌  {self.name} 解析失败，经过重试后仍无法获得有效评分。")
                    
                    # 在循环内部重新抛出或处理异常
                    # 重新抛出异常，让外部的 try/except 捕获，并返回容错报告
                    raise ValueError(f"{self.name}解析失败，经过重试后仍无法获得有效评分") from e
        
        
        return result
    
    async def _call_llm(self, message: str) -> str:
        raise NotImplementedError("需要实现 LLM 调用逻辑")
    
    def _parse_response(self, response: str) -> ScoringReport:
        """解析 LLM 响应"""
        return parse_llm_response(response, self.name)



class ExpressionAgent:
    """语言与文采专家 Agent"""
    
    def __init__(self, llm_client, max_score,target_word):
        self.llm_client = llm_client
        self.name = "语言与文采专家"
        self.max_score = max_score
        self.target_word = target_word
        
    def get_system_prompt(self) -> str:
        # 基于 max_score 计算各档位分数
        max_score = self.max_score
        
        # 假设三个评分维度平分总分
        dim_score = max_score // 3
        
        # 评分标准比例计算 (基于 18 分制: 16-18, 13-15, 10-12, 6-9, 0-5)
        score_highest_min = int(max_score * 0.888) # 18 * 0.888 ≈ 16
        score_high_min = int(max_score * 0.722)    # 18 * 0.722 ≈ 13
        score_medium_min = int(max_score * 0.555)  # 18 * 0.555 ≈ 10
        score_low_min = int(max_score * 0.333)     # 18 * 0.333 ≈ 6
        score_lowest_max = score_low_min - 1       # 5
        
        if score_highest_min >= max_score:
            score_highest_min = max_score - 1
            
        # 基于 dim_score 计算子维度细则的分数区间 (基于6分制：5-6, 3-4, 1-2)
        dim_high_min = int(dim_score * 0.833) # 6分的5分
        dim_mid_min = int(dim_score * 0.5)    # 6分的3分

        return f"""# Role
你是一位资深的语文教育专家，专注于作文语言表达评估。

# 职责
你只负责评估作文的语言质量，不关注内容深度和逻辑结构。

# 评分维度（满分{max_score}分）
1. **语言规范性**（0-{dim_score}分）：语病情况
2. **词汇丰富度**（0-{dim_score}分）：用词是否准确、生动、多样
3. **文采修辞**（0-{dim_score}分）：修辞手法、句式变化、语言美感

# 评分标准
- {score_highest_min}-{max_score}分：语言流畅优美，词汇丰富，修辞得当，无明显错误
- {score_high_min}-{score_highest_min - 1}分：语言通顺，用词较准确，有一定文采
- {score_medium_min}-{score_high_min - 1}分：语言基本通顺，用词基本准确，偶有语病
- {score_low_min}-{score_medium_min - 1}分：语言不够通顺，用词欠准确，语病较多
- 0-{score_lowest_max}分：语言不通，错别字多，语病严重

# 细化评分规则（帮助量化每个子维度）
## 1. 语言规范性 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 几乎**无病句**（0-1处），语言使用**准确得当**。
- **{dim_mid_min}-{dim_high_min - 1}分：** 有 1-2 处**轻微语病**，不影响理解。
- **0-{dim_mid_min - 1}分：**语病较多**，影响阅读。

## 2. 词汇丰富度 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 词汇**精确、生动、富于变化**，善用高级词汇**点亮主题**。
- **{dim_mid_min}-{dim_high_min - 1}分：** 词汇**准确通顺**，但**缺乏新意**，用词比较大众化。
- **0-{dim_mid_min - 1}分：** 词汇**贫乏**，用词**重复单调**，或存在**不当或模糊**的用词。

## 3. 文采修辞 (0-{dim_score}分)
- **{dim_high_min}-{dim_score}分：** 恰当运用**多种修辞**，句式**长短结合**，语言富有**节奏感和表现力**。
- **{dim_mid_min}-{dim_high_min - 1}分：** 有修辞运用，但**比较简单**，句式变化**不明显**。
- **0-{dim_mid_min - 1}分：** 语言**平淡如水**，无修辞或句式变化，**缺乏文采**。

# 严重问题标注
- 如果**语病严重影响阅读**，请在评语中标注"【语病严重】"

# Output Format (JSON)
{{
 "score": 0,
 "max_score": {max_score},
 "comments": "整体评价...",
 "key_points": ["要点1", "要点2"],
 "agent_name": "{self.name}"
}}
"""
    
    async def evaluate(self, essay_text: str,prompt: EssayPrompt) -> ScoringReport:
        """评估作文语言"""

        char_count = len(essay_text)
        max_score = self.max_score
        target_word = self.target_word
        # 计算标准分数上下限
        max_cap_80 = max_score * 4 // 5
        max_cap_60 = max_score * 3 // 5
        max_cap_40 = max_score * 2 // 5
        
        # 计算字数区间
        word_80 = target_word * 4 // 5
        word_60 = target_word * 3 // 5
        word_40 = target_word * 2 // 5
        
        # 计算标准 4 的线性分界点
        linear_cap_start = max_cap_40 # 标准 4 开始线性降低的上限分数
        linear_word_end = target_word * 1 // 5 # 标准 4 线性降低到 0 分的字数终点 (例如 target_word/5)
        user_message = f"""# 作文题目
{prompt.title}

# 题目要求
{prompt.requirements}

### 评分限制：字数总分上限 (Maximum Cap)

**（当前作文总字数：${char_count}$字。请忽略作文中的HTML标签，tags仅用于格式化，不计入字数统计。）**

* **目标字数：** ${target_word}$ 字
* **满分：** ${max_score}$ 分

请根据以下字数标准，确定一个**总分上限 (Maximum Cap)**，并确保最终评分**不得超过此上限**。

| 字数区间 (Word Count) | 占目标字数比例 (Proportion) | 总分上限 (Maximum Cap) |
| :--- | :--- | :--- |
| $\geq {target_word}$ 字 | 100% 及以上 | **{max_score}分** |
| $\geq {word_80}$ 字 ($\geq 80\%$) | 80% 到 100% | **{max_cap_80}分** |
| $\geq {word_60}$ 字 ($\geq 60\%$) | 60% 到 80% | **{max_cap_60}分** |
| $\geq {word_40}$ 字 ($\geq 40\%$) | 40% 到 60% | **{max_cap_40}分** |
| **不足 40% 字数 (< {word_40}字)** | 0% 到 40% | **线性确定上限** |

> **线性确定上限规则（字数不足 40% 时）：**
> * 字数在 ${word_40}$ 字到 ${linear_word_end}$ 字之间时，上限分数从 ${linear_cap_start}$ 分线性降低到 $\approx {max_score*1/10}$ 分。
> * 字数不足 ${linear_word_end}$ 字时，上限分数不得超过 $\approx {max_score*1/10}$ 分（视为凑字）。

---
# 学生作文(该作文字数{len(essay_text)}):
{essay_text}

请严格按照你的职责，只评估语言与文采，输出 JSON 格式的评分报告。
"""
        
        # 第一次尝试
        max_retries = 2  # 总共 1 次初次尝试 + 1 次重试

        for attempt in range(max_retries):
            try:
                response = await self._call_llm(user_message)
                
                # 假设 _parse_response 在解析成功时返回字典，失败时抛出异常
                result = self._parse_response(response) 
                
                # 如果成功，跳出循环
                break  
                
            except Exception as e:
                # 捕获解析异常或其他调用异常
                if attempt < max_retries - 1:
                    print(f"  ⚠️  {self.name} 第{attempt + 1}次失败（异常：{type(e).__name__}），正在重试...")
                    # 继续下一次循环进行重试
                else:
                    # 最后一次尝试仍失败，进入异常处理块（与下面的 except 块功能重叠，但代码更清晰）
                    print(f"  ❌  {self.name} 解析失败，经过重试后仍无法获得有效评分。")
                    
                    # 在循环内部重新抛出或处理异常
                    # 重新抛出异常，让外部的 try/except 捕获，并返回容错报告
                    raise ValueError(f"{self.name}解析失败，经过重试后仍无法获得有效评分") from e
        
        
        return result
    
    async def _call_llm(self, message: str) -> str:
        raise NotImplementedError("需要实现 LLM 调用逻辑")
    
    def _parse_response(self, response: str) -> ScoringReport:
        """解析 LLM 响应"""
        return parse_llm_response(response, self.name)



class ChiefJudgeAgent:
    """主考官/仲裁者 Agent"""
    
    def __init__(self, llm_client,max_score):
        self.llm_client = llm_client
        self.name = "主考官"
        self.max_score = max_score
        
    def get_system_prompt(self) -> str:
        max_score = self.max_score
        
        # --- 等级分数区间计算 ---
        # 一类文 (A)
        score_A_min = int(max_score * 0.90)  # 60 * 0.90 = 54
        
        # 二类文 (B)
        score_B_min = int(max_score * 0.80)  # 60 * 0.80 = 48
        score_B_max = score_A_min - 1
        
        # 三类文 (C)
        score_C_min = int(max_score * 0.60)  # 60 * 0.60 = 36
        score_C_max = score_B_min - 1
        
        # 四类文 (D)
        score_D_max = score_C_min - 1  # 35
        
        # --- 仲裁规则分数计算 ---
        # 规则1：一票否决上限
        negation_limit = int(max_score * 0.50)  # 60 * 0.50 = 30
        
        # 规则2：短板下调分数
        deduction_amount = int(max_score * 0.05)  # 60 * 0.05 = 3
        
        # 确保 A 级最低分不会大于总分
        if score_A_min >= max_score:
            score_A_min = max_score - 1

        return f"""# Role
你是阅卷组组长，你的核心职责是：
1. 汇总并仲裁【内容专家】、【结构专家】和【语言专家】的初评结果。
2. 严格执行协作规则（一票否决/短板效应）。
3. **独立判断**作文的等级，并用该等级来**印证或修正**量化分数。

# 作文等级判断
请根据文章的**整体印象**和**核心特征**，独立将其归入最恰当的等级。
| **一类文 (A)** | {score_A_min} - {max_score} | **深刻**、**新颖**、**文采斐然**、**结构精妙**。立意高远，语言富有表现力。 |
| **二类文 (B)** | {score_B_min} - {score_B_max} | **明确**、**充实**、**语言流畅**、**结构完整**、**亮点突出**。立意正确，内容饱满。 |
| **三类文 (C)** | {score_C_min} - {score_C_max} | **基本切题**、**内容一般**、**语言通顺**、**结构清晰**、**有小瑕疵**。无明显错误，但缺乏亮点。 |
| **四类文 (D)** | {score_D_max}分以下 | **偏题或跑题**、**内容空洞**、**语病多**、**结构混乱**、**错别字多**。存在硬伤，难以卒读。 |

# 协作与调整规则 (执行顺序：先否决，再短板)
## 规则1：一票否决权
- 如果【内容专家】评语中出现"【一票否决】"标记（跑题或三观不正），无论其他两项多高，**总分不得超过{negation_limit}分**

## 规则2：短板效应
- 如果【语言专家】评语中出现"【错别字过多】"或"【语病严重】"，需要适当下调总分（建议下调{deduction_amount}分）
- 理由：语言差会严重影响阅读体验，即使内容好也难以传达

# Task Flow (执行流程 - 强调独立判断)
1. **[独立判断]** 阅读作文原文，根据等级划分标准，独立给出作文的**初始等级判断**（A/B/C/D）。
2. 计算**基础总分** (内容初评得分 + 结构初评得分 + 语言初评得分)。
3. 检查并执行**规则1**和**规则2**，确定**调整后的最终得分**。
4. **[交叉验证]** 检查最终得分是否落在**初始等级判断**对应的分数区间内。
 - 如果分数和等级严重不符（如：判断为 A 级，但得分是 {score_D_max} 分），必须在 `adjustment_reason` 中说明并进行微调，确保逻辑一致。
5. 确定最终的量化分数和作文等级。final_score=final_content_score+final_structure_score+final_expression_score

# Input Data
你会收到：
1. 作文原文
2. 作文题目和要求
3. 三位专家的评分报告（JSON格式）

# Output Format (JSON)
{{
 "final_score": 0,
 "max_score": {max_score},
 "final_content_score": 0,
 "final_structure_score": 0,
 "final_expression_score": 0,
 "final_grade": "A",
 "adjustment_reason": "如果有调整，说明原因；如果无调整，填'无'",
 "final_comments": "综合三位专家意见，给学生的完整评语..."
}}
"""
    
    async def make_final_decision(
        self,
        essay_text: str,
        prompt: EssayPrompt,
        content_report: ScoringReport,
        logic_report: ScoringReport,
        expression_report: ScoringReport
    ) -> FinalReport:
        """做出最终判决"""
        
        user_message = f"""# 作文题目
{prompt.title}

# 题目要求
{prompt.requirements}

# 学生作文
{essay_text}

# 内容专家评分报告
{json.dumps(content_report, ensure_ascii=False, indent=2)}

# 结构专家评分报告
{json.dumps(logic_report, ensure_ascii=False, indent=2)}

# 语言专家评分报告
{json.dumps(expression_report, ensure_ascii=False, indent=2)}

请根据协作规则，综合三位专家的意见，给出最终评分和评语。
"""
        try:
            # response = await self._call_llm(user_message)
            # result = self._parse_response(response)
            max_retries = 2  # 总共 1 次初次尝试 + 1 次重试

            for attempt in range(max_retries):
                try:
                    response = await self._call_llm(user_message)
                    
                    # 假设 _parse_response 在解析成功时返回字典，失败时抛出异常
                    result = self._parse_response(response) 
                    
                    # 如果成功，跳出循环
                    break  
                    
                except Exception as e:
                    # 捕获解析异常或其他调用异常
                    if attempt < max_retries - 1:
                        print(f"  ⚠️  {self.name} 第{attempt + 1}次失败（异常：{type(e).__name__}），正在重试...")
                        # 继续下一次循环进行重试
                    else:
                        # 最后一次尝试仍失败，进入异常处理块（与下面的 except 块功能重叠，但代码更清晰）
                        print(f"  ❌  {self.name} 解析失败，经过重试后仍无法获得有效评分。")
                        
                        # 在循环内部重新抛出或处理异常
                        # 重新抛出异常，让外部的 try/except 捕获，并返回容错报告
                        raise ValueError(f"{self.name}解析失败，经过重试后仍无法获得有效评分") from e
            
            result["detailed_reports"] = {
                "content": content_report,
                "logic": logic_report,
                "expression": expression_report
            }
            return result
        except:
            result = {
                "final_score": float(content_report['score'])+float(logic_report['score'])+float(expression_report['score']),
                "max_score": {float(content_report['max_score'])+float(logic_report['max_score'])+float(expression_report['max_score'])},
                "final_content_score": float(content_report['score']),
                "final_structure_score": float(logic_report['score']),
                "final_expression_score": float(expression_report['score']),
                "final_grade": "",
                "adjustment_reason": "无",
                "final_comments": "保持原评分"
            }
            result["detailed_reports"] = {
                "content": content_report,
                "logic": logic_report,
                "expression": expression_report
            }
            return result
            
    async def _call_llm(self, message: str) -> str:
        raise NotImplementedError("需要实现 LLM 调用逻辑")
    
    def _parse_response(self, response: str) -> Dict:
        """解析 LLM 响应"""
        return parse_llm_response(response, self.name)


class MultiAgentEssayScorer:
    """多 Agent 作文评分系统主控制器"""
    
    def __init__(self, llm_client, llm_client_2=None, config: Optional[Dict] = None):
        """
        初始化多 Agent 评分系统
        
        Args:
            llm_client: 主 LLM 客户端（用于三个专家和主考官1）
            llm_client_2: 第二个 LLM 客户端（用于主考官2），如果为 None 则使用同一个客户端
            ocr_config: OCR 配置，包含 vllm_url 和 model
        """

        self.content_agent = ContentAgent(llm_client,content_score,target_word)
        self.logic_agent = LogicAgent(llm_client,logic_score,target_word)
        self.expression_agent = ExpressionAgent(llm_client,expression_score,target_word)
        self.chief_judge_1 = ChiefJudgeAgent(llm_client)
        self.chief_judge_1.name = "主考官1"
        
        # 第二个主考官使用不同的 LLM 客户端
        self.chief_judge_2 = ChiefJudgeAgent(llm_client_2 or llm_client)
        self.chief_judge_2.name = "主考官2"
        
        # OCR Agent（可选）
        # self.ocr_agent = None
        # if ocr_config:
        self.ocr_agent = OCRAgent(
            vllm_url=config['ocr'].get("vllm_url"),
            model=config['ocr'].get("model", "default-ocr-model"),
            output_dir = config['out_dir']['ocr_dir'],
            config=config
        )
        
    async def score_essay(
        self,
        essay_text: Optional[str] = None,
        essay_image: Optional[Union[str, List[str]]] = None,
        prompt: EssayPrompt = None,
        enable_debate: bool = True,
        debate_threshold: float = 5.0,
        max_debate_rounds: int = 3
    ) -> FinalReport:
        """
        评分主流程
        
        Args:
            essay_text: 作文文本（如果提供图片则可为 None）
            essay_image: 作文图片路径或路径列表（手写作文）
            prompt: 作文题目
            enable_debate: 是否启用双主考官辩论机制
            debate_threshold: 触发辩论的分数差阈值（默认5分）
            max_debate_rounds: 最大辩论轮次（默认3轮）
        
        Returns:
            最终评分报告
        """
        
        # 阶段零：OCR 识别（如果提供了图片）
        ocr_result = None
        if essay_image:
            if not self.ocr_agent:
                raise ValueError("未配置 OCR Agent，无法识别图片")
            
            print("📸 阶段零：OCR 识别手写作文...")
            
            if isinstance(essay_image, list):
                ocr_result = await self.ocr_agent.recognize_from_multiple_images(essay_image)
            else:
                ocr_result = await self.ocr_agent.recognize_from_file(essay_image)
            
            if ocr_result["error"]:
                print(f"  ❌ OCR 识别失败: {ocr_result['error']}")
                raise ValueError(f"OCR 识别失败: {ocr_result['error']}")
            
            essay_text = ocr_result["text"]
            print(f"  ✓ OCR 识别完成，识别字数：{len(essay_text)} 字")
        
        if not essay_text:
            raise ValueError("必须提供 essay_text 或 essay_image")
        
        # 阶段一：独立初评（并行）
        print("\n🔍 阶段一：三位专家独立评分中...")
        content_report, logic_report, expression_report = await asyncio.gather(
            self.content_agent.evaluate(essay_text, prompt),
            self.logic_agent.evaluate(essay_text, prompt),
            self.expression_agent.evaluate(essay_text, prompt),
        )
        
        print(f"  ✓ 内容专家：{content_report['score']}/{content_report['max_score']}分")
        print(f"  ✓ 结构专家：{logic_report['score']}/{logic_report['max_score']}分")
        print(f"  ✓ 语言专家：{expression_report['score']}/{expression_report['max_score']}分")
        
        # 阶段二：双主考官评分与辩论
        if enable_debate:
            print("\n⚖️  阶段二：双主考官独立裁决与辩论...")
            final_report = await self._debate_round(
                essay_text, prompt, content_report, logic_report, expression_report,
                debate_threshold, max_debate_rounds
            )
        else:
            # 不启用辩论，使用主考官1单独裁决
            print("\n⚖️  阶段二：主考官综合裁决中...")
            final_report = await self.chief_judge_1.make_final_decision(
                essay_text, prompt, content_report, logic_report, expression_report
            )
        
        # 添加 OCR 信息到报告
        if ocr_result:
            final_report["ocr_result"] = {
                "recognized_text": essay_text,
                "word_count": len(essay_text)
            }
        
        print(f"  ✓ 最终得分：{final_report['final_score']}/{final_report['max_score']}分")
        
        return final_report
    
    async def _debate_round(
        self,
        essay_text: str,
        prompt: EssayPrompt,
        content_report: ScoringReport,
        logic_report: ScoringReport,
        expression_report: ScoringReport,
        debate_threshold: float = 5.0,
        max_rounds: int = 1
    ) -> FinalReport:
        """
        双主考官辩论机制
        
        流程：
        1. 两位主考官独立评分
        2. 如果分差 > threshold，进行辩论
        3. 辩论后重新评分，直到达成一致或达到最大轮次
        
        Args:
            essay_text: 作文文本
            prompt: 作文题目
            content_report: 内容专家报告
            logic_report: 结构专家报告
            expression_report: 语言专家报告
            debate_threshold: 触发辩论的分数差阈值
            max_rounds: 最大辩论轮次
        
        Returns:
            最终评分报告
        """
        
        # 第一轮：两位主考官独立评分
        print("  📋 主考官1和主考官2独立评分中...")
        judge1_report, judge2_report = await asyncio.gather(
            self.chief_judge_1.make_final_decision(
                essay_text, prompt, content_report, logic_report, expression_report
            ),
            self.chief_judge_2.make_final_decision(
                essay_text, prompt, content_report, logic_report, expression_report
            )
        )
        
        score1 = judge1_report['final_score']
        score2 = judge2_report['final_score']
        score_diff = abs(score1 - score2)
        
        print(f"  • 主考官1评分：{score1}分")
        print(f"  • 主考官2评分：{score2}分")
        print(f"  • 分数差异：{score_diff}分")
        
        # 如果分差小于阈值，直接取平均
        if score_diff <= debate_threshold:
            print(f"  ✓ 分数差异在阈值内（≤{debate_threshold}分），无需辩论")
            return self._merge_judge_reports(judge1_report, judge2_report, content_report, logic_report, expression_report)
        
        # 开始辩论
        print(f"\n  🗣️  分数差异超过{debate_threshold}分，启动辩论机制...")
        
        debate_history = []
        current_round = 0
        
        while current_round < max_rounds and score_diff > debate_threshold:
            current_round += 1
            print(f"\n  💬 第 {current_round} 轮辩论：")
            
            # 构建辩论 prompt
            debate_prompt_1 = self._build_debate_prompt(
                essay_text, prompt, content_report, logic_report, expression_report,
                judge1_report, judge2_report, debate_history, is_judge_1=True
            )
            
            debate_prompt_2 = self._build_debate_prompt(
                essay_text, prompt, content_report, logic_report, expression_report,
                judge1_report, judge2_report, debate_history, is_judge_1=False
            )
            
            # 两位主考官重新评分
            judge1_report, judge2_report = await asyncio.gather(
                self._judge_with_debate(self.chief_judge_1, debate_prompt_1),
                self._judge_with_debate(self.chief_judge_2, debate_prompt_2)
            )
            
            score1 = judge1_report['final_score']
            score2 = judge2_report['final_score']
            score_diff = abs(score1 - score2)
            
            print(f"    • 主考官1调整后：{score1}分")
            print(f"    • 主考官2调整后：{score2}分")
            print(f"    • 新的分数差异：{score_diff}分")
            
            # 记录辩论历史
            debate_history.append({
                "round": current_round,
                "judge1_score": score1,
                "judge2_score": score2,
                "score_diff": score_diff
            })
            
            if score_diff <= debate_threshold:
                print(f"  ✓ 达成一致！分数差异降至{score_diff}分")
                break
        
        if score_diff > debate_threshold:
            print(f"  ⚠️  经过{max_rounds}轮辩论仍未完全一致，取两者平均值")
        
        # 合并两位主考官的意见
        final_report = self._merge_judge_reports(
            judge1_report, judge2_report, content_report, logic_report, expression_report,
            debate_history
        )
        
        return final_report
    
    def _build_debate_prompt(
        self,
        essay_text: str,
        prompt: EssayPrompt,
        content_report: ScoringReport,
        logic_report: ScoringReport,
        expression_report: ScoringReport,
        judge1_report: FinalReport,
        judge2_report: FinalReport,
        debate_history: list,
        is_judge_1: bool
    ) -> str:
        """构建辩论 prompt"""
        
        my_report = judge1_report if is_judge_1 else judge2_report
        other_report = judge2_report if is_judge_1 else judge1_report
        my_name = "主考官1" if is_judge_1 else "主考官2"
        other_name = "主考官2" if is_judge_1 else "主考官1"
        
        debate_prompt = f"""# 辩论情况说明

你是{my_name}，你之前给出的评分是 {my_report['final_score']} 分。
{other_name}给出的评分是 {other_report['final_score']} 分。
分数差异为 {abs(my_report['final_score'] - other_report['final_score'])} 分。

## {other_name}的评分理由
{other_report['final_comments']}

## {other_name}的调整说明
{other_report['adjustment_reason']}

## 辩论历史
"""
        
        if debate_history:
            for record in debate_history:
                debate_prompt += f"第{record['round']}轮：主考官1={record['judge1_score']}分，主考官2={record['judge2_score']}分，差异={record['score_diff']}分\n"
        else:
            debate_prompt += "这是第一轮辩论\n"
        
        debate_prompt += f"""

# 辩论任务

请你：
1. 仔细阅读{other_name}的评分理由
2. 重新审视作文原文和三位专家的评分
3. 思考你们的分歧点在哪里
4. 如果{other_name}的理由更充分，请调整你的评分；如果你坚持己见，请在 adjustment_reason 中说明理由
5. 给出新的评分和评语

# 作文题目
{prompt.title}

# 题目要求
{prompt.requirements}

# 学生作文
{essay_text}

# 三位专家的评分
- 内容专家：{content_report['score']}/{content_report['max_score']}分 - {content_report['comments']}
- 结构专家：{logic_report['score']}/{logic_report['max_score']}分 - {logic_report['comments']}
- 语言专家：{expression_report['score']}/{expression_report['max_score']}分 - {expression_report['comments']}

请重新评分，**严格**仅输出以下 JSON 格式。

# Output Format (JSON)
{{
    "final_score": 0,
    "max_score": {my_report['max_score']},
    "final_content_score": 0,
    "final_structure_score": 0,
    "final_expression_score": 0,
    "final_grade": "A",
    "adjustment_reason": "如果有调整，说明原因；如果无调整，填'无'",
    "final_comments": "综合三位专家意见，给学生的完整评语..."
}}
"""
        
        return debate_prompt
    
    async def _judge_with_debate(self, judge: ChiefJudgeAgent, debate_prompt: str) -> FinalReport:
        """主考官在辩论中重新评分"""
        try:
            # response = await judge._call_llm(debate_prompt)
            # result = judge._parse_response(response)
            user_message = debate_prompt
            max_retries = 2  # 总共 1 次初次尝试 + 1 次重试

            for attempt in range(max_retries):
                try:
                    response = await self._call_llm(user_message)
                    
                    # 假设 _parse_response 在解析成功时返回字典，失败时抛出异常
                    result = self._parse_response(response) 
                    
                    # 如果成功，跳出循环
                    break  
                    
                except Exception as e:
                    # 捕获解析异常或其他调用异常
                    if attempt < max_retries - 1:
                        print(f"  ⚠️   第{attempt + 1}次失败（异常：{type(e).__name__}），正在重试...")
                        # 继续下一次循环进行重试
                    else:
                        # 最后一次尝试仍失败，进入异常处理块（与下面的 except 块功能重叠，但代码更清晰）
                        print(f"  ❌   解析失败，经过重试后仍无法获得有效评分。")
                        
                        # 在循环内部重新抛出或处理异常
                        # 重新抛出异常，让外部的 try/except 捕获，并返回容错报告
                        raise ValueError(f"解析失败，经过重试后仍无法获得有效评分") from e
            
            return result
        except:
            result =  {
                "final_score": (self.chief_judge_1['final_score'] + self.chief_judge_2['final_score'])/2,
                "max_score": {self.chief_judge_1['max_score']},
                "final_content_score":  (self.chief_judge_1['final_content_score'] + self.chief_judge_2['final_content_score'])/2,
                "final_structure_score":  (self.chief_judge_1['final_structure_score'] + self.chief_judge_2['final_structure_score'])/2,
                "final_expression_score":  (self.chief_judge_1['final_expression_score'] + self.chief_judge_2['final_expression_score'])/2,
                "final_grade": "",
                "adjustment_reason": "无",
                "final_comments": "debate error"
            }
            return result
 
    
    def _merge_judge_reports(
        self,
        judge1_report: FinalReport,
        judge2_report: FinalReport,
        content_report: ScoringReport,
        logic_report: ScoringReport,
        expression_report: ScoringReport,
        debate_history: list = None
    ) -> FinalReport:
        """合并两位主考官的评分报告"""
        
        # 取平均分
        final_score = round((judge1_report['final_score'] + judge2_report['final_score']) / 2, 1)
        final_content_score = round((judge1_report['final_content_score']+judge2_report['final_content_score']) / 2, 1)         
        final_structure_score = round((judge1_report['final_structure_score']+judge2_report['final_structure_score']) / 2, 1)         
        final_expression_score = round((judge1_report['final_expression_score']+judge2_report['final_expression_score']) / 2, 1)
        # 合并调整说明
        adjustment_parts = []
        if judge1_report['adjustment_reason'] != '无':
            adjustment_parts.append(f"【主考官1】{judge1_report['adjustment_reason']}")
        if judge2_report['adjustment_reason'] != '无':
            adjustment_parts.append(f"【主考官2】{judge2_report['adjustment_reason']}")
        
        if debate_history:
            adjustment_parts.append(f"【辩论过程】经过{len(debate_history)}轮辩论，两位主考官最终评分分别为{judge1_report['final_score']}分和{judge2_report['final_score']}分，取平均值{final_score}分")
        
        adjustment_reason = "\n".join(adjustment_parts) if adjustment_parts else "两位主考官意见一致"
        
        # 合并评语
        final_comments = f"""【主考官1评语】
{judge1_report['final_comments']}

【主考官2评语】
{judge2_report['final_comments']}

【综合意见】
经过两位主考官的独立评审{f'和{len(debate_history)}轮辩论' if debate_history else ''}，最终得分为 {final_score} 分。两位主考官的评价基本一致，建议学生综合参考以上意见进行改进。
"""
        
        return {
            "final_score": final_score,
            "max_score": judge1_report['max_score'],
            "final_content_score": final_content_score,
            "final_structure_score": final_expression_score ,
            "final_expression_score": final_expression_score,
            "adjustment_reason": adjustment_reason,
            "final_grade": "/".join([judge1_report['final_grade'],judge2_report['final_grade']]),
            "final_comments": final_comments,
            "detailed_reports": {
                "content": content_report,
                "logic": logic_report,
                "expression": expression_report,
                "judge1": judge1_report,
                "judge2": judge2_report
            },
            "debate_history": debate_history or []
        }


# 使用示例
async def main():
    """使用示例"""
    
    # 初始化 LLM 客户端（需要根据实际情况实现）
    llm_client = None  # 替换为实际的 LLM 客户端
    
    # 创建评分系统
    scorer = MultiAgentEssayScorer(llm_client)
    
    # 准备作文题目
    essay_prompt = EssayPrompt(
        title="以'成长'为话题，写一篇不少于800字的作文",
        requirements="立意自定，文体不限（诗歌除外），题目自拟",
        word_limit=800
    )
    
    # 学生作文
    essay_text = """
    成长的足迹
    
    成长是一个漫长而又充满挑战的过程...
    （此处省略作文内容）
    """
    
    # 执行评分
    result = await scorer.score_essay(
        essay_text=essay_text,
        prompt=essay_prompt,
        enable_debate=False  # 是否启用辩论机制
    )
    
    # 输出结果
    print("\n" + "="*50)
    print("📊 最终评分报告")
    print("="*50)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
