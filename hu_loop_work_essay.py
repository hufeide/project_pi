import sys
import os
import logging
import json
import requests
import time
import shutil
import concurrent.futures
import threading
import asyncio
import numpy as np
import pandas as pd
import re
import random
from typing import List, Dict
from typing import Dict, Any, List, Optional
from pydantic import BaseModel
from minio import Minio
from concurrent.futures import ThreadPoolExecutor
# 以下是原代码中使用的外部/工具函数
# 假设这些模块和函数在你的环境中是可用的
from utility.hu_function import load_config, group_files_by_prefix, readpng_fun,sample_two_groups_by_prefix
from utility.cv_omit import is_blank_composition

# --- 常量和日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 调整项目路径以匹配你的环境
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

# --- 独立工具函数（与类状态无关）---
class MyRequest(BaseModel):
    taskId: int
    examId: int
    subjectId: int
    targetPath: str
    correctionType: int
    trailEvalNum: Optional[int] = None
    modelQuestionNum: str
    batchNumber: str
    referenceAnswer: str
    instructType: int
    inferImageList: List[str] = []
    additionalAnswers: str = ""
    questionType:int
    scoringScale:str
    questionScore:float
    pointVoList:List[dict] = [{}]
def save_task_status(output_path: str, taskId: str, status_data: dict):
    """保存任务状态到 JSON 文件。"""
    status_file = os.path.join(output_path, f"task_status_{taskId}.json")
    try:
        with open(status_file, 'w', encoding='utf-8') as f:
            json.dump(status_data, f, indent=4)
        logger.info(f"[{taskId}] Status updated: {status_data.get('current_stage', 'Unknown Stage')}")
    except Exception as e:
        logger.error(f"[{taskId}] Failed to save task runningStatus: {e}", exc_info=True)

def send_callback(taskId: int, examId: int, subjectId: int, runningStatus: str, executionStage: int, callback_url: str):
    """发送任务阶段回调。"""
    payload = {
        "taskId": taskId,
        "examId": examId,
        "subjectId": subjectId,
        "runningStatus": runningStatus,
        "executionStage": executionStage,
    }
    try:
        response = requests.post(callback_url, json=payload, timeout=10)
        response.raise_for_status()
        logger.info(f"[{taskId}] Successfully sent {runningStatus} callback for stage '{executionStage}' to {callback_url}.")
    except requests.exceptions.RequestException as e:
        logger.error(f"[{taskId}] Failed to send {runningStatus} callback for stage '{executionStage}' to {callback_url}: {e}", exc_info=True)
    except Exception as e:
        logger.error(f"[{taskId}] An unexpected error occurred while sending callback for stage '{executionStage}': {e}", exc_info=True)

def result_send_callback(payload: List, result_callback_url: str):
    """发送最终结果或批量中间结果的回调。"""
    if not payload:
        return
    taskId = payload[0].get("taskId")
    correctionType = payload[0].get("correctionType")
    imageName = payload[0].get("imageName") # Note: This will only show the first image name for logging

    try:
        response = requests.post(result_callback_url, json=payload, timeout=20)
        response.raise_for_status()
        logger.info(f"[{taskId}] Successfully sent result_callback for correctionType '{correctionType}' to {result_callback_url}. Image: {imageName}")
    except requests.exceptions.RequestException as e:
        logger.error(f"[{taskId}] Failed to send result_callback for correctionType '{correctionType}' to {result_callback_url}: {e}", exc_info=True)
    except Exception as e:
        logger.error(f"[{taskId}] An unexpected error occurred while sending result_callback: {e}", exc_info=True)

def read_json_file(file_path):
    """读取 JSON 文件。"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

# --- TaskProcessor 类定义 ---

class TaskProcessoressay:
    """
    处理作文批改任务的类。
    模仿 hu_loop_work.py 的结构，将过程式逻辑封装到类方法中。
    """
    def __init__(self, request: MyRequest, config: Dict[str, Any], stop_event: threading.Event):
        """初始化任务处理器。"""
        self.request = request
        self.config = config
        self.stop_event = stop_event
        self.task_id = str(self.request.taskId)
        
        # 设置路径和状态
        self.output_path = self._setup_paths()
        self.stage_results: Dict[str, Any] = {}
        self.current_status = {
            "taskId": self.task_id,
            "overall_status": "in_progress",
            "current_stage": "Initializing",
            "progress": 0,
            "stage_results": self.stage_results
        }
 # 配置回调 URLs
        self.external_callback_url = self.config['api_endpoints'].get('external_callback_url')
        self.result_callback_url = self.config['api_endpoints'].get('result_callback_url')
        # Hardcoded config path from original code
        self.config_path = "/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/hu_config.yaml"
        
        # 获取图片文件列表
        self.abs_image_files = self._get_image_files_with_full_path()
        # self.request.inferImageList = [os.path.basename(x) for x in self.abs_image_files]
        if self.request.correctionType==1 and (self.request.trailEvalNum>0) and (len(self.request.inferImageList)==0):
            self.request.inferImageList = sample_two_groups_by_prefix([os.path.basename(x) for x in self.abs_image_files], SAMPLE_COUNT=min(len(self.abs_image_files),self.request.trailEvalNum))

        if len(self.request.inferImageList)>0:
            target_image_names = set(self.request.inferImageList)
            self.request.inferImageList = [os.path.basename(f) for f in self.abs_image_files if os.path.basename(f) in target_image_names]    
        if not self.external_callback_url or not self.result_callback_url:
             logger.warning(f"[{self.task_id}] No external_callback_url or result_callback_url found in config.yaml. Skipping external callbacks.")

    def _setup_paths(self) -> str:
        """设置并创建所有必要的输出路径，返回主输出目录。"""
        # 原 process_tasks 中使用的输出目录
        output_dir = os.path.join(
            self.config['paths']['output_path_begin'],
            str(self.request.examId),
            str(self.request.subjectId),
            str(self.request.modelQuestionNum),
            str(self.request.correctionType),
            str(self.request.batchNumber),
            str(self.request.taskId)
        )
        os.makedirs(output_dir, exist_ok=True)
        
        # 确保请求保存路径目录存在
        request_save_dir = os.path.join(
            self.config['paths']['output_path_begin'],
            str(self.request.examId),
            str(self.request.subjectId),
            "request_dir"
        )
        os.makedirs(request_save_dir, exist_ok=True)
        
        return output_dir

    def _get_image_files_with_full_path(self) -> List[str]:
        """获取所有需要处理的图片文件的完整路径 (原 process_tasks 中的内部函数逻辑)。"""
        method = self.config["data_source"]["method"]
        image_dir = self.request.targetPath
        image_files = []
        
        if method == "minio":
            minio_config = self.config['data_source']['minio']
            minio_client = Minio(
                minio_config['endpoint'],
                access_key=minio_config['access_key'],
                secret_key=minio_config['secret_key'],
                secure=minio_config['secure']
            )
            bucket_name = minio_config['bucket_name']
            
            # 使用 list_objects 获取文件路径
            image_files = [obj.object_name for obj in minio_client.list_objects(bucket_name, prefix=image_dir, recursive=True)]
            
        else: # folder method
            full_path_dir = os.path.join(self.config['paths']['data_path_begin'], image_dir)
            if os.path.isdir(full_path_dir):
                image_files = [os.path.join(full_path_dir, f) for f in os.listdir(full_path_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
        # 根据 inferImageList 过滤
        # if self.request.correctionType==1 and (self.request.trailEvalNum>0) and (len(self.request.inferImageList)==0):
        #     self.request.inferImageList = sample_two_groups_by_prefix([os.path.basename(x) for x in image_files], SAMPLE_COUNT=min(len(image_files),self.request.trailEvalNum))

        # if len(self.request.inferImageList)>0:
        #     target_image_names = set(self.request.inferImageList)
        #     return [f for f in image_files if os.path.basename(f) in target_image_names]
        

        return image_files

    def _post_request(self, inferlist: List[str]) -> Optional[Dict[str, Any]]:
        """发送单个 POST 请求到作文批改服务。"""
        request = self.request
        config = self.config
        output_dir = self.output_path
        config_path = self.config_path
        text = request.scoringScale
        try:
            essay_type = text.split("#scale_table#")[0].split("#essay_type#")[1].replace("\n","")
            scoringScale = text.split("#scale_table#")[1]
        except:
            essay_type = "1"
            scoringScale = text
            # logger.error(f"[{self.task_id}] 无效的 scoringScale JSON 格式")

        data = {
            "img_list": inferlist,
            "additionalAnswers": request.additionalAnswers,
            "scoringScale": scoringScale,
            "ref_essay": request.referenceAnswer,
            "essay_type": essay_type,
            "pointVoList": request.pointVoList,
            "config_path": config_path,
            "output_dir": output_dir,
            "method": config["data_source"]["method"]
        }
        try:
            url = config['api_endpoints']['essay_url']
            response = requests.post(url, json=data, timeout=30) 
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"请求失败 for {inferlist[0]}: {e}")
            return None

    def _process_single_response(self, response_data: Dict[str, Any]) -> tuple[Optional[Dict[str, Any]], Optional[List]]:
        """处理单个 API 响应数据，进行评分计算和格式化。"""
        # (此方法包含了原 process_tasks 中结果处理的复杂逻辑，保持原逻辑不变)
        try:
            pointResultVoList = response_data['pointVoList']
            image_name = response_data['output_file'].rsplit('/')[-1].replace('.json', '.PNG')
            # if image_name=="37002000220059_00_2_14.PNG":
            #     print("")
            grade_1 = response_data.get("grade_1")
            grade_2 = response_data.get("grade_2")

            if grade_1 is None and grade_2 is None:
                return None, None

            # 选择用于输出 comment 的来源：优先 g1，其次 g2
            comment_src = grade_1 if grade_1 is not None else grade_2

            # 计算 sub_scores 和 total_score
            if grade_1 is None:
                g = grade_2
                sub_scores = [
                    float(g["content_score"]),
                    float(g["structure_score"]),
                    float(g["language_score"]),
                ]
                total_score = float(g["total_score"])

            elif grade_2 is None:
                g = grade_1
                sub_scores = [
                    float(g["content_score"]),
                    float(g["structure_score"]),
                    float(g["language_score"]),
                ]
                total_score = float(g["total_score"])

            else:
                g1, g2 = grade_1, grade_2
                sub_scores = [
                    (float(g1["content_score"]) + float(g2["content_score"])) / 2,
                    (float(g1["structure_score"]) + float(g2["structure_score"])) / 2,
                    (float(g1["language_score"]) + float(g2["language_score"])) / 2,
                ]
                total_score = (float(g1["total_score"]) + float(g2["total_score"])) / 2

            # 生成最终 comment（不会因 grade_1 为 None 报错）
            comment = (
                "1、内容方面：" + comment_src.get("content_comment", "") +
                "2、结构方面：" + comment_src.get("structure_comment", "") +
                "3、语言方面：" + comment_src.get("language_comment", "") +
                "作文整体：" + comment_src.get("comment", "")
            )
            org_total_score = sum([x['pointScore'] for x in pointResultVoList])
            ocr_text_len = len(response_data.get('ocr_text', ''))
            
            # 2. 字数扣分逻辑 (保持原逻辑不变)
            cut_pct = 1
            cut_max_pct = 0
            if ocr_text_len < 2: cut_pct, cut_max_pct = 0, 0
            elif ocr_text_len < 20: cut_pct, cut_max_pct = 3/60, 2/60
            elif ocr_text_len < 150: cut_pct, cut_max_pct = 6/60, 3/60
            elif ocr_text_len < 200: cut_pct, cut_max_pct = 10/60, 3/60
            elif ocr_text_len < 300: cut_pct, cut_max_pct = 20/60, 3/60
            elif ocr_text_len < 400: cut_pct, cut_max_pct = 25/60, 4/60
            elif ocr_text_len < 500: cut_pct, cut_max_pct = 30/60, 5/60
            elif ocr_text_len < 600: cut_pct, cut_max_pct = 40/60, 6/60
            elif ocr_text_len < 700: cut_pct, cut_max_pct = 50/60, 7/60
            else: cut_pct, cut_max_pct = 60/60, 8/60
                
            total_score = min(round(org_total_score * cut_pct, 0), total_score)
            total_score = max(round(org_total_score * cut_max_pct, 0), total_score)
            
            # 3. 细项分数按比例分配
            begain_total_score = np.sum(sub_scores)
            converted_list = []

            if begain_total_score == 0:
                for item in pointResultVoList:
                    converted_list.append({"pointName": item['pointName'], "aiPointResult": 0})
            else:
                for i in range(3):
                    new_score = round(sub_scores[i] / begain_total_score * total_score, 0)
                    converted_list.append({"pointName": pointResultVoList[i]['pointName'], "aiPointResult": new_score})
            
            # 4. 格式化输出数据
            
            
            out_data = {
                "image_name": image_name,
                "pointVoList": converted_list,
                "comment": comment,
                "score": total_score,
                "aiContent": response_data['ocr_text']
            }
            
            # 5. 格式化 CSV 数据
            def get_scores(grade_data):
                return [
                    float(grade_data.get('total_score', 0.0)),
                    float(grade_data.get('content_score', 0.0)),
                    float(grade_data.get('structure_score', 0.0)),
                    float(grade_data.get('language_score', 0.0))
                ]
            
            g1_scores = get_scores(grade_1) if grade_1 else [0.0] * 4
            g2_scores = get_scores(grade_2) if grade_2 else [0.0] * 4

            out_csv_data = [image_name] + g1_scores + g2_scores + [total_score]
            
            return out_data, out_csv_data
            
        except Exception as e:
            logger.error(f"Error processing single response data for task {self.task_id}: {e}", exc_info=True)
            return None, None
            
    def _send_blank_results_callback(self, df_blank: pd.DataFrame, request: BaseModel, result_callback_url: str):
        """发送空白检测结果的回调。"""
        # (原 process_tasks 中的内嵌逻辑，逻辑不变)
        end_num_min = min(set([x.split(".")[0][-2:] for x in df_blank['image_path']]))
        check_results = df_blank[df_blank['blank'] == 0]
        check_results = check_results[[x.split(".")[0][-2:] == end_num_min for x in check_results['image_path']]]
        check_results_2 = check_results
        
        if len(check_results_2) > 0:
            batch_size = min(500000, len(check_results_2))
            
            for i in range(0, len(check_results_2), batch_size):
                batch = check_results_2.iloc[i:i + batch_size]
                payloads = []
                for index, row in batch.iterrows():
                    imageName = os.path.basename(row['image_path'])
                    # Hardcoded values from original code for blank images:
                    payload = {
                        "taskId": request.taskId,
                        "examId": request.examId,
                        "subjectId": request.subjectId,
                        "imageName": imageName,
                        "aiResult": 0.0,
                        "correctionType": request.correctionType,
                        "isBlank": 1,
                        "reason": 20,
                        "aiContent": ""
                    }
                    payloads.append(payload)

                result_send_callback(payload=payloads, result_callback_url=result_callback_url)

    def _send_final_results_callback(self, lines: List[Dict], request: BaseModel, result_callback_url: str):
        """发送最终批改结果的回调。"""
        # (原 process_tasks 末尾的逻辑，逻辑不变)
        payloads = []
        for line in lines:
            if len(line) == 0:
                continue
            
            imageName = os.path.basename(line['image_name'])
            
            payload = {
                "taskId": request.taskId,
                "examId": request.examId,
                "subjectId": request.subjectId,
                "imageName": imageName,
                "aiResult": float(line['score']),
                "correctionType": request.correctionType,
                "isBlank": 0,
                "reason": line['comment'],
                "aiContent": str(line['aiContent']),
                'pointResultVoList': line['pointVoList'],
            }
            payloads.append(payload)

        result_send_callback(payload=payloads, result_callback_url=result_callback_url)

    def process_task(self):
        """主任务执行逻辑。"""
        
        request = self.request
        config = self.config
        task_id_for_logging = self.task_id
        current_status = self.current_status
        output_dir = self.output_path
        
        # 1. 状态初始化与回调
        save_task_status(config['paths']['output_path_begin'], task_id_for_logging, current_status)

        if self.external_callback_url:
            send_callback(
                taskId=request.taskId,
                examId=request.examId,
                subjectId=request.subjectId,
                runningStatus=1,
                executionStage=current_status["progress"],
                callback_url=self.external_callback_url
            )

        if request.questionType != 2:
             logger.info(f"[{task_id_for_logging}] Question type is not 2. Skipping processing.")
             return self.stage_results
        
        start_time = time.time()
        
        # 2. 保存请求数据
        request_save_path = os.path.join(
            config['paths']['output_path_begin'],
            str(request.examId),
            str(request.subjectId),
            "request_dir",
            f'request_{request.subjectId}_{request.modelQuestionNum}_{request.correctionType}_{request.batchNumber}_{request.taskId}.json'
        )
        with open(request_save_path, 'w', encoding='utf-8') as f:
            json.dump(request.dict(), f, indent=2, ensure_ascii=False)
        
        # 3. Minio 客户端设置
        image_dir = request.targetPath
        config_path = self.config_path
        
        def sort_by_last_two_chars(item: str) -> str:
             return int(item.split(".")[0].split("_")[-1])
             
        minio_config = load_config(config_path)['data_source']['minio']
        client = Minio(
            minio_config['endpoint'],
            access_key=minio_config['access_key'],
            secret_key=minio_config['secret_key'],
            secure=minio_config['secure']
        )
        
        # 4. 空白检测 (Blank Detection)
        inferImageList_paths = [os.path.join(image_dir, img) for img in request.inferImageList]
        
        def blank_fun(image_path, method, client, minio_config):
             if method == "folder":
                 img = readpng_fun(method="folder", file_path=image_path)
             elif method == "minio":
                 img = readpng_fun(method="minio", client=client , object_name = image_path, bucket_name=minio_config['bucket_name'])
             return is_blank_composition(img)

        blank_path = os.path.join(output_dir, "blank.csv")
        
        if os.path.isfile(blank_path):
            df_blank = pd.read_csv(blank_path)
        else:
            blank_results = [None] * len(inferImageList_paths)
            max_workers = 10
            
            with ThreadPoolExecutor(max_workers=max_workers) as exe:
                futures = {}
                for idx, image_path in enumerate(inferImageList_paths):
                    future = exe.submit(blank_fun, image_path, config["data_source"]["method"], client, minio_config)
                    futures[future] = (idx, image_path)

                for future in concurrent.futures.as_completed(futures):
                    idx, image_path = futures[future]
                    try:
                        res = future.result()
                        blank_results[idx] = res
                    except Exception as e:
                        logger.error(f"Error processing image {image_path}: {e}")
                        blank_results[idx] = None
            
            df_blank = pd.DataFrame([inferImageList_paths, blank_results]).T
            df_blank.columns = ['image_path', 'blank']
            df_blank.to_csv(blank_path, index=False)
            
            # 发送空白结果回调
            if self.result_callback_url and request.correctionType == 0:
                self._send_blank_results_callback(df_blank, request, self.result_callback_url)

        # 5. 过滤非空白图片并排序
        inferImageList_filtered = df_blank.loc[df_blank['blank'] == 1, 'image_path'].tolist()
        inferImageList_filtered = sorted(inferImageList_filtered, key=sort_by_last_two_chars)
        result_original = group_files_by_prefix(inferImageList_filtered)

        # 6. 并发调用外部批改 API
        response_data_raw = []

        if 1==2:
            response_data_raw = []
            for inferlist in result_original:
                try:
                    with open(os.path.join(output_dir,"json",inferlist[0].rsplit('/')[-1].replace('.PNG','.json')), 'r', encoding='utf-8') as f:
                        result = json.load(f)
                    response_data_raw.append(result)
                except:
                    pass

        MAX_THREADS = 2
        BATCH_SIZE = 10
        MAX_RETRIES = 2
        
        # [修正 D] 确保 start_time 已定义
        start_time = time.time() 
        processed_count = 0
        response_data_raw = [] # 假设这个列表用于存储成功的结果
        
        current_requests = result_original
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
            # 循环进行初始尝试 (0) 和最多 MAX_RETRIES (1, 2, 3) 次重试
            for attempt in range(MAX_RETRIES + 1): 
                if not current_requests:
                    # 所有请求都已成功处理
                    # processed_count 应该等于 len(result_original)
                    logger.info(f"[{request.taskId}] All requests processed successfully after {attempt} attempts.")
                    break
                    
                if attempt > 0:
                    # [优化 E] 重试前等待
                    sleep_time = 2 ** (attempt - 1)  # 简单指数回退: 1s, 2s, 4s
                    logger.warning(f"[{request.taskId}] Starting retry attempt {attempt}/{MAX_RETRIES} for {len(current_requests)} requests. Waiting {sleep_time}s.")
                    time.sleep(sleep_time) # 阻塞式等待
                else:
                    logger.info(f"[{request.taskId}] Starting initial inference attempt for {len(current_requests)} requests.")
                    
                # 提交当前批次的请求
                # 注意：如果 current_requests 很大，map 会在内存中存储所有 futures
                future_results = executor.map(self._post_request, current_requests)
                
                next_requests_to_retry = []
                
                # 遍历结果和原始请求
                for original_request, result in zip(current_requests, future_results):
                    # 假设 original_request 有一个唯一的 id 键
                    # request_id = original_request.get('id', 'N/A') 

                    if result is not None:
                        # 成功获取结果
                        response_data_raw.append(result)
                        
                        processed_count += 1
                        # 批量日志记录
                        if processed_count % BATCH_SIZE == 0:
                            elapsed_time = time.time() - start_time
                            logger.info(f"[{request.taskId}] 成功处理 {processed_count} 条记录。时间{elapsed_time:.2f}s")
                    else:
                        # 推理失败
                        if attempt < MAX_RETRIES:
                            # 允许重试，加入下一批重试列表
                            next_requests_to_retry.append(original_request)
                            # [优化 G] 记录准备重试的请求
                            logger.debug(f"[{request.taskId}] Request {request_id} failed in attempt {attempt}. Will retry.")
                        else:
                            # 达到最大重试次数，不再重试
                            # [优化 G] 记录最终失败的请求 ID
                            logger.error(f"[{request.taskId}] Request {request_id} failed after {MAX_RETRIES + 1} attempts and will not be retried.")
                
                # [修正 A] 更新 current_requests 为下一批需要重试的请求
                current_requests = next_requests_to_retry
            
            # 记录当前重试失败数
            if current_requests and attempt < MAX_RETRIES:
                 logger.warning(f"[{request.taskId}] Attempt {attempt + 1} finished. {len(current_requests)} requests failed and will be retried.")
        # 7. 结果处理和评分计算
        response_data_list = []
        out_csv_data_list = []
        
        for response_data in response_data_raw:
            processed_data, out_csv_data = self._process_single_response(response_data)
            if processed_data:
                response_data_list.append(processed_data)
                out_csv_data_list.append(out_csv_data)
        
        # 8. 保存 CSV 结果
        new_columns = ['image_name','total_score_g1','content_score_g1','structure_score_g1','language_score_g1','total_score_g2','content_score_g2','structure_score_g2','language_score_g2','total_score']
        out_csv_data_df = pd.DataFrame(out_csv_data_list, columns=new_columns)
        out_csv_data_df.to_csv(os.path.join(output_dir, "result.csv"), index=False)

        # 9. 最终回调
        elapsed_seconds = time.time() - start_time
        elapsed_hours = elapsed_seconds / 3600
        logger.info(f"[{request.taskId}] Task completed in {elapsed_hours:.2f} hours.")
        
        if self.result_callback_url and len(response_data_list) > 0:
             self._send_final_results_callback(response_data_list, request, self.result_callback_url)
             
             if self.external_callback_url:
                 send_callback(
                     taskId=request.taskId,
                     examId=request.examId,
                     subjectId=request.subjectId,
                     runningStatus=2,
                     executionStage=current_status["progress"],
                     callback_url=self.external_callback_url
                 )

        return self.stage_results


def process_tasks(stop_event: threading.Event, request: MyRequest, config: dict = None):
    # 這裡將 request 參數的類型提示為 MyRequest
    # 如果調用方不傳入 MyRequest 物件，請在外部進行轉換
    request = MyRequest(**request.dict())  # Convert dict to MyRequest
    if not isinstance(request, MyRequest):
        logger.error("Invalid request object. Expected MyRequest instance.")
        return {"overall_status": "failure", "error": "Invalid request object."}
        
    processor = TaskProcessoressay(request, config, stop_event)
    return processor.process_task()
# --- 主执行块 (main block) ---

if __name__ == '__main__':
    # 假设 load_config 函数可用，且 config.yaml 路径正确
    config = load_config("/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/hu_config.yaml")
    
    # 重新定义 MyRequest，以便在 __main__ 中使用
        
    my_data_dict = {
  "taskId": 31,
  "examId": 485,
  "subjectId": 2173,
  "targetPath": "2025年度广东省中职学校“3加证书”系统性考试提高考试/语文/C_IMAGES/SPLIT_9/20251201164658_9",
  "correctionType": 1,
  "trailEvalNum": 2,
  "modelQuestionNum": "23",
  "batchNumber": "20251201164658_9",
  "referenceAnswer": "\"\"",
  "instructType": 1,
  "inferImageList": [
    "33035000180017_00_2_10.PNG",
    "33035000180017_00_2_11.PNG",
    "33035000180017_00_2_9.PNG",
    "33199000220021_00_2_10.PNG",
    "33199000220021_00_2_11.PNG",
    "33199000220021_00_2_9.PNG"
  ],
  "additionalAnswers": "#essay_type#1\n#scale_table#近年来，每到中秋节，关于怎么过节，不同群体却有不同的偏好和选择。老一辈早早买好了月饼，年轻人却认为月饼高油、高糖、高热量，不爱吃；家长盘算着“一家人整整齐齐”过个节，孩子却想趁着难得的假期，去“有风的地方”旅游；老一辈青睐游园、猜灯谜等传统项目，Z世代却更喜欢国潮非遗体验、中秋主题音乐会等新潮活动。\n有人不禁要问：当传统的习俗远去，节日的味道还在吗？传统节日怎样兼容“传统味”与“时代感”？如何让年轻人爱过、过好传统节日？\n以上材料引发了你怎样的感触与思考？请写一篇700字以上的文章。\n要求：自选角度，自拟标题，自选文体（诗歌除外）",
  "questionType": 2,
  "scoringScale": "【内容（20分）】\nA（16-20分）：\n深度紧扣“传统节日中‘传统味’与‘时代感’的兼容以及让年轻人爱过、过好传统节日”的核心议题。能精准剖析不同群体对传统节日形式选择差异的根源（如生活观念、时代发展、代际认知），全面深入探讨“节日味道的本质”“传统味与时代感兼容的方式”“吸引年轻人接纳传统节日的策略”。能提升到更高立意，如“传统节日对民族文化传承的价值”“科技时代的节日创新与发展关系”。论证深入，例证具有现实针对性和典型性（如不同地区中秋活动、代际态度变化案例等）。\n\nB（11-15分）：\n文章围绕“传统味、时代感与年轻人过传统节日”展开，有一定分析。能区分不同群体的过节偏好，并结合材料说明代际差异（如月饼口味、活动方式等）。有基本例证，但对差异成因分析较浅；对“传统味与时代感如何兼容”的论述不够充分，立意未提升到文化传承或时代命题层面，整体思考偏表层。\n\nC（6-10分）：\n整体涉及“传统节日”主题，理解材料观点基本准确。能提到不同群体的过节方式差异，但未建立该差异与“传统节日传承”的明确关系。缺乏典型例证，论述偏罗列；观点口号化（如反复强调“要重视传承”），缺少现实结合与深入分析。\n\nD（0-5分）：\n内容偏离主题，未围绕“传统味—时代感—年轻人过节”展开（如只谈手机、只谈娱乐活动等）。对材料理解存在明显错误，如将“群体差异”误解为“地区习俗不同”。内容空洞无例证，观点模糊甚至与材料核心立意相悖（如称“传统节日不必创新”）。\n\n【结构（20分）】\nA（16-20分）：\n结构严谨完整，层次清晰。开头吸引人，中间论证紧扣主题，结尾总结升华。段落衔接自然，逻辑流畅，整体结构成熟。\n\nB（11-15分）：\n结构较为合理，层次清晰。开头与结尾基本呼应主题，中间论述有序。存在轻微逻辑或过渡问题，但不影响整体阅读。\n\nC（6-10分）：\n结构略显松散，层次不分明。开头与结尾呼应较弱，中间论述存在跳跃或重复，整体结构需加强。\n\nD（0-5分）：\n结构混乱无序，段落之间缺乏关联。论述跳跃、重复，严重影响理解。\n\n【语言（20分）】\nA（16-20分）：\n语言流畅准确，有文采。用词贴切，句式丰富，修辞得当。无明显错别字或语病，阅读体验优质。全文不少于700字。\n\nB（11-15分）：\n语言较流畅，有一定文采。用词基本准确，句式有变化。偶有错别字或语病，但不影响整体阅读。全文不少于700字。\n\nC（6-10分）：\n语言基本通顺但欠缺文采，用词较简单，句式单一。错别字与语病较明显，对阅读造成一定影响。字数不少于500字。\n\nD（0-5分）：\n语言不通顺，错别字语病严重。句式混乱，用词不当。阅读体验差，影响理解。字数不足350字。\n注意：字数不足700字，每少50字扣1分。全文不足400字，综合给分不能超过20分。不足200字，10分以下评分，不再扣字数分。只写一两句话的，给1分或2分，不评0分。",
  "questionScore": 60.0,
  "pointVoList": [
    {
      "pointName": "23-1",
      "pointScore": 20.0
    },
    {
      "pointName": "23-2",
      "pointScore": 20.0
    },
    {
      "pointName": "23-3",
      "pointScore": 20.0
    }
  ]
}
    
    request = MyRequest(**my_data_dict)
    stop_event = threading.Event()
    result: dict[str, str] | Dict[str, Any] = process_tasks(stop_event,request,config)