import sys
import os
import logging
import json
import uvicorn
import time
import ast
import itertools
# utils.py
import logging
import requests
import json
import threading
import concurrent.futures
import os
from typing import Dict, Any,Optional
import atexit # For saving state on exit
import time # Import time for last_updated timestamp
# os.chdir("/home/aixz/data/hxf/ai_check/src")
# sys.path.append("/home/aixz/data/hxf/ai_check/src/models")
# sys.path.append("/home/aixz/data/hxf/ai_check/src/models/det_model")
import shutil
# from our_cls import *
#import nltk
import difflib
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)
# import torch
# from models.det_model.det_postpross_prelab import PreLabel
# # from models.ocr_model.utils.hu_rec_qwen_latex_api import QWenInference_api
# from Pos_Former.datamodule.posformer_data import save_images_to_dict
# from models.ocr_model.utils.hu_rec_compare import latex_compare_model
# from models.ocr_model.utils.hu_llm_compare_qwenvl import LLMFormulaComparer_qwen
import concurrent.futures
MAXV = 999999999
#unset LD_LIBRARY_PATH#这个很重要
# from pytorch_lightning import seed_everything
# seed_everything(7)
import time
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel
# seed_everything(7)
# import mysql.connector
from contextlib import contextmanager
# from mysql.connector import Error
from dataclasses import dataclass
import re
import threading
import asyncio  # 导入 asyncio 模块
from fastapi.responses import JSONResponse  # 导入 JSONResponse
logger = logging.getLogger(__name__)
# import yaml
import os
import logging
import yaml
import os
import logging
import ctypes, inspect  # for hard kill
# logger = logging.getLogger(__name__)
import random
from typing import List, Dict
import io
from PIL import Image
from minio import Minio
import os
import difflib
import re
from collections import Counter
from sympy.parsing.latex import parse_latex
from sympy import simplify
import numpy as np
from collections import Counter
import re

class TaskCancelled(Exception):
    pass

def group_by_prefix_and_sample(file_list: List[str], sample_size: int = 300) -> Dict[str, List[str]]:
    """
    根据文件名前缀进行分组，并从每组中随机抽取指定数量的文件。

    Args:
        file_list: 包含所有文件名的列表。
        sample_size: 每组希望抽取的数量（默认为 300）。
        prefix_length: 用于分组的前缀长度 (例如 '33001000120011' 是 14 位)。

    Returns:
        一个字典，键为文件名前缀，值为抽样后的文件列表。
    """
    grouped_files: Dict[str, List[str]] = {}

    # 1. 分组
    prefix_length = file_list[0].find("_")
    for filename in file_list:
        # 提取文件名前缀
        prefix = filename[:prefix_length]
        
        if prefix not in grouped_files:
            grouped_files[prefix] = []
            
        grouped_files[prefix].append(filename)

    sampled_results: Dict[str, List[str]] = {}

    # 2. 抽样
    print("--- 分组统计 ---")
    for prefix, files in grouped_files.items():
        total_count = len(files)
        
        # 确定实际抽样数量：取 min(组内总数, 目标抽样数)
        actual_sample_size = min(total_count, sample_size)
        
        # 使用 random.sample 进行无放回随机抽样
        sampled_list = random.sample(files, actual_sample_size)
        
        sampled_results[prefix] = sampled_list
        
        print(f"前缀 {prefix}: 总数 {total_count} 个文件，实际抽取 {actual_sample_size} 个。")

    return sampled_results

import random
from typing import List, Dict, Tuple

def sample_two_groups_by_prefix(file_list: List[str], SAMPLE_COUNT: int = 300) -> Dict[str, List[str]]:
    """
    找出所有具有相同前缀的文件组，从中随机抽取两个前缀，并返回这两个前缀下的所有文件名。
    
    Args:
        file_list: 包含所有文件名的列表。
        prefix_len: 定义文件名前缀的长度 (默认为 14)。
        
    Returns:
        一个字典，键为被抽取的前缀，值为该前缀下的所有文件名列表。
    """
    prefix_len = file_list[0].find("_")
    # 1. 按前缀分组 (与前一个问题中的逻辑相同)
    grouped_files: Dict[str, List[str]] = {}
    for filename in file_list:
        if len(filename) >= prefix_len:
            prefix = filename[:prefix_len]
            if prefix not in grouped_files:
                grouped_files[prefix] = []
            grouped_files[prefix].append(filename)
            
    # 2. 筛选：找出所有包含多个文件的前缀 (即前缀一样的组)
    duplicate_prefix_groups = {
        prefix: files 
        for prefix, files in grouped_files.items() 
        if len(files) >= 1
    }
    
    # 获取所有有重复文件的前缀列表
    available_prefixes = list(duplicate_prefix_groups.keys())
    total_duplicate_groups = len(available_prefixes)

    # 3. 抽样：随机抽取 2 个前缀
    actual_sample_count = min(total_duplicate_groups, SAMPLE_COUNT)
    logger.info(f"检测到 {total_duplicate_groups} 个包含多个文件的独特前缀组。抽取了 {actual_sample_count} 个。")
    if actual_sample_count == 0:
        print("没有找到足够的文件组 (>= 2个文件) 进行抽取。")
        return {}

    # 随机抽取前缀
    sampled_prefixes = random.sample(available_prefixes, actual_sample_count)
    # print(f"实际抽取了 {actual_sample_count} 个具有相同前缀的组: {sampled_prefixes}")

    # 4. 收集结果：返回被抽取前缀下的所有文件
    final_result: Dict[str, List[str]] = {}
    for prefix in sampled_prefixes:
        final_result[prefix] = duplicate_prefix_groups[prefix]
    final_result_list = []
    for prefix, files in final_result.items():
        final_result_list.extend(files)
    return final_result_list

# # ----------------------------------------------------
# # 示例数据
# # ----------------------------------------------------
# example_files = [
#     # A组 (重复)
#     '33001000120011_a.PNG', '33001000120011_b.PNG', '33001000120011_c.PNG', 
#     # B组 (重复)
#     '33001000120012_a.PNG', '33001000120012_b.PNG',
#     # C组 (重复)
#     '33001000120013_x.PNG', '33001000120013_y.PNG',
#     # D组 (仅一个文件，会被忽略)
#     '33001000120014_single.PNG', 
#     # E组 (重复)
#     '33001000120015_1.PNG', '33001000120015_2.PNG',
# ]

# # 调用函数
# sampled_groups = sample_two_groups_by_prefix(example_files, SAMPLE_COUNT=2)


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
    # cleaned_text = re.sub(r'[^\w\s]', '', text) # 移除所有非字母数字和非空白符的字符
    cleaned_text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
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

def load_config(file_path):
    """Loads configuration from a YAML file."""
    try:
        with open(file_path, 'r') as f:
            config_data = yaml.safe_load(f)
        # logger.info(f"Successfully loaded configuration from {file_path}")
        return config_data
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {file_path}. Please create it.")
        sys.exit(1)
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file {file_path}: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading config from {file_path}: {e}")
        sys.exit(1)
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

from collections import defaultdict

def group_files_by_prefix(file_list):
    """
    根据文件名中的特定前缀（例如 '10010010010002_00_2' 或 '10010010010002_00_3'）
    对文件列表进行分组，并返回一个字典。

    分组键是通过移除文件名后缀和最后一个 '_' 之后的部分（如 '_13.PNG'）得到的。

    Args:
        file_list (list): 包含文件名的字符串列表。

    Returns:
        dict: 键为分组前缀，值为对应文件列表的字典。
    """
    # 使用 defaultdict(list) 可以方便地添加元素到列表中，
    # 而无需检查键是否存在
    grouped_dict = defaultdict(list)

    for filename in file_list:
        # 1. 找到最后一个 '_' 的位置
        # 例如: '10010010010002_00_2_13.PNG' -> 倒数第二个 '_' 后的部分是 '_13.PNG'
        try:
            # 找到最后一个下划线 '_' 的索引
            # last_underscore_index = filename.rsplit("/")[-1].find('_')
            last_underscore_index_1 = filename.rfind("/")+1
            last_underscore_index = filename[last_underscore_index_1:].find('_')+last_underscore_index_1
            
            # 检查是否找到下划线，并且确保后面还有内容（防止空切片）
            if last_underscore_index != -1 and last_underscore_index > 0:
                # 键就是从文件名开头到最后一个下划线的位置
                # 例如 '10010010010002_00_2_13.PNG'[:len - 7] -> '10010010010002_00_2'
                key = filename[:last_underscore_index]
            else:
                # 如果文件名中没有下划线，或者格式不符合预期，则使用整个文件名作为键
                key = filename
        except Exception:
            # 发生其他错误时，使用整个文件名作为键
            key = filename

        # 将文件添加到对应的键的列表中
        grouped_dict[key].append(filename)

    # 将 defaultdict 转换为普通的 dict 返回
    return list(dict(grouped_dict).values())
    # 定义您指定的完整分组前缀长度（10010010010002_00_2 长度为 18）

# Value: a dictionary containing {'thread': threading.Thread, 'stop_event': threading.Event, 'status': str}
running_tasks = {}
running_tasks_lock = threading.Lock() # To safely access running_tasks from multiple threads
persisted_task_history = {}
persisted_history_lock = threading.Lock() 

def load_task_state(config):
    """Loads task history from the persistence file."""
    global persisted_task_history
    TASK_HISTORY_FILE = config.get('task_history', {}).get('file_path')
    if os.path.exists(TASK_HISTORY_FILE):
        with persisted_history_lock:
            try:
                with open(TASK_HISTORY_FILE, 'r') as f:
                    loaded_data = json.load(f)
                    
                    # === 关键修改部分开始 ===
                    # 确保 loaded_data 是一个字典
                    if isinstance(loaded_data, list):
                        # 如果是列表，将其转换为字典，以 taskId 为键
                        processed_data = {str(item.get('taskId')): item for item in loaded_data if item.get('taskId') is not None}
                    elif isinstance(loaded_data, dict):
                        processed_data = loaded_data
                    else:
                        raise ValueError(f"Unexpected data type in JSON file: {type(loaded_data)}")
                    # === 关键修改部分结束 ===
                        
                    # For any tasks marked 'running' in the persisted state,
                    # set them to 'stopped' as the service just started.
                    for taskId, task_info in processed_data.items():
                        if task_info.get('status') == 'running':
                            task_info['status'] = 'stopped'
                            task_info['message'] = 'Task stopped due to service restart.'
                            task_info['last_updated'] = time.time()
                        persisted_task_history[taskId] = task_info
                        
                logger.info(f"Loaded task history from {TASK_HISTORY_FILE}.")
                
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON from {TASK_HISTORY_FILE}: {e}. Starting with empty history.")
                persisted_task_history = {} # Reset if file is corrupted
            except Exception as e:
                # 捕获新的 ValueError 或其他可能的错误
                logger.error(f"Error loading task state from {TASK_HISTORY_FILE}: {e}. Starting with empty history.")
                persisted_task_history = {}
    else:
        logger.info(f"No task history file found at {TASK_HISTORY_FILE}. Starting with empty history.")
# def load_task_state(config):
#     """Loads task history from the persistence file."""
#     global persisted_task_history
#     TASK_HISTORY_FILE = config.get('task_history', {}).get('file_path')
#     if os.path.exists(TASK_HISTORY_FILE):
#         with persisted_history_lock:
#             try:
#                 with open(TASK_HISTORY_FILE, 'r') as f:
#                     loaded_data = json.load(f)
#                     # For any tasks marked 'running' in the persisted state,
#                     # set them to 'stopped' as the service just started.
#                     for taskId, task_info in loaded_data.items():
#                         if task_info.get('status') == 'running':
#                             task_info['status'] = 'stopped'
#                             task_info['message'] = 'Task stopped due to service restart.'
#                             task_info['last_updated'] = time.time()
#                         persisted_task_history[taskId] = task_info
#                 logger.info(f"Loaded task history from {TASK_HISTORY_FILE}.")
#             except json.JSONDecodeError as e:
#                 logger.error(f"Error decoding JSON from {TASK_HISTORY_FILE}: {e}. Starting with empty history.")
#                 persisted_task_history = {} # Reset if file is corrupted
#             except Exception as e:
#                 logger.error(f"Error loading task state from {TASK_HISTORY_FILE}: {e}. Starting with empty history.")
#                 persisted_task_history = {}
#     else:
#         logger.info(f"No task history file found at {TASK_HISTORY_FILE}. Starting with empty history.")

def save_task_state():
    """Saves current task history to the persistence file."""
    with persisted_history_lock:
        try:
            # Create a serializable copy, ensuring no live thread objects are saved
            serializable_history = {}
            for taskId, task_info in persisted_task_history.items():
                # Make a copy to avoid modifying the original dict during iteration
                temp_info = task_info.copy()
                # Ensure 'request_params' is saved as a dictionary
                if 'request_params' in temp_info and not isinstance(temp_info['request_params'], dict):
                    # Assuming request_params was a Pydantic object, convert to dict
                    temp_info['request_params'] = temp_info['request_params'].dict()
                serializable_history[taskId] = temp_info

            with open(TASK_HISTORY_FILE, 'w') as f:
                json.dump(serializable_history, f, indent=4)
            logger.debug(f"Saved task history to {TASK_HISTORY_FILE}.")
        except Exception as e:
            #pass
            logger.error(f"Error saving task state to {TASK_HISTORY_FILE}: {e}")

# Register save_task_state to run on program exit
atexit.register(save_task_state)

def start_task_thread(taskId, target_function, request_params, config, *args, **kwargs):
    """
    Starts a function in a new thread and registers it.
    request_params: The original request object (or its dict representation) to store for history.
    """
    with running_tasks_lock:
        if taskId in running_tasks and running_tasks[taskId]['status'] == 'running':
            logger.warning(f"Task {taskId} is already running. Not starting a new one.")
            return False

        stop_event = threading.Event()
        thread_args = (stop_event, request_params, config) + args
        thread_kwargs = kwargs
        thread = threading.Thread(
            target=target_function,
            args=thread_args,
            kwargs=thread_kwargs,
            name=f"{taskId}", # 建议为线程命名，方便调试
            daemon=True # Allow the main program to exit even if threads are running
        )
        # thread = threading.Thread(target=target_function, args=(stop_event, *args), kwargs=kwargs)
        # thread.daemon = True # Allow the main program to exit even if threads are running
        thread.start()
        stored_request_params = request_params
        if hasattr(request_params, 'model_dump'): # Pydantic v2+
            stored_request_params = request_params.model_dump()
        elif hasattr(request_params, 'dict'): # Pydantic v1
            stored_request_params = request_params.dict()
        running_tasks[taskId] = {
            'thread': thread,
            'stop_event': stop_event,
            'status': 'running',
            'request_params': stored_request_params,
            'config': config, # 也存储 config，方便日后查询任务详情
            'start_time': time.time() # 记录任务启动时间
        }
        logger.info(f"Task {taskId} started in a new thread.")

    # Update persisted history
    with persisted_history_lock:
        persisted_task_history[taskId] = {
            **({} if not persisted_task_history.get(taskId) else persisted_task_history[taskId]), # Preserve existing metadata
            **running_tasks[taskId]['request_params'], # Add request parameters
            'status': 'running',
            'message': 'Task started.',
            'last_updated': time.time()
        }
    save_task_state() # Save state after starting a task
    return True


def is_any_task_running() -> bool:
    """
    Checks if there is any task currently marked as 'running' and whose thread is alive.
    Returns True if at least one task is running, False otherwise.
    """
    with running_tasks_lock:
        for taskId, task_info in running_tasks.items():
            # 检查任务是否标记为 'running' 并且其线程仍然活跃
            if task_info.get('status') == 'running' and task_info['thread'].is_alive():
                logger.info(f"Detected running task: {taskId}")
                return True
    return False
def stop_task_thread(taskId):
    """
    Signals a running task thread to stop and waits for it to finish.
    """
    with running_tasks_lock:
        if taskId not in running_tasks:
            logger.warning(f"Task {taskId} not found or not running.")
            return False
        
        task_info = running_tasks[taskId]
        if task_info['status'] == 'stopping' or task_info['status'] == 'stopped':
            logger.warning(f"Task {taskId} is already in state '{task_info['status']}'.")
            return False

        task_info['stop_event'].set() # Set the event to signal the thread to stop
        task_info['status'] = 'stopping'
        logger.info(f"Signal sent to stop task {taskId}.")
    
    # Update persisted history
    with persisted_history_lock:
        if taskId in persisted_task_history:
            persisted_task_history[taskId]['status'] = 'stopping'
            persisted_task_history[taskId]['message'] = 'Stop signal sent.'
            persisted_task_history[taskId]['last_updated'] = time.time()
    save_task_state() # Save state after sending stop signal
    return True

def get_task_status(taskId):
    """
    Returns the current status of a task from live running tasks or historical data.
    """
    with running_tasks_lock:
        if taskId in running_tasks:
            thread = running_tasks[taskId]['thread']
            if not thread.is_alive():
                # Thread died unexpectedly or finished, update status in live and history
                current_status = 'stopped'
                running_tasks[taskId]['status'] = current_status
                logger.info(f"Task {taskId} thread detected as dead, status updated to 'stopped'.")
                # Also update persisted history
                with persisted_history_lock:
                    if taskId in persisted_task_history:
                        persisted_task_history[taskId]['status'] = current_status
                        persisted_task_history[taskId]['message'] = 'Task completed or stopped unexpectedly.'
                        persisted_task_history[taskId]['last_updated'] = time.time()
                save_task_state() # Save state after updating status
            return running_tasks[taskId]['status']
    
    with persisted_history_lock:
        if taskId in persisted_task_history:
            return persisted_task_history[taskId]['status']
    
    return "not_found"

def _async_raise(tid, exctype):
    if not inspect.isclass(exctype):
        exctype = type(exctype)
    res = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(tid), ctypes.py_object(exctype))
    if res == 0:
        raise ValueError("invalid thread id")
    elif res > 1:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(tid), None)
        raise SystemError("PyThreadState_SetAsyncExc failed")

def force_kill_thread(thread: threading.Thread):
    _async_raise(thread.ident, SystemExit)

# def stop_task_thread_hard(taskId: str, grace_seconds: float = 2.0) -> bool:
#     """
#     先优雅停止（stop_event.set），宽限 grace_seconds 秒；
#     若线程仍存活，则 ctypes 注入 SystemExit 强杀。
#     """
#     # 先按原逻辑发 stop 信号
#     ok = stop_task_thread(taskId)
#     if not ok:
#         return False

#     with running_tasks_lock:
#         info = running_tasks.get(taskId)
#         if not info:
#             return True
#         thread = info['thread']

#     # 宽限时间
#     thread.join(timeout=grace_seconds)
#     if thread.is_alive():
#         logger.warning(f"Task {taskId} did not stop in {grace_seconds}s, force killing...")
#         try:
#             force_kill_thread(thread)
#         except Exception as e:
#             logger.error(f"Force kill failed for task {taskId}: {e}")
#             return False

#     # 更新状态
#     with persisted_history_lock:
#         hist = persisted_task_history.get(taskId, {})
#         hist['status'] = 'stopped'
#         hist['message'] = 'Task force-stopped.'
#         hist['last_updated'] = time.time()
#         persisted_task_history[taskId] = hist
#     save_task_state()
#     return True
def stop_task_thread_hard(taskId, grace_seconds: int = 2):
    """
    Attempts to forcefully terminate a thread using ctypes.
    This is UNSAFE and should be used with extreme caution.
    It immediately sets the status to 'stopped' if successful in signaling.
    """
    with running_tasks_lock:
        if taskId not in running_tasks:
            logger.warning(f"Task {taskId} not found or not running for hard stop.")
            return False

        task_info = running_tasks[taskId]
        if task_info['status'] == 'stopped':
            logger.warning(f"Task {taskId} is already in state '{task_info['status']}'.")
            return False

        thread = task_info['thread']
        thread_id = thread.ident # Get the native thread ID

        if thread_id is None:
            logger.error(f"Cannot get thread ID for task {taskId}. Unable to hard stop.")
            return False

        logger.info(f"Attempting hard stop for task {taskId} (Thread ID: {thread_id}).")

        try:
            # First, try a graceful stop (setting stop_event) for a short grace_seconds
            # This allows a chance for the task to clean up if it's designed to.
            # However, since process_tasks doesn't check stop_event, this is largely symbolic.
            # task_info['stop_event'].set() # Not relevant if process_tasks doesn't check it
            # thread.join(timeout=grace_seconds)

            if thread.is_alive():
                _async_raise(thread_id, SystemExit) # Attempt to raise SystemExit in the target thread
                logger.info(f"SystemExit signal sent to thread {thread_id} for task {taskId}.")
                # Give it a very brief moment to react
                time.sleep(0.1)
        except (ValueError, SystemError) as e:
            logger.error(f"Failed to send async exception to thread {thread_id} for task {taskId}: {e}")
            # If we failed to send the signal, maybe the thread already died or ID was invalid
            # In this case, we still want to update its status if it's not alive
        except Exception as e:
            logger.error(f"An unexpected error occurred during hard stop for task {taskId}: {e}")
            # Even if an error occurs during hard stop attempt, we'll try to update status.

        # Crucially, immediately update the status to 'stopped' here
        # regardless of whether the hard kill was technically "successful"
        # in instantly terminating the thread, as from the management perspective
        # we've sent the termination signal.
        task_info['status'] = 'stopped'
        task_info['message'] = 'Task forcefully terminated.'
        task_info['last_updated'] = time.time()
        logger.info(f"Task {taskId} status forcibly set to 'stopped'.")

        # Update persisted history immediately
        with persisted_history_lock:
            if taskId in persisted_task_history:
                persisted_task_history[taskId]['status'] = 'stopped'
                persisted_task_history[taskId]['message'] = task_info['message']
                persisted_task_history[taskId]['last_updated'] = time.time()
        save_task_state() # Save state after attempting hard stop

        return True

def cleanup_stopped_tasks():
    """
    Cleans up entries for threads that have finished executing.
    Call this periodically or after stopping a thread.
    """
    with running_tasks_lock:
        tasks_to_remove = []
        for taskId, task_info in running_tasks.items():
            if not task_info['thread'].is_alive():
                tasks_to_remove.append(taskId)
        
        for taskId in tasks_to_remove:
            # Join the thread to ensure it's fully terminated and resources are released
            # A small timeout can prevent indefinite blocking if the thread doesn't respond
            task_info = running_tasks[taskId]
            if task_info['thread'].is_alive():
                 task_info['thread'].join(timeout=1) # Wait up to 1 second for cleanup
            
            # Update history for this task
            with persisted_history_lock:
                if taskId in persisted_task_history:
                    # If it was marked stopping, now it's stopped.
                    # If it was running and thread died, now it's stopped.
                    if persisted_task_history[taskId]['status'] not in ['stopped', 'completed', 'failed']:
                        persisted_task_history[taskId]['status'] = 'stopped' # Default if not explicitly completed/failed
                        persisted_task_history[taskId]['message'] = 'Task thread terminated.'
                        persisted_task_history[taskId]['last_updated'] = time.time()
            del running_tasks[taskId] # Remove from live tracking
            logger.info(f"Task {taskId} thread finished and removed from live tracking.")
        save_task_state() # Save state after cleanup

# DB_CONFIG = {
#     'host': '192.168.1.187',
#     'port': 3306,
#     'database': 'ai_test',
#     'user': 'root',
#     'password': 'dfjg',
#     'auth_plugin': 'mysql_native_password'
# }
# db = Database(DB_CONFIG)

CONFIG_FILE_NAME = '/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/hu_config.yaml'
CONFIG_FILE_PATH = os.path.join(project_root, CONFIG_FILE_NAME)
# Load the configuration
config = load_config(CONFIG_FILE_PATH)

# Assign values to global variables, with fallbacks
# QWEN_API_URL = CONFIG.get('qwen_api', {}).get('url')
TASK_HISTORY_FILE = config.get('task_history', {}).get('file_path')

if __name__ == '__main__':
    # 初始化数据库
    pass