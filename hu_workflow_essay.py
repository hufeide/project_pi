# main.py
import sys
import os
import logging
import json
import requests
import uvicorn
import time
import ast
import itertools
import shutil
import concurrent.futures
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
import threading # Explicitly import threading
from typing import Literal, Optional, List ,Dict, Any
import ctypes, inspect  # for hard kill
from urllib.parse import urlparse
import yaml
#from hu_function 
import http.client
# Custom imports
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)
log_file_path = os.path.join(project_root, 'app.log')
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename=os.path.join(project_root, 'app.log')
                    )
logger = logging.getLogger(__name__)
# 抑制第三方库的 INFO 级别 HTTP 请求日志
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
# 抑制 httpx 库 (这是异步请求最常见的底层库)
logging.getLogger("httpx").setLevel(logging.WARNING)

# 禁用 Python 标准库的 HTTP/HTTPS 调试输出 (最强力的一招)
http.client.HTTPConnection.debuglevel = 0 
http.client.HTTPSConnection.debuglevel = 0
global TASK_HISTORY_FILE
# Import configurations and utilities
# import models.utils.hu_config # For API URLs
from utility.hu_function import *
CONFIG_FILE_NAME = '/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/hu_config.yaml'
config = load_config(CONFIG_FILE_NAME)
TASK_HISTORY_FILE = config.get('task_history', {}).get('file_path')
with open(TASK_HISTORY_FILE, "w", encoding="utf-8") as f:
    json.dump([], f, ensure_ascii=False, indent=2)
def parse_fun(url):
    parsed_url = urlparse(url)
    base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
    return base_url



# Constants
MAXV = 999999999

# FastAPI app
app = FastAPI()

# Pydantic models for request/response
class MyRequest(BaseModel):
    taskId: int
    examId: int
    subjectId: int
    targetPath: str
    correctionType: int
    trailEvalNum: int = None
    modelQuestionNum: str
    batchNumber: str
    referenceAnswer: str
    instructType: int  # 保持原命名（首字母大写）
    inferImageList: List[str] = []   # 保持原命名（首字母大写）
    additionalAnswers: str = ""
    questionType:int
    scoringScale:str
    questionScore:float
    pointVoList:List[dict] = [{}]

class ResultResponse(BaseModel):
    code: int
    message: str
    status: str = "started" # Default status for start command
class ApiStatus(BaseModel):
    name: str
    url: str
    status: str
    detail: str

class AllApisResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, List[ApiStatus]]

# Setup logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename=os.path.join(project_root, 'app.log')
                    )
logger = logging.getLogger(__name__)
try:
    from hu_loop_work_essay_second import process_tasks
except ImportError as e:
    logger.error(f"Failed to import process_tasks from hu_loop_work_essay.py: {e}")
    sys.exit(1)

# Initialize QWen API client using config


# Default timeout for API pings (in seconds)
DEFAULT_PING_TIMEOUT = 3

# Define your API endpoints and their health check paths
APIS_CONFIG = {
    "ocr_service": {
        "url": parse_fun(config['api_endpoints']['ocr_url']),
        "health_path": "/health"
    },
    "ocr_service_grade_1": {
        "url": parse_fun(config['api_endpoints']['grade_1_url']),
        "health_path": "/health"
    },
    "ocr_service_grade_2": {
        "url": parse_fun(config['api_endpoints']['grade_2_url']),
        "health_path": "/health"
    },
}


def process_marking_task(stop_event: threading.Event, request: MyRequest , config:dict):
    """
    This function contains the actual processing logic for your marking task.
    It takes a stop_event to allow external termination.
    """
    taskId = f"{request.taskId}"
    start_time_all = time.time()
    logger.info(f"Starting task {taskId} for project {request.subjectId}, question {request.modelQuestionNum}, batch {request.batchNumber}")

    task_status = 'failed' # Default to failed unless completed successfully
    message = 'Task failed due to unexpected error.'

    try:
        # Simulate some work
        # for i in range(10): # Example loop for processing
        #     if stop_event.is_set():
        #         message = f"Task stopped by external signal at step {i+1}."
        #         task_status = 'stopped'
        #         break
        #     logger.info(f"Task {taskId} working... step {i+1}/10")
        #     time.sleep(200) # Simulate work
        if stop_event.is_set():
            message = f"Task stopped by external signal"
            task_status = 'stopped'
            # break

        # loop_work_request = MyRequest(
        #     taskId=456,
        #     examId = 1000,
        #     subjectId = 123,
        #     targetPath="/home/aixz/data/hxf/data/png6",
        #     correctionType = 1,
        #     trailEvalNum = 30,
        #     modelQuestionNum="4",
        #     batchNumber="batch_1",
        #     referenceAnswer="$\\frac { 125 \\sqrt { 3 } \\pi } { 3 }$",
        #     instructType = 1,
        #     inferImageList=[],
        #     additionalAnswers=""
        # )
        
        # Call the actual processing function from hu_loop_work
        if 1==1:
            result = process_tasks(stop_event, request, config)
        
        if not stop_event.is_set():
            end_time_all = time.time()
            elapsed_minutes_all = (end_time_all - start_time_all) / 60
            print("已经启动")
            logger.info(f"Task {taskId} finished. Total running time: {elapsed_minutes_all:.2f} minutes")
            
            # Example: Save final report
            report_df = pd.DataFrame([[request.taskId, request.subjectId, request.modelQuestionNum, request.batchNumber, elapsed_minutes_all]]).T
            report_path = os.path.join(config["paths"]["output_path_begin"], f"{taskId}_summary.csv")
            # Ensure output directory exists
            os.makedirs(config["paths"]["output_path_begin"], exist_ok=True) 
            report_df.to_csv(report_path, header=False, index=False)
            logger.info(f"Task {taskId} summary saved to {report_path}")
            message = 'Task completed successfully.'
            task_status = 'completed'
            # else:
            # message = "Task stopped by external signal."
            # task_status = 'stopped'
    except TaskCancelled:
        message = 'Task stopped by user.'
        task_status = 'stopped'
        logger.info(f"Task {taskId} cancelled by user.")
    except Exception as e:
        logger.error(f"Error processing task {taskId}: {e}", exc_info=True)

        message = f"Task failed with error: {e}"
        task_status = 'failed'
    finally:
        # Update persistence after task completes, stops, or fails
        with persisted_history_lock:
            if taskId in persisted_task_history: # Ensure it exists in history
                persisted_task_history[taskId]['status'] = task_status
                persisted_task_history[taskId]['message'] = message
                persisted_task_history[taskId]['last_updated'] = time.time()
        save_task_state() # Save the updated state

        # Also remove from live running_tasks if it's no longer active
        with running_tasks_lock:
            if taskId in running_tasks:
                if not running_tasks[taskId]['thread'].is_alive():
                    del running_tasks[taskId]
                    logger.info(f"Task {taskId} removed from live tracking after completion/failure.")

def ping_api(api_name, url, health_path=None, timeout=DEFAULT_PING_TIMEOUT):
    """
    Pings a given API URL and returns its status.
    """
    check_url = f"{url.rstrip('/')}{health_path}" if health_path else url
    status_detail = "OK"
    is_ok = False

    try:
        response = requests.get(check_url, timeout=timeout)
        if response.status_code == 200:
            is_ok = True
        else:
            status_detail = f"Error: HTTP Status Code {response.status_code}"
            logger.warning(f"API '{api_name}' ({check_url}) returned non-200 status: {response.status_code}")
    except requests.exceptions.Timeout:
        status_detail = f"Down: Request timed out after {timeout} seconds."
        logger.error(f"API '{api_name}' ({check_url}) timed out.")
    except requests.exceptions.ConnectionError:
        status_detail = "Down: Connection refused or network unreachable."
        logger.error(f"API '{api_name}' ({check_url}) connection error.")
    except requests.exceptions.RequestException as e:
        status_detail = f"Down: An unexpected request error occurred: {e}"
        logger.error(f"API '{api_name}' ({check_url}) unexpected request error: {e}")

    return ApiStatus(
        name=api_name,
        url=check_url,
        status="UP" if is_ok else "DOWN",
        detail=status_detail
    )

# --- FastAPI Endpoints ---

@app.post("/trigger_task")
async def trigger_task_endpoint(request: MyRequest):
    """
    Triggers or stops a long-running marking task.
    command: 'start' to begin processing, 'stop' to attempt to terminate.
    """
    taskId = f"{request.taskId}"
    command = request.instructType
    cleanup_stopped_tasks() # Periodically clean up finished threads

    if command == 1:
        if is_any_task_running(): #
            # raise HTTPException(status_code=204, detail="Only one task can run at a time. Another task is already active.") #
            return ResultResponse(code=204, message="Only one task can run at a time. Another task is already active.") #
        success = start_task_thread(taskId, process_marking_task, request, config) # Pass request object for processing and for metadata
        if success:
            return ResultResponse(code=200,message=f"Task {taskId} started successfully.", taskId=taskId, status="started")
        else:
            # raise HTTPException(status_code=204, detail=f"Task {taskId} is already running. Cannot start a new one.")
            return ResultResponse(code=204, message=f"Task {taskId} is already running. Cannot start a new one.")
    elif command == 2:
        success = stop_task_thread_hard(taskId, grace_seconds=1)
        if success:
            return ResultResponse(code=200,message=f"Task {taskId} is being stopped (hard-kill enabled).", taskId=taskId, status="stopped")
            # return ResultResponse(message=f"Task {taskId} stopped successfully.", taskId=taskId, status="stopped")
        else:
            status = get_task_status(taskId)
            # raise HTTPException(status_code=203, detail=f"Task {taskId} not found or already {status}.")
            return ResultResponse(code=200, message=f"Task {taskId} not found or already {status}.")
    else:
        # raise HTTPException(status_code=400, detail="Invalid command. Use 'start' or 'stop'.")
        return ResultResponse(code=204, message="Invalid command. Use 'start' or 'stop'.")
@app.get("/task_status/{taskId}")
async def get_task_status_endpoint(taskId: int):
    """
    Get the current status of a specific task.
    """
    status = get_task_status(taskId) # This function now checks live and persisted history
    if status == "not_found":
        # raise HTTPException(status_code=203, detail=f"Task {taskId} not found.")
        return ResultResponse(code=203, message=f"Task {taskId} not found.")
    
    with persisted_history_lock:
        task_info = persisted_task_history.get(taskId, {})
        return {
            "taskId": taskId,
            "status": status,
            "message": task_info.get('message', 'No message.'),
            "last_updated": task_info.get('last_updated', 0),
            "request_params": task_info.get('request_params', {})
        }

@app.get("/list_tasks")
async def list_tasks_endpoint():
    """
    List all tracked tasks and their statuses (including historical).
    """
    cleanup_stopped_tasks() # Ensure live statuses are up-to-date and cleaned up
    
    all_tasks = {} # Combine live and persisted
    with persisted_history_lock:
        all_tasks.update(persisted_task_history) # Start with all historical tasks
    
    with running_tasks_lock:
        for taskId, task_info in running_tasks.items():
            # Override historical status with live status if task is currently running
            current_status = task_info['status']
            if current_status == 'running' and not task_info['thread'].is_alive(): # If thread died, update live and history
                 current_status = 'stopped'
                 running_tasks[taskId]['status'] = current_status
                 with persisted_history_lock:
                    if taskId in persisted_task_history:
                        persisted_task_history[taskId]['status'] = current_status
                        persisted_task_history[taskId]['message'] = 'Task completed or stopped unexpectedly.'
                        persisted_task_history[taskId]['last_updated'] = time.time()
            
            # Ensure request_params is a dict for API response
            request_params_for_response = task_info['request_params']
            if hasattr(request_params_for_response, 'dict'):
                request_params_for_response = request_params_for_response.dict()

            all_tasks[taskId] = {
                **all_tasks.get(taskId, {}), # Keep existing historical data if any
                'taskId': taskId,
                'status': current_status,
                'message': task_info.get('message', 'Currently running.'),
                'last_updated': time.time(),
                'request_params': request_params_for_response
            }

    # Format for response
    task_list_response = []
    for taskId, info in all_tasks.items():
        task_list_response.append({
            "taskId": taskId,
            "status": info.get('status'),
            "message": info.get('message', 'No message.'),
            "last_updated": info.get('last_updated', 0),
            "request_params": info.get('request_params', {})
        })
    
    return {"tasks": task_list_response}

# --- New endpoint for API monitoring ---
@app.get("/monitor/all_apis", response_model=AllApisResponse)
async def monitor_all_apis():
    """
    Monitors the status of all defined API endpoints.
    Returns the status of each API and an overall status.
    """
    api_results = []
    all_apis_are_up = True

    for api_name, config in APIS_CONFIG.items():
        result = ping_api(api_name, config["url"], config.get("health_path"))
        api_results.append(result)
        if result.status == "DOWN":
            all_apis_are_up = False

    if all_apis_are_up:
        return AllApisResponse(
            code=200,
            message="All monitored APIs are up.",
            data={"api_details": api_results}
        )
    else:
        return AllApisResponse(
            code=-1,
            message="Some APIs are down or reporting errors. Check details.",
            data={"api_details": api_results}
        )

@app.get("/health")
async def get_monitor_status():
    """
    Basic health check for the monitoring service itself.
    """
    return {"code": 200, "message": "API Monitor service is running."}

if __name__ == "__main__":
    load_task_state(config) # Load task history on startup
    uvicorn.run(app, host="0.0.0.0", port=8002)