#!/usr/bin/env python3
"""
后端服务器
提供视频分析API接口
"""

import os
import sys
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from pathlib import Path
import uuid
import shutil

# FastAPI相关导入
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# 数据处理相关导入
import cv2
import numpy as np
from pydantic import BaseModel, Field
import sqlite3
from contextlib import contextmanager

# 导入数据模型
from data_models import (
    VideoMetadata, DetectionResult, DetectionTask, PlayerInfo,
    AnalysisStatistics, ExportTask, FieldCalibration, AppConfig
)

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="足球比赛视频分析API",
    description="提供视频上传、球员检测、轨迹分析等功能的RESTful API",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
active_tasks: Dict[str, DetectionTask] = {}
video_metadata_cache: Dict[str, VideoMetadata] = {}
detection_results_cache: Dict[str, List[DetectionResult]] = {}
websocket_connections: Dict[str, List[WebSocket]] = {}

# 数据库管理
class DatabaseManager:
    """数据库管理器"""
    
    def __init__(self, db_path: str = "data/analysis.db"):
        self.db_path = db_path
        self.init_database()
        
    @contextmanager
    def get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
            
    def init_database(self):
        """初始化数据库"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with self.get_connection() as conn:
            # 创建视频表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    filepath TEXT NOT NULL,
                    duration REAL NOT NULL,
                    fps REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    total_frames INTEGER NOT NULL,
                    format TEXT NOT NULL,
                    codec TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    upload_time TEXT NOT NULL,
                    processing_status TEXT NOT NULL DEFAULT 'pending',
                    metadata TEXT
                )
            ''')
            
            # 创建检测任务表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS detection_tasks (
                    task_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    current_frame INTEGER NOT NULL DEFAULT 0,
                    total_frames INTEGER NOT NULL DEFAULT 0,
                    estimated_remaining_time REAL NOT NULL DEFAULT 0.0,
                    fps REAL NOT NULL DEFAULT 0.0,
                    parameters TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id)
                )
            ''')
            
            # 创建检测结果表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS detection_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    bbox_x REAL NOT NULL,
                    bbox_y REAL NOT NULL,
                    bbox_w REAL NOT NULL,
                    bbox_h REAL NOT NULL,
                    world_x REAL NOT NULL,
                    world_y REAL NOT NULL,
                    confidence REAL NOT NULL,
                    team_id INTEGER,
                    is_visible BOOLEAN NOT NULL DEFAULT TRUE,
                    velocity_x REAL DEFAULT 0.0,
                    velocity_y REAL DEFAULT 0.0,
                    acceleration_x REAL DEFAULT 0.0,
                    acceleration_y REAL DEFAULT 0.0,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES detection_tasks(task_id)
                )
            ''')
            
            # 创建标注表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS annotations (
                    annotation_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    annotation_type TEXT NOT NULL,
                    track_id INTEGER,
                    bbox_x REAL,
                    bbox_y REAL,
                    bbox_w REAL,
                    bbox_h REAL,
                    world_x REAL,
                    world_y REAL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    user_notes TEXT,
                    is_manual BOOLEAN NOT NULL DEFAULT FALSE,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id)
                )
            ''')
            
            # 创建轨迹合并记录表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS track_merges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    source_track_id INTEGER NOT NULL,
                    target_track_id INTEGER NOT NULL,
                    merge_reason TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    merge_frame INTEGER NOT NULL,
                    similarity_score REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id)
                )
            ''')
            
            conn.commit()
            
    def save_video_metadata(self, metadata: VideoMetadata):
        """保存视频元数据"""
        with self.get_connection() as conn:
            conn.execute('''
                INSERT OR REPLACE INTO videos 
                (video_id, filename, filepath, duration, fps, width, height, 
                 total_frames, format, codec, file_size, upload_time, 
                 processing_status, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                metadata.video_id, metadata.filename, metadata.filepath,
                metadata.duration, metadata.fps, metadata.width, metadata.height,
                metadata.total_frames, metadata.format, metadata.codec,
                metadata.file_size, metadata.upload_time.isoformat(),
                metadata.processing_status, json.dumps(metadata.metadata)
            ))
            conn.commit()
            
    def get_video_metadata(self, video_id: str) -> Optional[VideoMetadata]:
        """获取视频元数据"""
        with self.get_connection() as conn:
            cursor = conn.execute('SELECT * FROM videos WHERE video_id = ?', (video_id,))
            row = cursor.fetchone()
            
            if row:
                return VideoMetadata(
                    video_id=row['video_id'],
                    filename=row['filename'],
                    filepath=row['filepath'],
                    duration=row['duration'],
                    fps=row['fps'],
                    width=row['width'],
                    height=row['height'],
                    total_frames=row['total_frames'],
                    format=row['format'],
                    codec=row['codec'],
                    file_size=row['file_size'],
                    upload_time=datetime.fromisoformat(row['upload_time']),
                    processing_status=row['processing_status'],
                    metadata=json.loads(row['metadata']) if row['metadata'] else {}
                )
        return None
        
    def save_detection_task(self, task: DetectionTask):
        """保存检测任务"""
        with self.get_connection() as conn:
            conn.execute('''
                INSERT OR REPLACE INTO detection_tasks 
                (task_id, video_id, status, progress, current_frame, total_frames,
                 estimated_remaining_time, fps, parameters, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                task.task_id, task.video_id, task.status, task.progress,
                task.current_frame, task.total_frames, task.estimated_remaining_time,
                task.fps, json.dumps(task.parameters),
                task.created_at.isoformat(), task.updated_at.isoformat()
            ))
            conn.commit()
            
    def get_detection_task(self, task_id: str) -> Optional[DetectionTask]:
        """获取检测任务"""
        with self.get_connection() as conn:
            cursor = conn.execute('SELECT * FROM detection_tasks WHERE task_id = ?', (task_id,))
            row = cursor.fetchone()
            
            if row:
                return DetectionTask(
                    task_id=row['task_id'],
                    video_id=row['video_id'],
                    status=row['status'],
                    progress=row['progress'],
                    current_frame=row['current_frame'],
                    total_frames=row['total_frames'],
                    estimated_remaining_time=row['estimated_remaining_time'],
                    fps=row['fps'],
                    parameters=json.loads(row['parameters']) if row['parameters'] else {},
                    created_at=datetime.fromisoformat(row['created_at']),
                    updated_at=datetime.fromisoformat(row['updated_at'])
                )
        return None
        
    def save_detection_results(self, task_id: str, results: List[DetectionResult]):
        """保存检测结果"""
        with self.get_connection() as conn:
            # 先删除该任务的旧结果
            conn.execute('DELETE FROM detection_results WHERE task_id = ?', (task_id,))
            
            # 插入新结果
            for result in results:
                conn.execute('''
                    INSERT INTO detection_results 
                    (task_id, frame_id, track_id, bbox_x, bbox_y, bbox_w, bbox_h,
                     world_x, world_y, confidence, team_id, is_visible, velocity_x,
                     velocity_y, acceleration_x, acceleration_y, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    task_id, result.frame_id, result.track_id,
                    result.bbox[0], result.bbox[1], result.bbox[2], result.bbox[3],
                    result.world_coords[0], result.world_coords[1], result.confidence,
                    result.team_id, result.is_visible,
                    result.velocity[0], result.velocity[1],
                    result.acceleration[0], result.acceleration[1],
                    result.frame_id / 30.0  # 假设30fps
                ))
                
            conn.commit()
            
    def get_detection_results(self, task_id: str, frame_start: int = None, 
                            frame_end: int = None, track_ids: List[int] = None) -> List[DetectionResult]:
        """获取检测结果"""
        with self.get_connection() as conn:
            query = 'SELECT * FROM detection_results WHERE task_id = ?'
            params = [task_id]
            
            if frame_start is not None:
                query += ' AND frame_id >= ?'
                params.append(frame_start)
                
            if frame_end is not None:
                query += ' AND frame_id <= ?'
                params.append(frame_end)
                
            if track_ids:
                placeholders = ','.join('?' * len(track_ids))
                query += f' AND track_id IN ({placeholders})'
                params.extend(track_ids)
                
            query += ' ORDER BY frame_id, track_id'
            
            cursor = conn.execute(query, params)
            results = []
            
            for row in cursor:
                results.append(DetectionResult(
                    track_id=row['track_id'],
                    frame_id=row['frame_id'],
                    bbox=[row['bbox_x'], row['bbox_y'], row['bbox_w'], row['bbox_h']],
                    world_coords=[row['world_x'], row['world_y']],
                    confidence=row['confidence'],
                    team_id=row['team_id'],
                    is_visible=bool(row['is_visible']),
                    velocity=[row['velocity_x'], row['velocity_y']],
                    acceleration=[row['acceleration_x'], row['acceleration_y']]
                ))
                
            return results

# 初始化数据库管理器
db_manager = DatabaseManager()

# Pydantic模型
class VideoUploadResponse(BaseModel):
    """视频上传响应"""
    video_id: str
    filename: str
    duration: float
    fps: float
    resolution: List[int]
    upload_time: str
    status: str

class DetectionStartRequest(BaseModel):
    """检测启动请求"""
    video_id: str
    parameters: Dict[str, Any] = Field(default_factory=dict)

class DetectionStartResponse(BaseModel):
    """检测启动响应"""
    task_id: str
    status: str
    estimated_time: int
    webhook_url: str

class AnnotationAddRequest(BaseModel):
    """标注添加请求"""
    video_id: str
    frame_id: int
    annotations: List[Dict[str, Any]]

class AnnotationUpdateRequest(BaseModel):
    """标注更新请求"""
    video_id: str
    updates: List[Dict[str, Any]]

class AnnotationDeleteRequest(BaseModel):
    """标注删除请求"""
    video_id: str
    deletions: List[Dict[str, Any]]
    reason: str = ""

class TrackMergeRequest(BaseModel):
    """轨迹合并请求"""
    video_id: str
    merges: List[Dict[str, Any]]

class TrackSplitRequest(BaseModel):
    """轨迹分割请求"""
    video_id: str
    track_id: int
    split_frame: int
    split_reason: str = ""

class ExportRequest(BaseModel):
    """导出请求"""
    video_id: str
    export_format: str = "csv"
    data_types: List[str] = Field(default_factory=lambda: ["detections", "trajectories", "statistics"])
    time_range: Optional[List[float]] = None
    track_ids: Optional[List[int]] = None

# API端点
@app.post("/api/v1/videos/upload", response_model=VideoUploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    metadata: str = Form(None)
):
    """上传视频文件"""
    try:
        # 检查文件类型
        if not file.filename.lower().endswith(tuple(AppConfig.VIDEO_FORMATS)):
            raise HTTPException(status_code=400, detail="不支持的文件格式")
            
        # 生成视频ID
        video_id = str(uuid.uuid4())
        
        # 保存文件
        file_path = os.path.join(AppConfig.VIDEOS_DIR, f"{video_id}_{file.filename}")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # 获取视频信息
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="无法打开视频文件")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        # 创建元数据
        metadata_obj = VideoMetadata(
            video_id=video_id,
            filename=file.filename,
            filepath=file_path,
            duration=duration,
            fps=fps,
            width=width,
            height=height,
            total_frames=total_frames,
            format=file.filename.split('.')[-1],
            codec='unknown',
            file_size=os.path.getsize(file_path),
            upload_time=datetime.now(),
            metadata=json.loads(metadata) if metadata else {}
        )
        
        # 保存到数据库
        db_manager.save_video_metadata(metadata_obj)
        
        # 添加到缓存
        video_metadata_cache[video_id] = metadata_obj
        
        return VideoUploadResponse(
            video_id=video_id,
            filename=file.filename,
            duration=duration,
            fps=fps,
            resolution=[width, height],
            upload_time=metadata_obj.upload_time.isoformat(),
            status="processing"
        )
        
    except Exception as e:
        logger.error(f"视频上传失败: {e}")
        raise HTTPException(status_code=500, detail=f"视频上传失败: {str(e)}")

@app.get("/api/v1/videos/{video_id}")
async def get_video_info(video_id: str):
    """获取视频信息"""
    # 先从缓存中查找
    if video_id in video_metadata_cache:
        metadata = video_metadata_cache[video_id]
    else:
        # 从数据库中查找
        metadata = db_manager.get_video_metadata(video_id)
        if metadata:
            video_metadata_cache[video_id] = metadata
            
    if not metadata:
        raise HTTPException(status_code=404, detail="视频未找到")
        
    return {
        "success": True,
        "data": {
            "video_id": metadata.video_id,
            "filename": metadata.filename,
            "duration": metadata.duration,
            "fps": metadata.fps,
            "resolution": [metadata.width, metadata.height],
            "total_frames": metadata.total_frames,
            "status": metadata.processing_status,
            "metadata": metadata.metadata
        }
    }

@app.get("/api/v1/videos/{video_id}/frames/{frame_number}")
async def get_video_frame(video_id: str, frame_number: int, 
                         format: str = "jpg", quality: int = 85):
    """获取视频帧"""
    # 获取视频元数据
    metadata = db_manager.get_video_metadata(video_id)
    if not metadata:
        raise HTTPException(status_code=404, detail="视频未找到")
        
    # 检查帧号是否有效
    if frame_number < 0 or frame_number >= metadata.total_frames:
        raise HTTPException(status_code=400, detail="无效的帧号")
        
    try:
        # 打开视频文件
        cap = cv2.VideoCapture(metadata.filepath)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise HTTPException(status_code=500, detail="无法读取帧")
            
        # 转换颜色空间
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 编码图像
        if format.lower() == "jpg":
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
            encoded = cv2.imencode(".jpg", frame, encode_params)[1]
        else:
            encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
            encoded = cv2.imencode(".png", frame, encode_params)[1]
            
        # 保存临时文件
        temp_file = f"/tmp/frame_{video_id}_{frame_number}.{format}"
        with open(temp_file, "wb") as f:
            f.write(encoded.tobytes())
            
        return FileResponse(temp_file, media_type=f"image/{format}")
        
    except Exception as e:
        logger.error(f"获取视频帧失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取视频帧失败: {str(e)}")

@app.post("/api/v1/detection/start", response_model=DetectionStartResponse)
async def start_detection(request: DetectionStartRequest, background_tasks: BackgroundTasks):
    """启动检测任务"""
    # 检查视频是否存在
    metadata = db_manager.get_video_metadata(request.video_id)
    if not metadata:
        raise HTTPException(status_code=404, detail="视频未找到")
        
    # 生成任务ID
    task_id = str(uuid.uuid4())
    
    # 创建检测任务
    task = DetectionTask(
        task_id=task_id,
        video_id=request.video_id,
        status="started",
        total_frames=metadata.total_frames,
        parameters=request.parameters
    )
    
    # 保存任务
    db_manager.save_detection_task(task)
    active_tasks[task_id] = task
    
    # 启动后台处理
    background_tasks.add_task(process_video_detection, task_id)
    
    return DetectionStartResponse(
        task_id=task_id,
        status="started",
        estimated_time=300,  # 估计5分钟
        webhook_url=f"ws://localhost:8000/ws/detection/{task_id}"
    )

@app.get("/api/v1/detection/progress/{task_id}")
async def get_detection_progress(task_id: str):
    """获取检测进度"""
    if task_id in active_tasks:
        task = active_tasks[task_id]
    else:
        task = db_manager.get_detection_task(task_id)
        
    if not task:
        raise HTTPException(status_code=404, detail="任务未找到")
        
    return {
        "success": True,
        "data": task.to_dict()
    }

@app.get("/api/v1/detection/results/{task_id}")
async def get_detection_results(task_id: str, frame_start: int = None, 
                               frame_end: int = None, track_ids: str = None):
    """获取检测结果"""
    # 解析track_ids参数
    track_id_list = None
    if track_ids:
        track_id_list = [int(x) for x in track_ids.split(',')]
        
    # 从数据库获取结果
    results = db_manager.get_detection_results(task_id, frame_start, frame_end, track_id_list)
    
    # 按帧分组
    detections_by_frame = {}
    for result in results:
        if result.frame_id not in detections_by_frame:
            detections_by_frame[result.frame_id] = []
        detections_by_frame[result.frame_id].append(result)
        
    # 转换为响应格式
    frame_detections = []
    for frame_id in sorted(detections_by_frame.keys()):
        detections = detections_by_frame[frame_id]
        frame_detections.append({
            "frame_id": frame_id,
            "timestamp": frame_id / 30.0,  # 假设30fps
            "detections": [
                {
                    "track_id": det.track_id,
                    "bbox": det.bbox,
                    "world_coords": det.world_coords,
                    "confidence": det.confidence,
                    "team_id": det.team_id,
                    "is_visible": det.is_visible,
                    "velocity": det.velocity if hasattr(det, 'velocity') else None
                }
                for det in detections
            ]
        })
        
    # 计算统计数据
    statistics = {
        "total_tracks": len(set(det.track_id for det in results)),
        "average_confidence": sum(det.confidence for det in results) / len(results) if results else 0,
        "detection_rate": len(detections_by_frame) / (frame_end - frame_start + 1) if frame_start and frame_end else 0.5
    }
    
    return {
        "success": True,
        "data": {
            "task_id": task_id,
            "detections": frame_detections,
            "statistics": statistics
        }
    }

@app.post("/api/v1/annotations/add")
async def add_annotation(request: AnnotationAddRequest):
    """添加人工标注"""
    try:
        annotation_ids = []
        
        with db_manager.get_connection() as conn:
            for annotation in request.annotations:
                annotation_id = annotation.get('annotation_id', str(uuid.uuid4()))
                
                conn.execute('''
                    INSERT INTO annotations 
                    (annotation_id, video_id, frame_id, annotation_type, track_id,
                     bbox_x, bbox_y, bbox_w, bbox_h, world_x, world_y, confidence,
                     user_notes, is_manual, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    annotation_id,
                    request.video_id,
                    request.frame_id,
                    annotation.get('type', 'bbox'),
                    annotation.get('track_id'),
                    annotation.get('bbox', [0, 0, 0, 0])[0] if annotation.get('bbox') else None,
                    annotation.get('bbox', [0, 0, 0, 0])[1] if annotation.get('bbox') else None,
                    annotation.get('bbox', [0, 0, 0, 0])[2] if annotation.get('bbox') else None,
                    annotation.get('bbox', [0, 0, 0, 0])[3] if annotation.get('bbox') else None,
                    annotation.get('world_coords', [0, 0])[0] if annotation.get('world_coords') else None,
                    annotation.get('world_coords', [0, 0])[1] if annotation.get('world_coords') else None,
                    annotation.get('confidence', 1.0),
                    annotation.get('user_notes'),
                    True,  # 人工标注
                    datetime.now().isoformat()
                ))
                
                annotation_ids.append(annotation_id)
                
            conn.commit()
            
        return {
            "success": True,
            "data": {
                "annotation_id": annotation_ids[0] if annotation_ids else None,
                "status": "added",
                "affected_frames": list(set(ann['frame_id'] for ann in request.annotations))
            }
        }
        
    except Exception as e:
        logger.error(f"添加标注失败: {e}")
        raise HTTPException(status_code=500, detail=f"添加标注失败: {str(e)}")

@app.put("/api/v1/annotations/update")
async def update_annotation(request: AnnotationUpdateRequest):
    """更新标注"""
    try:
        updated_count = 0
        
        with db_manager.get_connection() as conn:
            for update in request.updates:
                frame_id = update['frame_id']
                track_id = update['track_id']
                updates_data = update['updates']
                
                # 构建更新SQL
                update_fields = []
                params = []
                
                if 'bbox' in updates_data:
                    bbox = updates_data['bbox']
                    update_fields.extend(['bbox_x = ?', 'bbox_y = ?', 'bbox_w = ?', 'bbox_h = ?'])
                    params.extend(bbox)
                    
                if 'world_coords' in updates_data:
                    world_coords = updates_data['world_coords']
                    update_fields.extend(['world_x = ?', 'world_y = ?'])
                    params.extend(world_coords)
                    
                if 'confidence' in updates_data:
                    update_fields.append('confidence = ?')
                    params.append(updates_data['confidence'])
                    
                if update_fields:
                    query = f"UPDATE detection_results SET {', '.join(update_fields)} WHERE frame_id = ? AND track_id = ?"
                    params.extend([frame_id, track_id])
                    
                    cursor = conn.execute(query, params)
                    updated_count += cursor.rowcount
                    
            conn.commit()
            
        return {
            "success": True,
            "data": {
                "status": "updated",
                "updated_count": updated_count
            }
        }
        
    except Exception as e:
        logger.error(f"更新标注失败: {e}")
        raise HTTPException(status_code=500, detail=f"更新标注失败: {str(e)}")

@app.delete("/api/v1/annotations/delete")
async def delete_annotations(request: AnnotationDeleteRequest):
    """删除标注"""
    try:
        deleted_count = 0
        
        with db_manager.get_connection() as conn:
            for deletion in request.deletions:
                frame_id = deletion['frame_id']
                track_id = deletion['track_id']
                deletion_type = deletion.get('deletion_type', 'single')
                
                if deletion_type == 'single':
                    # 删除单个检测结果
                    cursor = conn.execute(
                        'DELETE FROM detection_results WHERE frame_id = ? AND track_id = ?',
                        (frame_id, track_id)
                    )
                    deleted_count += cursor.rowcount
                elif deletion_type == 'track':
                    # 删除整个轨迹
                    cursor = conn.execute(
                        'DELETE FROM detection_results WHERE track_id = ?',
                        (track_id,)
                    )
                    deleted_count += cursor.rowcount
                elif deletion_type == 'frame_range':
                    # 删除帧范围内的检测结果
                    start_frame = deletion.get('start_frame', frame_id)
                    end_frame = deletion.get('end_frame', frame_id)
                    cursor = conn.execute(
                        'DELETE FROM detection_results WHERE track_id = ? AND frame_id BETWEEN ? AND ?',
                        (track_id, start_frame, end_frame)
                    )
                    deleted_count += cursor.rowcount
                    
            conn.commit()
            
        return {
            "success": True,
            "data": {
                "status": "deleted",
                "deleted_count": deleted_count
            }
        }
        
    except Exception as e:
        logger.error(f"删除标注失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除标注失败: {str(e)}")

@app.post("/api/v1/tracks/merge")
async def merge_tracks(request: TrackMergeRequest):
    """合并轨迹"""
    try:
        merged_count = 0
        
        with db_manager.get_connection() as conn:
            for merge in request.merges:
                source_id = merge['source_track_id']
                target_id = merge['target_track_id']
                
                # 更新source_track_id的检测结果为target_track_id
                cursor = conn.execute(
                    'UPDATE detection_results SET track_id = ? WHERE track_id = ?',
                    (target_id, source_id)
                )
                merged_count += cursor.rowcount
                
                # 记录合并操作
                conn.execute('''
                    INSERT INTO track_merges 
                    (video_id, source_track_id, target_track_id, merge_reason, 
                     confidence, merge_frame, similarity_score, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    request.video_id,
                    source_id,
                    target_id,
                    merge['merge_reason'],
                    merge['confidence'],
                    0,  # 这里应该使用实际的合并帧
                    merge.get('similarity_score', 0.0),
                    datetime.now().isoformat()
                ))
                
            conn.commit()
            
        return {
            "success": True,
            "data": {
                "status": "merged",
                "merged_tracks": len(request.merges),
                "affected_frames": merged_count
            }
        }
        
    except Exception as e:
        logger.error(f"合并轨迹失败: {e}")
        raise HTTPException(status_code=500, detail=f"合并轨迹失败: {str(e)}")

@app.post("/api/v1/tracks/split")
async def split_track(request: TrackSplitRequest):
    """分割轨迹"""
    try:
        # 生成新的track_id
        new_track_id = request.track_id + 1000  # 简单的生成方式
        
        with db_manager.get_connection() as conn:
            # 将split_frame之后的帧分配给新的track_id
            cursor = conn.execute(
                'UPDATE detection_results SET track_id = ? WHERE track_id = ? AND frame_id >= ?',
                (new_track_id, request.track_id, request.split_frame)
            )
            
            affected_frames = cursor.rowcount
            
            conn.commit()
            
        return {
            "success": True,
            "data": {
                "status": "split",
                "original_track_id": request.track_id,
                "new_track_id": new_track_id,
                "split_frame": request.split_frame,
                "affected_frames": affected_frames
            }
        }
        
    except Exception as e:
        logger.error(f"分割轨迹失败: {e}")
        raise HTTPException(status_code=500, detail=f"分割轨迹失败: {str(e)}")

@app.get("/api/v1/tracks/conflicts/{video_id}")
async def get_track_conflicts(video_id: str):
    """获取轨迹冲突信息"""
    try:
        # 这里应该实现更复杂的冲突检测算法
        # 暂时返回模拟数据
        conflicts = [
            {
                "conflict_type": "id_switch",
                "track_id": 8,
                "frame_range": [8400, 8600],
                "confidence": 0.87,
                "suggested_action": "split_track"
            },
            {
                "conflict_type": "duplicate_id",
                "track_ids": [15, 23],
                "similarity": 0.92,
                "suggested_action": "merge_tracks"
            }
        ]
        
        return {
            "success": True,
            "data": {
                "video_id": video_id,
                "conflicts": conflicts
            }
        }
        
    except Exception as e:
        logger.error(f"获取轨迹冲突失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取轨迹冲突失败: {str(e)}")

@app.post("/api/v1/export/data")
async def export_data(request: ExportRequest, background_tasks: BackgroundTasks):
    """导出分析数据"""
    try:
        export_id = str(uuid.uuid4())
        
        # 创建导出任务
        export_task = ExportTask(
            export_id=export_id,
            video_id=request.video_id,
            export_format=request.export_format,
            data_types=request.data_types,
            time_range=request.time_range,
            track_ids=request.track_ids,
            status="preparing"
        )
        
        # 启动后台导出任务
        background_tasks.add_task(process_data_export, export_task)
        
        return {
            "success": True,
            "data": {
                "export_id": export_id,
                "status": "preparing",
                "download_url": f"/api/v1/export/download/{export_id}",
                "estimated_size": "15.2MB"
            }
        }
        
    except Exception as e:
        logger.error(f"导出数据失败: {e}")
        raise HTTPException(status_code=500, detail=f"导出数据失败: {str(e)}")

@app.get("/api/v1/export/status/{export_id}")
async def get_export_status(export_id: str):
    """获取导出状态"""
    # 这里应该查询数据库获取导出任务状态
    # 暂时返回模拟数据
    return {
        "success": True,
        "data": {
            "export_id": export_id,
            "status": "completed",
            "progress": 100,
            "file_path": "/exports/analysis_data.csv",
            "file_size": "15.2MB",
            "download_url": f"/api/v1/export/download/{export_id}"
        }
    }

@app.get("/api/v1/export/download/{export_id}")
async def download_export(export_id: str):
    """下载导出文件"""
    # 这里应该返回实际的导出文件
    # 暂时返回404
    raise HTTPException(status_code=404, detail="导出文件未找到")

@app.get("/api/v1/health")
async def health_check():
    """健康检查"""
    return {
        "success": True,
        "data": {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "active_tasks": len(active_tasks),
            "cached_videos": len(video_metadata_cache)
        }
    }

@app.get("/api/v1/info")
async def get_server_info():
    """获取服务器信息"""
    return {
        "success": True,
        "data": {
            "version": "1.0.0",
            "name": "足球比赛视频分析API",
            "features": [
                "视频上传和处理",
                "球员检测和跟踪",
                "轨迹分析",
                "人工标注",
                "数据导出"
            ],
            "supported_formats": AppConfig.VIDEO_FORMATS,
            "max_file_size": AppConfig.MAX_VIDEO_SIZE
        }
    }

# WebSocket端点
@app.websocket("/ws/detection/{task_id}")
async def websocket_detection(websocket: WebSocket, task_id: str):
    """检测任务WebSocket"""
    await websocket.accept()
    
    if task_id not in websocket_connections:
        websocket_connections[task_id] = []
    websocket_connections[task_id].append(websocket)
    
    try:
        while True:
            # 保持连接
            await websocket.receive_text()
            
    except WebSocketDisconnect:
        if task_id in websocket_connections:
            websocket_connections[task_id].remove(websocket)
            if not websocket_connections[task_id]:
                del websocket_connections[task_id]

# 后台任务
async def process_video_detection(task_id: str):
    """处理视频检测任务"""
    try:
        task = active_tasks.get(task_id)
        if not task:
            return
            
        # 更新任务状态
        task.status = "processing"
        task.updated_at = datetime.now()
        db_manager.save_detection_task(task)
        
        # 获取视频元数据
        metadata = db_manager.get_video_metadata(task.video_id)
        if not metadata:
            task.status = "failed"
            db_manager.save_detection_task(task)
            return
            
        # 模拟检测过程
        cap = cv2.VideoCapture(metadata.filepath)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        detection_results = []
        
        for frame_id in range(0, total_frames, 10):  # 每10帧处理一次
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            
            if not ret:
                continue
                
            # 模拟检测结果
            # 在实际应用中，这里应该调用真实的检测模型
            num_detections = np.random.randint(0, 5)
            
            for i in range(num_detections):
                # 生成随机检测结果
                x = np.random.randint(100, frame.shape[1] - 100)
                y = np.random.randint(100, frame.shape[0] - 100)
                w = np.random.randint(20, 80)
                h = np.random.randint(20, 80)
                
                # 转换为世界坐标（简化版本）
                world_x = (x / frame.shape[1]) * 105.0  # 标准足球场长度
                world_y = (y / frame.shape[0]) * 68.0   # 标准足球场宽度
                
                detection = DetectionResult(
                    track_id=np.random.randint(1, 30),
                    frame_id=frame_id,
                    bbox=[x, y, w, h],
                    world_coords=[world_x, world_y],
                    confidence=np.random.uniform(0.6, 0.95),
                    team_id=np.random.randint(1, 3),
                    is_visible=True
                )
                
                detection_results.append(detection)
                
            # 更新进度
            task.progress = (frame_id / total_frames) * 100
            task.current_frame = frame_id
            task.updated_at = datetime.now()
            
            # 每100帧保存一次结果
            if frame_id % 100 == 0:
                db_manager.save_detection_task(task)
                
            # 发送WebSocket更新
            if task_id in websocket_connections:
                message = {
                    "type": "progress_update",
                    "task_id": task_id,
                    "progress": task.progress,
                    "current_frame": frame_id,
                    "total_frames": total_frames
                }
                for ws in websocket_connections[task_id]:
                    try:
                        await ws.send_text(json.dumps(message))
                    except:
                        pass
                        
        cap.release()
        
        # 保存所有检测结果
        db_manager.save_detection_results(task_id, detection_results)
        
        # 更新任务状态
        task.status = "completed"
        task.progress = 100.0
        task.updated_at = datetime.now()
        db_manager.save_detection_task(task)
        
        # 发送完成通知
        if task_id in websocket_connections:
            message = {
                "type": "task_completed",
                "task_id": task_id,
                "status": "completed"
            }
            for ws in websocket_connections[task_id]:
                try:
                    await ws.send_text(json.dumps(message))
                except:
                    pass
                    
    except Exception as e:
        logger.error(f"检测任务失败: {e}")
        if task_id in active_tasks:
            task = active_tasks[task_id]
            task.status = "failed"
            db_manager.save_detection_task(task)

async def process_data_export(export_task: ExportTask):
    """处理数据导出任务"""
    try:
        # 这里应该实现实际的数据导出逻辑
        # 暂时只更新状态
        export_task.status = "completed"
        export_task.file_path = f"/exports/{export_task.export_id}.csv"
        export_task.file_size = "15.2MB"
        export_task.download_url = f"/api/v1/export/download/{export_task.export_id}"
        
        logger.info(f"数据导出完成: {export_task.export_id}")
        
    except Exception as e:
        logger.error(f"数据导出失败: {e}")
        export_task.status = "failed"

# 启动服务器
if __name__ == "__main__":
    uvicorn.run(
        "backend_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )