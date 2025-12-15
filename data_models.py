#!/usr/bin/env python3
"""
数据模型定义
定义应用中使用的数据结构
"""

from dataclasses import dataclass, field
import json
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime
from enum import Enum

import cv2
import numpy as np


class AnnotationType(Enum):
    """标注类型"""
    BBOX = "bbox"
    POINT = "point"
    LINE = "line"
    POLYGON = "polygon"


class TeamID(Enum):
    """队伍ID"""
    UNKNOWN = 0
    TEAM_A = 1
    TEAM_B = 2
    REFEREE = 3
    OTHER = 4


class DetectionStatus(Enum):
    """检测状态"""
    VISIBLE = "visible"
    OCCLUDED = "occluded"
    INVISIBLE = "invisible"


@dataclass
class VideoMetadata:
    """视频元数据"""
    video_id: str
    filename: str
    filepath: str
    duration: float  # 秒
    fps: float
    width: int
    height: int
    total_frames: int
    format: str
    codec: str
    file_size: int
    upload_time: datetime
    processing_status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionResult:
    """检测结果"""
    track_id: int
    frame_id: int
    bbox: List[float]  # [x, y, width, height] in pixels
    world_coords: List[float]  # [x, y] in meters
    confidence: float
    team_id: Optional[int] = None
    is_visible: bool = True
    velocity: Optional[List[float]] = None  # [vx, vy] in m/s
    acceleration: Optional[List[float]] = None  # [ax, ay] in m/s²
    status: DetectionStatus = DetectionStatus.VISIBLE
    keypoints: Optional[List[List[float]]] = None  # 关键点坐标
    
    def __post_init__(self):
        """初始化后处理"""
        if self.velocity is None:
            self.velocity = [0.0, 0.0]
        if self.acceleration is None:
            self.acceleration = [0.0, 0.0]


@dataclass
class PlayerInfo:
    """球员信息"""
    track_id: int
    team_id: Optional[int] = None
    first_frame: int = 0
    last_frame: int = 0
    total_frames: int = 0
    avg_confidence: float = 0.0
    total_distance: float = 0.0
    max_speed: float = 0.0
    avg_speed: float = 0.0
    positions: List[List[float]] = field(default_factory=list)  # 所有位置点
    trajectory_data: Dict[str, Any] = field(default_factory=dict)
    
    def update_statistics(self, detection: DetectionResult):
        """更新统计数据"""
        self.total_frames += 1
        self.last_frame = max(self.last_frame, detection.frame_id)
        
        # 更新平均置信度
        total_conf = self.avg_confidence * (self.total_frames - 1) + detection.confidence
        self.avg_confidence = total_conf / self.total_frames
        
        # 存储位置数据
        self.positions.append(detection.world_coords)
        
        # 更新速度和距离统计
        if detection.velocity:
            speed = (detection.velocity[0]**2 + detection.velocity[1]**2)**0.5
            self.max_speed = max(self.max_speed, speed)
            
    def calculate_trajectory_statistics(self):
        """计算轨迹统计"""
        if len(self.positions) < 2:
            return
            
        # 计算总距离
        total_distance = 0.0
        speeds = []
        
        for i in range(1, len(self.positions)):
            x1, y1 = self.positions[i-1]
            x2, y2 = self.positions[i]
            distance = ((x2-x1)**2 + (y2-y1)**2)**0.5
            total_distance += distance
            
            # 假设30fps计算速度
            speed = distance * 30  # 转换为m/s
            speeds.append(speed)
            
        self.total_distance = total_distance
        
        if speeds:
            self.avg_speed = sum(speeds) / len(speeds)
            self.max_speed = max(speeds)
            
        # 存储轨迹数据
        self.trajectory_data = {
            'positions': self.positions,
            'total_distance': self.total_distance,
            'avg_speed': self.avg_speed,
            'max_speed': self.max_speed,
            'speeds': speeds
        }


@dataclass
class Annotation:
    """标注信息"""
    annotation_id: str
    frame_id: int
    annotation_type: AnnotationType
    track_id: Optional[int] = None
    bbox: Optional[List[float]] = None  # [x, y, width, height]
    points: Optional[List[List[float]]] = None  # 多点标注
    world_coords: Optional[List[float]] = None  # 世界坐标
    confidence: float = 1.0
    user_notes: Optional[str] = None
    is_manual: bool = False
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'annotation_id': self.annotation_id,
            'frame_id': self.frame_id,
            'annotation_type': self.annotation_type.value,
            'track_id': self.track_id,
            'bbox': self.bbox,
            'points': self.points,
            'world_coords': self.world_coords,
            'confidence': self.confidence,
            'user_notes': self.user_notes,
            'is_manual': self.is_manual,
            'timestamp': self.timestamp.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Annotation':
        """从字典创建"""
        return cls(
            annotation_id=data['annotation_id'],
            frame_id=data['frame_id'],
            annotation_type=AnnotationType(data['annotation_type']),
            track_id=data.get('track_id'),
            bbox=data.get('bbox'),
            points=data.get('points'),
            world_coords=data.get('world_coords'),
            confidence=data.get('confidence', 1.0),
            user_notes=data.get('user_notes'),
            is_manual=data.get('is_manual', False),
            timestamp=datetime.fromisoformat(data['timestamp'])
        )


@dataclass
class TrackMergeInfo:
    """轨迹合并信息"""
    source_track_id: int
    target_track_id: int
    merge_reason: str
    confidence: float
    merge_frame: int
    similarity_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'source_track_id': self.source_track_id,
            'target_track_id': self.target_track_id,
            'merge_reason': self.merge_reason,
            'confidence': self.confidence,
            'merge_frame': self.merge_frame,
            'similarity_score': self.similarity_score
        }


@dataclass
class TrackSplitInfo:
    """轨迹分割信息"""
    original_track_id: int
    new_track_id: int
    split_frame: int
    split_reason: str
    split_confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'original_track_id': self.original_track_id,
            'new_track_id': self.new_track_id,
            'split_frame': self.split_frame,
            'split_reason': self.split_reason,
            'split_confidence': self.split_confidence
        }


@dataclass
class DetectionTask:
    """检测任务信息"""
    task_id: str
    video_id: str
    status: str  # "pending", "processing", "completed", "failed"
    progress: float = 0.0
    current_frame: int = 0
    total_frames: int = 0
    estimated_remaining_time: float = 0.0
    fps: float = 0.0
    parameters: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'task_id': self.task_id,
            'video_id': self.video_id,
            'status': self.status,
            'progress': self.progress,
            'current_frame': self.current_frame,
            'total_frames': self.total_frames,
            'estimated_remaining_time': self.estimated_remaining_time,
            'fps': self.fps,
            'parameters': self.parameters,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }


@dataclass
class AnalysisStatistics:
    """分析统计信息"""
    total_tracks: int = 0
    total_detections: int = 0
    average_confidence: float = 0.0
    detection_rate: float = 0.0
    total_distance_all: float = 0.0
    average_speed_all: float = 0.0
    longest_track: int = 0
    manual_annotations: int = 0
    corrected_detections: int = 0
    deleted_detections: int = 0
    
    def update_statistics(self, detections: List[DetectionResult], 
                         player_infos: Dict[int, PlayerInfo]):
        """更新统计数据"""
        self.total_detections = len(detections)
        self.total_tracks = len(player_infos)
        
        # 计算平均置信度
        if detections:
            confidences = [d.confidence for d in detections]
            self.average_confidence = sum(confidences) / len(confidences)
            
        # 计算总距离和平均速度
        total_distance = 0.0
        speeds = []
        
        for player_info in player_infos.values():
            total_distance += player_info.total_distance
            if player_info.avg_speed > 0:
                speeds.append(player_info.avg_speed)
                
        self.total_distance_all = total_distance
        if speeds:
            self.average_speed_all = sum(speeds) / len(speeds)
            
        # 最长轨迹
        if player_infos:
            self.longest_track = max(p.total_frames for p in player_infos.values())
            
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'total_tracks': self.total_tracks,
            'total_detections': self.total_detections,
            'average_confidence': self.average_confidence,
            'detection_rate': self.detection_rate,
            'total_distance_all': self.total_distance_all,
            'average_speed_all': self.average_speed_all,
            'longest_track': self.longest_track,
            'manual_annotations': self.manual_annotations,
            'corrected_detections': self.corrected_detections,
            'deleted_detections': self.deleted_detections
        }


@dataclass
class ExportTask:
    """导出任务信息"""
    export_id: str
    video_id: str
    export_format: str  # "csv", "json", "excel"
    data_types: List[str]
    time_range: Optional[List[float]] = None
    track_ids: Optional[List[int]] = None
    status: str = "preparing"  # "preparing", "processing", "completed", "failed"
    progress: float = 0.0
    file_path: Optional[str] = None
    file_size: Optional[str] = None
    download_url: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'export_id': self.export_id,
            'video_id': self.video_id,
            'export_format': self.export_format,
            'data_types': self.data_types,
            'time_range': self.time_range,
            'track_ids': self.track_ids,
            'status': self.status,
            'progress': self.progress,
            'file_path': self.file_path,
            'file_size': self.file_size,
            'download_url': self.download_url,
            'created_at': self.created_at.isoformat()
        }


@dataclass
class FieldCalibration:
    """场地校准信息"""
    field_corners: List[List[float]]  # 4个角点的像素坐标
    field_dimensions: List[float]  # [length, width] in meters
    calibration_matrix: Optional[List[List[float]]] = None
    distortion_coefficients: Optional[List[float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'field_corners': self.field_corners,
            'field_dimensions': self.field_dimensions,
            'calibration_matrix': self.calibration_matrix,
            'distortion_coefficients': self.distortion_coefficients
        }


@dataclass
class APIResponse:
    """API响应"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'success': self.success,
            'data': self.data,
            'error': self.error,
            'message': self.message
        }


class CoordinateTransformer:
    """坐标转换器"""
    
    def __init__(self, field_calibration: FieldCalibration):
        self.field_calibration = field_calibration
        self.calibration_matrix = np.array(field_calibration.calibration_matrix) if field_calibration.calibration_matrix else None
        self.distortion_coeffs = np.array(field_calibration.distortion_coefficients) if field_calibration.distortion_coefficients else None
        
    def pixel_to_world(self, pixel_coords: List[float]) -> List[float]:
        """将像素坐标转换为世界坐标"""
        if not self.calibration_matrix:
            # 简单的线性变换
            px, py = pixel_coords
            # 假设图像尺寸为1920x1080
            img_width, img_height = 1920, 1080
            
            # 将像素坐标归一化到[0,1]
            norm_x = px / img_width
            norm_y = py / img_height
            
            # 映射到场地坐标
            world_x = norm_x * self.field_calibration.field_dimensions[0]
            world_y = norm_y * self.field_calibration.field_dimensions[1]
            
            return [world_x, world_y]
        else:
            # 使用透视变换
            # 这里需要实现更复杂的坐标转换算法
            return self._perspective_transform(pixel_coords)
            
    def world_to_pixel(self, world_coords: List[float]) -> List[float]:
        """将世界坐标转换为像素坐标"""
        if not self.calibration_matrix:
            # 简单的线性变换
            wx, wy = world_coords
            
            # 映射到像素坐标
            img_width, img_height = 1920, 1080
            px = (wx / self.field_calibration.field_dimensions[0]) * img_width
            py = (wy / self.field_calibration.field_dimensions[1]) * img_height
            
            return [px, py]
        else:
            # 使用逆透视变换
            return self._inverse_perspective_transform(world_coords)
            
    def _perspective_transform(self, pixel_coords: List[float]) -> List[float]:
        """透视变换"""
        # 实现透视变换算法
        # 这里使用简化的版本
        corners = np.array(self.field_calibration.field_corners)
        
        # 计算透视变换矩阵
        src_pts = corners.astype(np.float32)
        dst_pts = np.array([
            [0, 0],
            [self.field_calibration.field_dimensions[0], 0],
            [self.field_calibration.field_dimensions[0], self.field_calibration.field_dimensions[1]],
            [0, self.field_calibration.field_dimensions[1]]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        
        # 应用变换
        pixel_point = np.array([[pixel_coords]], dtype=np.float32)
        world_point = cv2.perspectiveTransform(pixel_point, M)
        
        return world_point[0][0].tolist()
        
    def _inverse_perspective_transform(self, world_coords: List[float]) -> List[float]:
        """逆透视变换"""
        corners = np.array(self.field_calibration.field_corners)
        
        # 计算逆透视变换矩阵
        src_pts = corners.astype(np.float32)
        dst_pts = np.array([
            [0, 0],
            [self.field_calibration.field_dimensions[0], 0],
            [self.field_calibration.field_dimensions[0], self.field_calibration.field_dimensions[1]],
            [0, self.field_calibration.field_dimensions[1]]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(dst_pts, src_pts)
        
        # 应用变换
        world_point = np.array([[world_coords]], dtype=np.float32)
        pixel_point = cv2.perspectiveTransform(world_point, M)
        
        return pixel_point[0][0].tolist()


# 全局配置
class AppConfig:
    """应用配置"""
    
    # 视频处理配置
    VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
    MAX_VIDEO_SIZE = 2 * 1024 * 1024 * 1024  # 2GB
    DEFAULT_FPS = 25.0
    
    # 检测配置
    DEFAULT_CONFIDENCE_THRESHOLD = 0.5
    DEFAULT_NMS_THRESHOLD = 0.4
    DEFAULT_TRACKING_ALGORITHM = "deepsort"
    
    # 场地配置
    DEFAULT_FIELD_LENGTH = 105.0  # 米
    DEFAULT_FIELD_WIDTH = 68.0    # 米
    
    # 显示配置
    DEFAULT_DISPLAY_WIDTH = 800
    DEFAULT_DISPLAY_HEIGHT = 450
    
    # 文件路径配置
    DATA_DIR = "data"
    VIDEOS_DIR = "data/videos"
    RESULTS_DIR = "data/results"
    EXPORTS_DIR = "data/exports"
    CONFIG_DIR = "config"
    
    # API配置
    API_BASE_URL = "http://localhost:8000"
    API_TIMEOUT = 30
    
    @classmethod
    def ensure_directories(cls):
        """确保必要的目录存在"""
        import os
        directories = [cls.DATA_DIR, cls.VIDEOS_DIR, cls.RESULTS_DIR, 
                      cls.EXPORTS_DIR, cls.CONFIG_DIR]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

@dataclass
class DetectionData:
    """检测数据结构"""
    image_id: str
    bbox_ltwh: List[float]  # [left, top, width, height]
    bbox_conf: float
    video_id: str = ""
    category_id: int = 0
    track_id: Optional[Union[int, str]] = None

    @property
    def bbox(self) -> List[float]:
        """转换为[x, y, width, height]格式"""
        return self.bbox_ltwh

    @property
    def confidence(self) -> float:
        """返回置信度"""
        return self.bbox_conf


class DetectionDataLoader:
    """检测数据加载器"""
    
    @staticmethod
    def load_from_json(json_path: str) -> Dict[str, List[DetectionData]]:
        """从JSON文件加载检测数据"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            detections_by_frame = {}

            def _extract_track_id(item: Dict[str, Any]) -> Optional[Union[int, str]]:
                for key in ('track_id', 'id', 'trackId', 'track', 'tid'):
                    if key in item:
                        return item.get(key)
                return None
            
            # 处理单个检测或检测列表
            if isinstance(data, dict):
                # 如果是单个检测
                detection = DetectionData(
                    image_id=data['image_id'],
                    bbox_ltwh=data['bbox_ltwh'],
                    bbox_conf=data.get('bbox_conf', data.get('confidence', 0.0)),
                    video_id=data.get('video_id', ''),
                    category_id=data.get('category_id', data.get('class', 0)),
                    track_id=_extract_track_id(data)
                )
                frame_id = data['image_id']
                detections_by_frame[frame_id] = [detection]
                
            elif isinstance(data, list):
                # 如果是检测列表
                for item in data:
                    detection = DetectionData(
                        image_id=item['image_id'],
                        bbox_ltwh=item['bbox_ltwh'],
                        bbox_conf=item.get('bbox_conf', item.get('confidence', 0.0)),
                        video_id=item.get('video_id', ''),
                        category_id=item.get('category_id', item.get('class', 0)),
                        track_id=_extract_track_id(item)
                    )
                    
                    frame_id = item['image_id']
                    if frame_id not in detections_by_frame:
                        detections_by_frame[frame_id] = []
                    detections_by_frame[frame_id].append(detection)
            
            print(f"成功加载检测数据: {len(detections_by_frame)} 帧")
            return detections_by_frame
            
        except Exception as e:
            print(f"加载检测数据失败: {e}")
            return {}
# 初始化配置
AppConfig.ensure_directories()