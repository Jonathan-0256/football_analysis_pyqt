#!/usr/bin/env python3
"""
API客户端
处理与后端的通信
"""

import requests
import json
import time
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import logging
from urllib.parse import urljoin
import os

from data_models import (
    VideoMetadata, DetectionResult, DetectionTask, 
    PlayerInfo, AnalysisStatistics, ExportTask,
    APIResponse, AppConfig
)


class APIClient:
    """API客户端类"""
    
    def __init__(self, base_url: str = None, timeout: int = 30):
        """初始化API客户端"""
        self.base_url = base_url or AppConfig.API_BASE_URL
        self.timeout = timeout
        self.session = requests.Session()
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        
        # 设置请求头
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'User-Agent': 'FootballAnalysisClient/1.0'
        })
        
    def _make_request(self, method: str, endpoint: str, 
                     data: Dict[str, Any] = None, 
                     files: Dict[str, Any] = None,
                     params: Dict[str, Any] = None) -> Optional[Dict[str, Any]]:
        """发送HTTP请求"""
        url = urljoin(self.base_url, endpoint)
        
        try:
            self.logger.debug(f"Making {method} request to {url}")
            
            if method.upper() == 'GET':
                response = self.session.get(url, params=params, timeout=self.timeout)
            elif method.upper() == 'POST':
                if files:
                    # 文件上传时不设置Content-Type
                    headers = self.session.headers.copy()
                    headers.pop('Content-Type', None)
                    response = self.session.post(url, data=data, files=files, 
                                               headers=headers, timeout=self.timeout)
                else:
                    response = self.session.post(url, json=data, timeout=self.timeout)
            elif method.upper() == 'PUT':
                response = self.session.put(url, json=data, timeout=self.timeout)
            elif method.upper() == 'DELETE':
                response = self.session.delete(url, json=data, timeout=self.timeout)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")
                
            # 检查响应状态
            response.raise_for_status()
            
            # 解析JSON响应
            if response.headers.get('content-type', '').startswith('application/json'):
                return response.json()
            else:
                return {'success': True, 'data': response.content}
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request failed: {e}")
            return None
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON decode error: {e}")
            return None
            
    def upload_video(self, video_path: str, metadata: Dict[str, Any] = None) -> Optional[Dict[str, Any]]:
        """上传视频文件"""
        if not os.path.exists(video_path):
            self.logger.error(f"Video file not found: {video_path}")
            return None
            
        try:
            with open(video_path, 'rb') as f:
                files = {'file': (os.path.basename(video_path), f, 'video/mp4')}
                data = {'metadata': json.dumps(metadata or {})}
                
                response = self._make_request('POST', '/api/v1/videos/upload', 
                                            data=data, files=files)
                
                if response and response.get('success'):
                    self.logger.info(f"Video uploaded successfully: {video_path}")
                    return response.get('data')
                else:
                    self.logger.error(f"Video upload failed: {response}")
                    return None
                    
        except Exception as e:
            self.logger.error(f"Error uploading video: {e}")
            return None
            
    def get_video_info(self, video_id: str) -> Optional[VideoMetadata]:
        """获取视频信息"""
        response = self._make_request('GET', f'/api/v1/videos/{video_id}')
        
        if response and response.get('success'):
            data = response.get('data', {})
            return VideoMetadata(
                video_id=data.get('video_id'),
                filename=data.get('filename'),
                filepath=data.get('filepath', ''),
                duration=data.get('duration', 0.0),
                fps=data.get('fps', 0.0),
                width=data.get('resolution', [0, 0])[0],
                height=data.get('resolution', [0, 0])[1],
                total_frames=data.get('total_frames', 0),
                format=data.get('format', ''),
                codec=data.get('codec', ''),
                file_size=data.get('file_size', 0),
                upload_time=datetime.fromisoformat(data.get('upload_time', datetime.now().isoformat())),
                processing_status=data.get('status', 'pending')
            )
        return None
        
    def get_video_frame(self, video_id: str, frame_number: int, 
                       format: str = 'jpg', quality: int = 85) -> Optional[bytes]:
        """获取视频帧"""
        params = {'format': format, 'quality': quality}
        response = self._make_request('GET', 
                                    f'/api/v1/videos/{video_id}/frames/{frame_number}',
                                    params=params)
        
        if response and isinstance(response, bytes):
            return response
        return None
        
    def start_detection(self, video_id: str, parameters: Dict[str, Any] = None) -> Optional[Dict[str, Any]]:
        """启动检测任务"""
        data = {
            'video_id': video_id,
            'parameters': parameters or {
                'detection_model': 'yolov8',
                'confidence_threshold': AppConfig.DEFAULT_CONFIDENCE_THRESHOLD,
                'tracking_algorithm': AppConfig.DEFAULT_TRACKING_ALGORITHM,
                'field_calibration': {
                    'field_dimensions': [AppConfig.DEFAULT_FIELD_LENGTH, AppConfig.DEFAULT_FIELD_WIDTH]
                }
            }
        }
        
        response = self._make_request('POST', '/api/v1/detection/start', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def get_detection_progress(self, task_id: str) -> Optional[DetectionTask]:
        """获取检测进度"""
        response = self._make_request('GET', f'/api/v1/detection/progress/{task_id}')
        
        if response and response.get('success'):
            data = response.get('data', {})
            return DetectionTask(
                task_id=data.get('task_id'),
                video_id=data.get('video_id', ''),
                status=data.get('status', 'unknown'),
                progress=data.get('progress', 0.0),
                current_frame=data.get('current_frame', 0),
                total_frames=data.get('total_frames', 0),
                estimated_remaining_time=data.get('estimated_remaining_time', 0.0),
                fps=data.get('fps', 0.0)
            )
        return None
        
    def get_detection_results(self, task_id: str, **kwargs) -> Optional[Dict[str, Any]]:
        """获取检测结果"""
        params = {}
        if 'frame_start' in kwargs:
            params['frame_start'] = kwargs['frame_start']
        if 'frame_end' in kwargs:
            params['frame_end'] = kwargs['frame_end']
        if 'track_ids' in kwargs:
            params['track_ids'] = ','.join(map(str, kwargs['track_ids']))
            
        response = self._make_request('GET', f'/api/v1/detection/results/{task_id}', params=params)
        
        if response and response.get('success'):
            data = response.get('data', {})
            
            # 转换检测数据
            detections = []
            for det_data in data.get('detections', []):
                frame_detections = []
                for det in det_data.get('detections', []):
                    detection = DetectionResult(
                        track_id=det['track_id'],
                        frame_id=det_data['frame_id'],
                        bbox=det['bbox'],
                        world_coords=det['world_coords'],
                        confidence=det['confidence'],
                        team_id=det.get('team_id'),
                        is_visible=det.get('is_visible', True),
                        velocity=det.get('velocity'),
                        acceleration=det.get('acceleration')
                    )
                    frame_detections.append(detection)
                detections.append({
                    'frame_id': det_data['frame_id'],
                    'timestamp': det_data.get('timestamp', 0.0),
                    'detections': frame_detections
                })
                
            # 转换统计数据
            stats_data = data.get('statistics', {})
            statistics = AnalysisStatistics()
            statistics.total_tracks = stats_data.get('total_tracks', 0)
            statistics.average_confidence = stats_data.get('average_confidence', 0.0)
            statistics.detection_rate = stats_data.get('detection_rate', 0.0)
            
            return {
                'task_id': data.get('task_id'),
                'video_id': data.get('video_id'),
                'detections': detections,
                'statistics': statistics
            }
            
        return None
        
    def stop_detection(self, task_id: str) -> bool:
        """停止检测任务"""
        response = self._make_request('POST', f'/api/v1/detection/stop/{task_id}')
        return response and response.get('success', False)
        
    def add_annotation(self, video_id: str, annotations: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """添加人工标注"""
        data = {
            'video_id': video_id,
            'annotations': annotations
        }
        
        response = self._make_request('POST', '/api/v1/annotations/add', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def update_detection(self, video_id: str, updates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """更新检测结果"""
        data = {
            'video_id': video_id,
            'updates': updates
        }
        
        response = self._make_request('PUT', '/api/v1/annotations/update', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def delete_detections(self, video_id: str, deletions: List[Dict[str, Any]], 
                         reason: str = "") -> Optional[Dict[str, Any]]:
        """删除检测结果"""
        data = {
            'video_id': video_id,
            'deletions': deletions,
            'reason': reason
        }
        
        response = self._make_request('DELETE', '/api/v1/annotations/delete', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def merge_tracks(self, video_id: str, merges: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """合并轨迹"""
        data = {
            'video_id': video_id,
            'merges': merges
        }
        
        response = self._make_request('POST', '/api/v1/tracks/merge', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def split_track(self, video_id: str, track_id: int, split_frame: int, 
                   split_reason: str = "") -> Optional[Dict[str, Any]]:
        """分割轨迹"""
        data = {
            'video_id': video_id,
            'track_id': track_id,
            'split_frame': split_frame,
            'split_reason': split_reason
        }
        
        response = self._make_request('POST', '/api/v1/tracks/split', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def get_track_conflicts(self, video_id: str) -> Optional[Dict[str, Any]]:
        """获取轨迹冲突信息"""
        response = self._make_request('GET', f'/api/v1/tracks/conflicts/{video_id}')
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def delete_track(self, video_id: str, track_id: int) -> Optional[Dict[str, Any]]:
        """删除轨迹"""
        data = {
            'video_id': video_id,
            'track_id': track_id
        }
        
        response = self._make_request('DELETE', '/api/v1/tracks/delete', data=data)
        
        if response and response.get('success'):
            return response.get('data')
        return None
        
    def export_data(self, video_id: str, export_format: str = 'csv', 
                   data_types: List[str] = None, **kwargs) -> Optional[ExportTask]:
        """导出分析数据"""
        data = {
            'video_id': video_id,
            'export_format': export_format,
            'data_types': data_types or ['detections', 'trajectories', 'statistics']
        }
        
        if 'time_range' in kwargs:
            data['time_range'] = kwargs['time_range']
        if 'track_ids' in kwargs:
            data['track_ids'] = kwargs['track_ids']
            
        response = self._make_request('POST', '/api/v1/export/data', data=data)
        
        if response and response.get('success'):
            export_data = response.get('data', {})
            return ExportTask(
                export_id=export_data.get('export_id'),
                video_id=video_id,
                export_format=export_format,
                data_types=data['data_types'],
                status=export_data.get('status', 'preparing'),
                download_url=export_data.get('download_url')
            )
        return None
        
    def get_export_status(self, export_id: str) -> Optional[ExportTask]:
        """获取导出状态"""
        response = self._make_request('GET', f'/api/v1/export/status/{export_id}')
        
        if response and response.get('success'):
            data = response.get('data', {})
            return ExportTask(
                export_id=export_id,
                video_id=data.get('video_id', ''),
                export_format='',  # 这个信息在创建时已知
                data_types=[],     # 这个信息在创建时已知
                status=data.get('status', 'unknown'),
                progress=data.get('progress', 0.0),
                file_path=data.get('file_path'),
                file_size=data.get('file_size'),
                download_url=data.get('download_url')
            )
        return None
        
    def download_export(self, export_id: str, save_path: str) -> bool:
        """下载导出文件"""
        # 首先获取导出状态
        export_task = self.get_export_status(export_id)
        
        if not export_task or not export_task.download_url:
            self.logger.error(f"No download URL for export {export_id}")
            return False
            
        try:
            # 下载文件
            download_url = export_task.download_url
            if not download_url.startswith('http'):
                download_url = urljoin(self.base_url, download_url)
                
            response = self.session.get(download_url, stream=True, timeout=self.timeout)
            response.raise_for_status()
            
            # 保存文件
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    
            self.logger.info(f"Export downloaded successfully: {save_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error downloading export: {e}")
            return False
            
    def health_check(self) -> bool:
        """健康检查"""
        try:
            response = self._make_request('GET', '/api/v1/health')
            return response and response.get('success', False)
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False
            
    def get_server_info(self) -> Optional[Dict[str, Any]]:
        """获取服务器信息"""
        response = self._make_request('GET', '/api/v1/info')
        
        if response and response.get('success'):
            return response.get('data')
        return None


class WebSocketClient:
    """WebSocket客户端"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.replace('http://', 'ws://').replace('https://', 'wss://')
        self.ws = None
        self.is_connected = False
        
    def connect(self, video_id: str):
        """连接到WebSocket"""
        try:
            import websocket
            
            ws_url = f"{self.base_url}/ws/analysis/{video_id}"
            self.ws = websocket.WebSocketApp(ws_url,
                                           on_message=self.on_message,
                                           on_error=self.on_error,
                                           on_close=self.on_close,
                                           on_open=self.on_open)
            
            self.ws.run_forever()
            
        except ImportError:
            self.logger.error("websocket-client package is required for WebSocket support")
        except Exception as e:
            self.logger.error(f"WebSocket connection error: {e}")
            
    def on_open(self, ws):
        """连接建立"""
        self.is_connected = True
        self.logger.info("WebSocket connected")
        
    def on_message(self, ws, message):
        """收到消息"""
        try:
            data = json.loads(message)
            self.handle_message(data)
        except json.JSONDecodeError:
            self.logger.error(f"Invalid JSON message: {message}")
            
    def on_error(self, ws, error):
        """错误处理"""
        self.logger.error(f"WebSocket error: {error}")
        
    def on_close(self, ws, close_status_code, close_msg):
        """连接关闭"""
        self.is_connected = False
        self.logger.info("WebSocket disconnected")
        
    def handle_message(self, data: Dict[str, Any]):
        """处理收到的消息"""
        message_type = data.get('type')
        
        if message_type == 'detection_update':
            self.on_detection_update(data)
        elif message_type == 'progress_update':
            self.on_progress_update(data)
        elif message_type == 'error_occurred':
            self.on_error_occurred(data)
            
    def on_detection_update(self, data: Dict[str, Any]):
        """处理检测更新消息"""
        pass
        
    def on_progress_update(self, data: Dict[str, Any]):
        """处理进度更新消息"""
        pass
        
    def on_error_occurred(self, data: Dict[str, Any]):
        """处理错误消息"""
        pass
        
    def send_message(self, data: Dict[str, Any]):
        """发送消息"""
        if self.ws and self.is_connected:
            try:
                self.ws.send(json.dumps(data))
            except Exception as e:
                self.logger.error(f"Error sending message: {e}")
                
    def close(self):
        """关闭连接"""
        if self.ws:
            self.ws.close()