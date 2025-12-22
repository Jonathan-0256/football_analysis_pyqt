#!/usr/bin/env python3
"""
视频播放器组件
支持视频播放、帧导航、标注功能
"""

from pathlib import Path
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Callable
from data_models import DetectionData
import json
import re
from PyQt6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QSlider, QFrame, QMessageBox
)
from PyQt6.QtWidgets import QInputDialog
from PyQt6.QtCore import (
    Qt, QTimer, pyqtSignal, QThread, QObject,
    QPoint, QRect, QSize
)
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QBrush,
    QColor, QFont, QCursor, QMouseEvent,
    QPaintEvent, QWheelEvent
)

class VideoImageSequencePlayer:
    """简单的图片序列播放器兼容类（轻量版，仅用于快速测试/回退）。

    注意：项目中实际使用的是 `image_sequence_player.ImageSequencePlayer`，
    这个类只作为兼容占位符，行为尽量与 ImageSequencePlayer 一致。
    """
    def __init__(self, image_dir: str, fps: float = 25.0, frame_callback: Optional[Callable[[int], None]] = None):
        self.image_dir = Path(image_dir)
        self.fps = fps
        self.current_frame = 0
        self.total_frames = 0
        self.is_playing = False
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self.next_frame)
        self.frame_callback: Optional[Callable[[int], None]] = frame_callback

        # 加载图片列表
        self.image_files = sorted(self.image_dir.glob("*.jpg"))
        self.total_frames = len(self.image_files)

        print(f"VideoImageSequencePlayer: 找到 {self.total_frames} 张图片")

    def load_image(self, frame_num: int) -> Optional[np.ndarray]:
        if 0 <= frame_num < self.total_frames:
            p = self.image_files[frame_num]
            img = cv2.imread(str(p))
            if img is None:
                return None
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    def play(self):
        if not self.is_playing and self.total_frames > 0:
            interval = int(1000 / self.fps) if self.fps > 0 else 200
            self.play_timer.start(interval)
            self.is_playing = True

    def pause(self):
        self.play_timer.stop()
        self.is_playing = False

    def next_frame(self):
        if self.current_frame < self.total_frames - 1:
            self.current_frame += 1
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception as e:
                    print(f"VideoImageSequencePlayer: frame_callback 错误: {e}")
        else:
            self.pause()

    def previous_frame(self):
        if self.current_frame > 0:
            self.current_frame -= 1
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception as e:
                    print(f"VideoImageSequencePlayer: frame_callback 错误: {e}")

    def seek_to_frame(self, frame_num: int):
        if 0 <= frame_num < self.total_frames:
            self.current_frame = frame_num
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception as e:
                    print(f"VideoImageSequencePlayer: frame_callback 错误: {e}")

    def get_total_frames(self) -> int:
        return self.total_frames

    def get_current_frame(self) -> int:
        return self.current_frame

class VideoPlayerWidget(QLabel):
    """视频播放器组件"""
    
    frame_changed = pyqtSignal(int)
    annotation_added = pyqtSignal(int, int)  # x, y coordinates
    keypoints_lacking = pyqtSignal(int)
    video_loaded = pyqtSignal(str)
    video_ended = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 视频相关属性
        self.video_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_frame: int = 0
        self.total_frames: int = 0
        self.fps: float = 25.0
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.duration: float = 0.0
        
        # 添加删除模式
        
    
        
        # 播放控制
        self.is_playing: bool = False
        self.play_timer: QTimer = QTimer()
        self.play_timer.timeout.connect(self.next_frame)
        self.playback_speed: float = 1.0
        self.base_fps: float = 25.0
        
        # 标注相关
        self.annotations: Dict[int, List[Dict]] = {}  # frame_id -> annotations
        self.delete_mode = False
        self.current_tool: str = "select"  # "select", "add", "delete"
        self.selected_annotation: Optional[Dict] = None
        self.is_dragging: bool = False
        self.drag_start_pos: Optional[QPoint] = None
        
        # 添加标注模式
        self.add_annotation_mode = False
        self.annotation_start_pos = None
        self.current_annotation = None
        self.last_manual_track_id: str = ""
        self._last_annotation_use_sam: bool = True
        self._last_delete_all: bool = True

        # 关键点标注模式
        self.keypoint_mode = False
        self.is_annotating = False
        self.coords = {}
        self.current_annotation_frame: int = -1
        self.keypoints_map = {}

        
        # 坐标转换参数 (用于像素坐标到世界坐标的转换)
        self.field_corners: Optional[List[Tuple[float, float]]] = None
        self.field_dimensions: Tuple[float, float] = (105.0, 68.0)  # 标准足球场尺寸
        
        # 显示设置
        self.display_width: int = 800
        self.display_height: int = 450
        self.scale_factor: float = 1.0
        self.offset_x: int = 0
        self.offset_y: int = 0
        
        # 删除框选状态（删除模式下按住拖拽可以框选多个目标）
        self.delete_dragging = False
        self.delete_start_pos = None
        self.delete_current_pos = None

        # saved_image_data 支持：在内存中缓存并允许编辑/保存
        self.saved_lines_path: Optional[str] = None
        self._saved_lines_raw = None
        self.saved_lines_dirty: bool = False
        # frame index -> lines dict/list
        self.frame_lines: Dict[int, object] = {}
        # frame index -> keypoints dict/list
        self.frame_keypoints: Dict[int, object] = {}
        # optional id -> frame index map
        self.frame_id_map: Dict[str, int] = {}
        # mode: click to delete saved keypoint/line
        self.delete_saved_point_mode: bool = False
        # mode: edit saved keypoint (click to pick, drag to move)
        self.edit_saved_point_mode: bool = False
        # mode: add saved keypoint (click to add to lines)
        self.add_saved_point_mode: bool = False
        # add-point pending state (first click placed, waiting for second click)
        self._add_point_pending: bool = False
        # normalized coords tuple for start point when pending (x, y)
        self._add_point_start_norm = None
        # current widget pos for preview (QPoint)
        self._add_point_current_pos = None
        # editing state: (frame_idx, group_key, pt_index) or None
        self._editing: Optional[Tuple[int, object, int]] = None
        # store original point for potential undo (simple last-edit)
        self._last_edited_point = None
        try:
            self._try_load_saved_lines("E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_image_data.json")
        except Exception:
            pass

        # Debug: print summary of loaded lines (if any)
        try:
            if self.frame_lines:
                print(f"Loaded saved lines for {len(self.frame_lines)} frames (sample keys: {list(self.frame_lines.keys())[:10]})")
            else:
                print("No saved lines loaded (frame_lines empty)")
        except Exception:
            pass

        # 初始化UI
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        # 设置基本属性
        self.setMinimumSize(400, 300)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("""
            QLabel {
                background-color: #000000;
                border: 2px solid #313244;
                border-radius: 4px;
            }
        """)
        
        # 启用鼠标跟踪
        self.setMouseTracking(True)
        
        # 设置默认背景
        self.setText("拖拽视频文件到此处或点击打开视频")
        self.setStyleSheet("""
            QLabel {
                background-color: #000000;
                border: 2px solid #313244;
                border-radius: 4px;
                color: #6c7086;
                font-size: 16px;
            }
        """)
        
    def load_video(self, video_path: str) -> bool:
        """加载视频文件"""
        try:
            # 释放之前的视频
            self.release_video()
            
            # 打开新视频
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                return False
                
            # 获取视频信息
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.base_fps = self.fps if self.fps > 0 else self.base_fps
            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.duration = self.total_frames / self.fps if self.fps > 0 else 0
            
            # 计算显示尺寸
            self.calculate_display_size()
            
            # 更新状态
            self.video_path = video_path
            self.current_frame = 0
            
            # 显示第一帧
            self.show_frame(0)
            
            # 发送信号
            self.video_loaded.emit(video_path)
            
            return True
            
        except Exception as e:
            print(f"加载视频时出错: {e}")
            self.release_video()
            return False
            
    def release_video(self):
        """释放视频资源"""
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.video_path = None
        self.is_playing = False
        self.play_timer.stop()
        self.annotations.clear()
        
    def calculate_display_size(self):
        """计算显示尺寸"""
        if self.frame_width == 0 or self.frame_height == 0:
            return
            
        # 计算缩放比例以适应控件大小
        width_ratio = self.display_width / self.frame_width
        height_ratio = self.display_height / self.frame_height
        self.scale_factor = min(width_ratio, height_ratio)
        
        # 计算偏移量以居中显示
        scaled_width = int(self.frame_width * self.scale_factor)
        scaled_height = int(self.frame_height * self.scale_factor)
        self.offset_x = (self.display_width - scaled_width) // 2
        self.offset_y = (self.display_height - scaled_height) // 2
        
    def get_frame(self, frame_num: int) -> Optional[np.ndarray]:
        """获取指定帧"""
        if not self.cap or frame_num < 0 or frame_num >= self.total_frames:
            return None
            
        try:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = self.cap.read()
            
            if ret:
                # 转换颜色空间 (BGR -> RGB)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return frame
            
        except Exception as e:
            print(f"读取帧 {frame_num} 时出错: {e}")
            
        return None
        
    def show_frame(self, frame_num: int):
        """显示指定帧"""
        frame = self.get_frame(frame_num)
        if frame is not None:
            # 缩放帧到显示尺寸
            scaled_frame = self.scale_frame(frame)
            
            # 创建QImage
            height, width, channel = scaled_frame.shape
            bytes_per_line = channel * width
            qimage = QImage(scaled_frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            
            # 绘制标注
            if frame_num in self.annotations:
                qimage = self.draw_annotations(qimage, frame_num)
                
            # 显示图像
            pixmap = QPixmap.fromImage(qimage)
            self.setPixmap(pixmap)
            
            # 更新当前帧
            self.current_frame = frame_num
            self.frame_changed.emit(frame_num)
            
    def scale_frame(self, frame: np.ndarray) -> np.ndarray:
        """缩放帧到显示尺寸"""
        if self.scale_factor == 1.0:
            return frame
            
        new_width = int(self.frame_width * self.scale_factor)
        new_height = int(self.frame_height * self.scale_factor)
        
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
    def draw_annotations(self, qimage: QImage, frame_num: int) -> QImage:
        """在图像上绘制标注"""
        painter = QPainter(qimage)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 绘制手动/程序添加的 annotations
        if frame_num in self.annotations:
            for annotation in self.annotations[frame_num]:
                self.draw_annotation(painter, annotation)

        # 额外：绘制 saved_image_data.json 中的 lines（如果有）
        try:
            lines = None
            if frame_num in self.frame_lines:
                lines = self.frame_lines.get(frame_num)
            else:
                # 如果没有按 frame 索引直接命中，尝试按映射查找
                # 例如某些数据中我们只保存了 id->lines 映射
                # frame_id_map 存储 id->frame 的映射
                # 在此尝试查找当前 frame 对应的 id
                for fid, idx in self.frame_id_map.items():
                    if idx == frame_num:
                        lines = self.frame_lines.get(idx)
                        break

            if lines:
                img_w = qimage.width()
                img_h = qimage.height()

                palette = [QColor('#ff4b4b'), QColor('#4bff7a'), QColor('#4b8cff'), QColor('#ffd24b'), QColor('#b36bff'), QColor('#4bd2d2')]
                pal_idx = 0

                def draw_group(group_key, pts, label):
                    nonlocal pal_idx
                    color = palette[pal_idx % len(palette)]
                    pal_idx += 1
                    pen = QPen(color)
                    pen.setWidth(3)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)

                    if not isinstance(pts, list) or len(pts) == 0:
                        return

                    qpoints = []
                    for p in pts:
                        try:
                            if isinstance(p, dict):
                                x = float(p.get('x', 0.0))
                                y = float(p.get('y', 0.0))
                            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                                x = float(p[0]); y = float(p[1])
                            else:
                                continue
                        except Exception:
                            continue
                        px = int(round(x * img_w))
                        py = int(round(y * img_h))
                        qpoints.append((px, py))

                    if not qpoints:
                        return

                    # poly or single point
                    if len(qpoints) == 1:
                        x0, y0 = qpoints[0]
                        painter.setBrush(QBrush(color))
                        painter.drawEllipse(x0 - 6, y0 - 6, 12, 12)
                        painter.setPen(QPen(QColor('#ffffff')))
                        painter.setFont(QFont('Arial', 10))
                        painter.drawText(x0 + 8, max(12, y0 - 8), label)
                    else:
                        from PyQt6.QtGui import QPolygon
                        poly = QPolygon()
                        for (px, py) in qpoints:
                            poly.append(QPoint(px, py))
                        painter.drawPolyline(poly)
                        for i, (px, py) in enumerate(qpoints):
                            painter.setBrush(QBrush(color))
                            # if this point is currently being edited, draw a highlighted handle
                            try:
                                if self._editing is not None and self._editing[0] == frame_num:
                                    ek = self._editing[1]
                                    ei = self._editing[2]
                                    # group_key can be string (dict) or int (list)
                                    if ((isinstance(group_key, str) and group_key == ek) or (isinstance(group_key, int) and group_key == ek)) and i == ei:
                                        # highlight
                                        painter.setBrush(QBrush(QColor('#ffff00')))
                                        painter.drawEllipse(px - 6, py - 6, 12, 12)
                                        continue
                            except Exception:
                                pass
                            painter.drawEllipse(px - 4, py - 4, 8, 8)
                        x0, y0 = qpoints[0]
                        painter.setPen(QPen(QColor('#ffffff')))
                        painter.setFont(QFont('Arial', 10))
                        painter.drawText(x0 + 6, max(12, y0 - 6), label)

                # support dict-of-groups or list-of-groups
                if isinstance(lines, dict):
                    for name, pts in lines.items():
                        draw_group(name, pts, name)
                elif isinstance(lines, list):
                    for gi, group in enumerate(lines):
                        draw_group(gi, group, f"group_{gi}")
        except Exception:
            # 绘制错误不影响主流程
            pass

        painter.end()
        return qimage
        
    def draw_annotation(self, painter: QPainter, annotation: Dict):
        """绘制单个标注"""
        annotation_type = annotation.get('type', 'bbox')
        
        if annotation_type == 'bbox':
            self.draw_bounding_box(painter, annotation)
        elif annotation_type == 'point':
            self.draw_point_annotation(painter, annotation)
        elif annotation_type == 'line':
            self.draw_line_annotation(painter, annotation)
            
    def draw_bounding_box(self, painter: QPainter, annotation: Dict):
        """绘制边界框"""
        bbox = annotation.get('bbox', [0, 0, 0, 0])
        track_id = annotation.get('track_id', 0)
        confidence = annotation.get('confidence', 0.0)
        is_selected = annotation.get('selected', False)
        
        # 设置画笔
        if is_selected:
            pen = QPen(QColor('#fab387'), 3)
        else:
            # 根据track_id选择颜色
            color = self.get_track_color(track_id)
            pen = QPen(color, 2)
            
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        
        # 绘制矩形
        x, y, w, h = bbox
        painter.drawRect(x, y, w, h)
        
        # 绘制标签
        self.draw_annotation_label(painter, x, y, track_id, confidence)
        
    def draw_point_annotation(self, painter: QPainter, annotation: Dict):
        """绘制点标注"""
        x, y = annotation.get('point', [0, 0])
        color = annotation.get('color', QColor('#f38ba8'))
        
        painter.setPen(QPen(color, 2))
        painter.setBrush(QBrush(color))
        
        # 绘制圆点
        radius = 5
        painter.drawEllipse(x - radius, y - radius, radius * 2, radius * 2)
        
    def draw_line_annotation(self, painter: QPainter, annotation: Dict):
        """绘制线标注"""
        points = annotation.get('points', [])
        if len(points) >= 2:
            color = annotation.get('color', QColor('#a6e3a1'))
            pen = QPen(color, 2)
            painter.setPen(pen)
            
            for i in range(len(points) - 1):
                painter.drawLine(points[i][0], points[i][1], 
                               points[i+1][0], points[i+1][1])
                               
    def draw_annotation_label(self, painter: QPainter, x: int, y: int, 
                            track_id: int, confidence: float):
        """绘制标注标签"""
        label = f"ID:{track_id} ({confidence:.2f})"
        
        # 设置字体
        font = QFont('Arial', 10)
        font.setBold(True)
        painter.setFont(font)
        
        # 计算文本尺寸
        metrics = painter.fontMetrics()
        text_width = metrics.horizontalAdvance(label)
        text_height = metrics.height()
        
        # 绘制背景
        bg_rect = QRect(x, y - text_height - 4, text_width + 8, text_height + 4)
        painter.fillRect(bg_rect, QColor('#1e1e2e'))
        
        # 绘制文本
        painter.setPen(QColor('#cdd6f4'))
        painter.drawText(x + 4, y - 4, label)
        
    def get_track_color(self, track_id: int) -> QColor:
        """根据track_id获取颜色"""
        colors = [
            '#89b4fa', '#f38ba8', '#a6e3a1', '#f9e2af',
            '#cba6f7', '#74c7ec', '#fab387', '#eba0ac',
            '#94e2d5', '#f2cdcd', '#b4befe', '#cdd6f4'
        ]
        
        return QColor(colors[track_id % len(colors)])
        
    def play(self):
        """开始播放"""
        if not self.cap:
            return
            
        eff_fps = self.get_effective_fps()
        if eff_fps > 0:
            interval = int(1000 / eff_fps)  # 毫秒
            self.play_timer.start(interval)
            self.is_playing = True
            
    def pause(self):
        """暂停播放"""
        self.play_timer.stop()
        self.is_playing = False
        
    def stop(self):
        """停止播放"""
        self.pause()
        self.show_frame(0)
        
    def next_frame(self):
        """下一帧"""
        if self.current_frame < self.total_frames - 1:
            self.show_frame(self.current_frame + 1)
        else:
            # 视频结束
            self.pause()
            self.video_ended.emit()
            
    def previous_frame(self):
        """上一帧"""
        if self.current_frame > 0:
            self.show_frame(self.current_frame - 1)
            
    def seek_to_frame(self, frame_num: int):
        """跳转到指定帧"""
        if hasattr(self, 'image_player') and self.image_player:
            total = self.image_player.get_total_frames()
            if 0 <= frame_num < total:
                self.image_player.seek_to_frame(frame_num)
            return

        if 0 <= frame_num < self.total_frames:
            self.show_frame(frame_num)

    def set_playback_speed(self, speed: float) -> None:
        """设置播放倍速，兼容视频与图片序列。"""
        try:
            if speed <= 0:
                return
            self.playback_speed = float(speed)

            if hasattr(self, 'image_player') and self.image_player:
                if hasattr(self.image_player, 'set_playback_speed'):
                    self.image_player.set_playback_speed(self.playback_speed)
                elif hasattr(self.image_player, 'set_fps'):
                    self.image_player.set_fps(getattr(self.image_player, 'fps', 25.0) * self.playback_speed)
            else:
                # 视频模式，重启定时器以应用新速度
                if self.is_playing:
                    eff_fps = self.get_effective_fps()
                    if eff_fps > 0:
                        interval = int(1000 / eff_fps)
                        self.play_timer.start(interval)
        except Exception as exc:
            print(f"VideoPlayerWidget: set_playback_speed 失败: {exc}")

    def get_effective_fps(self) -> float:
        """返回当前播放的实际 FPS（包含倍速）。"""
        if hasattr(self, 'image_player') and self.image_player:
            try:
                return float(getattr(self.image_player, 'fps', self.base_fps))
            except Exception:
                return self.base_fps
        try:
            return float(self.base_fps) * float(self.playback_speed)
        except Exception:
            return self.fps
            
    def set_current_tool(self, tool: str):
        """设置当前工具"""
        self.current_tool = tool
        
        # 更新鼠标光标
        if tool == "add":
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif tool == "delete":
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            
    def add_annotation(self, frame_num: int, annotation: Dict):
        """添加标注"""
        if frame_num not in self.annotations:
            self.annotations[frame_num] = []
            
        self.annotations[frame_num].append(annotation)
        
        # 如果当前显示的是该帧，立即更新显示
        if self.current_frame == frame_num:
            self.show_frame(frame_num)
    
    #人工序列标注
    def start_add_annotation(self, pos: QPoint):
        """开始添加标注"""
        self.add_annotation_mode = True
        self.annotation_start_pos = pos
        print(f"开始添加标注: 位置({pos.x()}, {pos.y()})")
    
    
    def update_add_annotation(self, pos: QPoint):
        """更新添加标注"""
        if self.annotation_start_pos:
            # 创建一个临时的标注框
            # 使用与 show_image_frame 相同的缩放与居中计算，在画布上绘制临时框
            start = self.annotation_start_pos
            x1w = start.x()
            y1w = start.y()
            x2w = pos.x()
            y2w = pos.y()

            frame = self.image_player.load_image(self.current_frame)
            if frame is not None:
                orig_h, orig_w = frame.shape[:2]
                display_w = max(1, self.width())
                display_h = max(1, self.height())
                scale = min(display_w / orig_w, display_h / orig_h)
                scaled_w = max(1, int(orig_w * scale))
                scaled_h = max(1, int(orig_h * scale))
                offset_x = max(0, (display_w - scaled_w) // 2)
                offset_y = max(0, (display_h - scaled_h) // 2)

                # 缩放并放到画布
                scaled_frame = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((display_h, display_w, 3), dtype=np.uint8)
                canvas[offset_y:offset_y+scaled_h, offset_x:offset_x+scaled_w] = scaled_frame

                # 将 widget 坐标转换为画布内的坐标（考虑偏移）并画框
                lx1 = int(max(0, min(display_w-1, x1w - offset_x)))
                ly1 = int(max(0, min(display_h-1, y1w - offset_y)))
                lx2 = int(max(0, min(display_w-1, x2w - offset_x)))
                ly2 = int(max(0, min(display_h-1, y2w - offset_y)))

                # 转换为相对画布上的局部坐标（限于缩放图片范围）
                # Clamp to the scaled image area
                lx1 = max(0, min(lx1, scaled_w-1))
                lx2 = max(0, min(lx2, scaled_w-1))
                ly1 = max(0, min(ly1, scaled_h-1))
                ly2 = max(0, min(ly2, scaled_h-1))

                rx1 = min(lx1, lx2)
                ry1 = min(ly1, ly2)
                rx2 = max(lx1, lx2)
                ry2 = max(ly1, ly2)

                cv2.rectangle(canvas[offset_y:offset_y+scaled_h, offset_x:offset_x+scaled_w], (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)

                # 显示
                height_c, width_c, channel = canvas.shape
                bytes_per_line = channel * width_c
                qimage = QImage(canvas.data, width_c, height_c, bytes_per_line, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(qimage)
                self.setPixmap(pixmap)

    def _prompt_track_id(self) -> Optional[str]:
        """弹窗请求用户输入 track_id。"""
        default_value = self.last_manual_track_id or ""
        while True:
            track_text, ok = QInputDialog.getText(
                self,
                "设置 Track ID",
                "请输入 Track ID:",
                text=default_value
            )
            if not ok:
                return None

            track_text = track_text.strip()
            if track_text:
                self.last_manual_track_id = track_text
                return track_text

            QMessageBox.warning(self, "提示", "Track ID 不能为空，请重新输入。")

    def _prompt_keypoint_id(self) -> Optional[str]:
        """弹窗请求用户输入关键点 ID。"""
        default_value = ""
        while True:
            keypoint_text, ok = QInputDialog.getText(
                self,
                "设置 关键点 ID",
                "请输入 关键点 ID:",
                text=default_value
            )
            if not ok:
                return None
            keypoint_text = keypoint_text.strip()
            if keypoint_text:
                return keypoint_text
            QMessageBox.warning(self, "提示", "关键点 ID 不能为空，请重新输入。")

    def _prompt_annotation_mode(self) -> Optional[bool]:
        """返回 True 表示使用 SAM，False 表示单帧添加。"""
        options = ["利用SAM添加", "单帧添加"]
        default_index = 0 if self._last_annotation_use_sam else 1
        choice, ok = QInputDialog.getItem(
            self,
            "选择添加方式",
            "请选择添加方式:",
            options,
            default_index,
            False,
        )
        if not ok:
            return None
        use_sam = (choice == options[0])
        self._last_annotation_use_sam = use_sam
        return use_sam

    def _prompt_delete_mode(self) -> Optional[bool]:
        """返回 True 表示删除全部帧，False 表示仅当前帧。"""
        options = ["删除全部帧", "单帧删除"]
        default_index = 0 if self._last_delete_all else 1
        choice, ok = QInputDialog.getItem(
            self,
            "选择删除范围",
            "请选择删除范围:",
            options,
            default_index,
            False,
        )
        if not ok:
            return None
        delete_all = (choice == options[0])
        self._last_delete_all = delete_all
        return delete_all
    def finish_add_annotation(self, pos: QPoint):
        """完成添加标注"""
        if self.annotation_start_pos:
            start = self.annotation_start_pos
            x1w = start.x()
            y1w = start.y()
            x2w = pos.x()
            y2w = pos.y()

            # 将 widget 坐标映射到原始图像坐标，并调用 image_player.add_manual_annotation
            mapped = self._widget_rect_to_image_rect(x1w, y1w, x2w, y2w)
            if mapped is None:
                print("添加标注失败：无法映射坐标到图像")
            else:
                orig_x, orig_y, orig_w, orig_h = mapped
                # 确保尺寸合理（以原始像素为单位）
                if orig_w > 5 and orig_h > 5:
                    track_id = self._prompt_track_id()
                    if track_id is None:
                        print("取消添加标注：用户未输入 Track ID")
                    else:
                        use_sam = self._prompt_annotation_mode()
                        if use_sam is None:
                            print("取消添加标注：未选择添加方式")
                            self.annotation_start_pos = None
                            return
                        detection = self.image_player.add_manual_annotation(
                            self.current_frame,
                            int(orig_x),
                            int(orig_y),
                            int(orig_w),
                            int(orig_h),
                            track_id=track_id,
                            use_sam=use_sam
                        )
                        if detection:
                            # 重新显示当前帧
                            self.show_image_frame(self.current_frame)
                            # 发送标注添加信号（使用像素坐标回报给上层）
                            self.annotation_added.emit(int(orig_x), int(orig_y))
                            mode_text = "利用SAM" if use_sam else "单帧"
                            print(f"完成添加标注: 帧{self.current_frame}, bbox={detection.bbox_ltwh}, track_id={track_id}, 模式={mode_text}")
                        else:
                            print("添加标注失败")
                else:
                    print("添加标注失败：尺寸过小")
            
            # 重置状态
            self.add_annotation_mode = False
            self.annotation_start_pos = None
            
    def remove_annotation(self, frame_num: int, annotation_id: str):
        """删除标注"""
        if frame_num in self.annotations:
            self.annotations[frame_num] = [
                ann for ann in self.annotations[frame_num]
                if ann.get('id') != annotation_id
            ]
            
            # 如果当前显示的是该帧，立即更新显示
            if self.current_frame == frame_num:
                self.show_frame(frame_num)
                
    def clear_annotations(self, frame_num: Optional[int] = None):
        """清除标注"""
        if frame_num is not None:
            if frame_num in self.annotations:
                del self.annotations[frame_num]
        else:
            self.annotations.clear()
            
        # 更新显示
        self.show_frame(self.current_frame)
        
    def pixel_to_world_coords(self, pixel_x: int, pixel_y: int) -> Tuple[float, float]:
        """将像素坐标转换为世界坐标"""
        try:
            # Adjust for any offset (image centered inside widget)
            px = pixel_x - getattr(self, 'offset_x', 0)
            py = pixel_y - getattr(self, 'offset_y', 0)

            # Ensure non-negative (clicks outside image area map to image edge)
            if px < 0:
                px = 0
            if py < 0:
                py = 0

            scaled_w = int(self.frame_width * self.scale_factor) if (self.frame_width and self.scale_factor) else 0
            scaled_h = int(self.frame_height * self.scale_factor) if (self.frame_height and self.scale_factor) else 0

            # Fallback: if we don't have valid frame dimensions yet, use widget size
            if scaled_w <= 0 or scaled_h <= 0:
                widget_w = max(1, self.width())
                widget_h = max(1, self.height())
                rel_x = px / widget_w
                rel_y = py / widget_h
            else:
                rel_x = px / float(scaled_w)
                rel_y = py / float(scaled_h)

            # Clamp
            rel_x = max(0.0, min(1.0, rel_x))
            rel_y = max(0.0, min(1.0, rel_y))

            # If we had calibration corners, here would be where to apply a homography
            # For now return proportional mapping onto field dimensions
            return rel_x * self.field_dimensions[0], rel_y * self.field_dimensions[1]
        except Exception as e:
            # On any unexpected error, avoid crashing the app and return zeros
            print(f"pixel_to_world_coords error: {e}")
            return 0.0, 0.0
        
    def world_to_pixel_coords(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """将世界坐标转换为像素坐标"""
        try:
            rel_x = world_x / float(self.field_dimensions[0]) if self.field_dimensions[0] else 0.0
            rel_y = world_y / float(self.field_dimensions[1]) if self.field_dimensions[1] else 0.0

            scaled_w = int(self.frame_width * self.scale_factor) if (self.frame_width and self.scale_factor) else 0
            scaled_h = int(self.frame_height * self.scale_factor) if (self.frame_height and self.scale_factor) else 0

            if scaled_w <= 0 or scaled_h <= 0:
                widget_w = max(1, self.width())
                widget_h = max(1, self.height())
                pixel_x = int(rel_x * widget_w)
                pixel_y = int(rel_y * widget_h)
            else:
                pixel_x = int(rel_x * scaled_w) + getattr(self, 'offset_x', 0)
                pixel_y = int(rel_y * scaled_h) + getattr(self, 'offset_y', 0)

            return pixel_x, pixel_y
        except Exception as e:
            print(f"world_to_pixel_coords error: {e}")
            return 0, 0
    
    def _widget_point_to_image(self, xw: int, yw: int) -> Optional[Tuple[int, int]]:
        """将 widget (QLabel) 上的点映射到原始图像像素坐标（如果可能）。

        返回 (orig_x, orig_y) 或者 None（当映射不可用时）。
        """
        if not (hasattr(self, 'image_player') and self.image_player):
            return None

        frame = self.image_player.load_image(self.current_frame)
        if frame is None:
            return None

        orig_h, orig_w = frame.shape[:2]
        display_w = max(1, self.width())
        display_h = max(1, self.height())
        scale = min(display_w / orig_w, display_h / orig_h)
        scaled_w = max(1, int(orig_w * scale))
        scaled_h = max(1, int(orig_h * scale))
        offset_x = max(0, (display_w - scaled_w) // 2)
        offset_y = max(0, (display_h - scaled_h) // 2)

        lx = xw - offset_x
        ly = yw - offset_y

        # Clamp to image area
        lx = max(0, min(lx, scaled_w - 1))
        ly = max(0, min(ly, scaled_h - 1))

        scale_x = scaled_w / orig_w if orig_w else 1.0
        scale_y = scaled_h / orig_h if orig_h else 1.0

        orig_x = int(lx / scale_x)
        orig_y = int(ly / scale_y)

        orig_x = max(0, min(orig_x, orig_w - 1))
        orig_y = max(0, min(orig_y, orig_h - 1))

        return orig_x, orig_y

    def _widget_rect_to_image_rect(self, x1w: int, y1w: int, x2w: int, y2w: int) -> Optional[Tuple[int, int, int, int]]:
        """将 widget 上的矩形（两个角的坐标）映射到原始图像坐标，返回 (x, y, w, h) 或 None。"""
        p1 = self._widget_point_to_image(x1w, y1w)
        p2 = self._widget_point_to_image(x2w, y2w)
        if p1 is None or p2 is None:
            return None

        x1, y1 = p1
        x2, y2 = p2
        lx = min(x1, x2)
        ly = min(y1, y2)
        rw = abs(x2 - x1)
        rh = abs(y2 - y1)
        return lx, ly, rw, rh
        
    def set_field_calibration(self, corners: List[Tuple[float, float]], 
                            dimensions: Tuple[float, float]):
        """设置场地校准参数"""
        self.field_corners = corners
        self.field_dimensions = dimensions
        
    def get_total_frames(self) -> int:
        """获取总帧数"""
        return self.total_frames
        
    def get_current_frame(self) -> int:
        """获取当前帧号"""
        return self.current_frame
        
    def get_video_info(self) -> Dict:
        """获取视频信息"""
        return {
            'path': self.video_path,
            'total_frames': self.total_frames,
            'fps': self.fps,
            'width': self.frame_width,
            'height': self.frame_height,
            'duration': self.duration
        }
        
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下事件"""
        # Allow interactions when either a video is loaded or an image_player is set
        if not (hasattr(self, 'image_player') and self.image_player) and not self.cap:
            return
        
        pos = event.pos()
        
        if self.current_tool == "select":
            # 选择模式
            self.handle_select_click(pos)
        elif self.current_tool == "add":
            # 添加标注模式
            if event.button() == Qt.MouseButton.LeftButton:
                self.handle_add_annotation(pos)
            #添加人工标注模式
            if event.button() == Qt.MouseButton.LeftButton:
                self.start_add_annotation(pos)
        elif self.current_tool == "delete":
            # 删除模式
            if event.button() == Qt.MouseButton.LeftButton:
                # 开始框选
                self.delete_dragging = True
                self.delete_start_pos = pos
                self.delete_current_pos = pos
                # 初始预览
                try:
                    self._draw_delete_selection_preview()
                except Exception:
                    pass
            elif event.button() == Qt.MouseButton.RightButton:
                # 右键作为单点删除
                self.handle_delete_click(pos)

        # click-to-delete saved keypoint mode (separate from delete tool)
        if getattr(self, 'delete_saved_point_mode', False) and event.button() == Qt.MouseButton.LeftButton:
            # attempt to delete a saved point near the click
            try:
                removed = self._delete_saved_point_at(pos, radius_px=12)
                if removed:
                    print(f"mousePressEvent: removed saved point at {pos.x()},{pos.y()} for frame {self.current_frame}")
                else:
                    print(f"mousePressEvent: no saved point near {pos.x()},{pos.y()}")
            except Exception as e:
                print(f"mousePressEvent: error deleting saved point: {e}")
            
        # edit-saved-point mode: start editing (pick nearest point)
        if getattr(self, 'edit_saved_point_mode', False) and event.button() == Qt.MouseButton.LeftButton:
            try:
                found = self._find_saved_point_near(pos)
                if found:
                    frame_idx, group_key, pt_index = found
                    self._editing = (frame_idx, group_key, pt_index)
                    # store original point for simple undo
                    try:
                        orig_pt = None
                        lines_obj = self.frame_lines.get(frame_idx)
                        if isinstance(lines_obj, dict):
                            orig_pt = lines_obj.get(group_key)[pt_index]
                        elif isinstance(lines_obj, list):
                            orig_pt = lines_obj[group_key][pt_index]
                        if isinstance(orig_pt, dict):
                            self._last_edited_point = (frame_idx, group_key, pt_index, dict(orig_pt))
                        else:
                            self._last_edited_point = (frame_idx, group_key, pt_index, list(orig_pt))
                    except Exception:
                        self._last_edited_point = None
                    print(f"mousePressEvent: begin editing saved point: frame={frame_idx} group={group_key} idx={pt_index}")
                else:
                    print(f"mousePressEvent: edit mode - no saved point near {pos.x()},{pos.y()}")
            except Exception as e:
                print(f"mousePressEvent: error starting edit: {e}")

        # add-saved-point mode: two-click flow (click start, move to preview, click end -> prompt group)
        if getattr(self, 'add_saved_point_mode', False) and event.button() == Qt.MouseButton.LeftButton:
            try:
                disp = self._get_display_transform(self.current_frame)
                if disp is None:
                    print('add_saved_point: cannot get display transform')
                else:
                    scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h = disp
                    wx = pos.x(); wy = pos.y()
                    nx = (wx - offset_x) / float(scaled_w) if scaled_w else 0.0
                    ny = (wy - offset_y) / float(scaled_h) if scaled_h else 0.0
                    nx = max(0.0, min(1.0, nx))
                    ny = max(0.0, min(1.0, ny))

                    if not getattr(self, '_add_point_pending', False):
                        # start point
                        self._add_point_pending = True
                        self._add_point_start_norm = (nx, ny)
                        self._add_point_current_pos = pos
                        print(f'add_saved_point: start at ({nx:.6f},{ny:.6f}) - move mouse and click to finish')
                        try:
                            self.show_image_frame(self.current_frame)
                        except Exception:
                            pass
                    else:
                        # finish point
                        start = self._add_point_start_norm
                        end = (nx, ny)
                        # prompt group name
                        grp, ok = QInputDialog.getText(self, '添加关键点 - 组名', '输入 group 名称(用于将两点连接为线):')
                        if ok and grp:
                            # ensure frame entry exists and append as a group with two points
                            try:
                                existing = self.frame_lines.get(self.current_frame)
                                if existing is None or isinstance(existing, list):
                                    # convert to dict if needed
                                    if existing is None:
                                        self.frame_lines[self.current_frame] = {}
                                    else:
                                        newd = {}
                                        for i, g in enumerate(existing):
                                            newd[f'group_{i}'] = g if isinstance(g, list) else []
                                        self.frame_lines[self.current_frame] = newd
                                # now safe to append
                                fl = self.frame_lines.get(self.current_frame)
                                if grp not in fl or not isinstance(fl[grp], list):
                                    fl[grp] = []
                                fl[grp].append({'x': float(start[0]), 'y': float(start[1])})
                                fl[grp].append({'x': float(end[0]), 'y': float(end[1])})
                                # mark dirty and sync raw
                                self.saved_lines_dirty = True
                                if isinstance(self._saved_lines_raw, list):
                                    found = False
                                    for e in self._saved_lines_raw:
                                        try:
                                            eidx = None
                                            if isinstance(e, dict) and 'frame' in e:
                                                eidx = int(e['frame'])
                                            elif isinstance(e, dict) and 'frame_index' in e:
                                                eidx = int(e['frame_index'])
                                            elif isinstance(e, dict) and 'id' in e:
                                                eidx = self.frame_id_map.get(e['id'])
                                            if eidx == self.current_frame and isinstance(e, dict):
                                                e['lines'] = self.frame_lines.get(self.current_frame)
                                                found = True
                                                break
                                        except Exception:
                                            continue
                                    if not found:
                                        self._saved_lines_raw.append({'frame': self.current_frame, 'lines': self.frame_lines.get(self.current_frame)})
                            except Exception as ex:
                                print(f'add_saved_point: error appending group: {ex}')
                            print(f'add_saved_point: added group "{grp}" with 2 pts to frame {self.current_frame}')
                        else:
                            print('add_saved_point: cancelled at finish')

                        # clear pending
                        self._add_point_pending = False
                        self._add_point_start_norm = None
                        self._add_point_current_pos = None
                        try:
                            self.show_image_frame(self.current_frame)
                        except Exception:
                            pass
            except Exception as e:
                print(f"mousePressEvent: error adding saved point: {e}")
        self.update()
        
    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动事件"""
        # Allow dragging/interactions for both video and image sequence playback
        if not (hasattr(self, 'image_player') and self.image_player) and not self.cap:
            return
            
        pos = event.pos()
        
        if self.current_tool == "select" and self.is_dragging:
            self.handle_drag_move(pos)
            
        if self.current_tool == "add" and self.add_annotation_mode:
            self.update_add_annotation(event.pos())
        
        if self.current_tool == "delete" and self.delete_dragging:
            # 更新框选预览
            self.delete_current_pos = event.pos()
            try:
                self._draw_delete_selection_preview()
            except Exception:
                pass
        # If in edit mode and currently editing a point, update its position live
        if getattr(self, 'edit_saved_point_mode', False) and self._editing is not None:
            try:
                frame_idx, group_key, pt_index = self._editing
                disp = self._get_display_transform(frame_idx)
                if disp is None:
                    return
                scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h = disp
                wx = pos.x(); wy = pos.y()
                # map widget coords to normalized [0,1]
                nx = (wx - offset_x) / float(scaled_w) if scaled_w else 0.0
                ny = (wy - offset_y) / float(scaled_h) if scaled_h else 0.0
                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))

                lines_obj = self.frame_lines.get(frame_idx)
                if lines_obj is None:
                    return

                # update depending on stored point format
                try:
                    if isinstance(lines_obj, dict):
                        pt = lines_obj.get(group_key)[pt_index]
                        if isinstance(pt, dict) and 'x' in pt and 'y' in pt:
                            pt['x'] = float(nx)
                            pt['y'] = float(ny)
                        else:
                            # assume absolute pixel coords in original image
                            ptx = int(round(nx * orig_w))
                            pty = int(round(ny * orig_h))
                            if isinstance(pt, (list, tuple)):
                                lines_obj[group_key][pt_index] = [ptx, pty]
                            else:
                                lines_obj[group_key][pt_index] = [ptx, pty]
                    elif isinstance(lines_obj, list):
                        grp = lines_obj[group_key]
                        pt = grp[pt_index]
                        if isinstance(pt, dict) and 'x' in pt and 'y' in pt:
                            pt['x'] = float(nx)
                            pt['y'] = float(ny)
                        else:
                            ptx = int(round(nx * orig_w))
                            pty = int(round(ny * orig_h))
                            grp[pt_index] = [ptx, pty]
                except Exception:
                    pass

                # live preview
                try:
                    self.show_image_frame(self.current_frame)
                except Exception:
                    pass
            except Exception as e:
                print(f"mouseMoveEvent: edit update error: {e}")
        # If in add-saved-point pending state, update preview position and refresh
        if getattr(self, 'add_saved_point_mode', False) and getattr(self, '_add_point_pending', False):
            try:
                self._add_point_current_pos = pos
                try:
                    self.show_image_frame(self.current_frame)
                except Exception:
                    pass
            except Exception as e:
                print(f"mouseMoveEvent: add preview update error: {e}")
            
    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放事件"""
        if self.keypoint_mode and self.is_annotating:
            print(event.pos())
            x, y = self._widget_point_to_image(event.pos().x(), event.pos().y())
            disp = self._get_display_transform(self.current_frame)
            if disp is None:
                print('add_saved_point: cannot get display transform')
            else:
                scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h = disp
                wx = event.pos().x()
                wy = event.pos().y()
                nx = (wx - offset_x) / float(scaled_w) if scaled_w else 0.0
                ny = (wy - offset_y) / float(scaled_h) if scaled_h else 0.0
                x = max(0.0, min(1.0, nx))
                y = max(0.0, min(1.0, ny))
            # x, y = self.pixel_to_world_coords(x, y)
            # x = float(event.pos().x() / 1064)
            # y = float(event.pos().y() / 598)
            keypoint_id = self._prompt_keypoint_id()
            if keypoint_id is not None:
                map = {keypoint_id: {"x": x, "y": y}}
                print(map)
                self.coords.update(map)
                print(self.coords)
                self.show_image_frame(self.current_frame)
        if self.current_tool == "select":
            self.is_dragging = False
            self.drag_start_pos = None
            
        if self.current_tool == "add" and self.add_annotation_mode:
            self.finish_add_annotation(event.pos())
        
        if self.current_tool == "delete" and self.delete_dragging:
            # 完成框选删除
            end_pos = event.pos()
            try:
                self._finish_delete_selection(self.delete_start_pos, end_pos)
            except Exception as e:
                print(f"删除框选时出错: {e}")
            # 重置状态并刷新
            self.delete_dragging = False
            self.delete_start_pos = None
            self.delete_current_pos = None
            try:
                if hasattr(self, 'image_player') and self.image_player:
                    self.show_image_frame(self.current_frame)
            except Exception:
                pass

        # finish edit-saved-point mode (drop the edited point)
        if getattr(self, 'edit_saved_point_mode', False) and self._editing is not None:
            try:
                frame_idx, group_key, pt_index = self._editing
                # mark dirty and sync to raw entries
                self.saved_lines_dirty = True
                if isinstance(self._saved_lines_raw, list):
                    for e in self._saved_lines_raw:
                        try:
                            eidx = None
                            if isinstance(e, dict) and 'frame' in e:
                                eidx = int(e['frame'])
                            elif isinstance(e, dict) and 'frame_index' in e:
                                eidx = int(e['frame_index'])
                            elif isinstance(e, dict) and 'id' in e:
                                eidx = self.frame_id_map.get(e['id'])
                            if eidx == frame_idx and isinstance(e, dict):
                                e['lines'] = self.frame_lines.get(frame_idx)
                        except Exception:
                            continue
                print(f"mouseReleaseEvent: finished editing point frame={frame_idx} group={group_key} idx={pt_index}")
            except Exception as e:
                print(f"mouseReleaseEvent: error finishing edit: {e}")
            finally:
                self._editing = None
                self._last_edited_point = None

    def _draw_delete_selection_preview(self):
        """在删除模式拖拽时绘制矩形预览（不改变底层数据）。"""
        if not (hasattr(self, 'image_player') and self.image_player):
            return
        if not (self.delete_start_pos and self.delete_current_pos):
            return

        frame = self.image_player.load_image(self.current_frame)
        if frame is None:
            return

        # 计算与 show_image_frame 相同的缩放与居中
        orig_h, orig_w = frame.shape[:2]
        display_w = max(1, self.width())
        display_h = max(1, self.height())
        scale = min(display_w / orig_w, display_h / orig_h)
        scaled_w = max(1, int(orig_w * scale))
        scaled_h = max(1, int(orig_h * scale))
        offset_x = max(0, (display_w - scaled_w) // 2)
        offset_y = max(0, (display_h - scaled_h) // 2)

        # 获取当前帧检测并绘制（与 show_image_frame 一致）
        detections = self.image_player.get_detections_for_frame(self.current_frame)
        scaled_frame = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        if detections:
            scaled_frame = self.draw_detections_on_frame(scaled_frame, detections, scale, scale)

        # 放入画布
        canvas = np.zeros((display_h, display_w, 3), dtype=np.uint8)
        canvas[offset_y:offset_y+scaled_h, offset_x:offset_x+scaled_w] = scaled_frame

        # 计算并绘制预览矩形
        x1w, y1w = self.delete_start_pos.x(), self.delete_start_pos.y()
        x2w, y2w = self.delete_current_pos.x(), self.delete_current_pos.y()
        lx1 = int(max(0, min(display_w-1, x1w)))
        ly1 = int(max(0, min(display_h-1, y1w)))
        lx2 = int(max(0, min(display_w-1, x2w)))
        ly2 = int(max(0, min(display_h-1, y2w)))
        rx1 = min(lx1, lx2)
        ry1 = min(ly1, ly2)
        rx2 = max(lx1, lx2)
        ry2 = max(ly1, ly2)

        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)

        # 显示
        height_c, width_c, channel = canvas.shape
        bytes_per_line = channel * width_c
        qimage = QImage(canvas.data, width_c, height_c, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        self.setPixmap(pixmap)

    def save_line_to_current_frame(self, line_name: str, points: List[Dict[str, float]]):
        """Save a line to the current frame's data."""
        if hasattr(self, 'data_handler') and self.data_handler:
            # Use current_frame index
            self.data_handler.save_line(self.current_frame, line_name, points)
            # Force update UI if needed, though setPixmap usually handles it on next frame update
            # self.update() 
        else:
            print("Data handler not initialized, cannot save line.")

    def _try_load_saved_lines(self, path: Optional[str] = None):
        """尝试从 saved_image_data.json 加载每帧的 lines 数据到 self.frame_lines。

        支持标准 JSON（list of frames）或 JSONL（每行一个 frame 对象）。
        每个 frame 对象预期包含整数字段 'frame' 和可选的 'lines' 字段（字典）。
        """
        p = Path(path) if path else Path('data') / 'results' / 'state_30s-1' / 'saved_image_data.json'
        print(f"_try_load_saved_lines: attempting to load from {p}")
        try:
            if not p.exists():
                print(f"_try_load_saved_lines: file not found: {p}")
                return
            # reuse draw_keypoint_line's robust parser when available
            try:
                from draw_keypoint_line import build_frame_maps, FrameDataHandler
                # Use FrameDataHandler to manage data reading and writing
                self.data_handler = FrameDataHandler(p)
                self.frame_lines = self.data_handler.frame_lines
                self.frame_keypoints = self.data_handler.frame_keypoints
                self.frame_id_map = self.data_handler.frame_id_map
                print(f"_try_load_saved_lines: loaded lines for {len(self.frame_lines)} frames; id map size {len(self.frame_id_map)}")
                return
            except Exception as e:
                print(f"_try_load_saved_lines: failed to use draw_keypoint_line.FrameDataHandler: {e}")
                # Fallback to old method if handler fails (e.g. class not found in older version)
                try:
                    from draw_keypoint_line import build_frame_maps
                    fl, fmap = build_frame_maps(p)
                    if fl:
                        self.frame_lines = fl
                        self.frame_id_map = fmap
                        return
                except Exception:
                    pass

            # fallback: naive parsing
            text = p.read_text(encoding='utf-8', errors='ignore')
            try:
                raw = json.loads(text)
            except Exception:
                raw = []
                for line in text.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        raw.append(json.loads(s))
                    except Exception:
                        continue

            # raw could be list or dict
            frames = []
            if isinstance(raw, list):
                frames = raw
            elif isinstance(raw, dict):
                # values may be frame entries
                for v in raw.values():
                    if isinstance(v, dict):
                        frames.append(v)

            for entry in frames:
                try:
                    idx = entry.get('frame')
                    if idx is None:
                        # try parse from id like trailing digits
                        idx = entry.get('frame_index') or None
                    if idx is None:
                        continue
                    lines = entry.get('lines') or {}
                    keypoints = entry.get('keypoints') or {}
                    self.frame_lines[int(idx)] = lines
                    self.frame_keypoints[int(idx)] = keypoints
                    fid = str(entry.get('id') or entry.get('image_id') or '')
                    if fid:
                        self.frame_id_map[fid] = int(idx)
                except Exception:
                    continue
            # store raw and path for potential save
            self._saved_lines_raw = frames
            self.saved_lines_path = str(p)
            print(f"_try_load_saved_lines: loaded lines for {len(self.frame_lines)} frames; id map size {len(self.frame_id_map)}")
        except Exception:
            # ignore any load errors
            return

    def add_saved_point(self, frame_idx: int, group_name: str, x_norm: float, y_norm: float):
        """Add a saved point (normalized coords) into frame_lines and sync to raw entries."""
        try:
            x = float(x_norm); y = float(y_norm)
        except Exception:
            return False

        # ensure frame entry exists and prefer dict-of-groups
        existing = self.frame_lines.get(frame_idx)
        if existing is None:
            self.frame_lines[frame_idx] = {}
            existing = self.frame_lines[frame_idx]

        # if list, try to convert to dict preserving groups as group_# keys
        if isinstance(existing, list):
            newd = {}
            for i, grp in enumerate(existing):
                newd[f"group_{i}"] = grp if isinstance(grp, list) else []
            existing = newd
            self.frame_lines[frame_idx] = existing

        if not isinstance(existing, dict):
            # fallback: overwrite with dict
            existing = {}
            self.frame_lines[frame_idx] = existing

        # append point to group
        if group_name not in existing or not isinstance(existing[group_name], list):
            existing[group_name] = []
        existing[group_name].append({'x': float(x), 'y': float(y)})

        # mark dirty
        self.saved_lines_dirty = True

        # sync to raw entries
        if isinstance(self._saved_lines_raw, list):
            found = False
            for e in self._saved_lines_raw:
                try:
                    eidx = None
                    if isinstance(e, dict) and 'frame' in e:
                        eidx = int(e['frame'])
                    elif isinstance(e, dict) and 'frame_index' in e:
                        eidx = int(e['frame_index'])
                    elif isinstance(e, dict) and 'id' in e:
                        eidx = self.frame_id_map.get(e['id'])
                    if eidx == frame_idx and isinstance(e, dict):
                        e['lines'] = self.frame_lines.get(frame_idx)
                        found = True
                        break
                except Exception:
                    continue
            if not found:
                # append new frame entry
                self._saved_lines_raw.append({'frame': frame_idx, 'lines': self.frame_lines.get(frame_idx)})

        return True

    def save_saved_lines(self, path: Optional[str] = None) -> bool:
        """保存内存中编辑过的 saved lines 到文件（覆盖）。"""
        try:
            if path:
                p = Path(path)
            elif self.saved_lines_path:
                p = Path(self.saved_lines_path)
            else:
                print("save_saved_lines: no target path available")
                return False
            # update raw entries if present
            if isinstance(self._saved_lines_raw, list):
                for e in self._saved_lines_raw:
                    try:
                        idx = None
                        if isinstance(e, dict) and 'frame' in e:
                            idx = int(e['frame'])
                        elif isinstance(e, dict) and 'frame_index' in e:
                            idx = int(e['frame_index'])
                        elif isinstance(e, dict) and 'id' in e and isinstance(e['id'], str):
                            idx = self.frame_id_map.get(e['id'])
                        if idx is not None and idx in self.frame_lines:
                            if isinstance(e, dict):
                                e['lines'] = self.frame_lines.get(idx)
                    except Exception:
                        continue
                p.write_text(json.dumps(self._saved_lines_raw, ensure_ascii=False, indent=2), encoding='utf-8')
                self.saved_lines_dirty = False
                print(f"save_saved_lines: wrote {p}")
                return True
            # fallback: compose simple list
            out = []
            for idx, lines in self.frame_lines.items():
                out.append({'frame': idx, 'lines': lines})
            p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
            self.saved_lines_dirty = False
            print(f"save_saved_lines: wrote fallback {p}")
            return True
        except Exception as ex:
            print(f"save_saved_lines: exception: {ex}")
            return False

    def _delete_saved_point_at(self, widget_pos: QPoint, radius_px: int = 10) -> bool:
        """删除当前帧距离 widget_pos 最近的 saved point（像素半径 radius_px）并更新内存结构。
        返回 True 表示删除生效。
        """
        try:
            # map widget pos to image pixel coords used in show_image_frame
            img_coords = self._widget_point_to_image(widget_pos.x(), widget_pos.y())
            if img_coords is None:
                return False
            ix, iy = img_coords
            frame = self.current_frame
            # find target frame index in frame_lines
            target_idx = frame if frame in self.frame_lines else None
            if target_idx is None:
                # try id map
                for fid, idx in self.frame_id_map.items():
                    if idx == frame:
                        target_idx = idx
                        break
            if target_idx is None:
                print(f"_delete_saved_point_at: no saved lines for frame {frame}")
                return False
            lines_obj = self.frame_lines.get(target_idx)
            if not lines_obj:
                return False
            modified = False

            def to_px(p):
                try:
                    # use same scaled sizes and offsets as show_image_frame
                    frame_img = self.image_player.load_image(self.current_frame)
                    if frame_img is None:
                        return None
                    orig_h, orig_w = frame_img.shape[:2]
                    display_w = max(1, self.width())
                    display_h = max(1, self.height())
                    scale = min(display_w / orig_w, display_h / orig_h)
                    scaled_w = max(1, int(orig_w * scale))
                    scaled_h = max(1, int(orig_h * scale))
                    offset_x = max(0, (display_w - scaled_w) // 2)
                    offset_y = max(0, (display_h - scaled_h) // 2)

                    # point may be normalized (0..1) or absolute pixel coords
                    if isinstance(p, dict) and 'x' in p and 'y' in p:
                        px_f = float(p.get('x', 0.0))
                        py_f = float(p.get('y', 0.0))
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        px_f = float(p[0])
                        py_f = float(p[1])
                    else:
                        return None

                    # detect normalized vs pixel coords
                    if 0.0 <= px_f <= 1.0 and 0.0 <= py_f <= 1.0:
                        # normalized relative to image -> map to widget coords
                        wx = offset_x + int(round(px_f * scaled_w))
                        wy = offset_y + int(round(py_f * scaled_h))
                        return wx, wy
                    else:
                        # assume absolute pixel coords relative to original image
                        scale_x = scaled_w / orig_w if orig_w else 1.0
                        scale_y = scaled_h / orig_h if orig_h else 1.0
                        wx = offset_x + int(round(px_f * scale_x))
                        wy = offset_y + int(round(py_f * scale_y))
                        return wx, wy
                except Exception:
                    return None

            # adapt radius to image scale (so hit area is proportional across sizes)
            try:
                frame_img2 = self.image_player.load_image(self.current_frame)
                if frame_img2 is not None:
                    oh, ow = frame_img2.shape[:2]
                    disp_w = max(1, self.width())
                    disp_h = max(1, self.height())
                    sc = min(disp_w / ow, disp_h / oh)
                    scaled_w2 = max(1, int(ow * sc))
                    scaled_h2 = max(1, int(oh * sc))
                    adaptive_radius = max(8, int(0.012 * max(scaled_w2, scaled_h2)))
                else:
                    adaptive_radius = radius_px
            except Exception:
                adaptive_radius = radius_px

            if isinstance(lines_obj, dict):
                for key in list(lines_obj.keys()):
                    pts = lines_obj.get(key)
                    if not isinstance(pts, list):
                        continue
                    new_pts = []
                    removed_any = False
                    for pt in pts:
                        ppx = to_px(pt)
                        if ppx is None:
                            new_pts.append(pt)
                            continue
                        dx = ppx[0] - widget_pos.x()
                        dy = ppx[1] - widget_pos.y()
                        if dx*dx + dy*dy <= adaptive_radius * adaptive_radius:
                            removed_any = True
                            modified = True
                            continue
                        new_pts.append(pt)
                    if removed_any:
                        if new_pts:
                            lines_obj[key] = new_pts
                        else:
                            del lines_obj[key]
            elif isinstance(lines_obj, list):
                new_groups = []
                for group in lines_obj:
                    if not isinstance(group, list):
                        new_groups.append(group)
                        continue
                    new_pts = []
                    removed_any = False
                    for pt in group:
                        ppx = to_px(pt)
                        if ppx is None:
                            new_pts.append(pt)
                            continue
                        dx = ppx[0] - widget_pos.x()
                        dy = ppx[1] - widget_pos.y()
                        if dx*dx + dy*dy <= adaptive_radius * adaptive_radius:
                            removed_any = True
                            modified = True
                            continue
                        new_pts.append(pt)
                    if new_pts:
                        new_groups.append(new_pts)
                if modified:
                    self.frame_lines[target_idx] = new_groups

            if modified:
                self.saved_lines_dirty = True
                # update raw list entries if present
                if isinstance(self._saved_lines_raw, list):
                    for e in self._saved_lines_raw:
                        try:
                            eidx = None
                            if isinstance(e, dict) and 'frame' in e:
                                eidx = int(e['frame'])
                            elif isinstance(e, dict) and 'frame_index' in e:
                                eidx = int(e['frame_index'])
                            elif isinstance(e, dict) and 'id' in e:
                                eidx = self.frame_id_map.get(e['id'])
                            if eidx == target_idx and isinstance(e, dict):
                                e['lines'] = self.frame_lines.get(target_idx)
                        except Exception:
                            continue
                # refresh display
                try:
                    self.show_image_frame(frame)
                except Exception:
                    pass
                print(f"_delete_saved_point_at: deleted point(s) in frame {target_idx}")
                return True
            return False
        except Exception as ex:
            print(f"_delete_saved_point_at: exception: {ex}")
            return False

    def _get_display_transform(self, frame_idx: Optional[int] = None):
        """Return (scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h) for current frame display."""
        try:
            if frame_idx is None:
                frame_idx = self.current_frame
            if not (hasattr(self, 'image_player') and self.image_player):
                return None
            frame = self.image_player.load_image(frame_idx)
            if frame is None:
                return None
            orig_h, orig_w = frame.shape[:2]
            display_w = max(1, self.width())
            display_h = max(1, self.height())
            scale = min(display_w / orig_w, display_h / orig_h)
            scaled_w = max(1, int(orig_w * scale))
            scaled_h = max(1, int(orig_h * scale))
            offset_x = max(0, (display_w - scaled_w) // 2)
            offset_y = max(0, (display_h - scaled_h) // 2)
            return scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h
        except Exception:
            return None

    def _find_saved_point_near(self, widget_pos: QPoint, search_radius: int = 12):
        """Find saved point near widget_pos. Returns (frame_idx, group_key, pt_index) or None."""
        try:
            frame = self.current_frame
            # find frame mapping
            target_idx = frame if frame in self.frame_lines else None
            if target_idx is None:
                for fid, idx in self.frame_id_map.items():
                    if idx == frame:
                        target_idx = idx
                        break
            if target_idx is None:
                return None
            lines_obj = self.frame_lines.get(target_idx)
            if not lines_obj:
                return None

            disp = self._get_display_transform(target_idx)
            if disp is None:
                return None
            scaled_w, scaled_h, offset_x, offset_y, orig_w, orig_h = disp

            def point_widget_coords(p):
                # return widget coords (wx, wy) for a saved point p
                try:
                    if isinstance(p, dict) and 'x' in p and 'y' in p:
                        px_f = float(p.get('x', 0.0))
                        py_f = float(p.get('y', 0.0))
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        px_f = float(p[0]); py_f = float(p[1])
                    else:
                        return None
                    if 0.0 <= px_f <= 1.0 and 0.0 <= py_f <= 1.0:
                        wx = offset_x + int(round(px_f * scaled_w))
                        wy = offset_y + int(round(py_f * scaled_h))
                        return wx, wy
                    else:
                        # absolute pixel coords
                        sx = scaled_w / orig_w if orig_w else 1.0
                        sy = scaled_h / orig_h if orig_h else 1.0
                        wx = offset_x + int(round(px_f * sx))
                        wy = offset_y + int(round(py_f * sy))
                        return wx, wy
                except Exception:
                    return None

            wx = widget_pos.x(); wy = widget_pos.y()
            # adaptive radius
            adaptive_rad = max(8, int(0.012 * max(scaled_w, scaled_h)))

            if isinstance(lines_obj, dict):
                for key, pts in lines_obj.items():
                    if not isinstance(pts, list):
                        continue
                    for i, pt in enumerate(pts):
                        pc = point_widget_coords(pt)
                        if pc is None:
                            continue
                        dx = pc[0] - wx; dy = pc[1] - wy
                        if dx*dx + dy*dy <= adaptive_rad * adaptive_rad:
                            return target_idx, key, i
            elif isinstance(lines_obj, list):
                for gi, group in enumerate(lines_obj):
                    if not isinstance(group, list):
                        continue
                    for i, pt in enumerate(group):
                        pc = point_widget_coords(pt)
                        if pc is None:
                            continue
                        dx = pc[0] - wx; dy = pc[1] - wy
                        if dx*dx + dy*dy <= adaptive_rad * adaptive_rad:
                            return target_idx, gi, i
            return None
        except Exception as ex:
            print(f"_find_saved_point_near: {ex}")
            return None

    def _finish_delete_selection(self, start_pos: QPoint, end_pos: QPoint):
        """根据框选区域删除多个目标（优先按 track_id 跨帧删除）。"""
        if not (hasattr(self, 'image_player') and self.image_player):
            return
        # 映射到原始图像坐标
        mapped = self._widget_rect_to_image_rect(start_pos.x(), start_pos.y(), end_pos.x(), end_pos.y())
        if mapped is None:
            print("删除失败：无法映射选择框到图像坐标")
            return
        rx, ry, rw, rh = mapped
        if rw < 3 or rh < 3:
            # 太小就按单点删
            self.handle_delete_click(end_pos)
            return

        # 获取当前帧检测
        delete_all = self._prompt_delete_mode()
        if delete_all is None:
            print("取消删除：未选择删除范围")
            return

        detections = self.image_player.get_detections_for_frame(self.current_frame)
        if not detections:
            return

        def _get_bbox(det):
            if isinstance(det, dict):
                return det.get('bbox') or det.get('bbox_ltwh')
            return getattr(det, 'bbox_ltwh', getattr(det, 'bbox', None))

        def _get_tid(det):
            if isinstance(det, dict):
                for k in ("track_id", "id", "trackId", "track", "tid"):
                    if k in det and det[k] is not None:
                        return str(det[k])
                return None
            for k in ("track_id", "id", "trackId", "track", "tid"):
                v = getattr(det, k, None)
                if v is not None:
                    return str(v)
            return None

        def _intersects(b1, b2) -> bool:
            # b: [l, t, w, h]
            try:
                l1, t1, w1, h1 = float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3])
                l2, t2, w2, h2 = float(b2[0]), float(b2[1]), float(b2[2]), float(b2[3])
                r1, btm1 = l1 + w1, t1 + h1
                r2, btm2 = l2 + w2, t2 + h2
                return not (r1 < l2 or r2 < l1 or btm1 < t2 or btm2 < t1)
            except Exception:
                return False

        # 先按 track_id 聚合（避免重复删除同一 track）
        selection_rect = [rx, ry, rw, rh]
        selected_tids = []
        for idx, det in enumerate(detections):
            bbox = _get_bbox(det)
            if not bbox:
                continue
            if _intersects(bbox, selection_rect):
                tid = _get_tid(det)
                if tid is not None:
                    selected_tids.append(tid)

        # 去重
        selected_tids = list(dict.fromkeys(selected_tids))

        removed_count = 0
        # 删除带 track_id 的：为每个 tid 找到一个索引并触发跨帧删除
        for tid in selected_tids:
            # 重新获取当前帧的索引（可能随删除变化，逐个处理）
            cur_list = self.image_player.get_detections_for_frame(self.current_frame)
            found_idx = None
            for i, det in enumerate(cur_list):
                if _get_tid(det) == tid:
                    found_idx = i
                    break
            if found_idx is not None:
                if self.image_player.delete_detection(
                    self.current_frame,
                    found_idx,
                    delete_all_frames=delete_all,
                ):
                    removed_count += 1

        # 再删除无 track_id 的（仅当前帧）
        cur_list = self.image_player.get_detections_for_frame(self.current_frame)
        # 逆序删除，避免索引偏移
        for i in range(len(cur_list) - 1, -1, -1):
            det = cur_list[i]
            if _get_tid(det) is not None:
                continue
            bbox = _get_bbox(det)
            if bbox and _intersects(bbox, selection_rect):
                if self.image_player.delete_detection(
                    self.current_frame,
                    i,
                    delete_all_frames=delete_all,
                ):
                    removed_count += 1

        mode_text = "全部帧" if delete_all else "单帧"
        print(f"删除框选完成：共删除 {removed_count} 项，模式={mode_text}")
            
    def handle_select_click(self, pos: QPoint):
        """处理选择点击"""
        # 检查是否点击了标注
        clicked_annotation = self.find_annotation_at_position(pos)
        
        if clicked_annotation:
            # 选中标注
            self.select_annotation(clicked_annotation)
            self.is_dragging = True
            self.drag_start_pos = pos
        else:
            # 取消选择
            self.deselect_all_annotations()
            
    def handle_add_annotation(self, pos: QPoint):
        """处理添加标注"""
        # 创建新的标注
        annotation = {
            'id': f"manual_{self.current_frame}_{len(self.annotations.get(self.current_frame, []))}",
            'type': 'point',
            'point': [pos.x(), pos.y()],
            'frame': self.current_frame,
            'manual': True
        }
        
        self.add_annotation(self.current_frame, annotation)
        
        # 发送信号
        self.annotation_added.emit(pos.x(), pos.y())
        
    def handle_delete_click(self, pos: QPoint):
        """处理删除点击"""
        clicked_annotation = self.find_annotation_at_position(pos)
        
        if clicked_annotation:
            frame_num = clicked_annotation.get('frame', self.current_frame)
            annotation_id = clicked_annotation.get('id')
            self.remove_annotation(frame_num, annotation_id)
        detection_index = None
        # If we have an image_player, map click from widget coordinates back to original image coords
        try:
            if hasattr(self, 'image_player') and self.image_player:
                frame = self.image_player.load_image(self.current_frame)
                if frame is not None:
                    orig_h, orig_w = frame.shape[:2]
                    # compute scale to fit within display area (same logic as show_image_frame)
                    width_ratio = self.display_width / orig_w if orig_w else 1.0
                    height_ratio = self.display_height / orig_h if orig_h else 1.0
                    scale = min(width_ratio, height_ratio)
                    scaled_w = int(orig_w * scale)
                    scaled_h = int(orig_h * scale)
                    # Use actual widget size for offset (in case layout differs from display_width/height)
                    offset_x = max(0, (self.width() - scaled_w) // 2)
                    offset_y = max(0, (self.height() - scaled_h) // 2)

                    lx = pos.x() - offset_x
                    ly = pos.y() - offset_y
                    # Debug info
                    print(f"handle_delete_click: widget pos=({pos.x()},{pos.y()}) display_size=({self.width()},{self.height()})")
                    print(f"handle_delete_click: orig_size=({orig_w},{orig_h}) scaled_size=({scaled_w},{scaled_h}) offset=({offset_x},{offset_y}) lx/ly=({lx},{ly}) scale={scale:.4f}")

                    if 0 <= lx < scaled_w and 0 <= ly < scaled_h:
                        scale_x = scaled_w / orig_w if orig_w else 1.0
                        scale_y = scaled_h / orig_h if orig_h else 1.0
                        orig_x = int(lx / scale_x)
                        orig_y = int(ly / scale_y)
                        print(f"handle_delete_click: mapped to orig coords=({orig_x},{orig_y}) scale_x={scale_x:.4f} scale_y={scale_y:.4f}")
                        detection_index = self.image_player.find_detection_at_position(self.current_frame, orig_x, orig_y)

                        # If we didn't find an exact hit, try a proximity-based search (centers / distance)
                        if detection_index is None:
                            detections = self.image_player.get_detections_for_frame(self.current_frame)
                            print(f"handle_delete_click: exact hit not found, trying proximity/rect-distance search over {len(detections)} detections")
                            best_idx = None
                            best_dist = None
                            for i, det in enumerate(detections):
                                try:
                                    if isinstance(det, dict):
                                        bbox = det.get('bbox') or det.get('bbox_ltwh')
                                    else:
                                        bbox = getattr(det, 'bbox_ltwh', getattr(det, 'bbox', None))
                                    if not bbox:
                                        continue
                                    l, t, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                                    # compute distance from point to rectangle (0 if inside)
                                    rx1, ry1 = l, t
                                    rx2, ry2 = l + w, t + h
                                    dx = 0.0
                                    if orig_x < rx1:
                                        dx = rx1 - orig_x
                                    elif orig_x > rx2:
                                        dx = orig_x - rx2
                                    dy = 0.0
                                    if orig_y < ry1:
                                        dy = ry1 - orig_y
                                    elif orig_y > ry2:
                                        dy = orig_y - ry2
                                    dist = (dx*dx + dy*dy) ** 0.5
                                    # more forgiving tolerance: max(30 px, 25% of max(w,h))
                                    tol = max(30.0, 0.25 * max(w, h))
                                    cx = l + w/2.0
                                    cy = t + h/2.0
                                    print(f"  det[{i}] bbox=({l:.1f},{t:.1f},{w:.1f},{h:.1f}) center=({cx:.1f},{cy:.1f}) rect-dist={dist:.1f} tol={tol:.1f}")
                                    if dist <= tol and (best_dist is None or dist < best_dist):
                                        best_dist = dist
                                        best_idx = i
                                except Exception:
                                    continue
                            if best_idx is not None:
                                detection_index = best_idx
                                print(f"handle_delete_click: proximity matched detection index {detection_index} (rect-dist {best_dist:.1f})")
                            else:
                                print("handle_delete_click: proximity search found no match")
        except Exception as e:
            print(f"处理检测点映射时出错: {e}")
        
        if detection_index is not None:
            # 删除检测框
            delete_all = self._prompt_delete_mode()
            if delete_all is None:
                print("取消删除：未选择删除范围")
                return
            success = self.image_player.delete_detection(
                self.current_frame,
                detection_index,
                delete_all_frames=delete_all,
            )
            if success:
                # 重新显示当前帧
                self.show_image_frame(self.current_frame)
                mode_text = "全部帧" if delete_all else "单帧"
                print(f"已删除检测框: 帧{self.current_frame}, 索引{detection_index}, 模式={mode_text}")
            else:
                print(f"删除检测框失败: 帧{self.current_frame}, 索引{detection_index}")
        else:
            print(f"未找到点击位置的检测框: 位置({pos.x()}, {pos.y()})")    
            
            
            
            
            
    def find_annotation_at_position(self, pos: QPoint) -> Optional[Dict]:
        """查找指定位置的标注"""
        if self.current_frame not in self.annotations:
            return None
            
        for annotation in self.annotations[self.current_frame]:
            if self.is_position_in_annotation(pos, annotation):
                return annotation
                
        return None
        
    def is_position_in_annotation(self, pos: QPoint, annotation: Dict) -> bool:
        """检查位置是否在标注内"""
        annotation_type = annotation.get('type', 'bbox')
        
        if annotation_type == 'bbox':
            bbox = annotation.get('bbox', [0, 0, 0, 0])
            x, y, w, h = bbox
            return x <= pos.x() <= x + w and y <= pos.y() <= y + h
        elif annotation_type == 'point':
            point = annotation.get('point', [0, 0])
            x, y = point
            distance = ((pos.x() - x) ** 2 + (pos.y() - y) ** 2) ** 0.5
            return distance <= 10  # 10像素范围内
            
        return False
        
    def select_annotation(self, annotation: Dict):
        """选择标注"""
        # 取消之前的选择
        self.deselect_all_annotations()
        
        # 选择新的标注
        annotation['selected'] = True
        self.selected_annotation = annotation
        
    def deselect_all_annotations(self):
        """取消所有选择"""
        for frame_annotations in self.annotations.values():
            for annotation in frame_annotations:
                annotation['selected'] = False
                
        self.selected_annotation = None
        
    def handle_drag_move(self, pos: QPoint):
        """处理拖拽移动"""
        if self.selected_annotation and self.drag_start_pos:
            # 计算移动距离
            delta_x = pos.x() - self.drag_start_pos.x()
            delta_y = pos.y() - self.drag_start_pos.y()
            
            # 更新标注位置
            if self.selected_annotation.get('type') == 'bbox':
                bbox = self.selected_annotation.get('bbox', [0, 0, 0, 0])
                bbox[0] += delta_x
                bbox[1] += delta_y
                self.selected_annotation['bbox'] = bbox
            elif self.selected_annotation.get('type') == 'point':
                point = self.selected_annotation.get('point', [0, 0])
                point[0] += delta_x
                point[1] += delta_y
                self.selected_annotation['point'] = point
                
            # 更新起始位置
            self.drag_start_pos = pos
            
            # 更新显示
            self.show_frame(self.current_frame)
            
    def wheelEvent(self, event: QWheelEvent):
        """滚轮事件"""
        # Allow frame navigation for both video and image sequences
        if not (hasattr(self, 'image_player') and self.image_player) and not self.cap:
            return
            
        # 滚轮控制帧导航
        angle_delta = event.angleDelta().y()
        
        if angle_delta > 0:
            # 向上滚动 - 上一帧
            self.previous_frame()
        else:
            # 向下滚动 - 下一帧
            self.next_frame()
            
    def resizeEvent(self, event):
        """大小改变事件"""
        super().resizeEvent(event)
        
        # 更新显示尺寸
        self.display_width = self.width()
        self.display_height = self.height()
        # Redraw when either a video or image sequence is active
        if self.cap:
            # video mode
            self.calculate_display_size()
            self.show_frame(self.current_frame)
        elif hasattr(self, 'image_player') and self.image_player:
            # image sequence mode
            # show_image_frame handles scaling per-image
            self.show_image_frame(self.current_frame)
            # 在 VideoPlayerWidget 类中添加

    def set_image_player(self, image_player):
        """设置图片序列播放器"""
        # 接受任何实现了 load_image / get_current_frame 的图片播放器
        self.image_player = image_player
        self.cap = None  # 禁用视频播放
        try:
            self.base_fps = float(getattr(self.image_player, 'fps', self.base_fps))
            self.playback_speed = 1.0
        except Exception:
            pass
        try:
            self.total_frames = self.image_player.get_total_frames()
            self.current_frame = self.image_player.get_current_frame()
        except Exception:
            self.total_frames = 0
            self.current_frame = 0

        # 注册回调，让 ImageSequencePlayer 在帧变化时调用 show_image_frame
        def _frame_cb(frame_idx: int):
            # 调用在 Qt 主线程上下文中更新 UI
            try:
                self.show_image_frame(frame_idx)
            except Exception as e:
                print(f"VideoPlayerWidget: frame callback 错误: {e}")

        self.image_player.frame_callback = _frame_cb
        
    def play(self):
        """开始播放"""
        if hasattr(self, 'image_player') and self.image_player:
            if self.keypoint_mode:
                self.is_annotating = False
            self.image_player.play()
        elif self.cap:
            super().play()
            
    def pause(self):
        """暂停播放"""
        if hasattr(self, 'image_player') and self.image_player:
            self.image_player.pause()
        elif self.cap:
            super().pause()
            
    def next_frame(self):
        """下一帧"""
        if hasattr(self, 'image_player') and self.image_player:
            if self.keypoint_mode:
                self.is_annotating = False
            self.image_player.next_frame()
            self.show_image_frame(self.image_player.get_current_frame())
        elif self.cap:
            super().next_frame()
            
    def previous_frame(self):
        """上一帧"""
        if hasattr(self, 'image_player') and self.image_player:
            if self.keypoint_mode:
                self.is_annotating = False
            self.image_player.previous_frame()
            self.show_image_frame(self.image_player.get_current_frame())
        elif self.cap:
            super().previous_frame()
            
    def show_image_frame(self, frame_num: int, transparent_points = None):
        """显示图片帧并绘制检测框"""
        if hasattr(self, 'image_player') and self.image_player:
            if self.keypoint_mode:
                if self.current_annotation_frame != frame_num:
                    self.is_annotating = False
                    self.current_annotation_frame = -1
                    self.coords = {}
            frame = self.image_player.load_image(frame_num)
            if frame is not None:
                # 获取检测数据
                detections = self.image_player.get_detections_for_frame(frame_num)
                try:
                    tracking_detections = self.image_player.get_tracking_for_frame(frame_num)
                except AttributeError:
                    tracking_detections = []

                # 计算显示尺寸并在这里统一缩放（避免每帧调整控件大小导致布局抖动）
                orig_h, orig_w = frame.shape[:2]
                display_w = max(1, self.width())
                display_h = max(1, self.height())
                scale = min(display_w / orig_w, display_h / orig_h)
                scaled_w = max(1, int(orig_w * scale))
                scaled_h = max(1, int(orig_h * scale))

                # 使用 OpenCV 缩放到目标显示尺寸（比在布局中频繁调整控件更稳定）
                scaled_frame = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

                # 在图片上绘制检测框（支持 dict 或 DetectionData 对象），按缩放比例调整坐标
                if detections:
                    scaled_frame = self.draw_detections_on_frame(
                        scaled_frame,
                        detections,
                        scale,
                        scale,
                        color=(255, 0, 0),
                        label_prefix="S",
                    )
                if tracking_detections:
                    scaled_frame = self.draw_detections_on_frame(
                        scaled_frame,
                        tracking_detections,
                        scale,
                        scale,
                        color=(0, 0, 255),
                        label_prefix="T",
                    )

                # 将缩放后的图片放到与控件同大小的画布并居中，这样后续的坐标映射使用相同的 offset
                offset_x = max(0, (display_w - scaled_w) // 2)
                offset_y = max(0, (display_h - scaled_h) // 2)
                canvas = np.zeros((display_h, display_w, 3), dtype=np.uint8)
                canvas[offset_y:offset_y+scaled_h, offset_x:offset_x+scaled_w] = scaled_frame

                # 额外：如果在 saved_image_data.json 中有 lines 数据，则在 canvas 上绘制它们
                try:
                    lines = self.frame_lines.get(frame_num)
                    if lines is None:
                        # 也尝试通过 id 映射查找
                        for fid, idx in self.frame_id_map.items():
                            if idx == frame_num:
                                lines = self.frame_lines.get(idx)
                                break
                    if lines is None:
                        print(f"show_image_frame: no saved lines found for frame {frame_num}")

                    if lines:
                        # 使用 OpenCV 在 canvas（显示尺寸像素）上绘制
                        print(f"show_image_frame: drawing {len(lines)} line groups for frame {frame_num}")
                        # 颜色表（BGR）
                        palette = [ (20,75,255), (20,255,120), (200,140,30), (50,200,255), (180,80,200), (200,200,50) ]
                        pi = 0
                        for name, pts in (lines or {}).items():
                            color = palette[pi % len(palette)]
                            pi += 1
                            if not pts:
                                continue
                            coords = []
                            for p in pts:
                                try:
                                    x = float(p.get('x', 0.0))
                                    y = float(p.get('y', 0.0))
                                except Exception:
                                    continue
                                px = offset_x + int(round(x * scaled_w))
                                py = offset_y + int(round(y * scaled_h))
                                coords.append((px, py))

                            if not coords:
                                continue

                            if len(coords) == 1:
                                cv2.circle(canvas, coords[0], radius=6, color=color, thickness=-1, lineType=cv2.LINE_AA)
                                cv2.putText(canvas, name, (coords[0][0]+8, max(12, coords[0][1]-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                            else:
                                pts_arr = np.array(coords, dtype=np.int32)
                                cv2.polylines(canvas, [pts_arr], isClosed=False, color=color, thickness=3, lineType=cv2.LINE_AA)
                                for (cx, cy) in coords:
                                    cv2.circle(canvas, (cx, cy), radius=4, color=color, thickness=-1, lineType=cv2.LINE_AA)
                                cv2.putText(canvas, name, (coords[0][0]+6, max(12, coords[0][1]-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                    if self.keypoint_mode and self.coords is not None:
                        overlay = np.zeros_like(canvas, dtype=np.uint8)
                        for key, p in self.coords.items():
                            x = float(p.get('x', 0.0))
                            y = float(p.get('y', 0.0))
                            print("offset_x, scale_w, offset_y, scaled_h:", offset_x, scaled_w, offset_y, scaled_h)
                            px = offset_x + int(round(x * scaled_w))
                            py = offset_y + int(round(y * scaled_h))
                            cv2.circle(overlay, (px, py), radius=4, color=(255, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
                            print("draw transparent point:", key, px, py)
                        alpha = 0.5
                        canvas = cv2.addWeighted(overlay, alpha, canvas, 1, 0, canvas)
                except Exception:
                    pass

                # If we are in add-saved-point pending state, draw a preview line from start to current mouse
                try:
                    if getattr(self, 'add_saved_point_mode', False) and getattr(self, '_add_point_pending', False) and self._add_point_start_norm is not None and self._add_point_current_pos is not None:
                        sx, sy = self._add_point_start_norm
                        # start in canvas coords
                        sx_px = offset_x + int(round(sx * scaled_w))
                        sy_px = offset_y + int(round(sy * scaled_h))
                        # current mouse pos -> clamp inside canvas
                        cxw = self._add_point_current_pos.x(); cyw = self._add_point_current_pos.y()
                        cx = max(offset_x, min(offset_x + scaled_w - 1, cxw))
                        cy = max(offset_y, min(offset_y + scaled_h - 1, cyw))
                        # draw preview line and endpoints
                        cv2.line(canvas, (sx_px, sy_px), (cx, cy), (0, 255, 255), 2, cv2.LINE_AA)
                        cv2.circle(canvas, (sx_px, sy_px), 6, (0, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(canvas, (cx, cy), 6, (0, 255, 255), -1, cv2.LINE_AA)
                except Exception:
                    pass

                # 转换为QImage并显示
                height, width, channel = canvas.shape
                bytes_per_line = channel * width
                qimage = QImage(canvas.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(qimage)
                self.setPixmap(pixmap)

                # 更新 display_* 与 offset 用于坐标映射
                self.display_width = display_w
                self.display_height = display_h
                self.offset_x = offset_x
                self.offset_y = offset_y
                
                self.current_frame = frame_num
                self.frame_changed.emit(frame_num)
                print(
                    f"显示图片帧 {frame_num}，检测到 {len(detections)} 个保存目标，{len(tracking_detections)} 个跟踪目标"
                )
                if self.keypoint_mode and self.frame_keypoints and not transparent_points and not self.is_annotating:
                    if len(self.frame_keypoints[frame_num]) < 6:
                        self.current_annotation_frame = frame_num
                        self.keypoints_lacking.emit(frame_num)
                        # print("frame_num", frame_num)
                        # print("keypoint_mode:", self.keypoint_mode)
                        # # print("frame_keypoints:", self.frame_keypoints)
                        # print("transparent_points:", transparent_points)
                        # print("is_annotating:", self.is_annotating)
                        self.is_annotating = True
            else:
                print(f"无法显示图片帧 {frame_num}")
                self.setText(f"无法加载图片帧 {frame_num}")
        else:
            print("没有图片播放器")

    def act_keypoint_mode(self, enable: bool):
        """切换关键点模式"""
        self.keypoint_mode = enable
        if enable:
            # self.is_annotating = True
            print("已启用关键点标注模式")
        else:
            self.is_annotating = False
            self.coords = {}
            self.current_annotation_frame = -1
            print("已禁用关键点标注模式")

    def extract_ids_and_coordinates(self, keypoints):
        ids = []
        for keypoint_id, _ in keypoints.items():
            ids.append(keypoint_id)
        return ids

    def paint_in_15frames(self, frame_idx: int):
        if len(self.frame_keypoints[frame_idx]) >= 6:
            print(len(self.frame_keypoints[frame_idx]))
            return 16
        ids = self.extract_ids_and_coordinates(self.frame_keypoints[frame_idx])
        # print(ids)
        for offset in range(1, 16):
            if frame_idx - offset >=0:
                keypoints_num = len(self.frame_keypoints[frame_idx - offset])
                if keypoints_num >= 6:
                    idx = self.extract_ids_and_coordinates(self.frame_keypoints[frame_idx - offset])
                    missing_ids = list(set(idx) - set(ids))
                    print(missing_ids)
                    self.coords = {ids: self.frame_keypoints[frame_idx - offset].get(ids) for ids in missing_ids}
                    print(self.coords)
                    self.show_image_frame(frame_idx, transparent_points=self.coords)
                    return -offset
            if frame_idx + offset < self.total_frames:
                keypoints_num = len(self.frame_keypoints[frame_idx + offset])
                if keypoints_num >= 6:
                    idx = self.extract_ids_and_coordinates(self.frame_keypoints[frame_idx + offset])
                    missing_ids = list(set(idx) - set(ids))
                    print(missing_ids)
                    self.coords = {ids: self.frame_keypoints[frame_idx + offset].get(ids) for ids in missing_ids}
                    print(self.coords)
                    self.show_image_frame(frame_idx, transparent_points=self.coords)
                    return offset
        return 0

    def finish_keypoints_annotation(self):
        self.keypoints_map[self.current_frame] = self.coords
        # print(self.keypoints_map[self.current_frame])
        self.frame_keypoints[self.current_frame].update(self.coords)
        # print(self.frame_keypoints[self.current_frame])
        # print(self.frame_lines[self.current_frame])
        self.frame_lines[self.current_frame] = self.kp_to_line(self.frame_keypoints[self.current_frame])
        # print(self.frame_lines[self.current_frame])
        self.update_json(self.current_frame)
        self.is_annotating = False
        self.coords = {}

    def redo_keypoints_annotation(self):
        self.coords = {}
        self.show_image_frame(self.current_frame)

    def undo_keypoints_annotation(self):
        return self.paint_in_15frames(self.current_frame)

    def draw_detections_on_frame(
        self,
        frame: np.ndarray,
        detections: List[DetectionData],
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        color: Tuple[int, int, int] = (255, 0, 0),
        label_prefix: str = "ID",
        thickness: int = 2,
    ) -> np.ndarray:
        """在帧上绘制检测框"""
        frame_with_boxes = frame.copy()

        for detection in detections:
            # 支持 detection 既可以是对象也可以是字典
            if isinstance(detection, dict):
                bbox = detection.get('bbox', detection.get('bbox_ltwh', [0, 0, 0, 0]))
                conf = detection.get('confidence', detection.get('bbox_conf', 0.0))
                cat = detection.get('category_id', detection.get('class', 0))
                tid = detection.get('track_id', detection.get('id', detection.get('trackId', detection.get('track', None))))
            else:
                try:
                    bbox = detection.bbox
                except Exception:
                    bbox = getattr(detection, 'bbox_ltwh', [0, 0, 0, 0])
                conf = getattr(detection, 'confidence', getattr(detection, 'bbox_conf', 0.0))
                cat = getattr(detection, 'category_id', getattr(detection, 'class', 0))
                tid = getattr(detection, 'track_id', None)

            if not bbox or len(bbox) < 4:
                continue

            try:
                left, top, width, height = map(float, bbox[:4])
            except Exception:
                continue

            # 缩放坐标
            x1 = int(left * scale_x)
            y1 = int(top * scale_y)
            x2 = int((left + width) * scale_x)
            y2 = int((top + height) * scale_y)

            # 确保坐标在图片范围内
            h, w = frame_with_boxes.shape[:2]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), color, thickness)

            label_id = tid if tid is not None else cat
            try:
                label_id = int(label_id)
            except Exception:
                pass

            try:
                label_conf = float(conf) if conf is not None else 0.0
            except Exception:
                label_conf = 0.0

            label_text = f"{label_prefix}:{label_id} {label_conf:.2f}"
            cv2.putText(
                frame_with_boxes,
                label_text,
                (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                max(1, thickness - 1),
            )

        return frame_with_boxes

    def kp_to_line(self, keypoints):
        line_keypoints_match = {"Big rect. left bottom": [24, 68, 25],
                                "Big rect. left main": [5, 64, 31, 46, 34, 66, 25],
                                "Big rect. left top": [4, 62, 5],
                                "Big rect. right bottom": [26, 69, 27],
                                "Big rect. right main": [6, 65, 33, 56, 36, 67, 26],
                                "Big rect. right top": [6, 63, 7],
                                "Circle central": [32, 48, 38, 50, 42, 53, 35, 54, 43, 52, 39, 49],
                                "Circle left": [31, 37, 47, 41, 34],
                                "Circle right": [33, 40, 55, 44, 36],
                                "Goal left crossbar": [16, 12],
                                "Goal left post left": [16, 17],
                                "Goal left post right": [12, 13],
                                "Goal right crossbar": [15, 19],
                                "Goal right post left": [15, 14],
                                "Goal right post right": [19, 18],
                                "Middle line": [2, 32, 51, 35, 29],
                                "Side line bottom": [28, 70, 71, 29, 72, 73, 30],
                                "Side line left": [1, 4, 8, 13, 17, 20, 24, 28],
                                "Side line right": [3, 7, 11, 14, 18, 23, 27, 30],
                                "Side line top": [1, 58, 59, 2, 60, 61, 3],
                                "Small rect. left bottom": [20, 21],
                                "Small rect. left main": [9, 21],
                                "Small rect. left top": [8, 9],
                                "Small rect. right bottom": [22, 23],
                                "Small rect. right main": [10, 22],
                                "Small rect. right top": [10, 11]}

        lines = {}
        for line_name, kp_indices in line_keypoints_match.items():
            line = []
            for idx in kp_indices:
                if str(idx) in keypoints.keys():
                    line.append({'x': keypoints[str(idx)]['x'], 'y': keypoints[str(idx)]['y']})
            if line:
                lines[line_name] = line
        return lines

    def update_json(self, frame_num, data_path="E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_image_data.json", target_path="E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_image_data1.json"):
        """更新 JSON 数据"""
        try:
            with open(data_path, 'r') as f:
                raw = json.load(f)
            # print(raw)
            for item in raw:
                if item['frame'] == frame_num:
                    former = item['lines'].copy()
                    item['lines'] = self.frame_lines.get(frame_num, former)
                    former = item['keypoints'].copy()
                    item['keypoints'] = self.frame_keypoints.get(frame_num, former)
                    break

            with open(target_path, 'w') as f:
                json.dump(raw, f, indent=2)
            print(f"已更新 JSON 数据，帧 {frame_num}")
        except Exception as e:
            print(f"加载 JSON 数据时出错: {e}")
            
    
            
