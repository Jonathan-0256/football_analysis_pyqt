#!/usr/bin/env python3
"""
标注工具组件
提供各种标注功能和工具栏
"""

from typing import Dict, List, Optional, Tuple, Callable
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QButtonGroup, QLabel, QComboBox, QSpinBox,
    QDoubleSpinBox, QGroupBox, QFormLayout, QCheckBox,
    QColorDialog, QSlider, QToolButton, QMenu
)
from PyQt6.QtCore import Qt, pyqtSignal, QSize
from PyQt6.QtGui import QIcon, QPixmap, QColor, QPainter, QPen, QBrush
from polars import datetime
from pyparsing import Any


class AnnotationToolbar(QWidget):
    """标注工具栏"""
    
    tool_changed = pyqtSignal(str)  # 工具切换信号
    annotation_settings_changed = pyqtSignal(dict)  # 设置变化信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 当前工具
        self.current_tool: str = "select"
        
        # 工具设置
        self.settings = {
            'line_width': 2,
            'color': QColor('#89b4fa'),
            'fill_color': QColor('#89b4fa'),
            'opacity': 0.8,
            'show_labels': True,
            'label_size': 12,
            'snap_to_grid': False,
            'grid_size': 10
        }
        
        # 初始化UI
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        
        # 工具选择组
        tool_group = self.create_tool_group()
        layout.addWidget(tool_group)
        
        # 样式设置组
        style_group = self.create_style_group()
        layout.addWidget(style_group)
        
        # 显示设置组
        display_group = self.create_display_group()
        layout.addWidget(display_group)
        
        # 高级设置组
        advanced_group = self.create_advanced_group()
        layout.addWidget(advanced_group)
        
        layout.addStretch()
        self.setLayout(layout)
        
    def create_tool_group(self) -> QGroupBox:
        """创建工具选择组"""
        group = QGroupBox("工具")
        layout = QVBoxLayout()
        
        # 工具按钮组
        self.tool_group = QButtonGroup()
        self.tool_group.setExclusive(True)
        self.tool_group.buttonClicked.connect(self.on_tool_selected)
        
        # 选择工具
        self.select_btn = QPushButton("选择")
        self.select_btn.setCheckable(True)
        self.select_btn.setChecked(True)
        self.tool_group.addButton(self.select_btn)
        layout.addWidget(self.select_btn)
        
        # 矩形工具
        self.rect_btn = QPushButton("矩形")
        self.rect_btn.setCheckable(True)
        self.tool_group.addButton(self.rect_btn)
        layout.addWidget(self.rect_btn)
        
        # 圆形工具
        self.circle_btn = QPushButton("圆形")
        self.circle_btn.setCheckable(True)
        self.tool_group.addButton(self.circle_btn)
        layout.addWidget(self.circle_btn)
        
        # 多边形工具
        self.polygon_btn = QPushButton("多边形")
        self.polygon_btn.setCheckable(True)
        self.tool_group.addButton(self.polygon_btn)
        layout.addWidget(self.polygon_btn)
        
        # 线条工具
        self.line_btn = QPushButton("线条")
        self.line_btn.setCheckable(True)
        self.tool_group.addButton(self.line_btn)
        layout.addWidget(self.line_btn)
        
        # 点工具
        self.point_btn = QPushButton("点")
        self.point_btn.setCheckable(True)
        self.tool_group.addButton(self.point_btn)
        layout.addWidget(self.point_btn)
        
        # 删除工具
        self.delete_btn = QPushButton("删除")
        self.delete_btn.setCheckable(True)
        self.tool_group.addButton(self.delete_btn)
        layout.addWidget(self.delete_btn)
        
        group.setLayout(layout)
        return group
        
    def create_style_group(self) -> QGroupBox:
        """创建样式设置组"""
        group = QGroupBox("样式")
        layout = QFormLayout()
        
        # 线宽
        self.line_width_spin = QSpinBox()
        self.line_width_spin.setRange(1, 10)
        self.line_width_spin.setValue(self.settings['line_width'])
        self.line_width_spin.valueChanged.connect(self.update_settings)
        layout.addRow("线宽:", self.line_width_spin)
        
        # 颜色
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(30, 30)
        self.color_btn.setStyleSheet(f"background-color: {self.settings['color'].name()}")
        self.color_btn.clicked.connect(self.choose_color)
        layout.addRow("颜色:", self.color_btn)
        
        # 填充颜色
        self.fill_color_btn = QPushButton()
        self.fill_color_btn.setFixedSize(30, 30)
        self.fill_color_btn.setStyleSheet(f"background-color: {self.settings['fill_color'].name()}")
        self.fill_color_btn.clicked.connect(self.choose_fill_color)
        layout.addRow("填充色:", self.fill_color_btn)
        
        # 透明度
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(self.settings['opacity'] * 100))
        self.opacity_slider.valueChanged.connect(self.update_opacity)
        layout.addRow("透明度:", self.opacity_slider)
        
        group.setLayout(layout)
        return group
        
    def create_display_group(self) -> QGroupBox:
        """创建显示设置组"""
        group = QGroupBox("显示")
        layout = QFormLayout()
        
        # 显示标签
        self.show_labels_check = QCheckBox()
        self.show_labels_check.setChecked(self.settings['show_labels'])
        self.show_labels_check.stateChanged.connect(self.update_settings)
        layout.addRow("显示标签:", self.show_labels_check)
        
        # 标签大小
        self.label_size_spin = QSpinBox()
        self.label_size_spin.setRange(8, 24)
        self.label_size_spin.setValue(self.settings['label_size'])
        self.label_size_spin.valueChanged.connect(self.update_settings)
        layout.addRow("标签大小:", self.label_size_spin)
        
        # 显示网格
        self.show_grid_check = QCheckBox()
        self.show_grid_check.setChecked(False)
        self.show_grid_check.stateChanged.connect(self.update_settings)
        layout.addRow("显示网格:", self.show_grid_check)
        
        group.setLayout(layout)
        return group
        
    def create_advanced_group(self) -> QGroupBox:
        """创建高级设置组"""
        group = QGroupBox("高级")
        layout = QFormLayout()
        
        # 吸附到网格
        self.snap_to_grid_check = QCheckBox()
        self.snap_to_grid_check.setChecked(self.settings['snap_to_grid'])
        self.snap_to_grid_check.stateChanged.connect(self.update_settings)
        layout.addRow("吸附网格:", self.snap_to_grid_check)
        
        # 网格大小
        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(5, 50)
        self.grid_size_spin.setValue(self.settings['grid_size'])
        self.grid_size_spin.valueChanged.connect(self.update_settings)
        layout.addRow("网格大小:", self.grid_size_spin)
        
        group.setLayout(layout)
        return group
        
    def on_tool_selected(self, button):
        """工具选择事件"""
        tool_map = {
            self.select_btn: "select",
            self.rect_btn: "rect",
            self.circle_btn: "circle",
            self.polygon_btn: "polygon",
            self.line_btn: "line",
            self.point_btn: "point",
            self.delete_btn: "delete"
        }
        
        self.current_tool = tool_map.get(button, "select")
        self.tool_changed.emit(self.current_tool)
        
    def choose_color(self):
        """选择颜色"""
        color = QColorDialog.getColor(self.settings['color'])
        if color.isValid():
            self.settings['color'] = color
            self.color_btn.setStyleSheet(f"background-color: {color.name()}")
            self.update_settings()
            
    def choose_fill_color(self):
        """选择填充颜色"""
        color = QColorDialog.getColor(self.settings['fill_color'])
        if color.isValid():
            self.settings['fill_color'] = color
            self.fill_color_btn.setStyleSheet(f"background-color: {color.name()}")
            self.update_settings()
            
    def update_opacity(self, value: int):
        """更新透明度"""
        self.settings['opacity'] = value / 100.0
        self.update_settings()
        
    def update_settings(self):
        """更新设置"""
        # 从UI控件获取值
        self.settings['line_width'] = self.line_width_spin.value()
        self.settings['show_labels'] = self.show_labels_check.isChecked()
        self.settings['label_size'] = self.label_size_spin.value()
        self.settings['snap_to_grid'] = self.snap_to_grid_check.isChecked()
        self.settings['grid_size'] = self.grid_size_spin.value()
        
        # 发送设置变化信号
        self.annotation_settings_changed.emit(self.settings.copy())
        
    def get_current_tool(self) -> str:
        """获取当前工具"""
        return self.current_tool
        
    def get_settings(self) -> Dict:
        """获取当前设置"""
        return self.settings.copy()
        
    def set_settings(self, settings: Dict):
        """设置工具配置"""
        self.settings.update(settings)
        self.update_ui_from_settings()
        
    def update_ui_from_settings(self):
        """从设置更新UI"""
        self.line_width_spin.setValue(self.settings['line_width'])
        self.color_btn.setStyleSheet(f"background-color: {self.settings['color'].name()}")
        self.fill_color_btn.setStyleSheet(f"background-color: {self.settings['fill_color'].name()}")
        self.opacity_slider.setValue(int(self.settings['opacity'] * 100))
        self.show_labels_check.setChecked(self.settings['show_labels'])
        self.label_size_spin.setValue(self.settings['label_size'])
        self.snap_to_grid_check.setChecked(self.settings['snap_to_grid'])
        self.grid_size_spin.setValue(self.settings['grid_size'])


class AnnotationManager:
    """标注管理器"""
    
    def __init__(self):
        self.annotations: Dict[str, Dict] = {}  # annotation_id -> annotation_data
        self.selected_annotations: List[str] = []
        self.history: List[Dict] = []
        self.history_index: int = -1
        
    def add_annotation(self, annotation: Dict) -> str:
        """添加标注"""
        import uuid
        annotation_id = str(uuid.uuid4())
        annotation['id'] = annotation_id
        annotation['timestamp'] = datetime.now().isoformat()
        
        self.annotations[annotation_id] = annotation
        self._add_to_history({
            'action': 'add',
            'annotation_id': annotation_id,
            'annotation': annotation.copy()
        })
        
        return annotation_id
        
    def update_annotation(self, annotation_id: str, updates: Dict):
        """更新标注"""
        if annotation_id in self.annotations:
            old_annotation = self.annotations[annotation_id].copy()
            self.annotations[annotation_id].update(updates)
            
            self._add_to_history({
                'action': 'update',
                'annotation_id': annotation_id,
                'old_annotation': old_annotation,
                'new_annotation': self.annotations[annotation_id].copy()
            })
            
    def delete_annotation(self, annotation_id: str):
        """删除标注"""
        if annotation_id in self.annotations:
            deleted_annotation = self.annotations[annotation_id].copy()
            del self.annotations[annotation_id]
            
            self._add_to_history({
                'action': 'delete',
                'annotation_id': annotation_id,
                'annotation': deleted_annotation
            })
            
            # 从选中的标注中移除
            if annotation_id in self.selected_annotations:
                self.selected_annotations.remove(annotation_id)
                
    def get_annotation(self, annotation_id: str) -> Optional[Dict]:
        """获取标注"""
        return self.annotations.get(annotation_id)
        
    def get_annotations_by_frame(self, frame_id: int) -> List[Dict]:
        """获取指定帧的所有标注"""
        return [ann for ann in self.annotations.values() if ann.get('frame_id') == frame_id]
        
    def select_annotation(self, annotation_id: str):
        """选择标注"""
        if annotation_id not in self.selected_annotations:
            self.selected_annotations.append(annotation_id)
            
    def deselect_annotation(self, annotation_id: str):
        """取消选择标注"""
        if annotation_id in self.selected_annotations:
            self.selected_annotations.remove(annotation_id)
            
    def clear_selection(self):
        """清除所有选择"""
        self.selected_annotations.clear()
        
    def _add_to_history(self, action: Dict):
        """添加到历史记录"""
        # 删除当前索引之后的历史记录
        self.history = self.history[:self.history_index + 1]
        
        # 添加新操作
        self.history.append(action)
        self.history_index += 1
        
        # 限制历史记录大小
        if len(self.history) > 100:
            self.history = self.history[-100:]
            self.history_index = len(self.history) - 1
            
    def undo(self) -> bool:
        """撤销操作"""
        if self.history_index < 0:
            return False
            
        action = self.history[self.history_index]
        
        if action['action'] == 'add':
            # 撤销添加：删除标注
            if action['annotation_id'] in self.annotations:
                del self.annotations[action['annotation_id']]
        elif action['action'] == 'update':
            # 撤销更新：恢复旧标注
            self.annotations[action['annotation_id']] = action['old_annotation']
        elif action['action'] == 'delete':
            # 撤销删除：恢复标注
            self.annotations[action['annotation_id']] = action['annotation']
            
        self.history_index -= 1
        return True
        
    def redo(self) -> bool:
        """重做操作"""
        if self.history_index >= len(self.history) - 1:
            return False
            
        self.history_index += 1
        action = self.history[self.history_index]
        
        if action['action'] == 'add':
            # 重做添加：添加标注
            self.annotations[action['annotation_id']] = action['annotation']
        elif action['action'] == 'update':
            # 重做更新：应用新标注
            self.annotations[action['annotation_id']] = action['new_annotation']
        elif action['action'] == 'delete':
            # 重做删除：删除标注
            if action['annotation_id'] in self.annotations:
                del self.annotations[action['annotation_id']]
                
        return True
        
    def clear_frame_annotations(self, frame_id: int):
        """清除指定帧的所有标注"""
        annotations_to_delete = [
            ann_id for ann_id, ann in self.annotations.items()
            if ann.get('frame_id') == frame_id
        ]
        
        for annotation_id in annotations_to_delete:
            self.delete_annotation(annotation_id)
            
    def export_annotations(self, format: str = 'json') -> Dict[str, Any]:
        """导出标注"""
        if format.lower() == 'json':
            return {
                'annotations': list(self.annotations.values()),
                'total_count': len(self.annotations),
                'export_time': datetime.now().isoformat()
            }
        elif format.lower() == 'csv':
            # 转换为CSV格式
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # 写入表头
            writer.writerow(['id', 'frame_id', 'type', 'track_id', 'x', 'y', 'confidence'])
            
            # 写入数据
            for annotation in self.annotations.values():
                writer.writerow([
                    annotation.get('id', ''),
                    annotation.get('frame_id', ''),
                    annotation.get('type', ''),
                    annotation.get('track_id', ''),
                    annotation.get('world_coords', [0, 0])[0],
                    annotation.get('world_coords', [0, 0])[1],
                    annotation.get('confidence', 1.0)
                ])
                
            return {'csv_data': output.getvalue()}
            
        return {}
        
    def import_annotations(self, data: Dict[str, Any]):
        """导入标注"""
        annotations = data.get('annotations', [])
        
        for annotation in annotations:
            self.add_annotation(annotation)


class AnnotationUtils:
    """标注工具类"""
    
    @staticmethod
    def create_bbox_annotation(frame_id: int, bbox: List[float], 
                             track_id: int = None, confidence: float = 1.0) -> Dict:
        """创建边界框标注"""
        return {
            'frame_id': frame_id,
            'type': 'bbox',
            'bbox': bbox,  # [x, y, width, height]
            'track_id': track_id,
            'confidence': confidence,
            'color': '#89b4fa',
            'line_width': 2
        }
        
    @staticmethod
    def create_point_annotation(frame_id: int, point: List[float], 
                              track_id: int = None, confidence: float = 1.0) -> Dict:
        """创建点标注"""
        return {
            'frame_id': frame_id,
            'type': 'point',
            'point': point,  # [x, y]
            'track_id': track_id,
            'confidence': confidence,
            'color': '#f38ba8',
            'radius': 5
        }
        
    @staticmethod
    def create_line_annotation(frame_id: int, points: List[List[float]], 
                             track_id: int = None, confidence: float = 1.0) -> Dict:
        """创建线条标注"""
        return {
            'frame_id': frame_id,
            'type': 'line',
            'points': points,  # [[x1, y1], [x2, y2], ...]
            'track_id': track_id,
            'confidence': confidence,
            'color': '#a6e3a1',
            'line_width': 2
        }
        
    @staticmethod
    def is_point_in_bbox(point: List[float], bbox: List[float]) -> bool:
        """检查点是否在边界框内"""
        px, py = point
        bx, by, bw, bh = bbox
        return bx <= px <= bx + bw and by <= py <= by + bh
        
    @staticmethod
    def calculate_bbox_center(bbox: List[float]) -> List[float]:
        """计算边界框中心"""
        x, y, w, h = bbox
        return [x + w/2, y + h/2]
        
    @staticmethod
    def calculate_distance(point1: List[float], point2: List[float]) -> float:
        """计算两点间距离"""
        return ((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)**0.5
        
    @staticmethod
    def snap_to_grid(point: List[float], grid_size: int) -> List[float]:
        """将点吸附到网格"""
        x, y = point
        snapped_x = round(x / grid_size) * grid_size
        snapped_y = round(y / grid_size) * grid_size
        return [snapped_x, snapped_y]