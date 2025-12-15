#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
坐标图显示组件
显示球员在场地上的位置坐标
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
import matplotlib.patches as mpatches
from typing import Dict, List, Optional, Tuple
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QSpinBox, QCheckBox, QComboBox, QGroupBox,
    QFormLayout, QSlider, QToolBar
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QColor

from data_models import DetectionResult, PlayerInfo


class CoordinateViewWidget(QWidget):
    """坐标图显示组件"""
    
    coordinate_clicked = pyqtSignal(float, float)  # world_x, world_y
    player_selected = pyqtSignal(int)  # track_id
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 数据存储
        self.detections: Dict[int, List[DetectionResult]] = {}  # frame_id -> detections
        self.player_trajectories: Dict[int, List[Tuple[float, float, int]]] = {}  # track_id -> [(x, y, frame)]
        self.selected_track_id: Optional[int] = None
        self.highlighted_track_id: Optional[int] = None
        
        # 场地参数 (标准足球场尺寸: 105m x 68m)
        self.field_length: float = 105.0  # 米
        self.field_width: float = 68.0    # 米
        
        # 显示设置
        self.show_field_lines: bool = True
        self.show_player_ids: bool = True
        self.show_trajectories: bool = True
        self.show_velocity: bool = False
        self.show_heatmap: bool = False
        self.trajectory_length: int = 50  # 显示的轨迹长度
        
        # 颜色设置
        self.team_colors: Dict[int, str] = {
            1: '#89b4fa',  # 队伍1 - 蓝色
            2: '#f38ba8',  # 队伍2 - 红色
            0: '#a6e3a1'   # 未分类 - 绿色
        }
        
        # 初始化UI
        self.init_ui()
        self.setup_plot()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        
        # 工具栏
        toolbar = self.create_toolbar()
        layout.addWidget(toolbar)
        
        # Matplotlib画布
        self.figure = Figure(figsize=(10, 6), facecolor='#1e1e2e')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self.on_canvas_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        
        layout.addWidget(self.canvas)
        
        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)
        
        self.setLayout(layout)
        
    def create_toolbar(self) -> QToolBar:
        """创建工具栏"""
        toolbar = QToolBar()
        
        # 显示选项
        self.field_lines_check = QCheckBox("场地线")
        self.field_lines_check.setStyleSheet("color: white;")
        self.field_lines_check.setChecked(self.show_field_lines)
        self.field_lines_check.stateChanged.connect(self.toggle_field_lines)
        toolbar.addWidget(self.field_lines_check)
        
        self.player_ids_check = QCheckBox("球员ID")
        self.player_ids_check.setStyleSheet("color: white;")
        self.player_ids_check.setChecked(self.show_player_ids)
        self.player_ids_check.stateChanged.connect(self.toggle_player_ids)
        toolbar.addWidget(self.player_ids_check)
        
        self.trajectories_check = QCheckBox("轨迹")
        self.trajectories_check.setStyleSheet("color: white;")
        self.trajectories_check.setChecked(self.show_trajectories)
        self.trajectories_check.stateChanged.connect(self.toggle_trajectories)
        toolbar.addWidget(self.trajectories_check)
        
        self.velocity_check = QCheckBox("速度向量")
        self.velocity_check.setStyleSheet("color: white;")
        self.velocity_check.setChecked(self.show_velocity)
        self.velocity_check.stateChanged.connect(self.toggle_velocity)
        toolbar.addWidget(self.velocity_check)
        
        self.heatmap_check = QCheckBox("热力图")
        self.heatmap_check.setStyleSheet("color: white;")
        self.heatmap_check.setChecked(self.show_heatmap)
        self.heatmap_check.stateChanged.connect(self.toggle_heatmap)
        toolbar.addWidget(self.heatmap_check)
        
        toolbar.addSeparator()
        
        # 轨迹长度控制
        toolbar.addWidget(QLabel("轨迹长度:"))
        self.trajectory_slider = QSlider(Qt.Orientation.Horizontal)
        self.trajectory_slider.setRange(10, 200)
        self.trajectory_slider.setValue(self.trajectory_length)
        self.trajectory_slider.setFixedWidth(100)
        self.trajectory_slider.valueChanged.connect(self.on_trajectory_length_changed)
        toolbar.addWidget(self.trajectory_slider)
        
        self.trajectory_label = QLabel(str(self.trajectory_length))
        self.trajectory_label.setFixedWidth(30)
        toolbar.addWidget(self.trajectory_label)
        
        toolbar.addSeparator()
        
        # 刷新按钮
        refresh_btn = QPushButton("刷新")
        refresh_btn.clicked.connect(self.refresh_plot)
        toolbar.addWidget(refresh_btn)
        
        return toolbar
        
    def create_control_panel(self) -> QGroupBox:
        """创建控制面板"""
        panel = QGroupBox("显示控制")
        layout = QHBoxLayout()
        
        # 帧控制
        frame_group = QGroupBox("帧控制")
        frame_layout = QFormLayout()
        
        self.current_frame_spin = QSpinBox()
        self.current_frame_spin.setRange(0, 99999)
        self.current_frame_spin.valueChanged.connect(self.on_frame_changed)
        frame_layout.addRow("当前帧:", self.current_frame_spin)
        
        self.total_frames_label = QLabel("0")
        frame_layout.addRow("总帧数:", self.total_frames_label)
        
        frame_group.setLayout(frame_layout)
        layout.addWidget(frame_group)
        
        # 统计信息
        stats_group = QGroupBox("统计信息")
        stats_layout = QFormLayout()
        
        self.total_players_label = QLabel("0")
        stats_layout.addRow("在场球员:", self.total_players_label)
        
        self.avg_speed_label = QLabel("0.00 m/s")
        stats_layout.addRow("平均速度:", self.avg_speed_label)
        
        self.field_coverage_label = QLabel("0.00%")
        stats_layout.addRow("场地覆盖:", self.field_coverage_label)
        
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)
        
        panel.setLayout(layout)
        return panel
        
    def setup_plot(self):
        """设置绘图"""
        self.figure.clear()
        
        # 创建子图
        self.ax = self.figure.add_subplot(111)
        
        # 设置坐标轴
        self.ax.set_xlim(0, self.field_length)
        self.ax.set_ylim(0, self.field_width)
        self.ax.set_aspect('equal')
        
        # 设置标题和标签
        self.ax.set_title('足球场坐标图', color='#cdd6f4', fontsize=14, pad=20)
        self.ax.set_xlabel('长度 (米)', color='#cdd6f4', fontsize=12)
        self.ax.set_ylabel('宽度 (米)', color='#cdd6f4', fontsize=12)
        
        # 设置背景色
        self.ax.set_facecolor('#181825')
        self.figure.patch.set_facecolor('#1e1e2e')
        
        # 设置网格
        self.ax.grid(True, alpha=0.3, color='#6c7086')
        self.ax.tick_params(colors='#cdd6f4')
        
        # 绘制场地
        self.draw_field()
        
        # 初始化图例
        self.setup_legend()
        
        self.canvas.draw()
        
    def draw_field(self):
        """绘制足球场"""
        if not self.show_field_lines:
            return
            
        # 场地外框
        field_rect = Rectangle((0, 0), self.field_length, self.field_width,
                             linewidth=2, edgecolor='#cdd6f4', facecolor='none')
        self.ax.add_patch(field_rect)
        
        # 中线
        self.ax.plot([self.field_length/2, self.field_length/2], 
                    [0, self.field_width], color='#cdd6f4', linewidth=2)
        
        # 中圈
        center_circle = plt.Circle((self.field_length/2, self.field_width/2), 
                                 9.15, color='#cdd6f4', fill=False, linewidth=2)
        self.ax.add_patch(center_circle)
        
        # 球门区
        # 左球门
        self.ax.plot([0, 0], [self.field_width/2-7.32/2, self.field_width/2+7.32/2], 
                    color='#cdd6f4', linewidth=4)
        # 右球门
        self.ax.plot([self.field_length, self.field_length], 
                    [self.field_width/2-7.32/2, self.field_width/2+7.32/2], 
                    color='#cdd6f4', linewidth=4)
        
        # 禁区
        # 左禁区
        left_penalty = Rectangle((0, self.field_width/2-20.15), 16.5, 40.3,
                               linewidth=2, edgecolor='#cdd6f4', facecolor='none')
        self.ax.add_patch(left_penalty)
        
        # 右禁区
        right_penalty = Rectangle((self.field_length-16.5, self.field_width/2-20.15), 
                                16.5, 40.3, linewidth=2, edgecolor='#cdd6f4', facecolor='none')
        self.ax.add_patch(right_penalty)
        
        # 点球点
        self.ax.plot([11, 11], [self.field_width/2-0.5, self.field_width/2+0.5], 
                    color='#cdd6f4', linewidth=4)
        self.ax.plot([self.field_length-11, self.field_length-11], 
                    [self.field_width/2-0.5, self.field_width/2+0.5], 
                    color='#cdd6f4', linewidth=4)
        
        # 角球区
        corners = [(0, 0), (0, self.field_width), 
                  (self.field_length, 0), (self.field_length, self.field_width)]
        for corner in corners:
            arc = mpatches.Arc(corner, 2, 2, angle=0, theta1=0, theta2=90, 
                             color='#cdd6f4', linewidth=2)
            self.ax.add_patch(arc)
            
    def setup_legend(self):
        """设置图例"""
        legend_elements = []
        
        # 队伍图例
        for team_id, color in self.team_colors.items():
            if team_id == 1:
                label = 'Team A'
            elif team_id == 2:
                label = 'Team B'
            else:
                label = 'Unknown'
                
            element = plt.Line2D([0], [0], marker='o', color='w', 
                               markerfacecolor=color, markersize=4, label=label)
            legend_elements.append(element)
        
        # 人工标注图例
        manual_element = plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor='#f38ba8', markersize=10, 
                                  label='manual annotation')
        legend_elements.append(manual_element)
        
        self.ax.legend(handles=legend_elements, loc='upper right', 
                      facecolor='#181825', edgecolor='#313244', 
                      labelcolor='#cdd6f4')
        
    def update_detections(self, detections: List[DetectionResult], current_frame: int):
        """更新检测结果"""
        self.detections[current_frame] = detections
        
        # 更新轨迹数据
        for detection in detections:
            track_id = detection.track_id
            world_x, world_y = detection.world_coords
            
            if track_id not in self.player_trajectories:
                self.player_trajectories[track_id] = []
                
            self.player_trajectories[track_id].append((world_x, world_y, current_frame))
            
            # 限制轨迹长度
            if len(self.player_trajectories[track_id]) > self.trajectory_length:
                self.player_trajectories[track_id] = self.player_trajectories[track_id][-self.trajectory_length:]
                
        # 更新显示
        self.refresh_plot()
        
        # 更新统计信息
        self.update_statistics(detections)
        
    def refresh_plot(self):
        """刷新绘图"""
        self.ax.clear()
        
        # 重新设置坐标轴
        self.ax.set_xlim(0, self.field_length)
        self.ax.set_ylim(0, self.field_width)
        self.ax.set_aspect('equal')
        
        # 设置标题和标签
        self.ax.set_title('Field Coordinate View', color='#cdd6f4', fontsize=14, pad=20)
        self.ax.set_xlabel('Length(m)', color='#cdd6f4', fontsize=12)
        self.ax.set_ylabel('Width(m)', color='#cdd6f4', fontsize=12)
        
        # 设置背景色
        self.ax.set_facecolor('#181825')
        
        # 设置网格
        self.ax.grid(True, alpha=0.3, color='#6c7086')
        self.ax.tick_params(colors='#cdd6f4')
        
        # 绘制场地
        self.draw_field()
        
        # 绘制热力图
        if self.show_heatmap:
            self.draw_heatmap()
        
        # 绘制轨迹
        if self.show_trajectories:
            self.draw_trajectories()
        
        # 绘制球员位置
        self.draw_players()
        
        # 绘制速度向量
        if self.show_velocity:
            self.draw_velocity_vectors()
        
        # 设置图例
        self.setup_legend()
        
        self.canvas.draw()
        
    def draw_players(self):
        """绘制球员位置"""
        current_frame = self.current_frame_spin.value()
        
        if current_frame not in self.detections:
            return
            
        for detection in self.detections[current_frame]:
            if not detection.is_visible:
                continue
                
            x, y = detection.world_coords
            track_id = detection.track_id
            team_id = detection.team_id or 0
            confidence = detection.confidence
            
            # 获取颜色
            color = self.team_colors.get(team_id, self.team_colors[0])
            
            # 高亮选中的球员
            if track_id == self.selected_track_id or track_id == self.highlighted_track_id:
                # 绘制外圈
                circle_outer = Circle((x, y), 3, color=color, alpha=0.3)
                self.ax.add_patch(circle_outer)
                
            # 绘制球员圆点
            circle = Circle((x, y), 1.5, color=color, alpha=0.8)
            self.ax.add_patch(circle)
            
            # 绘制ID标签
            if self.show_player_ids:
                label = f"{track_id}"
                self.ax.text(x + 2, y + 2, label, fontsize=8, color='#cdd6f4', 
                           fontweight='bold', ha='left', va='bottom')
                
    def draw_trajectories(self):
        """绘制轨迹"""
        for track_id, trajectory in self.player_trajectories.items():
            if len(trajectory) < 2:
                continue
                
            # 获取队伍颜色
            team_id = self.get_track_team_id(track_id)
            color = self.team_colors.get(team_id, self.team_colors[0])
            
            # 提取坐标
            x_coords = [point[0] for point in trajectory]
            y_coords = [point[1] for point in trajectory]
            
            # 绘制轨迹线
            self.ax.plot(x_coords, y_coords, color=color, alpha=0.6, linewidth=2)
            
            # 绘制轨迹点
            for i, (x, y, frame) in enumerate(trajectory):
                alpha = 0.3 + 0.7 * (i / len(trajectory))  # 渐变的透明度
                self.ax.plot(x, y, 'o', color=color, alpha=alpha, markersize=3)
                
    def draw_velocity_vectors(self):
        """绘制速度向量"""
        current_frame = self.current_frame_spin.value()
        
        if current_frame not in self.detections:
            return
            
        for detection in self.detections[current_frame]:
            if not hasattr(detection, 'velocity') or not detection.is_visible:
                continue
                
            x, y = detection.world_coords
            vx, vy = detection.velocity
            
            # 绘制速度向量
            self.ax.arrow(x, y, vx * 2, vy * 2, head_width=1, head_length=1, 
                        fc='#f9e2af', ec='#f9e2af', alpha=0.8)
            
    def draw_heatmap(self):
        """绘制热力图"""
        if not self.player_trajectories:
            return
            
        # 收集所有位置数据
        all_positions = []
        for trajectory in self.player_trajectories.values():
            for x, y, frame in trajectory:
                all_positions.append([x, y])
                
        if not all_positions:
            return
            
        positions = np.array(all_positions)
        
        # 创建热力图
        from scipy.stats import gaussian_kde
        
        try:
            # 计算核密度估计
            kde = gaussian_kde(positions.T)
            
            # 创建网格
            x_grid = np.linspace(0, self.field_length, 50)
            y_grid = np.linspace(0, self.field_width, 30)
            X, Y = np.meshgrid(x_grid, y_grid)
            
            # 计算密度
            positions_grid = np.vstack([X.ravel(), Y.ravel()])
            Z = kde(positions_grid).reshape(X.shape)
            
            # 绘制热力图
            self.ax.imshow(Z, extent=[0, self.field_length, 0, self.field_width],
                         origin='lower', alpha=0.3, cmap='hot')
                           
        except Exception as e:
            print(f"绘制热力图时出错: {e}")
            
    def get_track_team_id(self, track_id: int) -> int:
        """获取轨迹的队伍ID"""
        # 从最新的检测中获取队伍信息
        for detections in self.detections.values():
            for detection in detections:
                if detection.track_id == track_id:
                    return detection.team_id or 0
        return 0
        
    def update_statistics(self, detections: List[DetectionResult]):
        """更新统计信息"""
        # 在场球员数
        visible_players = [d for d in detections if d.is_visible]
        self.total_players_label.setText(str(len(visible_players)))
        
        # 计算平均速度
        speeds = []
        for detection in detections:
            if hasattr(detection, 'velocity'):
                vx, vy = detection.velocity
                speed = np.sqrt(vx**2 + vy**2)
                speeds.append(speed)
                
        if speeds:
            avg_speed = np.mean(speeds)
            self.avg_speed_label.setText(f"{avg_speed:.2f} m/s")
            
        # 计算场地覆盖率
        if visible_players:
            positions = [d.world_coords for d in visible_players]
            if positions:
                x_coords = [p[0] for p in positions]
                y_coords = [p[1] for p in positions]
                
                x_range = max(x_coords) - min(x_coords)
                y_range = max(y_coords) - min(y_coords)
                
                coverage = (x_range * y_range) / (self.field_length * self.field_width) * 100
                self.field_coverage_label.setText(f"{coverage:.1f}%")
                
    def on_canvas_click(self, event):
        """画布点击事件"""
        if event.inaxes != self.ax:
            return
            
        # 检查是否点击了球员
        clicked_track_id = self.find_player_at_position(event.xdata, event.ydata)
        
        if clicked_track_id is not None:
            self.selected_track_id = clicked_track_id
            self.player_selected.emit(clicked_track_id)
        else:
            # 发送坐标点击信号
            self.coordinate_clicked.emit(event.xdata, event.ydata)
            
        self.refresh_plot()
        
    def on_mouse_move(self, event):
        """鼠标移动事件"""
        if event.inaxes != self.ax:
            return
            
        # 高亮悬停的球员
        hovered_track_id = self.find_player_at_position(event.xdata, event.ydata)
        
        if hovered_track_id != self.highlighted_track_id:
            self.highlighted_track_id = hovered_track_id
            self.refresh_plot()
            
    def find_player_at_position(self, x: float, y: float) -> Optional[int]:
        """查找指定位置的球员"""
        current_frame = self.current_frame_spin.value()
        
        if current_frame not in self.detections:
            return None
            
        for detection in self.detections[current_frame]:
            if not detection.is_visible:
                continue
                
            px, py = detection.world_coords
            distance = np.sqrt((x - px)**2 + (y - py)**2)
            
            if distance <= 3:  # 3米范围内
                return detection.track_id
                
        return None
        
    def highlight_track(self, track_id: int):
        """高亮显示轨迹"""
        self.selected_track_id = track_id
        self.refresh_plot()
        
    def add_manual_annotation(self, world_x: float, world_y: float, frame: int):
        """添加人工标注"""
        # 创建人工标注点
        manual_detection = DetectionResult(
            track_id=-1,  # 特殊ID表示人工标注
            frame_id=frame,
            bbox=[world_x-1, world_y-1, 2, 2],
            world_coords=[world_x, world_y],
            confidence=1.0,
            team_id=0,
            is_visible=True
        )
        
        # 添加到检测结果
        if frame not in self.detections:
            self.detections[frame] = []
            
        self.detections[frame].append(manual_detection)
        
        # 更新显示
        self.refresh_plot()
        
    def clear_detections(self):
        """清除所有检测结果"""
        self.detections.clear()
        self.player_trajectories.clear()
        self.selected_track_id = None
        self.highlighted_track_id = None
        self.refresh_plot()
        
    def set_field_dimensions(self, length: float, width: float):
        """设置场地尺寸"""
        self.field_length = length
        self.field_width = width
        self.setup_plot()
        
    def on_frame_changed(self, frame: int):
        """帧变化事件"""
        self.current_frame_spin.setValue(frame)
        
    def on_trajectory_length_changed(self, value: int):
        """轨迹长度变化事件"""
        self.trajectory_length = value
        self.trajectory_label.setText(str(value))
        self.refresh_plot()
        
    def toggle_field_lines(self, state: int):
        """切换场地线显示"""
        self.show_field_lines = state == Qt.CheckState.Checked.value
        self.refresh_plot()
        
    def toggle_player_ids(self, state: int):
        """切换球员ID显示"""
        self.show_player_ids = state == Qt.CheckState.Checked.value
        self.refresh_plot()
        
    def toggle_trajectories(self, state: int):
        """切换轨迹显示"""
        self.show_trajectories = state == Qt.CheckState.Checked.value
        self.refresh_plot()
        
    def toggle_velocity(self, state: int):
        """切换速度向量显示"""
        self.show_velocity = state == Qt.CheckState.Checked.value
        self.refresh_plot()
        
    def toggle_heatmap(self, state: int):
        """切换热力图显示"""
        self.show_heatmap = state == Qt.CheckState.Checked.value
        self.refresh_plot()