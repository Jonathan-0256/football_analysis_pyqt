#!/usr/bin/env python3
"""
轨迹图显示组件
显示球员的运动轨迹和相关统计数据
"""
from PyQt6.QtWidgets import QFrame
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Circle
import matplotlib.patches as mpatches
from typing import Dict, List, Optional, Tuple
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QSpinBox, QCheckBox, QComboBox, QGroupBox,
    QFormLayout, QSplitter, QTabWidget
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor

from data_models import DetectionResult, PlayerInfo


class TrajectoryPlotWidget(QWidget):
    """轨迹图显示组件"""
    
    track_selected = pyqtSignal(int)  # track_id
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 数据存储
        self.player_trajectories: Dict[int, List[Tuple[float, float, int, float]]] = {}  # track_id -> [(x, y, frame, timestamp)]
        self.detection_data: Dict[int, List[DetectionResult]] = {}  # frame_id -> detections
        self.selected_track_id: Optional[int] = None
        self.highlighted_track_id: Optional[int] = None
        
        # 显示设置
        self.show_speed_plot: bool = True
        self.show_distance_plot: bool = True
        self.show_acceleration_plot: bool = False
        self.show_heatmap: bool = False
        self.time_window: int = 300  # 显示的时间窗口（秒）
        
        # 颜色设置
        self.team_colors: Dict[int, str] = {
            1: '#89b4fa',  # 队伍1 - 蓝色
            2: '#f38ba8',  # 队伍2 - 红色
            0: '#a6e3a1'   # 未分类 - 绿色
        }
        
        # 初始化UI
        self.init_ui()
        self.setup_plots()
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        
        # 创建标签页
        self.tab_widget = QTabWidget()
        
        # 轨迹图标签页
        self.trajectory_tab = self.create_trajectory_tab()
        self.tab_widget.addTab(self.trajectory_tab, "运动轨迹")
        
        # 速度分析标签页
        self.speed_tab = self.create_speed_tab()
        self.tab_widget.addTab(self.speed_tab, "速度分析")
        
        # 统计分析标签页
        self.stats_tab = self.create_stats_tab()
        self.tab_widget.addTab(self.stats_tab, "统计分析")
        
        layout.addWidget(self.tab_widget)
        
        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)
        
        self.setLayout(layout)
        
    def create_trajectory_tab(self) -> QWidget:
        """创建轨迹图标签页"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Matplotlib画布
        self.trajectory_figure = Figure(figsize=(10, 6), facecolor='#1e1e2e')
        self.trajectory_canvas = FigureCanvas(self.trajectory_figure)
        
        layout.addWidget(self.trajectory_canvas)
        widget.setLayout(layout)
        
        return widget
        
    def create_speed_tab(self) -> QWidget:
        """创建速度分析标签页"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # 速度图
        self.speed_figure = Figure(figsize=(10, 4), facecolor='#1e1e2e')
        self.speed_canvas = FigureCanvas(self.speed_figure)
        layout.addWidget(self.speed_canvas)
        
        # 距离图
        self.distance_figure = Figure(figsize=(10, 4), facecolor='#1e1e2e')
        self.distance_canvas = FigureCanvas(self.distance_figure)
        layout.addWidget(self.distance_canvas)
        
        widget.setLayout(layout)
        
        return widget
        
    def create_stats_tab(self) -> QWidget:
        """创建统计分析标签页"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # 统计图表
        self.stats_figure = Figure(figsize=(10, 6), facecolor='#1e1e2e')
        self.stats_canvas = FigureCanvas(self.stats_figure)
        layout.addWidget(self.stats_canvas)
        
        widget.setLayout(layout)
        
        return widget
        
    def create_control_panel(self) -> QGroupBox:
        """创建控制面板"""
        panel = QGroupBox("轨迹控制")
        layout = QHBoxLayout()
        
        # 显示选项
        self.speed_plot_check = QCheckBox("速度图")
        self.speed_plot_check.setChecked(self.show_speed_plot)
        self.speed_plot_check.stateChanged.connect(self.toggle_speed_plot)
        layout.addWidget(self.speed_plot_check)
        
        self.distance_plot_check = QCheckBox("距离图")
        self.distance_plot_check.setChecked(self.show_distance_plot)
        self.distance_plot_check.stateChanged.connect(self.toggle_distance_plot)
        layout.addWidget(self.distance_plot_check)
        
        self.acceleration_plot_check = QCheckBox("加速度图")
        self.acceleration_plot_check.setChecked(self.show_acceleration_plot)
        self.acceleration_plot_check.stateChanged.connect(self.toggle_acceleration_plot)
        layout.addWidget(self.acceleration_plot_check)
        
        self.heatmap_check = QCheckBox("热力图")
        self.heatmap_check.setChecked(self.show_heatmap)
        self.heatmap_check.stateChanged.connect(self.toggle_heatmap)
        layout.addWidget(self.heatmap_check)
        
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        separator.setLineWidth(1)
        layout.addWidget(separator)
        
        # 时间窗口控制
        layout.addWidget(QLabel("时间窗口:"))
        self.time_window_spin = QSpinBox()
        self.time_window_spin.setRange(30, 1800)
        self.time_window_spin.setValue(self.time_window)
        self.time_window_spin.setSuffix(" 秒")
        self.time_window_spin.valueChanged.connect(self.on_time_window_changed)
        layout.addWidget(self.time_window_spin)
        
        layout.addStretch()
        
        # 刷新按钮
        refresh_btn = QPushButton("刷新")
        refresh_btn.clicked.connect(self.refresh_all_plots)
        layout.addWidget(refresh_btn)
        
        panel.setLayout(layout)
        return panel
        
    def setup_plots(self):
        """设置所有图表"""
        self.setup_trajectory_plot()
        self.setup_speed_plot()
        self.setup_distance_plot()
        self.setup_stats_plot()
        
    def setup_trajectory_plot(self):
        """设置轨迹图"""
        self.trajectory_figure.clear()
        
        # 创建3D轨迹图
        self.trajectory_ax = self.trajectory_figure.add_subplot(111, projection='3d')
        
        # 设置坐标轴
        self.trajectory_ax.set_xlim(0, 105)
        self.trajectory_ax.set_ylim(0, 68)
        self.trajectory_ax.set_zlim(0, 100)
        
        # 设置标签
        self.trajectory_ax.set_xlabel('Length (m)', color='#cdd6f4')
        self.trajectory_ax.set_ylabel('Width (m)', color='#cdd6f4')
        self.trajectory_ax.set_zlabel('Time (frames)', color='#cdd6f4')
        
        # 设置标题
        self.trajectory_ax.set_title('3D motion trajectory', color='#cdd6f4', fontsize=14, pad=20)
        
        # 设置背景色
        self.trajectory_ax.set_facecolor('#181825')
        self.trajectory_figure.patch.set_facecolor('#1e1e2e')
        
        # 设置坐标轴颜色
        self.trajectory_ax.tick_params(colors='#cdd6f4')
        
        self.trajectory_canvas.draw()
        
    def setup_speed_plot(self):
        """设置速度图"""
        self.speed_figure.clear()
        
        # 创建速度子图
        self.speed_ax = self.speed_figure.add_subplot(111)
        
        # 设置标题和标签
        self.speed_ax.set_title('Speed-time graph', color='#cdd6f4', fontsize=14)
        self.speed_ax.set_xlabel('time (s)', color='#cdd6f4')
        self.speed_ax.set_ylabel('velocity (m/s)', color='#cdd6f4')
        
        # 设置背景色
        self.speed_ax.set_facecolor('#181825')
        self.speed_figure.patch.set_facecolor('#1e1e2e')
        
        # 设置网格
        self.speed_ax.grid(True, alpha=0.3, color='#6c7086')
        self.speed_ax.tick_params(colors='#cdd6f4')
        
        self.speed_canvas.draw()
        
    def setup_distance_plot(self):
        """设置距离图"""
        self.distance_figure.clear()
        
        # 创建距离子图
        self.distance_ax = self.distance_figure.add_subplot(111)
        
        # 设置标题和标签
        self.distance_ax.set_title('Cumulative distance-time graph', color='#cdd6f4', fontsize=14)
        self.distance_ax.set_xlabel('time (s)', color='#cdd6f4')
        self.distance_ax.set_ylabel('Cumulative distance (m)', color='#cdd6f4')
        
        # 设置背景色
        self.distance_ax.set_facecolor('#181825')
        self.distance_figure.patch.set_facecolor('#1e1e2e')
        
        # 设置网格
        self.distance_ax.grid(True, alpha=0.3, color='#6c7086')
        self.distance_ax.tick_params(colors='#cdd6f4')
        
        self.distance_canvas.draw()
        
    def setup_stats_plot(self):
        """设置统计图"""
        self.stats_figure.clear()
        
        # 创建2x2的子图布局
        self.stats_ax1 = self.stats_figure.add_subplot(221)
        self.stats_ax2 = self.stats_figure.add_subplot(222)
        self.stats_ax3 = self.stats_figure.add_subplot(223)
        self.stats_ax4 = self.stats_figure.add_subplot(224)
        
        # 设置背景色
        for ax in [self.stats_ax1, self.stats_ax2, self.stats_ax3, self.stats_ax4]:
            ax.set_facecolor('#181825')
            ax.tick_params(colors='#cdd6f4')
            ax.grid(True, alpha=0.3, color='#6c7086')
            
        self.stats_figure.patch.set_facecolor('#1e1e2e')
        
        # 设置子图标题
        self.stats_ax1.set_title('速度分布', color='#cdd6f4', fontsize=12)
        self.stats_ax2.set_title('活动区域分布', color='#cdd6f4', fontsize=12)
        self.stats_ax3.set_title('运动强度', color='#cdd6f4', fontsize=12)
        self.stats_ax4.set_title('轨迹长度对比', color='#cdd6f4', fontsize=12)
        
        self.stats_canvas.draw()
        
    def update_trajectory(self, current_frame: int):
        """更新轨迹显示"""
        self.refresh_trajectory_plot()
        
        if self.show_speed_plot:
            self.refresh_speed_plot()
            
        if self.show_distance_plot:
            self.refresh_distance_plot()
            
        self.refresh_stats_plot()
        
    def refresh_trajectory_plot(self):
        """刷新轨迹图"""
        self.trajectory_ax.clear()
        
        # 设置3D坐标轴
        self.trajectory_ax.set_xlim(0, 105)
        self.trajectory_ax.set_ylim(0, 68)
        self.trajectory_ax.set_zlim(0, 100)
        
        self.trajectory_ax.set_xlabel('长度 (米)', color='#cdd6f4')
        self.trajectory_ax.set_ylabel('宽度 (米)', color='#cdd6f4')
        self.trajectory_ax.set_zlabel('时间 (帧)', color='#cdd6f4')
        
        self.trajectory_ax.set_title('3D运动轨迹', color='#cdd6f4', fontsize=14, pad=20)
        self.trajectory_ax.set_facecolor('#181825')
        self.trajectory_ax.tick_params(colors='#cdd6f4')
        
        # 绘制轨迹
        for track_id, trajectory in self.player_trajectories.items():
            if len(trajectory) < 2:
                continue
                
            # 获取队伍颜色
            team_id = self.get_track_team_id(track_id)
            color = self.team_colors.get(team_id, self.team_colors[0])
            
            # 高亮选中的轨迹
            if track_id == self.selected_track_id or track_id == self.highlighted_track_id:
                linewidth = 4
                alpha = 1.0
            else:
                linewidth = 2
                alpha = 0.7
                
            # 提取3D坐标
            x_coords = [point[0] for point in trajectory]
            y_coords = [point[1] for point in trajectory]
            z_coords = [point[2] for point in trajectory]  # 帧号作为Z轴
            
            # 绘制3D轨迹
            self.trajectory_ax.plot(x_coords, y_coords, z_coords, 
                                  color=color, linewidth=linewidth, alpha=alpha,
                                  label=f'Track {track_id}' if track_id == self.selected_track_id else "")
            
            # 绘制起点和终点
            if len(trajectory) > 0:
                # 起点
                self.trajectory_ax.scatter(x_coords[0], y_coords[0], z_coords[0], 
                                         c='green', s=50, marker='o', alpha=0.8)
                # 终点
                self.trajectory_ax.scatter(x_coords[-1], y_coords[-1], z_coords[-1], 
                                         c='red', s=50, marker='s', alpha=0.8)
                
        # 添加图例
        if self.selected_track_id:
            self.trajectory_ax.legend(loc='upper right', 
                                    facecolor='#181825', edgecolor='#313244', 
                                    labelcolor='#cdd6f4')
            
        self.trajectory_canvas.draw()
        
    def refresh_speed_plot(self):
        """刷新速度图"""
        self.speed_ax.clear()
        
        # 设置标题和标签
        self.speed_ax.set_title('速度-时间图', color='#cdd6f4', fontsize=14)
        self.speed_ax.set_xlabel('时间 (秒)', color='#cdd6f4')
        self.speed_ax.set_ylabel('速度 (m/s)', color='#cdd6f4')
        self.speed_ax.set_facecolor('#181825')
        self.speed_ax.tick_params(colors='#cdd6f4')
        self.speed_ax.grid(True, alpha=0.3, color='#6c7086')
        
        # 计算并绘制速度数据
        for track_id, trajectory in self.player_trajectories.items():
            if len(trajectory) < 2:
                continue
                
            # 获取队伍颜色
            team_id = self.get_track_team_id(track_id)
            color = self.team_colors.get(team_id, self.team_colors[0])
            
            # 计算速度
            speeds = []
            times = []
            
            for i in range(1, len(trajectory)):
                x1, y1, frame1, t1 = trajectory[i-1]
                x2, y2, frame2, t2 = trajectory[i]
                
                if t2 > t1:  # 避免除零
                    distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                    time_diff = t2 - t1
                    speed = distance / time_diff
                    
                    speeds.append(speed)
                    times.append(t2)
                    
            if speeds and times:
                # 高亮选中的轨迹
                if track_id == self.selected_track_id or track_id == self.highlighted_track_id:
                    linewidth = 3
                    alpha = 1.0
                else:
                    linewidth = 1.5
                    alpha = 0.7
                    
                self.speed_ax.plot(times, speeds, color=color, linewidth=linewidth, 
                                 alpha=alpha, label=f'Track {track_id}' if track_id == self.selected_track_id else "")
                
        # 添加图例
        if self.selected_track_id:
            self.speed_ax.legend(loc='upper right', 
                               facecolor='#181825', edgecolor='#313244', 
                               labelcolor='#cdd6f4')
            
        self.speed_canvas.draw()
        
    def refresh_distance_plot(self):
        """刷新距离图"""
        self.distance_ax.clear()
        
        # 设置标题和标签
        self.distance_ax.set_title('累计距离-时间图', color='#cdd6f4', fontsize=14)
        self.distance_ax.set_xlabel('时间 (秒)', color='#cdd6f4')
        self.distance_ax.set_ylabel('累计距离 (米)', color='#cdd6f4')
        self.distance_ax.set_facecolor('#181825')
        self.distance_ax.tick_params(colors='#cdd6f4')
        self.distance_ax.grid(True, alpha=0.3, color='#6c7086')
        
        # 计算并绘制累计距离
        for track_id, trajectory in self.player_trajectories.items():
            if len(trajectory) < 2:
                continue
                
            # 获取队伍颜色
            team_id = self.get_track_team_id(track_id)
            color = self.team_colors.get(team_id, self.team_colors[0])
            
            # 计算累计距离
            cumulative_distances = [0]
            times = [trajectory[0][3]]
            
            for i in range(1, len(trajectory)):
                x1, y1, frame1, t1 = trajectory[i-1]
                x2, y2, frame2, t2 = trajectory[i]
                
                distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                total_distance = cumulative_distances[-1] + distance
                
                cumulative_distances.append(total_distance)
                times.append(t2)
                
            if cumulative_distances and times:
                # 高亮选中的轨迹
                if track_id == self.selected_track_id or track_id == self.highlighted_track_id:
                    linewidth = 3
                    alpha = 1.0
                else:
                    linewidth = 1.5
                    alpha = 0.7
                    
                self.distance_ax.plot(times, cumulative_distances, color=color, 
                                    linewidth=linewidth, alpha=alpha,
                                    label=f'Track {track_id}' if track_id == self.selected_track_id else "")
                
        # 添加图例
        if self.selected_track_id:
            self.distance_ax.legend(loc='upper left', 
                                  facecolor='#181825', edgecolor='#313244', 
                                  labelcolor='#cdd6f4')
            
        self.distance_canvas.draw()
        
    def refresh_stats_plot(self):
        """刷新统计图"""
        # 清除所有子图
        for ax in [self.stats_ax1, self.stats_ax2, self.stats_ax3, self.stats_ax4]:
            ax.clear()
            
        # 1. 速度分布直方图
        self.stats_ax1.set_title('速度分布', color='#cdd6f4', fontsize=12)
        self.stats_ax1.set_xlabel('速度 (m/s)', color='#cdd6f4')
        self.stats_ax1.set_ylabel('频次', color='#cdd6f4')
        
        all_speeds = []
        for track_id, trajectory in self.player_trajectories.items():
            speeds = self.calculate_speeds(trajectory)
            all_speeds.extend(speeds)
            
        if all_speeds:
            self.stats_ax1.hist(all_speeds, bins=20, alpha=0.7, color='#89b4fa', 
                              edgecolor='#cdd6f4')
            
        # 2. 活动区域分布
        self.stats_ax2.set_title('活动区域分布', color='#cdd6f4', fontsize=12)
        self.stats_ax2.set_xlabel('场地长度 (米)', color='#cdd6f4')
        self.stats_ax2.set_ylabel('场地宽度 (米)', color='#cdd6f4')
        
        if self.player_trajectories:
            all_positions = []
            for trajectory in self.player_trajectories.values():
                positions = [(point[0], point[1]) for point in trajectory]
                all_positions.extend(positions)
                
            if all_positions:
                x_coords = [p[0] for p in all_positions]
                y_coords = [p[1] for p in all_positions]
                
                self.stats_ax2.hexbin(x_coords, y_coords, gridsize=15, alpha=0.7, 
                                    cmap='Blues')
                
        # 3. 运动强度
        self.stats_ax3.set_title('运动强度', color='#cdd6f4', fontsize=12)
        self.stats_ax3.set_xlabel('球员ID', color='#cdd6f4')
        self.stats_ax3.set_ylabel('平均速度 (m/s)', color='#cdd6f4')
        
        track_ids = []
        avg_speeds = []
        
        for track_id, trajectory in self.player_trajectories.items():
            speeds = self.calculate_speeds(trajectory)
            if speeds:
                track_ids.append(f'T{track_id}')
                avg_speeds.append(np.mean(speeds))
                
        if track_ids and avg_speeds:
            bars = self.stats_ax3.bar(track_ids, avg_speeds, color='#a6e3a1', 
                                    alpha=0.7, edgecolor='#cdd6f4')
            
            # 高亮选中的球员
            if self.selected_track_id:
                selected_idx = None
                for i, tid in enumerate(track_ids):
                    if tid == f'T{self.selected_track_id}':
                        selected_idx = i
                        break
                        
                if selected_idx is not None:
                    bars[selected_idx].set_color('#fab387')
                    
        # 4. 轨迹长度对比
        self.stats_ax4.set_title('轨迹长度对比', color='#cdd6f4', fontsize=12)
        self.stats_ax4.set_xlabel('球员ID', color='#cdd6f4')
        self.stats_ax4.set_ylabel('轨迹长度 (帧)', color='#cdd6f4')
        
        track_ids = []
        trajectory_lengths = []
        
        for track_id, trajectory in self.player_trajectories.items():
            track_ids.append(f'T{track_id}')
            trajectory_lengths.append(len(trajectory))
            
        if track_ids and trajectory_lengths:
            bars = self.stats_ax4.bar(track_ids, trajectory_lengths, color='#cba6f7', 
                                    alpha=0.7, edgecolor='#cdd6f4')
            
            # 高亮选中的球员
            if self.selected_track_id:
                selected_idx = None
                for i, tid in enumerate(track_ids):
                    if tid == f'T{self.selected_track_id}':
                        selected_idx = i
                        break
                        
                if selected_idx is not None:
                    bars[selected_idx].set_color('#fab387')
                    
        # 更新所有子图的样式
        for ax in [self.stats_ax1, self.stats_ax2, self.stats_ax3, self.stats_ax4]:
            ax.set_facecolor('#181825')
            ax.tick_params(colors='#cdd6f4')
            ax.grid(True, alpha=0.3, color='#6c7086')
            
        self.stats_canvas.draw()
        
    def calculate_speeds(self, trajectory: List[Tuple]) -> List[float]:
        """计算轨迹的速度"""
        speeds = []
        
        for i in range(1, len(trajectory)):
            x1, y1, frame1, t1 = trajectory[i-1]
            x2, y2, frame2, t2 = trajectory[i]
            
            if t2 > t1:  # 避免除零
                distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                time_diff = t2 - t1
                speed = distance / time_diff
                speeds.append(speed)
                
        return speeds
        
    def get_track_team_id(self, track_id: int) -> int:
        """获取轨迹的队伍ID"""
        # 从最新的检测中获取队伍信息
        for detections in self.detection_data.values():
            for detection in detections:
                if detection.track_id == track_id:
                    return detection.team_id or 0
        return 0
        
    def highlight_track(self, track_id: int):
        """高亮显示轨迹"""
        self.selected_track_id = track_id
        self.refresh_all_plots()
        self.track_selected.emit(track_id)
        
    def update_trajectory(self, current_frame: int):
        """更新轨迹显示"""
        self.refresh_all_plots()
        
    def add_detection_data(self, frame_id: int, detections: List[DetectionResult]):
        """添加检测数据"""
        self.detection_data[frame_id] = detections
        
        # 更新轨迹数据
        for detection in detections:
            if not detection.is_visible:
                continue
                
            track_id = detection.track_id
            world_x, world_y = detection.world_coords
            timestamp = frame_id / 30.0  # 假设30fps
            
            if track_id not in self.player_trajectories:
                self.player_trajectories[track_id] = []
                
            self.player_trajectories[track_id].append((world_x, world_y, frame_id, timestamp))
            
    def clear_trajectories(self):
        """清除所有轨迹数据"""
        self.player_trajectories.clear()
        self.detection_data.clear()
        self.selected_track_id = None
        self.highlighted_track_id = None
        self.refresh_all_plots()
        
    def refresh_all_plots(self):
        """刷新所有图表"""
        self.refresh_trajectory_plot()
        
        if self.show_speed_plot:
            self.refresh_speed_plot()
            
        if self.show_distance_plot:
            self.refresh_distance_plot()
            
        self.refresh_stats_plot()
        
    def toggle_speed_plot(self, state: int):
        """切换速度图显示"""
        self.show_speed_plot = state == Qt.CheckState.Checked.value
        self.refresh_all_plots()
        
    def toggle_distance_plot(self, state: int):
        """切换距离图显示"""
        self.show_distance_plot = state == Qt.CheckState.Checked.value
        self.refresh_all_plots()
        
    def toggle_acceleration_plot(self, state: int):
        """切换加速度图显示"""
        self.show_acceleration_plot = state == Qt.CheckState.Checked.value
        # TODO: 实现加速度图
        self.refresh_all_plots()
        
    def toggle_heatmap(self, state: int):
        """切换热力图显示"""
        self.show_heatmap = state == Qt.CheckState.Checked.value
        self.refresh_all_plots()
        
    def on_time_window_changed(self, value: int):
        """时间窗口变化事件"""
        self.time_window = value
        self.refresh_all_plots()