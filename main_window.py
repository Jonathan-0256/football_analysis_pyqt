#!/usr/bin/env python3
"""
足球比赛视频分析工具 - 主窗口
基于PyQt6的现代化视频分析界面
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QToolBar, QMenuBar, QStatusBar,
    QFileDialog, QMessageBox, QSplitter, QGroupBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QFrame, QProgressBar, QSpinBox,
    QCheckBox, QComboBox, QTextEdit, QDockWidget, QToolButton,
    QMenu, QButtonGroup, QRadioButton, QLineEdit, QFormLayout,
    QSizePolicy
)
from PyQt6.QtCore import (
    Qt, QTimer, pyqtSignal, QThread, QObject, QUrl,
    QSize, QPoint, QRect
)
from PyQt6.QtGui import (
    QImage, QPixmap, QIcon, QKeySequence, QAction,
    QPalette, QColor, QFont, QPainter, QPen, QBrush,
    QCursor, QDragEnterEvent, QDropEvent
)

# 导入自定义组件

from coordinate_view import CoordinateViewWidget
from image_sequence_viewer import ImageSequenceViewer
from trajectory_plot import TrajectoryPlotWidget
from annotation_tools import AnnotationToolbar
from api_client import APIClient
from data_models import DetectionResult, PlayerInfo, VideoMetadata

from video_player import VideoPlayerWidget
from image_sequence_player import ImageSequencePlayer
from video_player import VideoImageSequencePlayer
from track_id_manager import TrackIdManagerDialog
from soccer_field import SoccerFieldWindow


class AspectRatioWidget(QWidget):
    """保持固定宽高比的容器组件，用于包裹视频区域等内容。

    支持两种缩放模式：
    - contain: 保持比例完整显示，可能出现留边（默认）
    - cover: 保持比例铺满父区域，必要时裁剪超出部分（无黑边）
    """

    def __init__(self, width_ratio: int, height_ratio: int, child: QWidget, parent: Optional[QWidget] = None, mode: str = "contain"):
        super().__init__(parent)
        self.width_ratio = width_ratio
        self.height_ratio = height_ratio
        self.mode = mode
        self.child = child
        self.child.setParent(self)
        self.setMinimumSize(160, 90)
        # 在布局中尽可能扩展，便于填满可用空间
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.child.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        

    def sizeHint(self):
        # 提供一个合适的默认尺寸（16:9）
        return QSize(1280, 720)

    def resizeEvent(self, event):
        """在容器尺寸变化时，按照固定比例对内部子组件进行缩放并居中"""
        available_width = self.width()
        available_height = self.height()

        if self.mode == "cover":
            # 覆盖父区域：以填满为目标，可能超出后被父级裁剪
            target_width = available_width
            target_height = int(available_width * self.height_ratio / self.width_ratio)
            if target_height < available_height:
                target_height = available_height
                target_width = int(available_height * self.width_ratio / self.height_ratio)
        else:
            # contain：完整显示，可能留边
            target_width = available_width
            target_height = int(available_width * self.height_ratio / self.width_ratio)
            if target_height > available_height:
                target_height = available_height
                target_width = int(available_height * self.width_ratio / self.height_ratio)

        offset_x = (available_width - target_width) // 2
        offset_y = (available_height - target_height) // 2
        self.child.setGeometry(offset_x, offset_y, target_width, target_height)


class ImageViewer(QWidget):
    def __init__(self, image_path, title="关键点ID对照图"):
        super().__init__()
        # 设置窗口属性
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.Window)
        self.setGeometry(100, 100, 600, 400)  # 初始大小
        # 创建布局
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)  # 无边框
        # 创建标签用于显示图片
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 加载并显示图片
        self.load_image(image_path)
        # 将标签添加到布局
        layout.addWidget(self.image_label)
        self.setLayout(layout)

    def load_image(self, image_path):
        """加载并显示图片"""
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            self.image_label.setText("图片加载失败")
            self.image_label.setStyleSheet("color: red; font-size: 16px;")
        else:
            self.image_label.setPixmap(pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

class MainWindow(QMainWindow):
    """主窗口类"""
    
    def __init__(self):
        super().__init__()
        self.current_video_path = None
        self.current_video_id = None
        self.detection_results = {}
        self.player_infos = {}
        self.is_playing = False
        self.keypoint_mode = False
        self.current_frame = 0
        self.total_frames = 0
        # 延迟加载图片序列，待 UI 初始化后再加载（避免在 log_text 等控件创建前调用 log_message）
        self._initial_image_dir = "E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1"

        self.track_manager_dialog: Optional[TrackIdManagerDialog] = None

        # 初始化API客户端
        self.api_client = APIClient(base_url="http://localhost:8000")
        
        # 图片序列查看器 & 关联窗口
        self.image_sequence_viewer = None
        self.image_player: Optional[ImageSequencePlayer] = None
        self.soccer_field_window: Optional[SoccerFieldWindow] = None
        # 设置窗口属性
        self.setWindowTitle("足球比赛视频分析工具")
        self.setGeometry(100, 100, 1600, 900)
        self.setMinimumSize(1280, 720)
        
        # 设置应用样式
        self.setup_styles()

        # 设置中文字体支持
        self.setup_chinese_font()
        
        # 初始化UI
        self.init_ui()
        
        # 设置拖拽支持
        self.setAcceptDrops(True)

        # 现在 UI 已初始化，可以安全加载图片序列
        try:
            image_dir = self._initial_image_dir
            # load_image_sequence will create the ImageSequencePlayer; no need to recreate here
            self.load_image_sequence(image_dir)
        except Exception:
            # 如果加载失败，确保程序继续运行，错误会在 load_image_sequence 中记录
            pass

    
    def load_video(self, file_path: str):
        """加载视频文件"""
        if file_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            # 加载视频文件
            super().load_video(file_path)
        else:
            # 尝试作为图片序列加载
            self.load_image_sequence(file_path)
            
    def load_image_sequence(self, image_dir: str):
        """加载图片序列"""
        try:
            print(f"尝试加载图片序列: {image_dir}")
            
            if not os.path.exists(image_dir):
                QMessageBox.warning(self, "警告", f"图片目录不存在: {image_dir}")
                return
                
            # 查找对应的检测JSON文件
            json_file = None
            possible_json_paths = [
                "E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_data.json",
                # "E:\\Git_file\\pyqt6_test\\data\\results\\state\\saved_data.json",
                os.path.join(os.path.dirname(image_dir), "saved_data.json"),
                os.path.join(image_dir, "saved_data.json")
            ]
            
            for json_path in possible_json_paths:
                if os.path.exists(json_path):
                    json_file = json_path
                    print(f"找到检测数据文件: {json_file}")
                    break
            
            if not json_file:
                print("未找到检测数据文件，将只显示图片")

            tracking_file = None
            tracking_candidates = [
                "E:\\Git_file\\sam2\\tmp\\sam2_tracking_results\\tracking_result_20251130_185731_frame92_obj90.json",
                os.path.join(os.path.dirname(image_dir), "tracking_result.json"),
                os.path.join(image_dir, "tracking_result.json"),
            ]

            for tracking_path in tracking_candidates:
                if tracking_path and os.path.exists(tracking_path):
                    tracking_file = tracking_path
                    print(f"找到跟踪结果文件: {tracking_file}")
                    break

            if tracking_file is None:
                try:
                    tracking_dir = Path("E:/Git_file/sam2/tmp/sam2_tracking_results")
                    if tracking_dir.exists():
                        latest_tracking = max(
                            tracking_dir.glob("tracking_result*.json"),
                            key=lambda p: p.stat().st_mtime,
                            default=None
                        )
                        if latest_tracking:
                            tracking_file = str(latest_tracking)
                            print(f"使用最新的跟踪结果文件: {tracking_file}")
                except Exception as exc:
                    print(f"搜索默认跟踪结果时出错: {exc}")
                    tracking_file = None
            
            # 创建图片序列播放器（提高默认 FPS 并可选择预加载以获得更流畅播放）
            # 注意: preload_all=True 会把所有图片加载到内存，可能占用较多内存
            # 使用按需异步预加载：前后 5 帧（节省内存同时保持流畅）
            self.image_player = ImageSequencePlayer(
                image_dir,
                fps=30.0,
                detection_json=json_file,
                tracking_json=tracking_file,
                preload_all=False,
                preload_radius=5
            )
            self.video_player.set_image_player(self.image_player)
            if hasattr(self, 'soccer_field_button'):
                self.soccer_field_button.setEnabled(True)
            if self.soccer_field_window:
                self.soccer_field_window.set_image_player(self.image_player)
            
            # 更新UI
            self.total_frames = self.image_player.get_total_frames()
            self.progress_slider.setMaximum(self.total_frames - 1)
            self.frame_info_label.setText(f"帧: 0 / {self.total_frames}")
            
            # 启用控件
            self.enable_video_controls(True)
            self.detect_button.setEnabled(True)

            # 应用当前倍速
            self.set_playback_speed(getattr(self, "current_speed", 1.0))
            
            # 显示第一帧
            self.video_player.show_image_frame(0)
            
            self.status_label.setText(f"已加载图片序列: {Path(image_dir).name}")
            self.log_message(f"成功加载图片序列: {Path(image_dir).name} ({self.total_frames} 张图片)")
            
            # 如果有检测数据，显示统计信息
            if self.image_player.detection_data:
                total_detections = sum(len(detections) for detections in self.image_player.detection_data.values())
                self.log_message(f"加载检测数据: {len(self.image_player.detection_data)} 帧，{total_detections} 个检测目标")
            
        except Exception as e:
            error_msg = f"加载图片序列时出错: {str(e)}"
            print(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
            self.log_message(error_msg)
            
    def open_track_manager_dialog(self):
        """弹出 Track ID 管理对话框。"""
        if not self.image_player:
            return

        def jump_to(frame_idx: int) -> None:
            self.seek_to_frame(frame_idx)

        def refresh_current_frame() -> None:
            if self.image_player:
                self.video_player.show_image_frame(self.image_player.get_current_frame())

        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.close()
            except Exception:
                pass

        self.track_manager_dialog = TrackIdManagerDialog(
            image_player=self.image_player,
            jump_callback=jump_to,
            refresh_callback=refresh_current_frame,
            parent=self
        )
        self.track_manager_dialog.set_current_frame(self.current_frame)
        self.track_manager_dialog.show()
        self.track_manager_dialog.raise_()
        self.track_manager_dialog.activateWindow()
        self.log_message("已打开 Track ID 管理对话框")


    # 添加了setup_chinese_font方法
    def setup_chinese_font(self):
        """设置中文字体支持"""
        # 获取当前应用
        app = QApplication.instance()
        
        # 设置全局字体
        font = app.font()
        font.setFamily("SimHei")  # 设置中文字体为黑体
        app.setFont(font)
        
        # 确保所有子组件继承字体设置
        self.setFont(font)
        
    def setup_styles(self):
        """设置应用程序样式"""
        self.setStyleSheet("""
            /* 主窗口背景 */
            QMainWindow {
                background-color: #1e1e2e;
                color: #cdd6f4;
            }
            
            /* 菜单栏样式 */
            QMenuBar {
                background-color: #181825;
                color: #cdd6f4;
                border-bottom: 1px solid #313244;
            }
            
            QMenuBar::item {
                background-color: transparent;
                padding: 6px 12px;
            }
            
            QMenuBar::item:selected {
                background-color: #313244;
            }
            
            /* 工具栏样式 */
            QToolBar {
                background-color: #181825;
                border: 1px solid #313244;
                spacing: 5px;
                padding: 5px;
            }
            
            /* 按钮样式 */
            QPushButton {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 12px;
            }
            
            QPushButton:hover {
                background-color: #45475a;
                border-color: #585b70;
            }
            
            QPushButton:pressed {
                background-color: #fab387;
                color: #1e1e2e;
            }
            
            QPushButton:disabled {
                background-color: #181825;
                color: #6c7086;
                border-color: #313244;
            }
            
            /* 主要操作按钮 */
            QPushButton[primary="true"] {
                background-color: #89b4fa;
                color: #1e1e2e;
                font-weight: bold;
            }
            
            QPushButton[primary="true"]:hover {
                background-color: #74c7ec;
            }
            
            /* 危险操作按钮 */
            QPushButton[danger="true"] {
                background-color: #f38ba8;
                color: #1e1e2e;
            }
            
            QPushButton[danger="true"]:hover {
                background-color: #eba0ac;
            }
            
            /* 标签样式 */
            QLabel {
                color: #cdd6f4;
                font-size: 12px;
            }
            
            QLabel[header="true"] {
                font-size: 14px;
                font-weight: bold;
                color: #89b4fa;
            }
            
            /* 输入框样式 */
            QLineEdit, QSpinBox, QComboBox {
                background-color: #181825;
                color: #cdd6f4;
                border: 1px solid #313244;
                border-radius: 4px;
                padding: 4px 8px;
            }
            
            QLineEdit:focus, QSpinBox:focus, QComboBox:focus {
                border-color: #89b4fa;
            }
            
            /* 滑块样式 */
            QSlider {
                background-color: transparent;
            }
            
            QSlider::groove:horizontal {
                background-color: #313244;
                height: 4px;
                border-radius: 2px;
            }
            
            QSlider::handle:horizontal {
                background-color: #89b4fa;
                width: 16px;
                height: 16px;
                border-radius: 8px;
                margin: -6px 0;
            }
            
            QSlider::sub-page:horizontal {
                background-color: #89b4fa;
                border-radius: 2px;
            }
            
            /* 表格样式 */
            QTableWidget {
                background-color: #181825;
                color: #cdd6f4;
                border: 1px solid #313244;
                gridline-color: #313244;
            }
            
            QTableWidget::item {
                padding: 4px;
            }
            
            QTableWidget::item:selected {
                background-color: #313244;
            }
            
            /* 分组框样式 */
            QGroupBox {
                color: #89b4fa;
                font-weight: bold;
                border: 1px solid #313244;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px 0 4px;
            }
            
            /* 状态栏样式 */
            QStatusBar {
                background-color: #181825;
                color: #cdd6f4;
                border-top: 1px solid #313244;
            }
            
            /* 标签页样式 */
            QTabWidget::pane {
                border: 1px solid #313244;
                background-color: #181825;
            }
            
            QTabBar::tab {
                background-color: #313244;
                color: #cdd6f4;
                padding: 8px 16px;
                margin-right: 2px;
            }
            
            QTabBar::tab:selected {
                background-color: #45475a;
                color: #89b4fa;
            }
            
            /* 滚动条样式 */
            QScrollBar:vertical {
                background-color: #181825;
                width: 12px;
                border-radius: 6px;
            }
            
            QScrollBar::handle:vertical {
                background-color: #313244;
                border-radius: 6px;
                min-height: 20px;
            }
            
            QScrollBar::handle:vertical:hover {
                background-color: #45475a;
            }
            
            /* 进度条样式 */
            QProgressBar {
                background-color: #181825;
                border: 1px solid #313244;
                border-radius: 4px;
                text-align: center;
                color: #cdd6f4;
            }
            
            QProgressBar::chunk {
                background-color: #89b4fa;
                border-radius: 3px;
            }
        """)
        
    def init_ui(self):
        """初始化用户界面"""
        # 创建菜单栏
        self.create_menu_bar()
        
        # 创建工具栏
        self.create_toolbar()
        
        # 创建中央部件
        self.create_central_widget()
        
        # 创建状态栏
        self.create_status_bar()
        
        # 创建停靠窗口
        self.create_dock_widgets()

        self.create_keypoints_widgets()
        
    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu('文件(&F)')
        
        # 工具菜单
        tools_menu = menubar.addMenu('工具(&T)')
        
        # 添加标注
        add_annotation_action = QAction('添加标注模式', self)
        add_annotation_action.setShortcut(QKeySequence('A'))
        add_annotation_action.triggered.connect(self.toggle_add_mode)
        tools_menu.addAction(add_annotation_action)
        
        # 删除模式
        delete_mode_action = QAction('删除模式', self)
        delete_mode_action.setShortcut(QKeySequence('D'))
        delete_mode_action.triggered.connect(self.toggle_delete_mode)
        tools_menu.addAction(delete_mode_action)
        
        # 保存检测数据
        save_action = QAction('保存检测数据', self)
        save_action.setShortcut(QKeySequence('Ctrl+S'))
        save_action.triggered.connect(self.save_detections)
        tools_menu.addAction(save_action)
        
        # 打开视频
        open_action = QAction('打开视频...', self)
        open_action.setShortcut(QKeySequence('Ctrl+O'))
        open_action.triggered.connect(self.open_video)
        file_menu.addAction(open_action)
        
        # 最近打开的文件
        self.recent_menu = file_menu.addMenu('最近打开的文件')
        self.update_recent_files()
        
        file_menu.addSeparator()
        
        # 导出数据
        export_action = QAction('导出分析数据...', self)
        export_action.setShortcut(QKeySequence('Ctrl+E'))
        export_action.triggered.connect(self.export_data)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        # 退出
        exit_action = QAction('退出', self)
        exit_action.setShortcut(QKeySequence('Ctrl+Q'))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 编辑菜单
        edit_menu = menubar.addMenu('编辑(&E)')
        
        # 撤销
        undo_action = QAction('撤销', self)
        undo_action.setShortcut(QKeySequence('Ctrl+Z'))
        undo_action.triggered.connect(self.undo_action)
        edit_menu.addAction(undo_action)
        
        # 重做
        redo_action = QAction('重做', self)
        redo_action.setShortcut(QKeySequence('Ctrl+Y'))
        redo_action.triggered.connect(self.redo_action)
        edit_menu.addAction(redo_action)
        
        # 视图菜单
        view_menu = menubar.addMenu('视图(&V)')
        
        # 显示/隐藏面板
        self.toggle_coord_view = QAction('坐标视图', self, checkable=True)
        self.toggle_coord_view.setChecked(True)
        self.toggle_coord_view.triggered.connect(self.toggle_coordinate_view)
        view_menu.addAction(self.toggle_coord_view)
        
        self.toggle_traj_view = QAction('轨迹视图', self, checkable=True)
        self.toggle_traj_view.setChecked(True)
        self.toggle_traj_view.triggered.connect(self.toggle_trajectory_view)
        view_menu.addAction(self.toggle_traj_view)
        
        self.toggle_player_panel = QAction('球员面板', self, checkable=True)
        self.toggle_player_panel.setChecked(True)
        self.toggle_player_panel.triggered.connect(self.toggle_player_management)
        view_menu.addAction(self.toggle_player_panel)
        
        # 工具菜单
        tools_menu = menubar.addMenu('工具(&T)')
        
        # 检测设置
        detection_settings_action = QAction('检测设置...', self)
        detection_settings_action.triggered.connect(self.show_detection_settings)
        tools_menu.addAction(detection_settings_action)
        
        # 校准设置
        calibration_action = QAction('场地校准...', self)
        calibration_action.triggered.connect(self.show_calibration_dialog)
        tools_menu.addAction(calibration_action)
        
        # 帮助菜单
        help_menu = menubar.addMenu('帮助(&H)')
        
        about_action = QAction('关于...', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # 在文件菜单中添加
        image_sequence_action = QAction('加载图片序列...', self)
        image_sequence_action.triggered.connect(self.open_image_sequence)
        file_menu.addAction(image_sequence_action)

        
        # 打开图片序列查看器
        open_viewer_action = QAction('打开图片序列查看器', self)
        open_viewer_action.triggered.connect(self.open_image_sequence_viewer)
        file_menu.addAction(open_viewer_action)
    
        # 保存检测数据
        save_detections_action = QAction('保存检测数据', self)
        save_detections_action.setShortcut(QKeySequence('Ctrl+S'))
        save_detections_action.triggered.connect(self.save_detections)
        file_menu.addAction(save_detections_action)
        
    def open_image_sequence_viewer(self):
        """打开图片序列查看器"""
        try:
            if self.image_sequence_viewer is None:
                self.image_sequence_viewer = ImageSequenceViewer()
                self.image_sequence_viewer.closed.connect(self.on_viewer_closed)
            
            # 如果已经有图片序列，传递给查看器
            if hasattr(self, 'image_player') and self.image_player:
                # 复制图片序列播放器到查看器
                self.image_sequence_viewer.image_player = self.image_player
                self.image_sequence_viewer.setup_player()
            
            self.image_sequence_viewer.show()
            self.image_sequence_viewer.raise_()
            self.image_sequence_viewer.activateWindow()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"打开查看器失败: {str(e)}")
            
    def on_viewer_closed(self):
        """查看器关闭回调"""
        self.image_sequence_viewer = None

    def open_soccer_field_window(self):
        """打开足球坐标图窗口。"""
        if not self.image_player:
            QMessageBox.information(self, "提示", "请先加载图片序列。")
            return

        if self.soccer_field_window is None:
            self.soccer_field_window = SoccerFieldWindow(self)
            self.soccer_field_window.window_closed.connect(self._on_soccer_field_window_closed)

        self.soccer_field_window.set_image_player(self.image_player)
        self.soccer_field_window.show()
        self.soccer_field_window.raise_()
        self.soccer_field_window.activateWindow()


    def toggle_keypoints_mode(self):
        self.seek_to_frame(0)
        self.video_player.act_keypoint_mode(True)
        self.keypoint_mode = True
        self.outer_tab_widget.setCurrentIndex(1)
        self.quit_btn.setEnabled(True)
        self.undo_btn.setEnabled(True)
        self.annotate_btn.setEnabled(True)
        if not self.is_playing:
            self.video_player.play()
            self.play_button.setText("暂停")
            self.is_playing = True

    def _on_soccer_field_window_closed(self):
        self.soccer_field_window = None
        
    def create_toolbar(self):
        """创建工具栏"""
        toolbar = QToolBar()
        toolbar.setObjectName("main_toolbar")
        self.addToolBar(toolbar)
        
        # 文件操作
        toolbar.addAction(self.menuBar().findChild(QAction, '打开视频...'))
        
        toolbar.addSeparator()
        
        # 播放控制
        self.play_button = QPushButton("播放")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)
        toolbar.addWidget(self.play_button)
        
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_video)
        toolbar.addWidget(self.stop_button)
        
        toolbar.addSeparator()
        
        # 帧导航
        self.prev_frame_button = QPushButton("上一帧")
        self.prev_frame_button.setEnabled(False)
        self.prev_frame_button.clicked.connect(self.previous_frame)
        toolbar.addWidget(self.prev_frame_button)
        
        self.next_frame_button = QPushButton("下一帧")
        self.next_frame_button.setEnabled(False)
        self.next_frame_button.clicked.connect(self.next_frame)
        toolbar.addWidget(self.next_frame_button)
        
        toolbar.addSeparator()
        
        # 检测控制
        self.detect_button = QPushButton("开始检测")
        self.detect_button.setEnabled(False)
        self.detect_button.clicked.connect(self.start_detection)
        toolbar.addWidget(self.detect_button)
        
        self.stop_detect_button = QPushButton("停止检测")
        self.stop_detect_button.setEnabled(False)
        self.stop_detect_button.clicked.connect(self.stop_detection)
        toolbar.addWidget(self.stop_detect_button)
        
        toolbar.addSeparator()
        
        # 标注工具
        self.annotation_group = QButtonGroup()
        self.select_tool = QPushButton("选择")
        self.select_tool.setCheckable(True)
        self.select_tool.setChecked(True)
        self.annotation_group.addButton(self.select_tool)
        toolbar.addWidget(self.select_tool)
        
        self.add_player_tool = QPushButton("添加球员")
        self.add_player_tool.setCheckable(True)
        self.annotation_group.addButton(self.add_player_tool)
        toolbar.addWidget(self.add_player_tool)
        
        self.delete_tool = QPushButton("删除")
        self.delete_tool.setCheckable(True)
        self.delete_tool.clicked.connect(self.set_delete_tool)
        self.annotation_group.addButton(self.delete_tool)
        toolbar.addWidget(self.delete_tool)

        
        self.add_tool = QPushButton("添加标注")
        self.add_tool.setCheckable(True)
        self.add_tool.clicked.connect(self.set_add_tool)
        self.annotation_group.addButton(self.add_tool)
        toolbar.addWidget(self.add_tool)

        toolbar.addSeparator()
        self.soccer_field_button = QPushButton("足球坐标图")
        self.soccer_field_button.setEnabled(False)
        self.soccer_field_button.clicked.connect(self.open_soccer_field_window)
        toolbar.addWidget(self.soccer_field_button)

        toolbar.addSeparator()
        self.keypoint_button = QPushButton("关键点标注")
        self.keypoint_button.setCheckable(True)
        self.keypoint_button.clicked.connect(self.toggle_keypoints_mode)
        toolbar.addWidget(self.keypoint_button)
    
    
    def set_add_tool(self):
        """设置添加标注工具"""
        if hasattr(self, 'video_player'):
            self.video_player.set_current_tool("add")
            self.status_label.setText("添加标注模式：在图片中拖拽绘制矩形框")
            print("切换到添加标注模式")
        
    def toggle_add_mode(self):
        """切换添加标注模式"""
        if hasattr(self, 'add_tool'):
            self.add_tool.setChecked(not self.add_tool.isChecked())
            if self.add_tool.isChecked():
                self.set_add_tool()
            else:
                self.video_player.set_current_tool("select") 
                
    def toggle_delete_mode(self):
        """切换删除模式"""
        if hasattr(self, 'delete_tool'):
            self.delete_tool.setChecked(not self.delete_tool.isChecked())
            if self.delete_tool.isChecked():
                self.set_delete_tool()
            else:
                self.video_player.set_current_tool("select")   
        
    def set_delete_tool(self):
        """设置删除工具"""
        if hasattr(self, 'video_player'):
            self.video_player.set_current_tool("delete")
            self.status_label.setText("删除模式：点击图片中的检测框进行删除")
        
    def create_central_widget(self):
        """创建中央部件"""
        # 创建中央部件和布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主水平分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 左侧视频区域
        left_widget = self.create_video_area()
        main_splitter.addWidget(left_widget)
        
        # 右侧数据面板
        right_widget = self.create_data_panel()
        main_splitter.addWidget(right_widget)
        
        # 设置分割器比例
        main_splitter.setStretchFactor(0, 2)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([1000, 500])
        
        # 主布局
        main_layout = QVBoxLayout()
        main_layout.addWidget(main_splitter)
        main_layout.setContentsMargins(5, 5, 5, 5)
        central_widget.setLayout(main_layout)
        
    def create_video_area(self):
        """创建视频区域"""
        video_widget = QWidget()
        video_layout = QVBoxLayout()
        
        # 视频播放器
        self.video_player = VideoPlayerWidget()
        self.video_player.frame_changed.connect(self.on_frame_changed)
        self.video_player.annotation_added.connect(self.on_annotation_added)
        self.video_player.keypoints_lacking.connect(self.on_keypoints_lacking)
        # 使用固定16:9比例容器包裹视频播放器，采用cover模式铺满区域
        self.video_container = AspectRatioWidget(16, 9, self.video_player, mode="cover")
        self.video_container.setStyleSheet("background-color: black;")
        video_layout.addWidget(self.video_container)
        
        # 播放控制栏
        control_layout = QHBoxLayout()
        
        # 时间标签
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(100)
        control_layout.addWidget(self.time_label)
        
        # 进度滑块
        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setEnabled(False)
        self.progress_slider.sliderMoved.connect(self.seek_to_frame)
        control_layout.addWidget(self.progress_slider)

        # 倍速按钮
        self.speed_button = QToolButton()
        self.speed_button.setText("1.0x")
        self.speed_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        speed_menu = QMenu(self.speed_button)
        self._speed_options = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
        for s in self._speed_options:
            action = speed_menu.addAction(f"{s:.2g}x")
            action.triggered.connect(lambda checked=False, v=s: self.set_playback_speed(v))
        self.speed_button.setMenu(speed_menu)
        control_layout.addWidget(self.speed_button)
        
        # 帧信息显示
        self.frame_info_label = QLabel("帧: 0 / 0")
        self.frame_info_label.setMinimumWidth(100)
        control_layout.addWidget(self.frame_info_label)
        
        video_layout.addLayout(control_layout)
        video_widget.setLayout(video_layout)
        
        return video_widget

    def create_data_panel(self):
        """创建数据面板"""
        # 创建外层TabWidget
        self.outer_tab_widget = QTabWidget()

        # 添加数据显示标签页
        self.outer_tab_widget.addTab(self.create_data_display_widget(), "数据显示")

        # 添加标注显示标签页
        self.outer_tab_widget.addTab(self.create_annotation_widget(), "关键点标注")

        return self.outer_tab_widget

    def create_data_display_widget(self):
        """创建数据显示页面"""
        data_widget = QWidget()
        data_layout = QVBoxLayout()

        # 创建内层标签页
        self.data_tabs = QTabWidget()

        # 坐标图标签页
        self.coordinate_view = CoordinateViewWidget()
        self.data_tabs.addTab(self.coordinate_view, "坐标图")

        # 轨迹图标签页
        self.trajectory_view = TrajectoryPlotWidget()
        self.data_tabs.addTab(self.trajectory_view, "轨迹图")

        # 统计分析标签页
        self.stats_widget = self.create_stats_widget()
        self.data_tabs.addTab(self.stats_widget, "统计分析")

        data_layout.addWidget(self.data_tabs, stretch=2)

        # 球员信息管理面板
        self.player_panel = self.create_player_panel()
        data_layout.addWidget(self.player_panel, stretch=1)

        data_widget.setLayout(data_layout)
        return data_widget

    def create_annotation_widget(self):
        """创建标注显示页面"""
        annotation_widget = QWidget()
        annotation_layout = QVBoxLayout()

        if self.soccer_field_window is None:
            self.soccer_field_window = SoccerFieldWindow(self)
        self.soccer_field_window.set_image_player(self.image_player)
        self.soccer_field_window.show()
        annotation_layout.addWidget(self.soccer_field_window, stretch=4)  # 占4份空间

        # 下半部分：按钮控制区域
        control_group = QGroupBox("标注控制")
        control_layout = QHBoxLayout()

        # 创建4个功能按钮
        self.annotate_btn = QPushButton("完成标注")
        self.annotate_btn.setCheckable(True)
        self.annotate_btn.setEnabled(False)
        self.annotate_btn.clicked.connect(self.finish_keypoint_annotation)
        self.undo_btn = QPushButton("恢复补全")
        self.undo_btn.setEnabled(False)
        self.undo_btn.setCheckable(True)
        self.undo_btn.clicked.connect(self.undo_keypoints)
        self.redo_btn = QPushButton("重画")
        self.redo_btn.setEnabled(False)
        self.redo_btn.setCheckable(True)
        self.redo_btn.clicked.connect(self.redo_keypoints)
        self.quit_btn = QPushButton("退出")
        self.quit_btn.setEnabled(False)
        self.quit_btn.setCheckable(True)
        self.quit_btn.clicked.connect(self.quit_keypoint_annotation)

        control_layout.addStretch(1)  # 可以在按钮前或后添加弹性空间
        # 添加按钮到布局
        control_layout.addWidget(self.annotate_btn, stretch=1)
        control_layout.addWidget(self.undo_btn, stretch=1)
        control_layout.addWidget(self.redo_btn, stretch=1)
        control_layout.addWidget(self.quit_btn, stretch=1)

        # 添加一些弹性空间使按钮居中或分散
        control_layout.addStretch(1)  # 可以在按钮前或后添加弹性空间
        control_group.setLayout(control_layout)

        annotation_layout.addWidget(control_group, stretch=1)  # 占1份空间

        annotation_widget.setLayout(annotation_layout)
        return annotation_widget

    # def create_data_panel(self):
    #     """创建数据面板"""
    #     data_widget = QWidget()
    #     data_layout = QVBoxLayout()
    #
    #     # 创建标签页
    #     self.data_tabs = QTabWidget()
    #
    #     # 坐标图标签页
    #     self.coordinate_view = CoordinateViewWidget()
    #     self.data_tabs.addTab(self.coordinate_view, "坐标图")
    #
    #     # 轨迹图标签页
    #     self.trajectory_view = TrajectoryPlotWidget()
    #     self.data_tabs.addTab(self.trajectory_view, "轨迹图")
    #
    #     # 统计分析标签页
    #     self.stats_widget = self.create_stats_widget()
    #     self.data_tabs.addTab(self.stats_widget, "统计分析")
    #
    #     data_layout.addWidget(self.data_tabs, stretch=2)
    #
    #     # 球员信息管理面板
    #     self.player_panel = self.create_player_panel()
    #     data_layout.addWidget(self.player_panel, stretch=1)
    #
    #     data_widget.setLayout(data_layout)
    #     return data_widget
        
    def create_stats_widget(self):
        """创建统计部件"""
        stats_widget = QWidget()
        stats_layout = QVBoxLayout()
        
        # 检测统计
        detection_group = QGroupBox("检测统计")
        detection_layout = QFormLayout()
        
        self.total_players_label = QLabel("0")
        detection_layout.addRow("总检测人数:", self.total_players_label)
        
        self.avg_confidence_label = QLabel("0.00")
        detection_layout.addRow("平均置信度:", self.avg_confidence_label)
        
        self.detection_rate_label = QLabel("0.00%")
        detection_layout.addRow("检测覆盖率:", self.detection_rate_label)
        
        detection_group.setLayout(detection_layout)
        stats_layout.addWidget(detection_group)
        
        # 运动统计
        motion_group = QGroupBox("运动统计")
        motion_layout = QFormLayout()
        
        self.total_distance_label = QLabel("0.00 km")
        motion_layout.addRow("总运动距离:", self.total_distance_label)
        
        self.avg_speed_label = QLabel("0.00 m/s")
        motion_layout.addRow("平均速度:", self.avg_speed_label)
        
        self.max_speed_label = QLabel("0.00 m/s")
        motion_layout.addRow("最大速度:", self.max_speed_label)
        
        motion_group.setLayout(motion_layout)
        stats_layout.addWidget(motion_group)
        
        stats_layout.addStretch()
        stats_widget.setLayout(stats_layout)
        return stats_widget
        
    def create_player_panel(self):
        """创建球员管理面板"""
        panel = QGroupBox("球员管理")
        panel_layout = QVBoxLayout()
        
        # 工具栏
        toolbar_layout = QHBoxLayout()
        
        self.refresh_players_button = QPushButton("刷新")
        self.refresh_players_button.clicked.connect(self.refresh_player_list)
        toolbar_layout.addWidget(self.refresh_players_button)
        
        self.merge_ids_button = QPushButton("合并ID")
        self.merge_ids_button.clicked.connect(self.merge_track_ids)
        toolbar_layout.addWidget(self.merge_ids_button)
        
        self.delete_track_button = QPushButton("删除轨迹")
        self.delete_track_button.clicked.connect(self.delete_track)
        toolbar_layout.addWidget(self.delete_track_button)
        
        toolbar_layout.addStretch()
        panel_layout.addLayout(toolbar_layout)
        
        # 球员列表
        self.player_table = QTableWidget()
        self.player_table.setColumnCount(6)
        self.player_table.setHorizontalHeaderLabels([
            "ID", "置信度", "出现帧数", "队伍", "状态", "操作"
        ])
        self.player_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.player_table.setAlternatingRowColors(True)
        self.player_table.itemSelectionChanged.connect(self.on_player_selected)
        panel_layout.addWidget(self.player_table)
        
        panel.setLayout(panel_layout)
        return panel
        
    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(200)
        self.status_bar.addPermanentWidget(self.progress_bar)
        
        # 坐标显示
        self.coords_label = QLabel("坐标: (0, 0)")
        self.status_bar.addPermanentWidget(self.coords_label)
        
    def create_dock_widgets(self):
        """创建停靠窗口"""
        # 标注工具面板
        self.annotation_dock = QDockWidget("标注工具", self)
        self.annotation_dock.setStyleSheet("QDockWidget { color: white; }")
        self.annotation_toolbar = AnnotationToolbar()
        self.annotation_dock.setWidget(self.annotation_toolbar)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.annotation_dock)
        
        # 日志面板
        self.log_dock = QDockWidget("操作日志", self)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_dock.setWidget(self.log_text)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)

    def create_keypoints_widgets(self):
        """创建停靠窗口"""
        # 标注工具面板
        self.keypoints_dock = QDockWidget("关键点", self)
        self.keypoints_dock.setStyleSheet("QDockWidget { color: white; }")
        self.keypoints_show = ImageViewer("C:\\Users\\yangj\\Desktop\\keypoints.png")
        self.keypoints_dock.setWidget(self.keypoints_show)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.keypoints_dock)
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖拽进入事件"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                event.acceptProposedAction()
                
    def dropEvent(self, event: QDropEvent):
        """拖拽放下事件"""
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if os.path.exists(file_path):
                self.load_video(file_path)
                
    def open_video(self):
        """打开视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)"
        )
        if file_path:
            self.load_video(file_path)
            self.set_playback_speed(getattr(self, "current_speed", 1.0))
            
    def open_image_sequence(self):
        """打开图片序列目录并加载"""
        directory = QFileDialog.getExistingDirectory(
            self, "选择图片序列目录", "",
            QFileDialog.Option.ShowDirsOnly
        )
        if directory:
            self.load_image_sequence(directory)
            
    def load_video(self, file_path: str):
        """加载视频文件"""
        try:
            self.current_video_path = file_path
            self.status_label.setText(f"正在加载视频: {os.path.basename(file_path)}")
            
            # 加载视频到播放器
            success = self.video_player.load_video(file_path)
            if success:
                self.total_frames = self.video_player.get_total_frames()
                self.progress_slider.setMaximum(self.total_frames - 1)
                self.frame_info_label.setText(f"帧: 0 / {self.total_frames}")
                
                # 启用控件
                self.enable_video_controls(True)
                self.detect_button.setEnabled(True)
                
                # 更新状态
                self.status_label.setText(f"已加载: {os.path.basename(file_path)}")
                self.log_message(f"成功加载视频: {file_path}")
                
                # 添加到最近文件列表
                self.add_recent_file(file_path)

                # 应用当前倍速
                self.set_playback_speed(getattr(self, "current_speed", 1.0))
            else:
                QMessageBox.warning(self, "警告", "无法加载视频文件")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载视频时出错: {str(e)}")
            self.log_message(f"加载视频错误: {str(e)}")
            
    def enable_video_controls(self, enabled: bool):
        """启用/禁用视频控制"""
        self.play_button.setEnabled(enabled)
        self.stop_button.setEnabled(enabled)
        self.prev_frame_button.setEnabled(enabled)
        self.next_frame_button.setEnabled(enabled)
        self.progress_slider.setEnabled(enabled)
        if hasattr(self, 'speed_button'):
            self.speed_button.setEnabled(enabled)

    def set_playback_speed(self, speed: float):
        """设置全局播放倍速。"""
        try:
            if speed <= 0:
                return
            self.current_speed = float(speed)
            if hasattr(self, 'speed_button') and self.speed_button:
                self.speed_button.setText(f"{speed:.2g}x")
            if hasattr(self, 'image_player') and self.image_player:
                if hasattr(self.image_player, 'set_playback_speed'):
                    self.image_player.set_playback_speed(speed)
                elif hasattr(self.image_player, 'set_fps'):
                    self.image_player.set_fps(getattr(self.image_player, 'fps', 25.0) * speed)
            if hasattr(self, 'video_player') and self.video_player:
                if hasattr(self.video_player, 'set_playback_speed'):
                    self.video_player.set_playback_speed(speed)
        except Exception as exc:
            self.log_message(f"设置倍速失败: {exc}")
        
    def toggle_play(self):
        """切换播放/暂停"""
        if self.is_playing:
            self.video_player.pause()
            self.play_button.setText("播放")
            self.is_playing = False
        else:
            self.video_player.play()
            self.play_button.setText("暂停")
            self.is_playing = True
            
    def stop_video(self):
        """停止视频"""
        self.video_player.stop()
        self.play_button.setText("播放")
        self.is_playing = False
        
    def previous_frame(self):
        """上一帧"""
        self.video_player.previous_frame()
        
    def next_frame(self):
        """下一帧"""
        self.video_player.next_frame()
        
    def seek_to_frame(self, frame_num: int):
        """跳转到指定帧"""
        self.video_player.seek_to_frame(frame_num)
        
    def on_frame_changed(self, frame_num: int):
        """帧变化回调"""
        self.current_frame = frame_num
        self.progress_slider.setValue(frame_num)
        self.frame_info_label.setText(f"帧: {frame_num} / {self.total_frames}")

        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.set_current_frame(frame_num)
            except Exception:
                pass
        
        # 更新时间显示
        if self.video_player.fps > 0:
            current_time = frame_num / self.video_player.fps
            total_time = self.total_frames / self.video_player.fps
            self.time_label.setText(f"{self.format_time(current_time)} / {self.format_time(total_time)}")
        
        # 更新坐标图和轨迹图
        self.update_visualizations(frame_num)

    def on_keypoints_lacking(self, frame_num: int):
        if self.keypoint_mode:
            self.stop_video()
            offset = self.video_player.paint_in_15frames(frame_num)
            print(offset)
            if offset:
                QMessageBox.warning(self, "关键点不足6个", f"已自动补足第 {frame_num + offset} 帧的关键点，若不满意请点击重画按钮")
            else:
                QMessageBox.warning(self, "关键点不足6个", f"15帧内无可补足关键点，请手动标注")
            self.redo_btn.setEnabled(True)

    def redo_keypoints(self):
        """不接受自动补全/画错"""
        if self.keypoint_mode:
            self.video_player.redo_keypoints_annotation()


    def undo_keypoints(self):
        """恢复自动补全"""
        if self.keypoint_mode:
            offset = self.video_player.undo_keypoints_annotation()
            if offset == 16:
                QMessageBox.information(self, "提示", "已有6个关键点，无须补全")

    def finish_keypoint_annotation(self):
        """完成关键点标注"""
        if self.keypoint_mode:
            self.video_player.finish_keypoints_annotation()
            QMessageBox.information(self, "提示", "已完成当前帧关键点标注")
            self.redo_btn.setEnabled(False)
            self.toggle_play()

    def quit_keypoint_annotation(self):
        """退出关键点标注"""
        if self.keypoint_mode:
            self.keypoint_mode = False
            self.video_player.act_keypoint_mode(False)
            self.outer_tab_widget.setCurrentIndex(0)
            self.quit_btn.setEnabled(False)
            self.undo_btn.setEnabled(False)
            self.annotate_btn.setEnabled(False)
            self.redo_btn.setEnabled(False)
            QMessageBox.information(self, "提示", "已退出关键点标注模式")
            if not self.is_playing:
                self.toggle_play()
        
    def update_visualizations(self, frame_num: int):
        """更新可视化组件"""
        # 更新坐标图
        if frame_num in self.detection_results:
            detections = self.detection_results[frame_num]
            self.coordinate_view.update_detections(detections, frame_num)
            
        # 更新轨迹图
        self.trajectory_view.update_trajectory(frame_num)
        
    def start_detection(self):
        """开始球员检测"""
        if not self.current_video_path:
            QMessageBox.warning(self, "警告", "请先加载视频文件")
            return
            
        try:
            self.status_label.setText("正在开始检测...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # 不确定进度
            
            # 调用API开始检测
            response = self.api_client.start_detection(self.current_video_path)
            if response and 'task_id' in response:
                self.detection_task_id = response['task_id']
                self.status_label.setText(f"检测任务已启动: {self.detection_task_id}")
                self.log_message(f"开始检测任务: {self.detection_task_id}")
                
                # 启动进度监控
                self.start_progress_monitoring()
            else:
                QMessageBox.warning(self, "警告", "启动检测任务失败")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"启动检测时出错: {str(e)}")
            self.log_message(f"启动检测错误: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            
    def stop_detection(self):
        """停止检测"""
        if hasattr(self, 'detection_task_id'):
            try:
                self.api_client.stop_detection(self.detection_task_id)
                self.status_label.setText("检测任务已停止")
                self.log_message(f"停止检测任务: {self.detection_task_id}")
            except Exception as e:
                self.log_message(f"停止检测时出错: {str(e)}")
                
    def start_progress_monitoring(self):
        """开始进度监控"""
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self.check_detection_progress)
        self.progress_timer.start(1000)  # 每秒检查一次
        
    def check_detection_progress(self):
        """检查检测进度"""
        try:
            progress = self.api_client.get_detection_progress(self.detection_task_id)
            if progress:
                status = progress.get('status', 'unknown')
                progress_percent = progress.get('progress', 0)
                
                if status == 'completed':
                    self.progress_timer.stop()
                    self.progress_bar.setVisible(False)
                    self.status_label.setText("检测完成")
                    self.load_detection_results()
                elif status == 'failed':
                    self.progress_timer.stop()
                    self.progress_bar.setVisible(False)
                    self.status_label.setText("检测失败")
                    QMessageBox.warning(self, "警告", "检测任务执行失败")
                else:
                    # 更新进度条
                    self.progress_bar.setRange(0, 100)
                    self.progress_bar.setValue(int(progress_percent))
                    self.status_label.setText(f"检测进度: {progress_percent:.1f}%")
                    
        except Exception as e:
            self.log_message(f"检查进度时出错: {str(e)}")
            
    def load_detection_results(self):
        """加载检测结果"""
        try:
            results = self.api_client.get_detection_results(self.detection_task_id)
            if results and 'detections' in results:
                # 处理检测结果
                self.process_detection_results(results['detections'])
                self.update_statistics(results.get('statistics', {}))
                self.refresh_player_list()
                
                self.status_label.setText("检测结果已加载")
                self.log_message("成功加载检测结果")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载检测结果时出错: {str(e)}")
            self.log_message(f"加载检测结果错误: {str(e)}")
            
    def process_detection_results(self, detections: List[Dict]):
        """处理检测结果数据"""
        self.detection_results.clear()
        self.player_infos.clear()
        
        for detection_data in detections:
            frame_id = detection_data['frame_id']
            frame_detections = []
            
            for det in detection_data['detections']:
                detection = DetectionResult(
                    track_id=det['track_id'],
                    frame_id=frame_id,
                    bbox=det['bbox'],
                    world_coords=det['world_coords'],
                    confidence=det['confidence'],
                    team_id=det.get('team_id'),
                    is_visible=det.get('is_visible', True)
                )
                frame_detections.append(detection)
                
                # 更新球员信息
                if det['track_id'] not in self.player_infos:
                    self.player_infos[det['track_id']] = PlayerInfo(
                        track_id=det['track_id'],
                        team_id=det.get('team_id'),
                        first_frame=frame_id,
                        last_frame=frame_id,
                        total_frames=1,
                        avg_confidence=det['confidence']
                    )
                else:
                    player_info = self.player_infos[det['track_id']]
                    player_info.last_frame = max(player_info.last_frame, frame_id)
                    player_info.total_frames += 1
                    # 更新平均置信度
                    total_conf = player_info.avg_confidence * (player_info.total_frames - 1) + det['confidence']
                    player_info.avg_confidence = total_conf / player_info.total_frames
                    
            self.detection_results[frame_id] = frame_detections
            
    def update_statistics(self, stats: Dict):
        """更新统计数据"""
        self.total_players_label.setText(str(stats.get('total_tracks', 0)))
        self.avg_confidence_label.setText(f"{stats.get('average_confidence', 0):.2f}")
        self.detection_rate_label.setText(f"{stats.get('detection_rate', 0):.2%}")
        
    def refresh_player_list(self):
        """刷新球员列表"""
        self.player_table.setRowCount(len(self.player_infos))
        
        for row, (track_id, player_info) in enumerate(self.player_infos.items()):
            # ID
            self.player_table.setItem(row, 0, QTableWidgetItem(str(track_id)))
            
            # 置信度
            self.player_table.setItem(row, 1, QTableWidgetItem(f"{player_info.avg_confidence:.2f}"))
            
            # 出现帧数
            self.player_table.setItem(row, 2, QTableWidgetItem(str(player_info.total_frames)))
            
            # 队伍
            team_text = f"队伍 {player_info.team_id}" if player_info.team_id else "未分类"
            self.player_table.setItem(row, 3, QTableWidgetItem(team_text))
            
            # 状态
            status = "活跃" if player_info.total_frames > 100 else "短暂出现"
            self.player_table.setItem(row, 4, QTableWidgetItem(status))
            
            # 操作按钮
            # 这里可以添加自定义的操作控件
            
    def on_player_selected(self):
        """球员选择事件"""
        selected_items = self.player_table.selectedItems()
        if selected_items:
            row = selected_items[0].row()
            track_id = int(self.player_table.item(row, 0).text())
            
            # 高亮显示选中球员的轨迹
            self.coordinate_view.highlight_track(track_id)
            self.trajectory_view.highlight_track(track_id)
            
    def on_annotation_added(self, x: int, y: int):
        """标注添加事件"""
        # 将像素坐标转换为世界坐标
        world_x, world_y = self.video_player.pixel_to_world_coords(x, y)
        
        # 在坐标图中显示红点
        self.coordinate_view.add_manual_annotation(world_x, world_y, self.current_frame)
        
        # 记录操作日志
        self.log_message(f"添加人工标注 - 帧:{self.current_frame}, 坐标:({world_x:.1f}, {world_y:.1f})")
        
    def merge_track_ids(self):
        """合并Track ID"""
        # 获取选中的行
        selected_rows = set()
        for item in self.player_table.selectedItems():
            selected_rows.add(item.row())
            
        if len(selected_rows) < 2:
            QMessageBox.warning(self, "警告", "请至少选择两个需要合并的球员")
            return
            
        # 获取选中的track_id
        track_ids = []
        for row in selected_rows:
            track_id = int(self.player_table.item(row, 0).text())
            track_ids.append(track_id)
            
        # 显示合并对话框
        from dialogs import MergeTracksDialog
        dialog = MergeTracksDialog(track_ids, self)
        if dialog.exec():
            # 执行合并操作
            merge_config = dialog.get_merge_config()
            self.perform_track_merge(merge_config)
            
    def perform_track_merge(self, merge_config: Dict):
        """执行轨迹合并"""
        try:
            response = self.api_client.merge_tracks(
                self.current_video_id,
                merge_config['source_id'],
                merge_config['target_id']
            )
            
            if response and response.get('status') == 'merged':
                QMessageBox.information(self, "成功", "轨迹合并成功")
                self.refresh_player_list()
                self.log_message(f"合并轨迹: {merge_config['source_id']} -> {merge_config['target_id']}")
            else:
                QMessageBox.warning(self, "警告", "轨迹合并失败")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"合并轨迹时出错: {str(e)}")
            self.log_message(f"合并轨迹错误: {str(e)}")
            
    def delete_track(self):
        """删除轨迹"""
        selected_items = self.player_table.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要删除的球员")
            return
            
        row = selected_items[0].row()
        track_id = int(self.player_table.item(row, 0).text())
        
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除球员 {track_id} 的所有检测结果吗？\n此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            try:
                response = self.api_client.delete_track(self.current_video_id, track_id)
                if response and response.get('status') == 'deleted':
                    QMessageBox.information(self, "成功", "轨迹删除成功")
                    self.refresh_player_list()
                    self.log_message(f"删除轨迹: {track_id}")
                else:
                    QMessageBox.warning(self, "警告", "轨迹删除失败")
                    
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除轨迹时出错: {str(e)}")
                self.log_message(f"删除轨迹错误: {str(e)}")
                
    def toggle_coordinate_view(self, checked: bool):
        """切换坐标视图显示"""
        if hasattr(self, 'coordinate_view'):
            self.coordinate_view.setVisible(checked)
            
    def toggle_trajectory_view(self, checked: bool):
        """切换轨迹视图显示"""
        if hasattr(self, 'trajectory_view'):
            self.trajectory_view.setVisible(checked)
            
    def toggle_player_management(self, checked: bool):
        """切换球员管理面板显示"""
        if hasattr(self, 'player_panel'):
            self.player_panel.setVisible(checked)
            
    def format_time(self, seconds: float) -> str:
        """格式化时间显示"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
        
    def log_message(self, message: str):
        """记录操作日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        
    def update_recent_files(self):
        """更新最近文件列表"""
        # 这里可以实现最近文件功能
        pass
        
    def add_recent_file(self, file_path: str):
        """添加到最近文件列表"""
        # 这里可以实现添加到最近文件列表
        pass
        
    def undo_action(self):
        """撤销操作"""
        # 实现撤销功能
        self.log_message("撤销操作")
        
    def redo_action(self):
        """重做操作"""
        # 实现重做功能
        self.log_message("重做操作")
        
    def export_data(self):
        """导出分析数据"""
        # 实现数据导出功能
        pass
        
    def show_detection_settings(self):
        """显示检测设置对话框"""
        # 实现检测设置对话框
        pass
        
    def show_calibration_dialog(self):
        """显示场地校准对话框"""
        # 实现场地校准对话框
        pass
        
    def show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self, "关于",
            "足球比赛视频分析工具 v1.0\n\n"
            "基于PyQt6的现代化视频分析界面\n"
            "支持球员检测、轨迹分析、人工标注等功能"
        )
        
    def closeEvent(self, event):
        """关闭事件"""
        if hasattr(self, 'image_player') and self.image_player and self.image_player.has_manual_annotations_pending():
            reply = QMessageBox.question(
                self, "保存修改",
                "检测数据有新的人工标注，是否保存到JSON文件？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
            )

            if reply == QMessageBox.StandardButton.Yes:
                success = self.image_player.save_changes_to_json()
                if not success:
                    QMessageBox.warning(self, "警告", "保存检测数据失败")
            elif reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
        # 清理资源
        if hasattr(self, 'progress_timer'):
            self.progress_timer.stop()
        # 停止 image_player 的后台预加载线程（如有）
        if hasattr(self, 'image_player') and self.image_player:
            try:
                if hasattr(self.image_player, 'shutdown_preloader'):
                    self.image_player.shutdown_preloader()
            except Exception:
                pass
            
        event.accept()    
    
    def save_detections(self):
        """手动保存检测数据"""
        if hasattr(self, 'image_player') and self.image_player:
            if not self.image_player.has_manual_annotations_pending():
                QMessageBox.information(self, "提示", "没有新的人工标注需要保存")
                return
            success = self.image_player.save_changes_to_json()
            if success:
                QMessageBox.information(self, "成功", "检测数据已保存")
            else:
                QMessageBox.warning(self, "警告", "保存检测数据失败")
        else:
            QMessageBox.information(self, "提示", "没有可保存的检测数据")
    
    
    
    
        
    def save_settings(self):
        """保存应用设置"""
        # 这里可以实现设置保存功能
        pass


# 在 MainWindow 类中添加以下方法

    

    def show_image_frame(self, frame_num: int):
        """将图片序列帧显示交给 VideoPlayerWidget 处理（使用其缩放/绘制逻辑）。"""
        if hasattr(self, 'video_player') and self.video_player:
            # VideoPlayerWidget 实现了 show_image_frame 和 scale_frame
            try:
                self.video_player.show_image_frame(frame_num)
            except Exception as e:
                # 记录错误到日志面板
                self.log_message(f"显示图片帧出错: {e}")
        else:
            self.log_message("未找到 video_player，无法显示图片帧")
            
        if hasattr(self, 'image_player') and self.image_player:
            self.video_player.show_image_frame(frame_num)
            
def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    # 设置应用属性
    app.setApplicationName("足球比赛视频分析工具")
    app.setOrganizationName("SportsAnalysis")
    image_dir = "E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1"
    # 创建主窗口
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()