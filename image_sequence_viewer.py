#!/usr/bin/env python3
"""
独立的图片序列查看器窗口
支持缩放、标注、删除功能
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QToolBar, QMenuBar, QStatusBar,
    QFileDialog, QMessageBox, QSplitter, QGroupBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QFrame, QProgressBar, QSpinBox,
    QCheckBox, QComboBox, QTextEdit, QDockWidget, QToolButton,
    QMenu, QButtonGroup, QRadioButton, QLineEdit, QFormLayout,
    QSizePolicy, QInputDialog
)
from PyQt6.QtGui import (
    QImage, QPixmap, QIcon, QKeySequence, QAction,
    QPalette, QColor, QFont, QPainter, QPen, QBrush,
    QCursor, QDragEnterEvent, QDropEvent
)

from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QPoint, QRect, QSize
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QBrush, QColor, QFont,
    QCursor, QKeySequence, QWheelEvent, QMouseEvent
)

from image_sequence_player import ImageSequencePlayer
from automatic_pause import AutomaticPauseController
from video_player import VideoPlayerWidget
from data_models import DetectionData, DetectionDataLoader
from track_id_manager import TrackIdManagerDialog
from soccer_field import SoccerFieldDock


class ImageSequenceViewer(QMainWindow):
    """独立的图片序列查看器窗口"""
    
    closed = pyqtSignal()  # 窗口关闭信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 窗口属性
        self.setWindowTitle("图片序列查看器")
        self.setGeometry(200, 200, 1200, 800)
        self.setMinimumSize(800, 600)
        
        # 播放器
        self.image_player: Optional[ImageSequencePlayer] = None
        self.current_frame = 0
        self.auto_pause_controller: Optional[AutomaticPauseController] = None
        self._last_locked_track: Optional[str] = None
        self.current_speed = 1.0
        
        # 工具状态
        self.current_tool = "select"
        self.scale_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.is_panning = False
        self.last_pan_point = QPoint()
        
        # 标注相关
        self.add_annotation_mode = False
        self.annotation_start_pos = None
        self.selected_detection = None
        self.last_manual_track_id: str = ""
        self._last_annotation_use_sam: bool = True
        self._last_delete_all: bool = True

        self.keypoint_mode = False

        # Track ID 管理对话框引用
        self.track_manager_dialog: Optional[TrackIdManagerDialog] = None
        self.track_manager_dock: Optional[QDockWidget] = None
        self.soccer_field_dock: Optional[SoccerFieldDock] = None
        
        # 初始化UI
        self.init_ui()
        
    def init_ui(self):
        """初始化UI"""
        # 创建菜单栏
        self.create_menu_bar()
        
        # 创建工具栏
        self.create_toolbar()
        
        # 创建中央部件
        self.create_central_widget()
        
        # 创建状态栏
        self.create_status_bar()
        
    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu('文件(&F)')
        
        # 加载图片序列
        load_action = QAction('加载图片序列...', self)
        load_action.setShortcut(QKeySequence('Ctrl+O'))
        load_action.triggered.connect(self.load_image_sequence)
        file_menu.addAction(load_action)
        
        # 加载检测数据
        load_detections_action = QAction('加载检测数据...', self)
        load_detections_action.setShortcut(QKeySequence('Ctrl+D'))
        load_detections_action.triggered.connect(self.load_detection_data)
        file_menu.addAction(load_detections_action)
        
        file_menu.addSeparator()
        
        # 保存检测数据
        save_action = QAction('保存检测数据', self)
        save_action.setShortcut(QKeySequence('Ctrl+S'))
        save_action.triggered.connect(self.save_detections)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        # 退出
        exit_action = QAction('退出', self)
        exit_action.setShortcut(QKeySequence('Ctrl+Q'))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 视图菜单
        view_menu = menubar.addMenu('视图(&V)')
        
        # 缩放选项
        zoom_in_action = QAction('放大', self)
        zoom_in_action.setShortcut(QKeySequence('Ctrl++'))
        zoom_in_action.triggered.connect(self.zoom_in)
        view_menu.addAction(zoom_in_action)
        
        zoom_out_action = QAction('缩小', self)
        zoom_out_action.setShortcut(QKeySequence('Ctrl+-'))
        zoom_out_action.triggered.connect(self.zoom_out)
        view_menu.addAction(zoom_out_action)
        
        fit_window_action = QAction('适应窗口', self)
        fit_window_action.setShortcut(QKeySequence('Ctrl+F'))
        fit_window_action.triggered.connect(self.fit_to_window)
        view_menu.addAction(fit_window_action)
        
        # 工具菜单
        tools_menu = menubar.addMenu('工具(&T)')
        
        # 选择工具
        select_tool_action = QAction('选择工具', self)
        select_tool_action.setShortcut(QKeySequence('S'))
        select_tool_action.triggered.connect(lambda: self.set_tool("select"))
        tools_menu.addAction(select_tool_action)
        
        # 添加标注工具
        add_tool_action = QAction('添加标注工具', self)
        add_tool_action.setShortcut(QKeySequence('A'))
        add_tool_action.triggered.connect(lambda: self.set_tool("add"))
        tools_menu.addAction(add_tool_action)
        
        # 删除工具
        delete_tool_action = QAction('删除工具', self)
        delete_tool_action.setShortcut(QKeySequence('D'))
        delete_tool_action.triggered.connect(lambda: self.set_tool("delete"))
        tools_menu.addAction(delete_tool_action)
        
    def create_toolbar(self):
        """创建工具栏"""
        toolbar = QToolBar()
        self.addToolBar(toolbar)
        
        # 播放控制
        self.play_button = QPushButton("播放")
        self.play_button.clicked.connect(self.toggle_play)
        toolbar.addWidget(self.play_button)
        
        self.stop_button = QPushButton("停止")
        self.stop_button.clicked.connect(self.stop)
        toolbar.addWidget(self.stop_button)
        
        toolbar.addSeparator()
        
        # 帧导航
        self.prev_frame_button = QPushButton("上一帧")
        self.prev_frame_button.clicked.connect(self.previous_frame)
        toolbar.addWidget(self.prev_frame_button)
        
        self.next_frame_button = QPushButton("下一帧")
        self.next_frame_button.clicked.connect(self.next_frame)
        toolbar.addWidget(self.next_frame_button)
        
        toolbar.addSeparator()

        self.track_manager_button = QPushButton("Track ID管理")
        self.track_manager_button.clicked.connect(self.open_track_manager_dialog)
        self.track_manager_button.setEnabled(False)
        toolbar.addWidget(self.track_manager_button)

        self.soccer_field_button = QPushButton("球员坐标图")
        self.soccer_field_button.setCheckable(True)
        self.soccer_field_button.toggled.connect(self.toggle_soccer_field_panel)
        self.soccer_field_button.setEnabled(False)
        toolbar.addWidget(self.soccer_field_button)

        toolbar.addSeparator()
        
        # 工具按钮组
        self.tool_group = QButtonGroup()
        self.tool_group.setExclusive(True)
        
        # 选择工具
        self.select_tool = QPushButton("选择")
        self.select_tool.setCheckable(True)
        self.select_tool.setChecked(True)
        self.select_tool.clicked.connect(lambda: self.set_tool("select"))
        self.tool_group.addButton(self.select_tool)
        toolbar.addWidget(self.select_tool)
        
        # 添加标注工具
        self.add_tool = QPushButton("添加标注")
        self.add_tool.setCheckable(True)
        self.add_tool.clicked.connect(lambda: self.set_tool("add"))
        self.tool_group.addButton(self.add_tool)
        toolbar.addWidget(self.add_tool)
        

        # 删除关键点（来自 saved_image_data.json）按钮 - 切换到点击删除已保存关键点的模式
        self.delete_saved_point_button = QPushButton("删除关键点")
        self.delete_saved_point_button.setCheckable(True)
        def _toggle_delete_saved_point(checked: bool):
            # 将模式传递给 video player (player_widget)
            self.delete_saved_point_button.setChecked(checked)
            if hasattr(self, 'player_widget') and self.player_widget:
                self.player_widget.delete_saved_point_mode = checked
                # provide visual cue via cursor
                if checked:
                    self.player_widget.setCursor(QCursor(Qt.CursorShape.CrossCursor))
                else:
                    self.player_widget.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

        self.delete_saved_point_button.clicked.connect(_toggle_delete_saved_point)
        # toolbar.addWidget(self.delete_saved_point_button)
        # # 编辑关键点（移动已保存关键点）按钮 - 切换到编辑已保存关键点的位置模式
        # self.edit_saved_point_button = QPushButton("编辑关键点")
        # self.edit_saved_point_button.setCheckable(True)
        # def _toggle_edit_saved_point(checked: bool):
        #     self.edit_saved_point_button.setChecked(checked)
        #     if hasattr(self, 'player_widget') and self.player_widget:
        #         self.player_widget.edit_saved_point_mode = checked
        #         if checked:
        #             self.player_widget.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        #         else:
        #             self.player_widget.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

        # self.edit_saved_point_button.clicked.connect(_toggle_edit_saved_point)
        # toolbar.addWidget(self.edit_saved_point_button)

        self.add_saved_point_button = QPushButton("关键点标注")
        self.add_saved_point_button.setCheckable(True)
        def _toggle_add_saved_point(checked: bool):
            self.add_saved_point_button.setChecked(checked)
            if hasattr(self, 'player_widget') and self.player_widget:
                self.player_widget.add_saved_point_mode = checked
                if checked:
                    self.player_widget.setCursor(QCursor(Qt.CursorShape.CrossCursor))
                else:
                    self.player_widget.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

        self.add_saved_point_button.clicked.connect(self.toggle_keypoints_mode)
        toolbar.addWidget(self.add_saved_point_button)

        self.keypoint_combo = QComboBox()
        self.keypoint_combo.addItems(["完成标注", "恢复补全", "重画", "退出"])
        toolbar.addWidget(self.keypoint_combo)

        # 按钮
        self.keypoint_btn = QPushButton("执行")
        # 直接在连接时使用lambda判断
        self.keypoint_btn.clicked.connect(lambda: self.keypoint_func())
        self.keypoint_btn.setEnabled(False)
        self.keypoint_btn.setCheckable(True)
        toolbar.addWidget(self.keypoint_btn)

        # 删除工具
        self.delete_tool = QPushButton("删除")
        self.delete_tool.setCheckable(True)
        self.delete_tool.clicked.connect(lambda: self.set_tool("delete"))
        self.tool_group.addButton(self.delete_tool)
        toolbar.addWidget(self.delete_tool)
        
        toolbar.addSeparator()
        
        # 缩放控制
        toolbar.addWidget(QLabel("缩放:"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(10, 500)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.on_zoom_changed)
        toolbar.addWidget(self.zoom_slider)
        
        self.zoom_label = QLabel("100%")
        toolbar.addWidget(self.zoom_label)
        
    def create_central_widget(self):
        """创建中央部件"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout()
        
        # 使用 VideoPlayerWidget 作为显示与交互组件
        self.player_widget = VideoPlayerWidget()
        self.player_widget.setMinimumSize(400, 300)
        # 兼容旧代码路径：将 image_display 指向 player_widget
        self.image_display = self.player_widget
        self.player_widget.keypoints_lacking.connect(self.on_keypoints_lacking)
        main_layout.addWidget(self.player_widget, stretch=1)
        
        # 控制面板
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
        
        main_layout.addLayout(control_layout)
        
        central_widget.setLayout(main_layout)
        
    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label)
        
        # 坐标显示
        self.coords_label = QLabel("坐标: (0, 0)")
        self.status_bar.addPermanentWidget(self.coords_label)
        
        # 缩放显示
        self.zoom_status_label = QLabel("缩放: 100%")
        self.status_bar.addPermanentWidget(self.zoom_status_label)
        
    def load_image_sequence(self):
        """加载图片序列"""
        directory = QFileDialog.getExistingDirectory(
            self, "选择图片序列目录", "",
            QFileDialog.Option.ShowDirsOnly
        )
        
        if directory:
            try:
                if hasattr(self, 'track_manager_button') and self.track_manager_button:
                    self.track_manager_button.setEnabled(False)
                if hasattr(self, 'soccer_field_button') and self.soccer_field_button:
                    self.soccer_field_button.setEnabled(False)
                if self.track_manager_dialog:
                    try:
                        self.track_manager_dialog.close()
                    except Exception:
                        pass
                    self.track_manager_dialog = None

                base_dir = Path(directory)

                detection_json = None
                detection_candidates = [
                    Path("E:\\Git_file\\pyqt6_test\\data\\results\\state_1min\\saved_data.json"),
                    base_dir.parent / "saved_data.json",
                    base_dir / "saved_data.json"
                ]
                for candidate in detection_candidates:
                    if candidate and candidate.exists():
                        detection_json = str(candidate)
                        print(f"ImageSequenceViewer: 使用检测数据 {detection_json}")
                        break

                tracking_json = None
                tracking_candidates = [
                    Path("E:\\Git_file\\sam2\\tmp\\sam2_tracking_results\\tracking_result_20251202_164540_frame120_obj1001.json"),
                    base_dir.parent / "tracking_result.json",
                    base_dir / "tracking_result.json"
                ]
                for candidate in tracking_candidates:
                    if candidate and candidate.exists():
                        tracking_json = str(candidate)
                        print(f"ImageSequenceViewer: 使用跟踪数据 {tracking_json}")
                        break

                # 如果未显式找到，则尝试在默认目录中选择最新的 tracking 结果
                if tracking_json is None:
                    try:
                        tracking_dir = Path("E:/Git_file/sam2/tmp/sam2_tracking_results")
                        if tracking_dir.exists():
                            latest = max(
                                tracking_dir.glob("tracking_result*.json"),
                                key=lambda p: p.stat().st_mtime,
                                default=None
                            )
                            if latest:
                                tracking_json = str(latest)
                                print(f"ImageSequenceViewer: 使用最新跟踪数据 {tracking_json}")
                    except Exception:
                        tracking_json = None

                self.image_player = ImageSequencePlayer(
                    directory,
                    fps=25.0,
                    detection_json=detection_json,
                    tracking_json=tracking_json
                )
                self.setup_player()
                self.status_label.setText(f"已加载图片序列: {Path(directory).name}")

            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载图片序列失败: {str(e)}")
                if hasattr(self, 'track_manager_button') and self.track_manager_button:
                    self.track_manager_button.setEnabled(False)
                
    def load_detection_data(self):
        """加载检测数据"""
        if not self.image_player:
            QMessageBox.warning(self, "警告", "请先加载图片序列")
            return
            
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择检测数据文件", "",
            "JSON文件 (*.json);;所有文件 (*)"
        )
        
        if file_path:
            try:
                self.image_player.detection_data = DetectionDataLoader.load_from_json(file_path)
                self.image_player.original_detection_data = self.image_player._copy_detection_data(self.image_player.detection_data)
                self.image_player.detection_json_path = file_path
                
                total_detections = sum(len(detections) for detections in self.image_player.detection_data.values())
                self.status_label.setText(f"已加载检测数据: {len(self.image_player.detection_data)} 帧，{total_detections} 个检测框")
                
                # 刷新显示
                self.show_current_frame()
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载检测数据失败: {str(e)}")
                
    def open_track_manager_dialog(self):
        """在同一窗口内显示 Track ID 管理器（停靠面板）。"""
        if not self.image_player:
            QMessageBox.information(self, "提示", "请先加载图片序列")
            return

        dock = self._ensure_track_manager_dock()
        if not dock:
            return

        try:
            dock.show()
            dock.raise_()
        except Exception:
            pass

        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.set_current_frame(self.current_frame)
            except Exception:
                pass
        print("ImageSequenceViewer: Track ID 管理面板已打开")

    def toggle_soccer_field_panel(self, checked: bool):
        """显示或关闭球员坐标图停靠面板。"""
        if checked:
            if not self.image_player:
                QMessageBox.information(self, "提示", "请先加载图片序列")
                self._set_soccer_field_button_checked(False)
                return
            dock = self._ensure_soccer_field_dock()
            dock.set_image_player(self.image_player)
            dock.show()
            dock.raise_()
        else:
            self._close_soccer_field_dock()

    def _ensure_soccer_field_dock(self) -> SoccerFieldDock:
        if self.soccer_field_dock is None:
            dock = SoccerFieldDock(self)
            dock.dock_closed.connect(self._on_soccer_field_dock_closed)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.soccer_field_dock = dock
        return self.soccer_field_dock

    def _close_soccer_field_dock(self) -> None:
        if self.soccer_field_dock is not None:
            try:
                self.soccer_field_dock.close()
            except Exception:
                pass

    def _on_soccer_field_dock_closed(self) -> None:
        self.soccer_field_dock = None
        self._set_soccer_field_button_checked(False)

    def _set_soccer_field_button_checked(self, checked: bool) -> None:
        if hasattr(self, 'soccer_field_button') and self.soccer_field_button:
            block = self.soccer_field_button.blockSignals(True)
            self.soccer_field_button.setChecked(checked)
            self.soccer_field_button.blockSignals(block)

    def _ensure_track_manager_dock(self) -> Optional[QDockWidget]:
        """创建或返回 Track ID 管理停靠面板。"""
        if self.track_manager_dock is not None:
            return self.track_manager_dock

        if not self.image_player:
            return None

        def jump_to(frame_idx: int) -> None:
            self.seek_to_frame(frame_idx)

        def refresh_current_frame() -> None:
            self.show_current_frame()

        try:
            manager_widget = TrackIdManagerDialog(
                image_player=self.image_player,
                jump_callback=jump_to,
                refresh_callback=refresh_current_frame,
                lock_callback=self._lock_track_id,
                parent=self,
            )
            manager_widget.set_current_frame(self.current_frame)

            dock = QDockWidget("Track ID 管理", self)
            dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
            dock.setWidget(manager_widget)
            dock.visibilityChanged.connect(self._on_track_manager_visibility_changed)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

            self.track_manager_dialog = manager_widget
            self.track_manager_dock = dock
            return dock
        except Exception:
            self.track_manager_dialog = None
            self.track_manager_dock = None
            return None

    def _on_track_manager_visibility_changed(self, visible: bool) -> None:
        """停靠面板关闭时清理引用。"""
        if not visible:
            # 保留 dock 以便再次显示，但刷新指针
            pass

    def setup_player(self):
        """设置播放器"""
        if not self.image_player:
            return
            
        # 将 ImageSequencePlayer 挂载到 VideoPlayerWidget，由其负责显示/交互
        try:
            self.player_widget.set_image_player(self.image_player)
        except Exception:
            pass

        # 初始化自动暂停控制器，便于锁定 track 进行缺失监控
        try:
            self.auto_pause_controller = AutomaticPauseController(
                self.image_player,
                self.player_widget,
                parent=self,
                logger=self._log_auto_pause,
            )
            if self._last_locked_track:
                self.auto_pause_controller.lock_target(self._last_locked_track, enable=True)
        except Exception:
            self.auto_pause_controller = None
        
        self.total_frames = self.image_player.get_total_frames()
        self.progress_slider.setMaximum(self.total_frames - 1)
        self.progress_slider.setEnabled(True)
        self.frame_info_label.setText(f"帧: 0 / {self.total_frames}")
        
        # 连接信号
        self.image_player.frame_changed.connect(self.on_frame_changed)

        # 应用当前倍速
        try:
            self.set_playback_speed(getattr(self, "current_speed", 1.0))
        except Exception:
            pass
        
        if hasattr(self, 'track_manager_button') and self.track_manager_button:
            self.track_manager_button.setEnabled(True)
        if hasattr(self, 'soccer_field_button') and self.soccer_field_button:
            self.soccer_field_button.setEnabled(True)
        if self.soccer_field_dock:
            self.soccer_field_dock.set_image_player(self.image_player)
        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.image_player = self.image_player
                self.track_manager_dialog.populate_tracks(focus_frame=self.current_frame)
            except Exception:
                pass

        # 显示第一帧
        self.show_current_frame()
        
    def show_current_frame(self):
        """显示当前帧"""
        if not self.image_player:
            return
            
        frame = self.image_player.load_image(self.current_frame)
        if frame is not None:
            # 获取检测数据
            detections = self.image_player.get_detections_for_frame(self.current_frame)
            tracking_detections: List[Dict] = []
            try:
                tracking_detections = self.image_player.get_tracking_for_frame(self.current_frame)
            except AttributeError:
                tracking_detections = []
            
            # 缩放图片
            scaled_frame = self.scale_frame(frame)
            
            # 在图片上绘制检测框
            if detections:
                scaled_frame = self.draw_detections_on_frame(scaled_frame, detections, color=(0, 0, 255), label_prefix="S")
            if tracking_detections:
                scaled_frame = self.draw_detections_on_frame(scaled_frame, tracking_detections, color=(255, 0, 0), label_prefix="T")
            
            # 转换为QImage
            height, width, channel = scaled_frame.shape
            bytes_per_line = channel * width
            qimage = QImage(scaled_frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            
            # 显示图片：改为委托 VideoPlayerWidget 按内部缩放策略绘制
            try:
                self.player_widget.show_image_frame(self.current_frame)
            except Exception:
                # 回退：直接使用 QImage 显示
                pixmap = QPixmap.fromImage(qimage)
                self.image_display.setPixmap(pixmap)
            
            # 更新状态
            self.update_status()
            
    def scale_frame(self, frame: np.ndarray) -> np.ndarray:
        """缩放帧到显示尺寸"""
        new_width = int(frame.shape[1] * self.scale_factor)
        new_height = int(frame.shape[0] * self.scale_factor)
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
    def draw_detections_on_frame(
        self,
        frame: np.ndarray,
        detections: List[DetectionData],
        color: Optional[Tuple[int, int, int]] = None,
        label_prefix: str = "ID",
        thickness: Optional[int] = None,
    ) -> np.ndarray:
        """在帧上绘制检测框"""
        frame_with_boxes = frame.copy()

        default_color = (255, 0, 0) if self.current_tool == "delete" else (0, 255, 0)
        box_color = color if color is not None else default_color
        line_thickness = thickness if thickness is not None else (3 if (color is None and self.current_tool == "delete") else 2)

        for detection in detections:
            bbox = None
            conf = 0.0
            cat = 0
            track_id = None

            if isinstance(detection, dict):
                bbox = detection.get('bbox') or detection.get('bbox_ltwh')
                conf = detection.get('confidence', detection.get('bbox_conf', 0.0))
                cat = detection.get('category_id', detection.get('class', 0))
                track_id = detection.get('track_id', detection.get('id', detection.get('trackId', detection.get('track'))))
            else:
                bbox = getattr(detection, 'bbox_ltwh', None) or getattr(detection, 'bbox', None)
                conf = getattr(detection, 'bbox_conf', getattr(detection, 'confidence', 0.0))
                cat = getattr(detection, 'category_id', getattr(detection, 'class', 0))
                track_id = getattr(detection, 'track_id', None)

            if not bbox or len(bbox) < 4:
                continue

            try:
                left, top, width, height = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            except Exception:
                continue

            x1, y1 = int(left * self.scale_factor), int(top * self.scale_factor)
            x2, y2 = int((left + width) * self.scale_factor), int((top + height) * self.scale_factor)

            h, w = frame_with_boxes.shape[:2]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), box_color, line_thickness)

            try:
                conf_val = float(conf)
            except Exception:
                conf_val = 0.0

            label_id = track_id if track_id is not None else cat
            try:
                label_id = int(label_id)
            except Exception:
                pass

            label = f"{label_prefix}:{label_id} {conf_val:.2f}"
            cv2.putText(frame_with_boxes, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

        return frame_with_boxes
        
    def handle_mouse_press(self, event: QMouseEvent):
        """处理鼠标按下事件"""
        if not self.image_player:
            return
            
        pos = event.pos()
        
        if self.current_tool == "add":
            if event.button() == Qt.MouseButton.LeftButton:
                self.start_add_annotation(pos)
        elif self.current_tool == "delete":
            self.handle_delete_click(pos)
            
    def handle_mouse_move(self, event: QMouseEvent):
        """处理鼠标移动事件"""
        if self.current_tool == "add" and hasattr(self, 'annotation_start_pos') and self.annotation_start_pos:
            self.update_add_annotation(event.pos())
        elif self.current_tool == "select" and self.is_panning:
            self.pan_image(event.pos())
            
        # 更新坐标显示
        self.coords_label.setText(f"坐标: ({event.pos().x()}, {event.pos().y()})")
        
    def handle_mouse_release(self, event: QMouseEvent):
        """处理鼠标释放事件"""
        if self.current_tool == "add" and hasattr(self, 'annotation_start_pos') and self.annotation_start_pos:
            self.finish_add_annotation(event.pos())
        elif self.current_tool == "select":
            self.is_panning = False
            
    def handle_wheel_event(self, event: QWheelEvent):
        """处理滚轮事件"""
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()
            
    def start_add_annotation(self, pos: QPoint):
        """开始添加标注"""
        self.annotation_start_pos = pos
        print(f"开始添加标注: 位置({pos.x()}, {pos.y()})")
    
    def use_sam2_track(self,track_id:int):
        """使用 SAM2 跟踪 ID"""
        pass 
        
    def update_add_annotation(self, pos: QPoint):
        """更新添加标注"""
        if self.annotation_start_pos:
            # 这里可以添加临时绘制逻辑
            pass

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

    def _prompt_annotation_mode(self) -> Optional[bool]:
        """选择单帧添加还是利用 SAM 添加，返回 True 表示使用 SAM。"""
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
            x = min(self.annotation_start_pos.x(), pos.x())
            y = min(self.annotation_start_pos.y(), pos.y())
            width = abs(pos.x() - self.annotation_start_pos.x())
            height = abs(pos.y() - self.annotation_start_pos.y())
            
            if width > 10 and height > 10:
                # 转换回原始图片坐标
                orig_x = int(x / self.scale_factor)
                orig_y = int(y / self.scale_factor)
                orig_width = int(width / self.scale_factor)
                orig_height = int(height / self.scale_factor)
                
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
                        orig_x,
                        orig_y,
                        orig_width,
                        orig_height,
                        track_id=track_id,
                        use_sam=use_sam
                    )

                    if detection:
                        self.show_current_frame()
                        mode_text = "利用SAM" if use_sam else "单帧"
                        print(f"完成添加标注: 帧{self.current_frame}, bbox={detection.bbox_ltwh}, track_id={track_id}, 模式={mode_text}")
            
            self.annotation_start_pos = None
            
    def handle_delete_click(self, pos: QPoint):
        """处理删除点击"""
        detection_index = self.find_detection_at_position(pos)
        if detection_index is not None:
            delete_all = self._prompt_delete_mode()
            if delete_all is None:
                print("取消删除：未选择删除范围")
                return
            success = self.image_player.delete_detection(
                self.current_frame,
                detection_index,
                delete_all_frames=delete_all
            )
            if success:
                self.show_current_frame()
                mode_text = "全部帧" if delete_all else "单帧"
                print(f"已删除检测框: 帧{self.current_frame}, 索引{detection_index}, 模式={mode_text}")
                
    def find_detection_at_position(self, pos: QPoint) -> Optional[int]:
        """查找指定位置的检测框索引"""
        if not self.image_player:
            return None

        detections = self.image_player.get_detections_for_frame(self.current_frame)
        for i, detection in enumerate(detections):
            bbox = None
            if isinstance(detection, dict):
                bbox = detection.get('bbox') or detection.get('bbox_ltwh')
            else:
                bbox = getattr(detection, 'bbox_ltwh', None) or getattr(detection, 'bbox', None)

            if not bbox or len(bbox) < 4:
                continue

            try:
                left, top, width, height = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            except Exception:
                continue

            disp_left = int(left * self.scale_factor)
            disp_top = int(top * self.scale_factor)
            disp_width = int(width * self.scale_factor)
            disp_height = int(height * self.scale_factor)

            if (disp_left <= pos.x() <= disp_left + disp_width and
                    disp_top <= pos.y() <= disp_top + disp_height):
                return i
        return None
        
    def set_tool(self, tool: str):
        """设置当前工具"""
        self.current_tool = tool
        # 同步到 VideoPlayerWidget，让其处理点击/拖拽交互
        try:
            self.player_widget.set_current_tool(tool)
        except Exception:
            pass
        
        # 更新按钮状态
        if tool == "select":
            self.select_tool.setChecked(True)
        elif tool == "add":
            self.add_tool.setChecked(True)
        elif tool == "delete":
            self.delete_tool.setChecked(True)
            
        # 鼠标光标由 VideoPlayerWidget 内部处理
            
        self.status_label.setText(f"当前工具: {tool}")
        print(f"设置工具: {tool}")

    def toggle_keypoints_mode(self):
        self.seek_to_frame(0)
        self.player_widget.act_keypoint_mode(True)
        self.keypoint_mode = True
        self.keypoint_btn.setEnabled(True)
        if not self.image_player.is_playing:
            self.player_widget.play()
            self.play_button.setText("暂停")
            self.image_player.is_playing = True
        
    def toggle_play(self):
        """切换播放/暂停"""
        if self.image_player:
            if self.image_player.is_playing:
                self.image_player.pause()
                self.play_button.setText("播放")
            else:
                self.image_player.play()
                self.play_button.setText("暂停")

    def pause(self):
        """停止播放"""
        if self.image_player:
            self.image_player.pause()
            self.play_button.setText("播放")
                
    def stop(self):
        """停止播放"""
        if self.image_player:
            self.image_player.stop()
            self.play_button.setText("播放")

    def _lock_track_id(self, track_id: str) -> None:
        """锁定指定 track_id，播放时若缺失自动暂停并提示标注。"""
        if not track_id or not self.image_player or not self.player_widget:
            return
        if not self.auto_pause_controller:
            try:
                self.auto_pause_controller = AutomaticPauseController(
                    self.image_player,
                    self.player_widget,
                    parent=self,
                    logger=self._log_auto_pause,
                )
            except Exception:
                self.auto_pause_controller = None
        if self.auto_pause_controller:
            self._last_locked_track = track_id
            self.auto_pause_controller.lock_target(track_id, enable=True)
            self.status_label.setText(f"已锁定 Track {track_id}，播放时监控缺失")

    def set_playback_speed(self, speed: float) -> None:
        """设置播放倍速，更新播放器与按钮。"""
        try:
            if speed <= 0:
                return
            self.current_speed = float(speed)
            if hasattr(self, 'speed_button') and self.speed_button:
                self.speed_button.setText(f"{speed:.2g}x")
            if self.image_player and hasattr(self.image_player, "set_playback_speed"):
                self.image_player.set_playback_speed(self.current_speed)
            if hasattr(self, "player_widget") and self.player_widget and hasattr(self.player_widget, "set_playback_speed"):
                self.player_widget.set_playback_speed(self.current_speed)
        except Exception:
            pass
            
    def next_frame(self):
        """下一帧"""
        if self.image_player and self.current_frame < self.image_player.get_total_frames() - 1:
            self.seek_to_frame(self.current_frame + 1)
            
    def previous_frame(self):
        """上一帧"""
        if self.image_player and self.current_frame > 0:
            self.seek_to_frame(self.current_frame - 1)
            
    def seek_to_frame(self, frame_num: int):
        """跳转到指定帧"""
        if self.image_player and 0 <= frame_num < self.image_player.get_total_frames():
            self.current_frame = frame_num
            self.image_player.seek_to_frame(frame_num)
            self.show_current_frame()
            
    def on_frame_changed(self, frame_num: int):
        """帧变化回调"""
        self.current_frame = frame_num
        self.show_current_frame()
        self.progress_slider.setValue(frame_num)
        self.frame_info_label.setText(f"帧: {frame_num} / {self.image_player.get_total_frames()}")

        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.set_current_frame(frame_num)
            except Exception:
                pass
        
        # 更新时间显示
        eff_fps = 0.0
        try:
            if hasattr(self, "player_widget") and hasattr(self.player_widget, "get_effective_fps"):
                eff_fps = float(self.player_widget.get_effective_fps())
            elif self.image_player:
                eff_fps = float(getattr(self.image_player, "fps", 0.0))
        except Exception:
            eff_fps = 0.0

        if eff_fps > 0:
            current_time = frame_num / eff_fps
            total_time = self.image_player.get_total_frames() / eff_fps
            self.time_label.setText(f"{self.format_time(current_time)} / {self.format_time(total_time)}")

    def on_keypoints_lacking(self, frame_num: int):
        if self.keypoint_mode:
            self.pause()
            print(frame_num)
            offset = self.player_widget.paint_in_15frames(frame_num)
            print(offset)
            if offset:
                QMessageBox.warning(self, "关键点不足6个", f"已自动补足第 {frame_num + offset} 帧的关键点，若不满意请点击重画按钮")
            else:
                QMessageBox.warning(self, "关键点不足6个", f"15帧内无可补足关键点，请手动标注")
            # self.redo_btn.setEnabled(True)

    def keypoint_func(self):
        index = self.keypoint_combo.currentIndex()
        # 使用match-case（Python 3.10+）或if-else
        if index == 0:
            self.finish_keypoint_annotation()
        elif index == 1:
            self.undo_keypoints()
        elif index == 2:
            self.redo_keypoints()
        elif index == 3:
            self.quit_keypoint_annotation()

    def redo_keypoints(self):
        """不接受自动补全/画错"""
        if self.keypoint_mode:
            self.player_widget.redo_keypoints_annotation()


    def undo_keypoints(self):
        """恢复自动补全"""
        if self.keypoint_mode:
            offset = self.player_widget.undo_keypoints_annotation()
            if offset == 16:
                QMessageBox.information(self, "提示", "已有6个关键点，无须补全")

    def finish_keypoint_annotation(self):
        """完成关键点标注"""
        if self.keypoint_mode:
            self.player_widget.finish_keypoints_annotation()
            QMessageBox.information(self, "提示", "已完成当前帧关键点标注")
            # self.redo_btn.setEnabled(False)
            self.toggle_play()

    def quit_keypoint_annotation(self):
        """退出关键点标注"""
        if self.keypoint_mode:
            self.keypoint_mode = False
            self.player_widget.act_keypoint_mode(False)
            self.keypoint_btn.setEnabled(False)
            QMessageBox.information(self, "提示", "已退出关键点标注模式")
            if not self.image_player.is_playing:
                self.toggle_play()
            
    def update_status(self):
        """更新状态显示"""
        if self.image_player:
            detections = self.image_player.get_detections_for_frame(self.current_frame)
            try:
                tracking = self.image_player.get_tracking_for_frame(self.current_frame)
            except AttributeError:
                tracking = []
            self.status_label.setText(
                f"帧 {self.current_frame}: 保存检测 {len(detections)} 个，跟踪检测 {len(tracking)} 个"
            )

    def _log_auto_pause(self, msg: str) -> None:
        try:
            self.status_label.setText(msg)
        except Exception:
            pass
            
    def on_zoom_changed(self, value: int):
        """缩放变化"""
        self.scale_factor = value / 100.0
        self.zoom_label.setText(f"{value}%")
        self.zoom_status_label.setText(f"缩放: {value}%")
        self.show_current_frame()
        
    def zoom_in(self):
        """放大"""
        current_zoom = self.zoom_slider.value()
        new_zoom = min(current_zoom + 20, 500)
        self.zoom_slider.setValue(new_zoom)
        
    def zoom_out(self):
        """缩小"""
        current_zoom = self.zoom_slider.value()
        new_zoom = max(current_zoom - 20, 10)
        self.zoom_slider.setValue(new_zoom)
        
    def fit_to_window(self):
        """适应窗口"""
        if self.image_player:
            frame = self.image_player.load_image(self.current_frame)
            if frame is not None:
                # 计算适应窗口的缩放比例
                window_width = self.image_display.width()
                window_height = self.image_display.height()
                frame_width = frame.shape[1]
                frame_height = frame.shape[0]
                
                scale_x = window_width / frame_width
                scale_y = window_height / frame_height
                scale_factor = min(scale_x, scale_y) * 100
                
                self.zoom_slider.setValue(int(scale_factor))
                
    def format_time(self, seconds: float) -> str:
        """格式化时间显示"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
        
    def save_detections(self):
        """保存检测数据"""
        if self.image_player:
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
            
    def closeEvent(self, event):
        """关闭事件"""
        # 询问是否保存修改
        if self.image_player and self.image_player.has_manual_annotations_pending():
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
                
        # 如果 player_widget 的 saved lines 有修改，询问是否保存
        try:
            if hasattr(self, 'player_widget') and self.player_widget and getattr(self.player_widget, 'saved_lines_dirty', False):
                reply2 = QMessageBox.question(
                    self, '保存已编辑的关键点',
                    '检测到已编辑的 saved_image_data，是否保存这些更改？',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
                )
                if reply2 == QMessageBox.StandardButton.Cancel:
                    event.ignore()
                    return
                if reply2 == QMessageBox.StandardButton.Yes:
                    # If we already know the path, save directly; otherwise ask user where to save
                    save_path = getattr(self.player_widget, 'saved_lines_path', None)
                    if save_path:
                        ok = self.player_widget.save_saved_lines()
                    else:
                        suggested = str(Path('data') / 'results' / 'state_30s-1' / 'saved_image_data.json')
                        path, _ = QFileDialog.getSaveFileName(self, '选择保存路径', suggested, "JSON文件 (*.json);;所有文件 (*)")
                        if path:
                            ok = self.player_widget.save_saved_lines(path)
                        else:
                            ok = False
                    if not ok:
                        QMessageBox.warning(self, '保存失败', '保存编辑的关键点到文件失败')
        except Exception:
            pass

        if self.track_manager_dialog:
            try:
                self.track_manager_dialog.close()
            except Exception:
                pass
            self.track_manager_dialog = None
        if self.track_manager_dock:
            try:
                self.track_manager_dock.close()
            except Exception:
                pass
            self.track_manager_dock = None

        if self.soccer_field_dock:
            try:
                self.soccer_field_dock.close()
            except Exception:
                pass
            self.soccer_field_dock = None
            self._set_soccer_field_button_checked(False)

        self.closed.emit()
        event.accept()


# 使用示例
if __name__ == "__main__":
    import sys
    from PyQt6.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    viewer = ImageSequenceViewer()
    viewer.show()
    sys.exit(app.exec())
