#!/usr/bin/env python3
"""Track ID 管理对话框，支持查看、跳转和重命名轨迹 ID。"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QBrush
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QLineEdit,
    QInputDialog,
    QMessageBox,
    QAbstractItemView,
)

from image_sequence_player import ImageSequencePlayer


class TrackIdManagerDialog(QDialog):
    """展示并管理 track_id 的对话框。"""

    def __init__(
        self,
        image_player: ImageSequencePlayer,
        jump_callback: Callable[[int], None],
        refresh_callback: Optional[Callable[[], None]] = None,
        lock_callback: Optional[Callable[[str], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Track ID 管理")
        self.resize(600, 480)

        self.image_player = image_player
        self.jump_callback = jump_callback
        self.refresh_callback = refresh_callback
        self.lock_callback = lock_callback

        self.track_occurrences: Dict[str, List[int]] = {}
        self.current_frame: int = -1

        self._init_ui()

    # ------------------------------------------------------------------
    # UI 初始化
    # ------------------------------------------------------------------
    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.info_label = QLabel("正在统计 track_id...")
        layout.addWidget(self.info_label)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Track ID", "出现帧数", "第一帧", "最后一帧"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_track_selection_changed)
        layout.addWidget(self.table)

        self.detail_label = QLabel("请选择 Track ID")
        layout.addWidget(self.detail_label)

        frame_layout = QHBoxLayout()
        frame_layout.addWidget(QLabel("出现帧:"))
        self.frame_combo = QComboBox()
        self.frame_combo.setPlaceholderText("暂无帧数据")
        frame_layout.addWidget(self.frame_combo, stretch=1)

        self.jump_first_btn = QPushButton("跳转第一帧")
        self.jump_first_btn.clicked.connect(self._jump_to_first_frame)
        frame_layout.addWidget(self.jump_first_btn)

        self.jump_selected_btn = QPushButton("跳转所选帧")
        self.jump_selected_btn.clicked.connect(self._jump_to_selected_frame)
        frame_layout.addWidget(self.jump_selected_btn)

        layout.addLayout(frame_layout)

        rename_layout = QHBoxLayout()
        rename_layout.addWidget(QLabel("新 Track ID:"))
        self.rename_edit = QLineEdit()
        self.rename_edit.setPlaceholderText("输入新的 Track ID")
        rename_layout.addWidget(self.rename_edit, stretch=1)

        self.rename_btn = QPushButton("修改 Track ID")
        self.rename_btn.clicked.connect(self._rename_track_id)
        rename_layout.addWidget(self.rename_btn)

        layout.addLayout(rename_layout)

        footer_layout = QHBoxLayout()
        footer_layout.addStretch(1)
        self.lock_btn = QPushButton("锁定并监控")
        self.lock_btn.clicked.connect(self._lock_track_id)
        footer_layout.addWidget(self.lock_btn)
        self.refresh_btn = QPushButton("刷新列表")
        self.refresh_btn.clicked.connect(lambda: self.populate_tracks(focus_frame=self.current_frame))
        footer_layout.addWidget(self.refresh_btn)
        layout.addLayout(footer_layout)

    # ------------------------------------------------------------------
    # 数据处理
    # ------------------------------------------------------------------
    def populate_tracks(self, selected_track_id: Optional[str] = None, focus_frame: Optional[int] = None) -> None:
        """刷新 track 列表，可选按帧过滤。"""
        if focus_frame is not None:
            self.current_frame = focus_frame

        previous_selection = selected_track_id or self._current_track_id()

        self.track_occurrences = self.image_player.get_track_id_occurrences()
        all_track_ids = sorted(self.track_occurrences.keys(), key=self._track_sort_key)

        filtered_ids = []
        if self.current_frame is not None and self.current_frame >= 0:
            filtered_ids = [
                track_id for track_id in all_track_ids
                if self.current_frame in self.track_occurrences.get(track_id, [])
            ]

        showing_all = False
        if filtered_ids:
            sorted_ids = filtered_ids
        else:
            sorted_ids = all_track_ids
            showing_all = True and bool(all_track_ids)

        self.table.setRowCount(len(sorted_ids))
        for row, track_id in enumerate(sorted_ids):
            frames = self.track_occurrences[track_id]
            first_frame = frames[0] if frames else "-"
            last_frame = frames[-1] if frames else "-"

            id_item = QTableWidgetItem(track_id)
            count_item = QTableWidgetItem(str(len(frames)))
            first_item = QTableWidgetItem(str(first_frame))
            last_item = QTableWidgetItem(str(last_frame))

            for item in (id_item, count_item, first_item, last_item):
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            self.table.setItem(row, 0, id_item)
            self.table.setItem(row, 1, count_item)
            self.table.setItem(row, 2, first_item)
            self.table.setItem(row, 3, last_item)

        if not self.track_occurrences:
            self.info_label.setText("未检测到任何 Track ID")
        elif showing_all and self.current_frame >= 0:
            self.info_label.setText(
                f"当前帧 {self.current_frame} 无 Track，显示全部 {len(sorted_ids)} 个 Track ID"
            )
        else:
            self.info_label.setText(
                f"当前帧 {self.current_frame} 包含 {len(sorted_ids)} 个 Track ID"
            )

        # 恢复选择
        if previous_selection and self._select_track(previous_selection):
            pass
        else:
            self.frame_combo.clear()
            self.frame_combo.setPlaceholderText("暂无帧数据")
            self.detail_label.setText("请选择 Track ID")
            if self.table.rowCount() > 0:
                self.table.selectRow(0)

        self._highlight_current_frame_tracks()

    def set_current_frame(self, frame_idx: int) -> None:
        """高亮当前帧中出现的 track。"""
        self.current_frame = frame_idx
        current_selection = self._current_track_id()
        self.populate_tracks(selected_track_id=current_selection, focus_frame=frame_idx)

    def _highlight_current_frame_tracks(self) -> None:
        if self.current_frame is None or self.current_frame < 0:
            return

        highlight_tracks = {
            track_id
            for track_id, frames in self.track_occurrences.items()
            if self.current_frame in frames
        }

        highlight_brush = QBrush(QColor("#1d4ed8"))
        transparent_brush = QBrush(Qt.GlobalColor.transparent)

        for row in range(self.table.rowCount()):
            track_item = self.table.item(row, 0)
            if not track_item:
                continue
            track_id = track_item.text()
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                if not item:
                    continue
                if track_id in highlight_tracks:
                    item.setBackground(highlight_brush)
                else:
                    item.setBackground(transparent_brush)

    # ------------------------------------------------------------------
    # 事件处理
    # ------------------------------------------------------------------
    def _on_track_selection_changed(self) -> None:
        track_id = self._current_track_id()
        if not track_id:
            self.frame_combo.clear()
            self.frame_combo.setPlaceholderText("暂无帧数据")
            self.detail_label.setText("请选择 Track ID")
            return

        frames = self.track_occurrences.get(track_id, [])
        self.frame_combo.blockSignals(True)
        self.frame_combo.clear()
        for frame_idx in frames:
            image_name = ""
            if 0 <= frame_idx < len(self.image_player.image_files):
                image_name = self.image_player.image_files[frame_idx].stem
            display_text = f"帧 {frame_idx} (图像: {image_name})"
            self.frame_combo.addItem(display_text, frame_idx)
        self.frame_combo.blockSignals(False)

        if frames:
            self.frame_combo.setCurrentIndex(0)
            self.detail_label.setText(
                f"Track {track_id}: 共 {len(frames)} 帧，范围 {frames[0]} - {frames[-1]}"
            )
        else:
            self.detail_label.setText(f"Track {track_id}: 未找到帧数据")

        if track_id:
            self.rename_edit.setText(track_id)

    def _jump_to_first_frame(self) -> None:
        track_id = self._current_track_id()
        if not track_id:
            QMessageBox.information(self, "提示", "请先选择 Track ID")
            return

        frames = self.track_occurrences.get(track_id)
        if not frames:
            QMessageBox.warning(self, "提示", "未找到该 Track ID 对应的帧")
            return

        self.jump_callback(frames[0])

    def _jump_to_selected_frame(self) -> None:
        data = self.frame_combo.currentData()
        if data is None:
            QMessageBox.information(self, "提示", "请选择帧")
            return
        self.jump_callback(int(data))

    def _rename_track_id(self) -> None:
        track_id = self._current_track_id()
        if not track_id:
            QMessageBox.information(self, "提示", "请先选择需要修改的 Track ID")
            return

        # 限制可选目标 ID 为 1-30，避免输入超范围值
        candidate_ids = [str(i) for i in range(1, 26)]
        default_index = 0
        try:
            default_index = candidate_ids.index(track_id)
        except ValueError:
            default_index = 0

        selection, ok = QInputDialog.getItem(
            self,
            "选择新的 Track ID",
            "请选择要改成的目标 ID (1-25):",
            candidate_ids,
            default_index,
            False,
        )
        if not ok:
            return

        new_track_id = selection.strip()
        self.rename_edit.setText(new_track_id)

        if new_track_id == track_id:
            QMessageBox.information(self, "提示", "新的 Track ID 与原值相同，无需修改")
            return

        if new_track_id in self.track_occurrences:
            reply = QMessageBox.question(
                self,
                "确认",
                f"Track ID {new_track_id} 已存在，是否仍要合并轨迹?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        updated = self.image_player.rename_track_id(track_id, new_track_id)
        if not updated:
            QMessageBox.warning(self, "提示", "未能修改 Track ID，请检查数据是否存在")
            return

        QMessageBox.information(self, "成功", f"已将 Track {track_id} 修改为 {new_track_id}")

        self.populate_tracks(selected_track_id=new_track_id, focus_frame=self.current_frame)
        if self.refresh_callback:
            self.refresh_callback()

    def _lock_track_id(self) -> None:
        track_id = self._current_track_id()
        if not track_id:
            QMessageBox.information(self, "提示", "请先选择需要锁定的 Track ID")
            return

        if not self.lock_callback:
            QMessageBox.warning(self, "提示", "当前窗口未提供锁定回调，无法启用自动暂停")
            return

        try:
            self.lock_callback(track_id)
            QMessageBox.information(self, "已锁定", f"已锁定 Track {track_id}，播放时将监控缺失并自动暂停")
        except Exception as exc:
            QMessageBox.warning(self, "提示", f"锁定 Track ID 失败: {exc}")

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def _current_track_id(self) -> Optional[str]:
        selected_ranges = self.table.selectedRanges()
        if not selected_ranges:
            return None
        row = selected_ranges[0].topRow()
        item = self.table.item(row, 0)
        return item.text() if item else None

    def _select_track(self, track_id: str) -> bool:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.text() == track_id:
                self.table.blockSignals(True)
                self.table.selectRow(row)
                self.table.blockSignals(False)
                self.table.setCurrentCell(row, 0)
                self._on_track_selection_changed()
                self.table.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
                return True
        return False

    @staticmethod
    def _track_sort_key(track_id: str):
        try:
            return (0, int(track_id))
        except Exception:
            return (1, track_id)
