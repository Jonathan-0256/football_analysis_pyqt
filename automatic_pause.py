"""
自动暂停与目标轨迹监控逻辑。

用法概要（在加载好 ImageSequencePlayer 和 VideoPlayerWidget 后）：
		controller = AutomaticPauseController(image_player, video_widget, parent=self, logger=self.log_message)
		controller.set_target_from_frame(0)  # 或 controller.set_target_id("12")
		controller.enable(True)

功能要点：
- 在播放过程中，当前帧找不到 target_id 时自动暂停并提示人工处理。
- 支持三类缺失处理：
	1) 目标不在画面：允许标记缺席区间并跳帧继续。
	2) 未被检测到：一键切换到框选+SAM 跟踪流程。
	3) track id 变化：列出当帧其他轨迹，直接改成 target_id。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox, QInputDialog

from data_models import DetectionData
from image_sequence_player import ImageSequencePlayer
from video_player import VideoPlayerWidget

TrackId = Union[str, int, float]


class AutomaticPauseController(QObject):
    """监听帧变化，自动在缺失目标时暂停并引导操作员处理。"""

    paused_for_missing = pyqtSignal(int, dict)
    target_restored = pyqtSignal(int)
    target_id_changed = pyqtSignal(str)

    def __init__(
        self,
        image_player: ImageSequencePlayer,
        video_widget: VideoPlayerWidget,
        parent=None,
        logger: Optional[Callable[[str], None]] = None,
        request_tracking: Optional[Callable[[int, TrackId], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.image_player = image_player
        self.video_widget = video_widget
        self.logger = logger
        self.request_tracking = request_tracking

        self.enabled: bool = False
        self.target_id: Optional[str] = None
        self.allowed_absence: List[Tuple[int, int]] = []
        self._prompt_in_progress = False
        self._last_prompt_frame: Optional[int] = None
        self._was_playing_before_pause = False

        if self.image_player:
            try:
                self.image_player.frame_changed.connect(self._on_frame_changed)
            except Exception:
                pass

    # 公共 API ---------------------------------------------------------
    def enable(self, value: bool) -> None:
        self.enabled = bool(value)

    def set_target_id(self, target_id: TrackId) -> None:
        """直接指定目标 track id。"""
        if target_id is None:
            return
        self.target_id = str(target_id)
        self.target_id_changed.emit(self.target_id)
        self._log(f"已设置 target id = {self.target_id}")

    def lock_target(self, target_id: TrackId, enable: bool = True) -> None:
        """便捷方法：设置目标并可选启用自动暂停。"""
        self.set_target_id(target_id)
        if enable:
            self.enable(True)

    def clear_target(self, disable: bool = True) -> None:
        """清除当前目标，可选同时关闭自动暂停。"""
        self.target_id = None
        if disable:
            self.enable(False)
        self._last_prompt_frame = None
        self._log("已取消目标锁定")

    def set_target_from_frame(self, frame_idx: int, target_id: Optional[TrackId] = None) -> None:
        """从指定帧选择或确认 target_id。"""
        if target_id is not None:
            self.set_target_id(target_id)
            return

        candidates = sorted(self._collect_frame_track_ids(frame_idx))
        if not candidates:
            self._log("当前帧没有可用 track id，无法设置 target")
            return

        choice, ok = QInputDialog.getItem(
            self.parent() or self.video_widget,
            "选择目标 Track ID",
            f"帧 {frame_idx} 中的 Track ID 列表：",
            candidates,
            0,
            False,
        )
        if ok and choice:
            self.set_target_id(choice)

    def mark_absent_until(self, start_frame: int, end_frame: int) -> None:
        """标记目标在给定区间内不出现，避免反复暂停。"""
        if end_frame < start_frame:
            return
        self.allowed_absence.append((start_frame, end_frame))
        self._log(f"记录缺席区间 {start_frame}-{end_frame}") 

    def reassign_track_id(self, old_track_id: TrackId) -> bool:
        """将旧 track id 改为 target_id。"""
        if self.target_id is None:
            return False
        changed = self.image_player.rename_track_id(str(old_track_id), self.target_id)
        if changed:
            try:
                self.video_widget.show_image_frame(self.image_player.get_current_frame())
            except Exception:
                pass
            self.target_restored.emit(self.image_player.get_current_frame())
            self._log(f"已将 {old_track_id} 修改为 {self.target_id}")
        return changed

    # 内部逻辑 ---------------------------------------------------------
    def _on_frame_changed(self, frame_idx: int) -> None:
        if not self.enabled or self.target_id is None:
            return

        if self._prompt_in_progress:
            return

        # 只在播放时自动暂停
        if not getattr(self.image_player, "is_playing", False):
            return

        if self._is_in_absence_range(frame_idx):
            return

        if self._frame_contains_target(frame_idx):
            self._last_prompt_frame = None
            self.target_restored.emit(frame_idx)
            return

        if self._last_prompt_frame == frame_idx:
            return

        self._pause_playback()
        # 确保停留在缺失的这一帧而不是自动向后走
        try:
            if hasattr(self.image_player, "current_frame"):
                try:
                    self.image_player.current_frame = frame_idx
                except Exception:
                    pass
            if hasattr(self.image_player, "seek_to_frame"):
                self.image_player.seek_to_frame(frame_idx)
            if hasattr(self.video_widget, "show_image_frame"):
                self.video_widget.show_image_frame(frame_idx)
            if hasattr(self.video_widget, "update"):
                self.video_widget.update()
        except Exception:
            pass
        self._last_prompt_frame = frame_idx
        details = {
            "frame": frame_idx,
            "target_id": self.target_id,
            "candidates": sorted(self._collect_frame_track_ids(frame_idx)),
        }
        self.paused_for_missing.emit(frame_idx, details)
        self._prompt_user(frame_idx, details)

    def _frame_contains_target(self, frame_idx: int) -> bool:
        tids = self._collect_frame_track_ids(frame_idx)
        return self.target_id is not None and self.target_id in tids

    def _collect_frame_track_ids(self, frame_idx: int) -> List[str]:
        ids: List[str] = []
        try:
            tracking = self.image_player.get_tracking_for_frame(frame_idx)
        except Exception:
            tracking = []

        dets = self.image_player.get_detections_for_frame(frame_idx)
        for det in tracking:
            tid = self._extract_tid(det)
            if tid is not None:
                ids.append(tid)
        for det in dets:
            tid = self._extract_tid(det)
            if tid is not None:
                ids.append(tid)
        return sorted({tid for tid in ids})

    def _extract_tid(self, det: object) -> Optional[str]:
        keys = ("track_id", "id", "trackId", "track", "tid")
        if isinstance(det, dict):
            for k in keys:
                if k in det and det.get(k) is not None:
                    return str(det.get(k))
        if isinstance(det, DetectionData):
            if det.track_id is not None:
                return str(det.track_id)
        tid = getattr(det, "track_id", None)
        return str(tid) if tid is not None else None

    def _pause_playback(self) -> None:
        self._was_playing_before_pause = getattr(self.image_player, "is_playing", False)
        try:
            self.video_widget.pause()
        except Exception:
            try:
                self.image_player.pause()
            except Exception:
                pass

    def _resume_playback(self) -> None:
        if self._was_playing_before_pause:
            try:
                self.video_widget.play()
            except Exception:
                try:
                    self.image_player.play()
                except Exception:
                    pass

    def _prompt_user(self, frame_idx: int, details: Dict) -> None:
        self._prompt_in_progress = True
        try:
            candidates: Sequence[str] = details.get("candidates", [])
            has_candidates = bool(candidates)

            dialog = QMessageBox(self.parent() or self.video_widget)
            dialog.setWindowTitle("目标缺失提醒")
            dialog.setText(
                f"在帧 {frame_idx} 未找到目标 {self.target_id}\n"
                "请选择处理方式："
            )

            btn_skip = dialog.addButton("标记不在画面", QMessageBox.ButtonRole.ActionRole)
            btn_manual = dialog.addButton("手动标注", QMessageBox.ButtonRole.ActionRole)
            btn_track = dialog.addButton("SAM 跟踪", QMessageBox.ButtonRole.ActionRole)
            btn_rename = None
            if has_candidates:
                btn_rename = dialog.addButton("修改 track id", QMessageBox.ButtonRole.ActionRole)
            btn_cancel_lock = dialog.addButton("取消锁定", QMessageBox.ButtonRole.RejectRole)
            btn_continue = dialog.addButton("忽略本帧继续", QMessageBox.ButtonRole.DestructiveRole)
            dialog.setDefaultButton(btn_track)
            dialog.exec()

            clicked = dialog.clickedButton()
            if clicked == btn_skip:
                self._handle_absent(frame_idx)
            elif clicked == btn_manual:
                self._handle_manual_annotation(frame_idx)
            elif clicked == btn_track:
                self._handle_tracking(frame_idx)
            elif btn_rename is not None and clicked == btn_rename:
                self._handle_rename(frame_idx, candidates)
            elif clicked == btn_cancel_lock:
                # 取消锁定并退出提醒
                self.clear_target(disable=True)
                # 保持暂停状态，让用户手动继续
            else:
                self._resume_playback()
        finally:
            self._prompt_in_progress = False

    def _handle_absent(self, frame_idx: int) -> None:
        total = self.image_player.get_total_frames()
        default_end = min(total - 1, frame_idx + 50)
        end_frame, ok = QInputDialog.getInt(
            self.parent() or self.video_widget,
            "标记缺席区间",
            "目标缺席到第几帧（包含）?",
            default_end,
            frame_idx + 1,
            total - 1,
        )
        if ok:
            self.mark_absent_until(frame_idx, end_frame)
            try:
                self.image_player.seek_to_frame(end_frame)
                self.video_widget.show_image_frame(end_frame)
            except Exception:
                pass
        self._resume_playback()

    def _handle_manual_annotation(self, frame_idx: int) -> None:
        """切换到手动标注模式，让用户框选目标。"""
        if self.target_id is not None and hasattr(self.video_widget, "last_manual_track_id"):
            try:
                self.video_widget.last_manual_track_id = self.target_id
            except Exception:
                pass
        if hasattr(self.video_widget, "set_current_tool"):
            try:
                self.video_widget.set_current_tool("add")
            except Exception:
                pass
        # 保持暂停，让用户手动框选并保存
        self._log("请手动框选目标完成标注后，再点击播放继续。")

    def _handle_tracking(self, frame_idx: int) -> None:
        if self.target_id is not None and hasattr(self.video_widget, "last_manual_track_id"):
            try:
                self.video_widget.last_manual_track_id = self.target_id
            except Exception:
                pass
        if hasattr(self.video_widget, "set_current_tool"):
            try:
                self.video_widget.set_current_tool("add")
            except Exception:
                pass
        if self.request_tracking:
            try:
                self.request_tracking(frame_idx, self.target_id)
            except Exception as exc:
                self._log(f"自定义跟踪回调失败: {exc}")
        self._log("请框选当前帧中的目标并选择 SAM 跟踪，向后跟踪所需帧数。")
        self._resume_playback()

    def _handle_rename(self, frame_idx: int, candidates: Sequence[str]) -> None:
        # 模仿 TrackIdManager：选择目标 ID（1-25），并将当前锁定的 target_id 重命名为该值。
        candidate_ids = [str(i) for i in range(1, 26)]
        default_index = 0
        if self.target_id is not None:
            try:
                default_index = candidate_ids.index(str(self.target_id))
            except ValueError:
                default_index = 0

        selection, ok = QInputDialog.getItem(
            self.parent() or self.video_widget,
            "修改 Track ID",
            "请选择要改成的目标 ID (1-25):",
            candidate_ids,
            default_index,
            False,
        )
        if not ok:
            self._resume_playback()
            return

        new_track_id = selection.strip()
        if self.target_id is not None and new_track_id == str(self.target_id):
            QMessageBox.information(self.parent() or self.video_widget, "提示", "新的 Track ID 与当前目标相同，无需修改")
            self._resume_playback()
            return

        # 如果新 ID 已在当帧候选里，提示可能合并轨迹
        if new_track_id in candidates:
            reply = QMessageBox.question(
                self.parent() or self.video_widget,
                "确认",
                f"Track ID {new_track_id} 已存在，是否将当前目标 {self.target_id} 重命名并与之合并?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self._resume_playback()
                return

        # 将当前锁定的 target_id 重命名为新值
        if self.target_id is None:
            self._log("当前未锁定目标，无法修改 track id")
            self._resume_playback()
            return

        old_target = str(self.target_id)
        updated = self.image_player.rename_track_id(old_target, new_track_id)
        if not updated:
            QMessageBox.warning(self.parent() or self.video_widget, "提示", "未能修改 Track ID，请检查数据是否存在")
            self._resume_playback()
            return

        # 更新当前目标 ID
        self.set_target_id(new_track_id)
        try:
            self.video_widget.show_image_frame(self.image_player.get_current_frame())
        except Exception:
            pass
        QMessageBox.information(self.parent() or self.video_widget, "成功", f"已将 Track {old_target} 修改为 {new_track_id}")
        self._resume_playback()

    def _is_in_absence_range(self, frame_idx: int) -> bool:
        for start, end in self.allowed_absence:
            if start <= frame_idx <= end:
                return True
        return False

    def _log(self, message: str) -> None:
        if self.logger:
            try:
                self.logger(message)
                return
            except Exception:
                pass
        try:
            print(message)
        except Exception:
            pass
