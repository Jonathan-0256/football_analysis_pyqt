"""Soccer field 2D visualization linked to ImageSequencePlayer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, TYPE_CHECKING

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QBrush
from PyQt6.QtWidgets import QDockWidget, QLabel, QVBoxLayout, QWidget, QPushButton, QHBoxLayout

if TYPE_CHECKING:
	from image_sequence_player import ImageSequencePlayer


class SoccerFieldCanvas(QWidget):
	"""Widget that draws a standard soccer pitch and player markers."""

	_FIELD_LENGTH = 105.0
	_FIELD_WIDTH = 68.0
	_FIELD_CENTER_X = 52.5
	_FIELD_CENTER_Y = 34.0
	_FIELD_LINES = [
		((0.0, 54.16), (16.5, 54.16)),
		((16.5, 13.84), (16.5, 54.16)),
		((16.5, 13.84), (0.0, 13.84)),
		((88.5, 54.16), (105.0, 54.16)),
		((88.5, 13.84), (88.5, 54.16)),
		((88.5, 13.84), (105.0, 13.84)),
		((52.5, 0.0), (52.5, 68.0)),
		((0.0, 68.0), (105.0, 68.0)),
		((0.0, 0.0), (0.0, 68.0)),
		((105.0, 0.0), (105.0, 68.0)),
		((0.0, 0.0), (105.0, 0.0)),
		((0.0, 43.16), (5.5, 43.16)),
		((5.5, 43.16), (5.5, 24.84)),
		((5.5, 24.84), (0.0, 24.84)),
		((99.5, 43.16), (105.0, 43.16)),
		((99.5, 43.16), (99.5, 24.84)),
		((99.5, 24.84), (105.0, 24.84)),
	]

	_PALETTE = [
		QColor(255, 107, 107),
		QColor(255, 177, 66),
		QColor(106, 176, 76),
		QColor(52, 172, 224),
		QColor(34, 166, 179),
		QColor(155, 89, 182),
		QColor(229, 80, 57),
		QColor(232, 126, 4),
		QColor(39, 174, 96),
		QColor(26, 188, 156),
	]

	def __init__(self, parent: Optional[QWidget] = None) -> None:
		super().__init__(parent)
		self.pitch_length = self._FIELD_LENGTH
		self.pitch_width = self._FIELD_WIDTH
		self.positions: List[Tuple[str, float, float]] = []
		self.current_frame = 0
		self._color_cache: Dict[str, QColor] = {}
		self.setMinimumSize(600, 360)

	def sizeHint(self) -> QSize:  # noqa: D401
		return QSize(800, 450)

	def set_positions(self, frame_idx: int, positions: List[Tuple[str, float, float]]) -> None:
		self.current_frame = frame_idx
		self.positions = positions
		self.update()

	def paintEvent(self, event) -> None:  # noqa: N802
		painter = QPainter(self)
		painter.setRenderHint(QPainter.RenderHint.Antialiasing)
		drawing_rect = self.rect().adjusted(20, 20, -20, -20)
		painter.fillRect(drawing_rect, QColor(18, 94, 43))
		self._draw_pitch(painter, drawing_rect)
		self._draw_players(painter, drawing_rect)
		painter.end()

	def _draw_pitch(self, painter: QPainter, rect) -> None:
		painter.setPen(QPen(QColor(240, 240, 240), 2))
		painter.setBrush(Qt.BrushStyle.NoBrush)
		painter.drawRect(rect)

		for (x1, y1), (x2, y2) in self._FIELD_LINES:
			px1, py1 = self._map_point(rect, x1, y1, centered=False)
			px2, py2 = self._map_point(rect, x2, y2, centered=False)
			painter.drawLine(QPointF(px1, py1), QPointF(px2, py2))

		center_radius = rect.width() * (9.15 / self.pitch_length)
		center_point = QPointF(rect.center())
		painter.drawLine(QPointF(center_point.x(), rect.top()), QPointF(center_point.x(), rect.bottom()))
		painter.drawEllipse(center_point, center_radius, center_radius)

		self._draw_area(painter, rect, depth=16.5, width=40.32)
		self._draw_area(painter, rect, depth=5.5, width=18.32)

		penalty_offset = rect.width() * (11.0 / self.pitch_length)
		self._draw_spot(painter, rect.left() + penalty_offset, rect.center().y())
		self._draw_spot(painter, rect.right() - penalty_offset, rect.center().y())

		arc_radius = rect.width() * (1.0 / self.pitch_length)
		for point, angle in [
			(rect.topLeft(), 0),
			(rect.topRight(), 90),
			(rect.bottomRight(), 180),
			(rect.bottomLeft(), 270),
		]:
			painter.drawArc(QRectF(point.x(), point.y(), arc_radius * 2, arc_radius * 2), angle * 16, 90 * 16)

	def _draw_area(self, painter: QPainter, rect, depth: float, width: float) -> None:
		depth_px = rect.width() * (depth / self.pitch_length)
		half_width_px = rect.height() * ((width / 2) / self.pitch_width)
		top = rect.center().y() - half_width_px
		left_rect = QRectF(rect.left(), top, depth_px, 2 * half_width_px)
		right_rect = QRectF(rect.right() - depth_px, top, depth_px, 2 * half_width_px)
		painter.drawRect(left_rect)
		painter.drawRect(right_rect)

	def _draw_spot(self, painter: QPainter, x: float, y: float) -> None:
		painter.setBrush(QBrush(QColor(240, 240, 240)))
		painter.drawEllipse(QPointF(x, y), 3, 3)
		painter.setBrush(Qt.BrushStyle.NoBrush)

	def _draw_players(self, painter: QPainter, rect) -> None:
		painter.setFont(QFont("Arial", 9))
		for track_id, x_m, y_m in self.positions:
			px, py = self._map_point(rect, x_m, y_m)
			color = self._color_for_track(track_id)
			painter.setBrush(QBrush(color))
			painter.setPen(QPen(Qt.GlobalColor.white, 1.5))
			painter.drawEllipse(QPointF(px, py), 8, 8)
			painter.drawText(QPointF(px + 10, py + 4), str(track_id))
		painter.setBrush(Qt.BrushStyle.NoBrush)

	def _map_point(self, rect, x_m: float, y_m: float, centered: bool = True) -> Tuple[float, float]:
		if not centered:
			x_rel = x_m - self._FIELD_CENTER_X
			y_rel = y_m - self._FIELD_CENTER_Y
		else:
			x_rel = x_m
			y_rel = y_m
		half_length = self.pitch_length / 2.0
		half_width = self.pitch_width / 2.0
		x_ratio = (x_rel + half_length) / (2 * half_length)
		y_ratio = (y_rel + half_width) / (2 * half_width)
		x_ratio = max(0.0, min(1.0, x_ratio))
		y_ratio = max(0.0, min(1.0, y_ratio))
		px = rect.left() + rect.width() * x_ratio
		py = rect.top() + rect.height() * y_ratio
		return px, py

	def _color_for_track(self, track_id: str) -> QColor:
		key = str(track_id)
		if key not in self._color_cache:
			self._color_cache[key] = self._PALETTE[len(self._color_cache) % len(self._PALETTE)]
		return self._color_cache[key]


class SoccerFieldPanel(QWidget):
	"""Panel that mirrors ImageSequencePlayer playback and draws saved_data positions."""

	def __init__(self, parent: Optional[QWidget] = None) -> None:
		super().__init__(parent)
		self.canvas = SoccerFieldCanvas()
		self.info_label = QLabel("等待图片序列...")
		self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.play_button = QPushButton("播放")
		self.play_button.setEnabled(False)
		self.play_button.clicked.connect(self.toggle_playback)
		controls_layout = QHBoxLayout()
		controls_layout.addStretch(1)
		controls_layout.addWidget(self.play_button)
		controls_layout.addStretch(1)
		layout = QVBoxLayout()
		layout.addWidget(self.canvas)
		layout.addWidget(self.info_label)
		# layout.addLayout(controls_layout)
		self.setLayout(layout)
		self._image_player: Optional["ImageSequencePlayer"] = None
		self._saved_positions_by_image: Dict[str, List[Tuple[str, float, float]]] = {}
		self._saved_data_path: Optional[Path] = None
		self._saved_entry_count = 0

	def set_image_player(self, player: Optional["ImageSequencePlayer"]) -> None:
		if self._image_player is player and player is not None:
			self._refresh(player.get_current_frame())
			self._update_play_button_state()
			return

		self.detach_player()
		self._image_player = player

		if player is None:
			self.canvas.set_positions(0, [])
			self.info_label.setText("尚未加载图片序列")
			self._update_play_button_state()
			return

		self._sync_saved_data_source(player)
		try:
			player.frame_changed.connect(self._refresh)
		except Exception:
			pass
		self._refresh(player.get_current_frame())
		self._update_play_button_state()

	def detach_player(self) -> None:
		if self._image_player is not None:
			try:
				self._image_player.frame_changed.disconnect(self._refresh)
			except Exception:
				pass
		self._image_player = None

	def _refresh(self, frame_idx: int) -> None:
		positions = self._collect_positions(frame_idx)
		self.canvas.set_positions(frame_idx, positions)
		self.info_label.setText(f"帧 {frame_idx} | 球员 {len(positions)}")
		self._update_play_button_state()

	def toggle_playback(self) -> None:
		player = self._image_player
		if not player:
			return
		if player.is_playing:
			player.pause()
		else:
			player.play()
		self._update_play_button_state()

	def _update_play_button_state(self) -> None:
		player = self._image_player
		enabled = bool(player and player.get_total_frames() > 0)
		self.play_button.setEnabled(enabled)
		if not enabled:
			self.play_button.setText("播放")
			return
		self.play_button.setText("暂停" if player and player.is_playing else "播放")

	def _collect_positions(self, frame_idx: int) -> List[Tuple[str, float, float]]:
		detection_positions = self._positions_from_detections(frame_idx)
		saved_positions = self._positions_from_saved_data(frame_idx)
		if not saved_positions:
			return detection_positions
		seen = {(tid, round(x, 4), round(y, 4)) for tid, x, y in detection_positions}
		combined = list(detection_positions)
		for tid, x, y in saved_positions:
			key = (tid, round(x, 4), round(y, 4))
			if key in seen:
				continue
			combined.append((tid, x, y))
			seen.add(key)
		return combined

	def _positions_from_detections(self, frame_idx: int) -> List[Tuple[str, float, float]]:
		player = self._image_player
		if player is None:
			return []
		detections = player.get_detections_for_frame(frame_idx) or []
		positions: List[Tuple[str, float, float]] = []
		for det in detections:
			track_id = self._get_track_id(det)
			bbox_pitch = self._get_bbox_pitch(det)
			if bbox_pitch is None:
				continue
			x_val = self._coalesce([
				bbox_pitch.get('x_bottom_middle'),
				self._average_pair(bbox_pitch.get('x_bottom_left'), bbox_pitch.get('x_bottom_right')),
			])
			y_val = self._coalesce([
				bbox_pitch.get('y_bottom_middle'),
				self._average_pair(bbox_pitch.get('y_bottom_left'), bbox_pitch.get('y_bottom_right')),
			])
			if x_val is None or y_val is None:
				continue
			identifier = track_id if track_id is not None else "?"
			positions.append((identifier, x_val, y_val))
		return positions

	def _positions_from_saved_data(self, frame_idx: int) -> List[Tuple[str, float, float]]:
		if not self._saved_positions_by_image:
			return []
		frame_key = self._frame_key_for_index(frame_idx)
		if not frame_key:
			return []
		positions = self._saved_positions_by_image.get(frame_key)
		if positions is not None:
			return positions
		return []

	def _frame_key_for_index(self, frame_idx: int) -> Optional[str]:
		player = self._image_player
		if player is None:
			return None
		resolver = getattr(player, '_frame_index_to_image_key', None)
		if callable(resolver):
			result = resolver(frame_idx)
			if result:
				return result
		try:
			image_file = player.image_files[frame_idx]
		except Exception:
			return None
		return image_file.stem

	def _sync_saved_data_source(self, player: "ImageSequencePlayer") -> None:
		for candidate in self._guess_saved_data_candidates(player):
			if candidate is None:
				continue
			try:
				resolved = candidate.resolve()
			except Exception:
				resolved = candidate
			if not resolved.exists():
				continue
			if self._saved_data_path and resolved == self._saved_data_path:
				return
			if self._load_saved_data_file(resolved):
				return

	def _guess_saved_data_candidates(self, player: "ImageSequencePlayer") -> List[Path]:
		candidates: List[Path] = []
		detection_path = getattr(player, 'detection_json_path', None)
		if detection_path:
			candidates.append(Path(str(detection_path)))
		image_dir = getattr(player, 'image_dir', None)
		if image_dir:
			base = Path(image_dir)
			candidates.append(base / 'saved_data.json')
			candidates.append(base.parent / 'saved_data.json')
		module_root = Path(__file__).resolve().parent
		candidates.append(module_root / 'data' / 'results' / 'state_30s-1' / 'saved_data.json')
		candidates.append(module_root / 'data' / 'results' / 'state_1min' / 'saved_data.json')
		seen: set[Path] = set()
		unique: List[Path] = []
		for candidate in candidates:
			try:
				resolved = candidate.resolve()
			except Exception:
				resolved = candidate
			if resolved in seen:
				continue
			seen.add(resolved)
			unique.append(resolved)
		return unique

	def _load_saved_data_file(self, path: Path) -> bool:
		try:
			with path.open('r', encoding='utf-8') as f:
				payload = json.load(f)
		except Exception as exc:
			print(f"SoccerFieldPanel: 读取 {path} 失败: {exc}")
			return False
		if isinstance(payload, dict):
			records = payload.get('data') or []
		elif isinstance(payload, list):
			records = payload
		else:
			records = []
		if not isinstance(records, list):
			records = []
		mapped: Dict[str, List[Tuple[str, float, float]]] = {}
		count = 0
		for entry in records:
			if not isinstance(entry, dict):
				continue
			frame_key = self._image_key_from_entry(entry)
			if not frame_key:
				continue
			pos = self._extract_saved_position(entry)
			if pos is None:
				continue
			mapped.setdefault(frame_key, []).append(pos)
			count += 1
		self._saved_positions_by_image = mapped
		self._saved_data_path = path
		self._saved_entry_count = count
		print(f"SoccerFieldPanel: 从 {path} 读取 {count} 条 bbox_pitch 数据")
		return True

	def _image_key_from_entry(self, entry: Dict[str, object]) -> str:
		value = entry.get('image_id') or entry.get('image')
		if value is None:
			return ''
		try:
			return Path(str(value)).stem
		except Exception:
			return str(value)

	def _extract_saved_position(self, entry: Dict[str, object]) -> Optional[Tuple[str, float, float]]:
		bbox_pitch = entry.get('bbox_pitch')
		if not isinstance(bbox_pitch, dict):
			return None
		x_val = self._coalesce([
			bbox_pitch.get('x_bottom_middle'),
			self._average_pair(bbox_pitch.get('x_bottom_left'), bbox_pitch.get('x_bottom_right')),
		])
		y_val = self._coalesce([
			bbox_pitch.get('y_bottom_middle'),
			self._average_pair(bbox_pitch.get('y_bottom_left'), bbox_pitch.get('y_bottom_right')),
		])
		if x_val is None or y_val is None:
			return None
		track_id = self._get_track_id(entry)
		identifier = track_id if track_id is not None else "?"
		return identifier, x_val, y_val

	def _get_track_id(self, det) -> Optional[str]:
		for value in self._iter_candidate_values(det, ('track_id', 'id', 'track', 'trackId')):
			if value in (None, '', 'None'):
				continue
			return str(value)
		return None

	def _get_bbox_pitch(self, det) -> Optional[Dict[str, float]]:
		raw = det.get('bbox_pitch') if isinstance(det, dict) else getattr(det, 'bbox_pitch', None)
		return raw if isinstance(raw, dict) else None

	def _coalesce(self, values: Iterable[Optional[float]]) -> Optional[float]:
		for value in values:
			num = self._coerce_float(value)
			if num is not None:
				return num
		return None

	def _average_pair(self, left, right) -> Optional[float]:
		left_num = self._coerce_float(left)
		right_num = self._coerce_float(right)
		if left_num is None or right_num is None:
			return None
		return (left_num + right_num) / 2.0

	def _coerce_float(self, value) -> Optional[float]:
		try:
			if value is None:
				return None
			if isinstance(value, (int, float)):
				return float(value)
			text = str(value).strip()
			if not text:
				return None
			return float(text)
		except Exception:
			return None

	def _iter_candidate_values(self, det, keys: Tuple[str, ...]) -> Iterable[Optional[object]]:
		if isinstance(det, dict):
			for key in keys:
				yield det.get(key)
		else:
			for key in keys:
				yield getattr(det, key, None)


class SoccerFieldWindow(QWidget):
	"""Standalone window that hosts the soccer field panel."""

	window_closed = pyqtSignal()

	def __init__(self, parent: Optional[QWidget] = None) -> None:
		super().__init__(parent)
		self.setWindowTitle("足球坐标图")
		self.panel = SoccerFieldPanel()
		layout = QVBoxLayout()
		layout.setContentsMargins(0, 0, 0, 0)
		layout.addWidget(self.panel)
		self.setLayout(layout)
		self.resize(760, 520)

	def set_image_player(self, player: Optional["ImageSequencePlayer"]) -> None:
		self.panel.set_image_player(player)

	def closeEvent(self, event) -> None:  # noqa: N802
		self.panel.detach_player()
		self.window_closed.emit()
		super().closeEvent(event)


class SoccerFieldDock(QDockWidget):
	"""Dockable soccer field panel."""

	dock_closed = pyqtSignal()

	def __init__(self, parent: Optional[QWidget] = None) -> None:
		super().__init__("球员坐标图", parent)
		self.setObjectName("soccer_field_dock")
		features = (
			QDockWidget.DockWidgetFeature.DockWidgetClosable
			| QDockWidget.DockWidgetFeature.DockWidgetMovable
			| QDockWidget.DockWidgetFeature.DockWidgetFloatable
		)
		self.setFeatures(features)
		self.panel = SoccerFieldPanel()
		self.setWidget(self.panel)

	def set_image_player(self, player: Optional["ImageSequencePlayer"]) -> None:
		self.panel.set_image_player(player)

	def closeEvent(self, event) -> None:  # noqa: N802
		self.panel.detach_player()
		self.dock_closed.emit()
		super().closeEvent(event)
