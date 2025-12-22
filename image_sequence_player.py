import json
import math
import os
import re
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Callable, Set, Tuple, Union
from data_models import DetectionData, DetectionDataLoader
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
import threading
import queue
import cv2
import numpy as np

class ImageSequencePlayer(QObject):
    """图片序列播放器

    改进点：
    - 可以通过 set_fps() 动态调整帧率
    - 可以选择 preload_all=True 将所有图片加载到内存以获得最流畅的播放（视内存而定）
    """
    
    frame_changed = pyqtSignal(int)
    detections_updated = pyqtSignal(str)  # 检测数据更新信号
    
    def __init__(self, image_dir: str, fps: float = 25.0, detection_json: Optional[str] = None, tracking_json: Optional[str] = None, preload_all: bool = False, preload_radius: int = 0):
        super().__init__()
        self.image_dir = Path(image_dir)
        self.fps = fps
        self._base_fps = float(fps) if fps else 25.0
        self.current_frame = 0
        self.total_frames = 0
        self.is_playing = False
        self.play_timer = QTimer()
        # Prefer more precise timing for smoother playback when available
        try:
            # PyQt6: QTimer has setTimerType
            self.play_timer.setTimerType(QTimer.TimerType.PreciseTimer)
        except Exception:
            pass
        # frame timer will call next_frame during playback; ensure method exists
        self.play_timer.timeout.connect(self.next_frame)
        # optional callback (UI can set this) - called with new frame index
        self.frame_callback: Optional[Callable[[int], None]] = None
        
        # 检测数据: 映射 image_id (通常使用文件名 stem) -> list of detection dicts
        # detection dict shape: {'bbox':[l,t,w,h], 'confidence': float, 'category_id': int}
        self.detection_data: Dict[str, List[DetectionData]] = {}
        self.original_detection_data: Dict[str, List[DetectionData]] = {}  # 原始数据备份
        self.detection_json_path = detection_json
        self.detection_data: Dict[str, List[Dict]] = {}
        self._manual_annotations_pending: bool = False
        self.default_video_id: Optional[Union[str, int, float]] = None
        self.default_category_id: Optional[Union[int, float]] = None

        # 跟踪结果数据
        self.tracking_json_path: Optional[str] = tracking_json
        self.tracking_detections_by_frame: Dict[int, List[Dict]] = {}
        self.frame_key_to_index: Dict[str, int] = {}
        self.tracking_unmatched_keys: List[str] = []
        
    # Optional full-image preload flag (legacy) and on-demand preload radius (frames before/after)
        self.preload_all = bool(preload_all)
        self.preload_radius = int(preload_radius) if preload_radius is not None else 0
        # image_cache maps frame_idx -> numpy array (RGB) or None if failed to load
        self.image_cache: Dict[int, Optional[np.ndarray]] = {}
        # background preload queue & thread (used when preload_radius > 0)
        self._preload_queue: "queue.Queue[int]" = queue.Queue()
        self._preloader_thread: Optional[threading.Thread] = None
        self._preloader_stop = False
        self._cache_lock = threading.Lock()
        
        # 人工标注计数器
        self.manual_annotation_counter = 1000  # 从1000开始，避免与自动检测ID冲突
        
        
        if detection_json and Path(detection_json).exists():
            try:
                # 尝试直接解析为 JSON 数组（某些导出为数组）
                import json, re
                # 宽松读取，忽略无法解码字符
                text = Path(detection_json).read_text(encoding='utf-8', errors='ignore')
                text = text.strip()
                parsed = None
                try:
                    parsed = json.loads(text)
                except Exception:
                    parsed = None

                # 将 parsed 归一为 items 列表，支持 list 或 dict 根节点
                items = []
                if isinstance(parsed, list):
                    items = parsed
                elif isinstance(parsed, dict):
                    # 如果看起来就是一条检测记录
                    if ('image_id' in parsed) or ('bbox_ltwh' in parsed) or ('bbox' in parsed):
                        items = [parsed]
                    else:
                        # 展开 values，支持 value 是 list 或 dict
                        for v in parsed.values():
                            if isinstance(v, list):
                                items.extend(v)
                            elif isinstance(v, dict):
                                items.append(v)
                else:
                    # 尝试按行解析（JSON Lines 或每行一个 Python 字面量）
                    line_items = []
                    try:
                        import ast as _ast
                        for line in text.splitlines():
                            s = line.strip()
                            if not s:
                                continue
                            # 去尾随逗号，兼容某些导出格式
                            if s.endswith(','):
                                s = s[:-1].strip()
                            parsed_line = None
                            try:
                                parsed_line = json.loads(s)
                            except Exception:
                                try:
                                    parsed_line = _ast.literal_eval(s)
                                except Exception:
                                    parsed_line = None
                            if isinstance(parsed_line, dict):
                                line_items.append(parsed_line)
                    except Exception:
                        line_items = []

                    if line_items:
                        items = line_items
                    else:
                        # 再退一步：用括号深度法从文本中提取对象，兼容跨行与数组
                        def _extract_json_objects(s: str):
                            objs = []
                            depth = 0
                            start = None
                            in_str = False
                            esc = False
                            for i, ch in enumerate(s):
                                if in_str:
                                    if esc:
                                        esc = False
                                    elif ch == '\\':
                                        esc = True
                                    elif ch == '"':
                                        in_str = False
                                    continue
                                else:
                                    if ch == '"':
                                        in_str = True
                                        continue
                                    if ch == '{':
                                        if depth == 0:
                                            start = i
                                        depth += 1
                                    elif ch == '}':
                                        if depth > 0:
                                            depth -= 1
                                            if depth == 0 and start is not None:
                                                objs.append(s[start:i+1])
                                                start = None
                            return objs

                        try:
                            for o in _extract_json_objects(text):
                                try:
                                    items.append(json.loads(o))
                                except Exception:
                                    # 尝试去掉对象末尾多余逗号等轻微不规范
                                    o2 = o.replace(',\n}', '\n}').replace(',}', '}')
                                    try:
                                        items.append(json.loads(o2))
                                    except Exception:
                                        continue
                        except Exception:
                            pass

                # 规范化 items 中的每个对象
                loaded_count = 0
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    image_id_raw = item.get('image_id') or item.get('image') or item.get('file')
                    # 统一规范为文件 stem（去掉路径和扩展名），便于与磁盘图片名匹配
                    try:
                        image_id = Path(str(image_id_raw)).stem if image_id_raw else None
                    except Exception:
                        image_id = str(image_id_raw) if image_id_raw else None
                    if not image_id:
                        continue
                    
                    # 支持不同的 bbox 字段名
                    bbox = item.get('bbox') or item.get('bbox_ltwh') or item.get('bbox_xywh') or item.get('bbox_cxcywh')
                    if not bbox:
                        continue

                    # Ensure bbox is [l,t,w,h]
                    if len(bbox) >= 4:
                        l, t, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                    else:
                        continue

                    # 读取置信度与类别（兼容多种键名）
                    try:
                        conf_val = float(item.get('bbox_conf', item.get('confidence', 0.0)))
                    except Exception:
                        conf_val = 0.0
                    try:
                        cat_val = int(item.get('category_id', item.get('class', 0)))
                    except Exception:
                        cat_val = 0
                    # 提取跟踪ID（若存在）
                    track_val = None
                    for k in ("track_id", "id", "trackId", "track"):
                        if k in item:
                            try:
                                track_val = int(item.get(k))
                            except Exception:
                                # 有些可能是字符串或无法转为 int，尽量保留原值
                                try:
                                    track_val = int(float(item.get(k)))
                                except Exception:
                                    track_val = item.get(k)
                            break

                    det = {
                        'bbox': [l, t, w, h],
                        'confidence': conf_val,
                        'category_id': cat_val,
                        'track_id': track_val,
                        'video_id': item.get('video_id', item.get('video', '')),
                        'bbox_conf': conf_val,
                    }

                    if image_id not in self.detection_data:
                        self.detection_data[image_id] = []
                    self.detection_data[image_id].append(det)
                    self._capture_default_metadata(det)
                    loaded_count += 1
                try:
                    print(f"检测JSON加载完成: 记录 {loaded_count} 条，帧键 {len(self.detection_data)} 个")
                except Exception:
                    pass
            except Exception as e:
                print(f"加载检测 JSON 失败: {e}")
        self._update_manual_annotation_state()
        
        # 加载图片列表
        self.image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
            files = sorted(self.image_dir.glob(ext))
            self.image_files.extend(files)
        
        self.total_frames = len(self.image_files)

        # 建立帧索引映射，便于不同数据源对齐
        self._build_frame_key_lookup()
        
        print(f"ImageSequencePlayer: 初始化完成")
        print(f"图片目录: {self.image_dir}")
        print(f"找到图片数量: {self.total_frames}")
        print(f"检测数据帧数: {len(self.detection_data)}")
        # 调试信息：打印部分键与文件stem，便于排查匹配问题
        try:
            sample_keys = list(self.detection_data.keys())[:5]
            sample_files = [p.stem for p in self.image_files[:5]]
            print(f"检测数据示例键: {sample_keys}")
            print(f"图片文件示例stem: {sample_files}")
        except Exception:
            pass

        # 如果提供跟踪 JSON，尝试加载对应数据
        if self.tracking_json_path:
            try:
                self.load_tracking_json(self.tracking_json_path)
            except Exception as exc:
                print(f"ImageSequencePlayer: 加载跟踪数据失败 ({self.tracking_json_path}): {exc}")

        # 如果选择全量预加载（兼容旧行为），一次性加载所有图片到内存（注意内存占用）
        if self.preload_all and self.total_frames > 0:
            try:
                print("ImageSequencePlayer: 开始全量预加载所有图片到内存（可能占用大量内存）...")
                for i, p in enumerate(self.image_files):
                    img = cv2.imread(str(p))
                    if img is not None:
                        with self._cache_lock:
                            self.image_cache[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    else:
                        with self._cache_lock:
                            self.image_cache[i] = None
                print(f"ImageSequencePlayer: 全量预加载完成，共缓存 {len(self.image_cache)} 张图片")
            except Exception as e:
                print(f"ImageSequencePlayer: 全量预加载失败: {e}")

        # 如果使用按需预加载（preload_radius>0），启动后台预加载线程
        if not self.preload_all and self.preload_radius > 0:
            self._preloader_stop = False
            self._preloader_thread = threading.Thread(target=self._preload_worker, name="ImagePreloader", daemon=True)
            self._preloader_thread.start()




    def _copy_detection_data(self, data: Dict[str, List[DetectionData]]) -> Dict[str, List[DetectionData]]:
        """复制检测数据"""
        copied_data = {}
        for frame_id, detections in data.items():
            copied_data[frame_id] = [DetectionData(
                image_id=d.image_id,
                bbox_ltwh=d.bbox_ltwh.copy(),
                bbox_conf=d.bbox_conf,
                video_id=d.video_id,
                category_id=d.category_id,
                track_id=d.track_id
            ) for d in detections]
        return copied_data

    def _capture_default_metadata(self, det: object) -> None:
        """记录检测数据中的默认 video_id 和 category_id 以复用。"""
        try:
            if self.default_video_id is None:
                if isinstance(det, dict):
                    vid = det.get('video_id') or det.get('video')
                else:
                    vid = getattr(det, 'video_id', None)
                if vid not in (None, '', 'manual'):
                    self.default_video_id = vid

            if self.default_category_id is None:
                if isinstance(det, dict):
                    cat = det.get('category_id')
                else:
                    cat = getattr(det, 'category_id', None)
                if cat is not None:
                    try:
                        self.default_category_id = float(cat)
                    except Exception:
                        self.default_category_id = cat
        except Exception:
            pass

    def _update_manual_annotation_state(self) -> None:
        """检测当前数据中是否存在待保存的人工标注。"""
        try:
            for dets in self.detection_data.values():
                for det in dets:
                    if isinstance(det, dict):
                        conf_val = det.get('bbox_conf', det.get('confidence', 0.0))
                    else:
                        conf_val = getattr(det, 'bbox_conf', getattr(det, 'confidence', 0.0))
                    try:
                        if abs(float(conf_val) - 1.0) < 1e-6:
                            self._manual_annotations_pending = True
                            return
                    except Exception:
                        continue
            self._manual_annotations_pending = False
        except Exception:
            self._manual_annotations_pending = False

    def has_manual_annotations_pending(self) -> bool:
        """是否有尚未保存的人工标注。"""
        return self._manual_annotations_pending

    def _preload_worker(self):
        """后台预加载线程：从队列中读取帧索引，并将对应图片加载到缓存中。"""
        while not self._preloader_stop:
            try:
                idx = self._preload_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # bounds check
            if idx < 0 or idx >= self.total_frames:
                try:
                    self._preload_queue.task_done()
                except Exception:
                    pass
                continue

            with self._cache_lock:
                if idx in self.image_cache:
                    try:
                        self._preload_queue.task_done()
                    except Exception:
                        pass
                    continue

            try:
                p = self.image_files[idx]
                img = cv2.imread(str(p))
                arr = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
                with self._cache_lock:
                    self.image_cache[idx] = arr
            except Exception:
                with self._cache_lock:
                    self.image_cache[idx] = None
            finally:
                try:
                    self._preload_queue.task_done()
                except Exception:
                    pass

    def _build_frame_key_lookup(self) -> None:
        """构建用于匹配不同数据源帧键的查找表。"""
        self.frame_key_to_index = {}
        for idx, image_path in enumerate(self.image_files):
            stem = image_path.stem
            if not stem:
                continue

            candidates = [stem, stem.lower(), stem.upper()]
            for candidate in candidates:
                if candidate and candidate not in self.frame_key_to_index:
                    self.frame_key_to_index[candidate] = idx

            digits_all = ''.join(ch for ch in stem if ch.isdigit())
            if digits_all:
                normalized = digits_all.lstrip('0') or '0'
                for candidate in {digits_all, normalized}:
                    if candidate and candidate not in self.frame_key_to_index:
                        self.frame_key_to_index[candidate] = idx

            tail_match = re.search(r'(\d+)$', stem)
            if tail_match:
                tail = tail_match.group(1)
                if tail:
                    normalized_tail = tail.lstrip('0') or '0'
                    for candidate in {tail, normalized_tail}:
                        if candidate and candidate not in self.frame_key_to_index:
                            self.frame_key_to_index[candidate] = idx

            # 同时映射帧索引（0-based / 1-based），方便按序号对齐
            zero_based = str(idx)
            one_based = str(idx + 1)
            if zero_based not in self.frame_key_to_index:
                self.frame_key_to_index[zero_based] = idx
            if one_based not in self.frame_key_to_index:
                self.frame_key_to_index[one_based] = idx

    def _resolve_tracking_frame_index(self, frame_key: str) -> Optional[int]:
        """根据跟踪数据中的帧键解析到图片序列中的帧索引。"""
        if not frame_key:
            return None

        key = str(frame_key).strip()
        if not key:
            return None

        candidates = [key, key.lower(), key.upper(), key.lstrip('0') or '0']

        # 数字提取（整体与尾部）
        digits_all = ''.join(ch for ch in key if ch.isdigit())
        if digits_all:
            candidates.extend([digits_all, digits_all.lstrip('0') or '0'])
        tail_match = re.search(r'(\d+)$', key)
        if tail_match:
            tail = tail_match.group(1)
            candidates.extend([tail, tail.lstrip('0') or '0'])

        # 去重保持顺序
        seen = set()
        ordered_candidates = []
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                ordered_candidates.append(candidate)

        for candidate in ordered_candidates:
            if candidate in self.frame_key_to_index:
                return self.frame_key_to_index[candidate]

        # 尝试按数字索引解析
        try:
            idx = int(key)
            if 0 <= idx < self.total_frames:
                return idx
            if 1 <= idx <= self.total_frames:
                return idx - 1
        except Exception:
            pass

        return None

    def load_tracking_json(self, tracking_json: Optional[str]) -> None:
        """加载跟踪结果 JSON，并映射到帧索引。"""
        if tracking_json is None:
            print("ImageSequencePlayer: 未提供跟踪 JSON 路径")
            return

        path = Path(tracking_json)
        if not path.exists():
            print(f"ImageSequencePlayer: 跟踪 JSON 不存在: {tracking_json}")
            return

        if not self.frame_key_to_index:
            self._build_frame_key_lookup()

        self.tracking_json_path = str(path)
        self.tracking_detections_by_frame = {}
        self.tracking_unmatched_keys = []

        try:
            with path.open('r', encoding='utf-8') as f:
                tracking_data = json.load(f)
        except Exception as exc:
            print(f"ImageSequencePlayer: 解析跟踪 JSON 失败: {exc}")
            return

        if not isinstance(tracking_data, dict):
            print("ImageSequencePlayer: 跟踪 JSON 根节点不是字典，忽略")
            return

        loaded_detections = 0
        matched_frame_keys = set()
        entries_for_merge: List[Dict[str, object]] = []
        updated_image_ids: Set[str] = set()

        for frame_key, tracks in tracking_data.items():
            if not isinstance(tracks, dict):
                continue

            frame_index = self._resolve_tracking_frame_index(frame_key)
            if frame_index is None:
                self.tracking_unmatched_keys.append(str(frame_key))
                continue

            image_key = self._frame_index_to_image_key(frame_index)
            if image_key is None:
                continue

            for track_id, info in tracks.items():
                if not isinstance(info, dict):
                    continue

                bbox_xyxy = info.get('bbox') or info.get('bbox_xyxy') or info.get('bbox_xyxywh')
                if not bbox_xyxy or len(bbox_xyxy) < 4:
                    continue

                try:
                    x1 = float(bbox_xyxy[0])
                    y1 = float(bbox_xyxy[1])
                    third = float(bbox_xyxy[2])
                    fourth = float(bbox_xyxy[3])
                except Exception:
                    continue

                # 默认按 [x1, y1, x2, y2] 解析；若宽高非正，则回退到 [x, y, w, h]
                width = max(0.0, third - x1)
                height = max(0.0, fourth - y1)
                if width <= 0 or height <= 0:
                    width = max(0.0, third)
                    height = max(0.0, fourth)
                if width <= 0 or height <= 0:
                    continue

                confidence = info.get('score', info.get('confidence', info.get('bbox_conf', 0.0)))
                category = info.get('category_id', info.get('class', 0))

                try:
                    track_id_val = int(track_id)
                except Exception:
                    track_id_val = track_id

                det = {
                    'bbox': [x1, y1, width, height],
                    'track_id': track_id_val,
                    'confidence': confidence,
                    'category_id': category,
                    'source': 'tracking',
                }

                self.tracking_detections_by_frame.setdefault(frame_index, []).append(det)
                loaded_detections += 1
                matched_frame_keys.add(frame_index)

                entry_for_file: Dict[str, object] = {
                    'image_id': image_key,
                    'bbox_ltwh': [x1, y1, width, height],
                    'bbox_conf': float(confidence) if confidence is not None else 0.0,
                    'video_id': self.default_video_id if self.default_video_id is not None else 'tracking',
                    'category_id': category if category is not None else (self.default_category_id if self.default_category_id is not None else 0),
                }
                if track_id_val is not None:
                    entry_for_file['track_id'] = track_id_val
                entries_for_merge.append(entry_for_file)

                display_entry = {
                    'bbox': [x1, y1, width, height],
                    'bbox_ltwh': [x1, y1, width, height],
                    'bbox_conf': entry_for_file['bbox_conf'],
                    'track_id': track_id_val,
                    'confidence': confidence,
                    'category_id': entry_for_file['category_id'],
                    'video_id': entry_for_file['video_id'],
                    'source': 'tracking',
                }

                frame_list = self.detection_data.setdefault(image_key, [])
                replaced = False
                for idx, existing in enumerate(frame_list):
                    try:
                        if isinstance(existing, dict):
                            existing_tid = existing.get('track_id') or existing.get('id') or existing.get('track')
                            existing_source = existing.get('source')
                        else:
                            existing_tid = getattr(existing, 'track_id', None)
                            existing_source = getattr(existing, 'source', None)
                        if existing_tid is None:
                            continue
                        if track_id_val is None:
                            continue
                        if str(existing_tid) == str(track_id_val) and existing_source == 'tracking':
                            frame_list[idx] = display_entry
                            replaced = True
                            break
                    except Exception:
                        continue
                if not replaced:
                    frame_list.append(display_entry)

                try:
                    self._capture_default_metadata(display_entry)
                except Exception:
                    pass

                updated_image_ids.add(image_key)

        print(
            f"ImageSequencePlayer: 跟踪数据加载完成，帧数 {len(matched_frame_keys)}，检测 {loaded_detections} 条"
        )
        if self.tracking_unmatched_keys:
            preview = ', '.join(self.tracking_unmatched_keys[:10])
            extra = '' if len(self.tracking_unmatched_keys) <= 10 else '...'
            print(f"ImageSequencePlayer: 未匹配的跟踪帧键示例: {preview}{extra}")

        for image_key in updated_image_ids:
            try:
                self.detections_updated.emit(image_key)
            except Exception:
                pass

        if entries_for_merge and self.detection_json_path:
            try:
                merged = self.save_changes_to_json(extra_entries=entries_for_merge)
                if merged:
                    print(
                        f"ImageSequencePlayer: 已将 {len(entries_for_merge)} 条跟踪结果合并到 {self.detection_json_path}"
                    )
            except Exception as exc:
                print(f"ImageSequencePlayer: 合并跟踪结果到检测文件失败: {exc}")

    
    def delete_detection(self, frame_num: int, detection_index: int, delete_all_frames: bool = True) -> bool:
        """删除指定帧的指定检测框。

        Args:
            frame_num: 目标帧索引。
            detection_index: 当前帧中待删除检测的索引。
            delete_all_frames: True 时沿用原有逻辑（若存在 track_id 则跨帧全部删除），
                False 时无论是否有 track_id 都仅删除当前帧的该检测。
        """
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem
            
            # 解析到检测数据键（考虑 image_id 与文件名不完全一致的情况）
            resolved = self._resolve_frame_id(frame_id) or frame_id
            if resolved in self.detection_data:
                detections = self.detection_data.get(resolved, [])
                if 0 <= detection_index < len(detections):
                    target = detections[detection_index]

                    # 抽取 track_id（兼容 dict 或对象）
                    def _get_tid(d) -> Optional[str]:
                        try:
                            if isinstance(d, dict):
                                for k in ("track_id", "id", "trackId", "track", "tid"):
                                    if k in d and d[k] is not None:
                                        return str(d[k])
                            else:
                                for k in ("track_id", "id", "trackId", "track", "tid"):
                                    v = getattr(d, k, None)
                                    if v is not None:
                                        return str(v)
                        except Exception:
                            pass
                        return None

                    target_tid = _get_tid(target)

                    removed = 0
                    # collect signatures of removed entries to persist deletion to file
                    removed_signatures: Set[Tuple[str, Optional[Tuple[float, float, float, float]], str]] = set()
                    removed_entry_detail: Optional[Tuple[str, object]] = None

                    def _make_signatures(img_key: str, bbox_val, tid_val) -> Set[Tuple[str, Optional[Tuple[float, float, float, float]], str]]:
                        bbox_key: Optional[Tuple[float, float, float, float]]
                        try:
                            if bbox_val and len(bbox_val) >= 4:
                                bbox_key = tuple(round(float(x), 4) for x in bbox_val[:4])
                            else:
                                bbox_key = None
                        except Exception:
                            try:
                                bbox_key = tuple(bbox_val[:4]) if bbox_val else None  # type: ignore[arg-type]
                            except Exception:
                                bbox_key = None
                        tid_key = self._normalize_track_key(tid_val)
                        sigs: Set[Tuple[str, Optional[Tuple[float, float, float, float]], str]] = {
                            (str(img_key), bbox_key, tid_key)
                        }
                        if tid_key:
                            sigs.add((str(img_key), bbox_key, ''))
                        return sigs
                    single_frame_only = (target_tid is None) or (not delete_all_frames)

                    if single_frame_only:
                        try:
                            rem = detections.pop(detection_index)
                            removed = 1
                            removed_entry_detail = (resolved, rem)
                            try:
                                img = resolved
                                if isinstance(rem, dict):
                                    bbox = rem.get('bbox') or rem.get('bbox_ltwh')
                                    tid = rem.get('track_id') or rem.get('id') or rem.get('track')
                                else:
                                    bbox = getattr(rem, 'bbox_ltwh', getattr(rem, 'bbox', None))
                                    tid = getattr(rem, 'track_id', getattr(rem, 'id', None))
                                for sig in _make_signatures(img, bbox, tid):
                                    removed_signatures.add(sig)
                            except Exception:
                                pass
                            try:
                                self.detections_updated.emit(resolved)
                            except Exception:
                                pass
                        except Exception:
                            pass
                    else:
                        # 跨所有帧删除相同 track_id 的检测
                        for key, lst in list(self.detection_data.items()):
                            before = len(lst)
                            new_list = []
                            for d in lst:
                                tid = _get_tid(d)
                                if tid is not None and str(tid) == target_tid:
                                    # record signature for removal
                                    try:
                                        img = key
                                        if isinstance(d, dict):
                                            bbox = d.get('bbox') or d.get('bbox_ltwh')
                                            tid_val = d.get('track_id') or d.get('id') or d.get('track')
                                        else:
                                            bbox = getattr(d, 'bbox_ltwh', getattr(d, 'bbox', None))
                                            tid_val = getattr(d, 'track_id', getattr(d, 'id', None))
                                        for sig in _make_signatures(img, bbox, tid_val):
                                            removed_signatures.add(sig)
                                    except Exception:
                                        pass
                                    removed += 1
                                    continue
                                new_list.append(d)
                            if len(new_list) != before:
                                self.detection_data[key] = new_list
                                try:
                                    self.detections_updated.emit(key)
                                except Exception:
                                    pass

                    # persist deletion to underlying JSON if possible
                    try:
                        if removed and self.detection_json_path:
                            persisted = False
                            if single_frame_only and removed_entry_detail:
                                persisted = self._remove_single_frame_entry_from_file(
                                    removed_entry_detail[0],
                                    removed_entry_detail[1]
                                )
                                if not persisted and removed_signatures:
                                    persisted = self._remove_entries_from_json(removed_signatures)
                            elif removed_signatures:
                                persisted = self._remove_entries_from_json(removed_signatures)
                            if not persisted:
                                print("警告：未能在 saved_data.json 中删除对应条目，请稍后检查文件状态。")
                    except Exception:
                        pass

                    mode_text = "全部帧" if delete_all_frames else "单帧"
                    print(f"删除检测框: 帧{frame_num}, 索引{detection_index}, track_id={target_tid}，模式={mode_text}，共删除 {removed} 个")
                    return removed > 0
        return False

    def _resolve_frame_id(self, frame_stem: str) -> Optional[str]:
        """Resolve a frame file stem to a detection_data key.
        Handles cases where detection image_id has a prefix (e.g. '2new000001') while
        files are named '000001'. Returns the matching key or None.
        """
        # 1) 精确匹配
        if frame_stem in self.detection_data:
            return frame_stem

        # 2) endswith 互相包含匹配
        for key in self.detection_data.keys():
            try:
                if key.endswith(frame_stem) or frame_stem.endswith(key):
                    return key
            except Exception:
                continue

        # 3) 数字后缀匹配（处理不同的前缀/零填充长度）
        import re
        def digits_suffix(s: str) -> Optional[str]:
            m = re.search(r"(\d+)$", s)
            return m.group(1) if m else None
        fs = digits_suffix(frame_stem)
        if fs:
            for key in self.detection_data.keys():
                ks = digits_suffix(key)
                if ks and (ks == fs or ks.endswith(fs) or fs.endswith(ks)):
                    return key

        # 4) 进一步：去除非字母数字后再匹配
        def alnum(s: str) -> str:
            return ''.join(ch for ch in s if ch.isalnum())
        fa = alnum(frame_stem)
        for key in self.detection_data.keys():
            ka = alnum(key)
            if ka.endswith(fa) or fa.endswith(ka):
                return key

        # 调试输出，仅输出少量信息
        try:
            some_keys = list(self.detection_data.keys())[:3]
            print(f"未能为帧 '{frame_stem}' 匹配检测数据键，样例键: {some_keys}")
        except Exception:
            pass
        return None

    def _frame_index_to_image_key(self, frame_idx: int) -> Optional[str]:
        """Map a frame index to the detection数据中的 image_id 键。"""
        try:
            image_file = self.image_files[frame_idx]
        except Exception:
            return None

        frame_id = image_file.stem
        resolved = self._resolve_frame_id(frame_id)
        if resolved:
            return resolved
        return frame_id

    def _normalize_track_key(self, value: Optional[object]) -> str:
        """Return a canonical string key for track identifiers."""
        if value is None:
            return ''
        try:
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped:
                    return ''
                try:
                    num = float(stripped)
                except Exception:
                    return stripped
                if math.isfinite(num):
                    if abs(num - round(num)) < 1e-6:
                        return str(int(round(num)))
                    return str(num)
                return ''

            if isinstance(value, (int,)):
                return str(int(value))

            if isinstance(value, float):
                if not math.isfinite(value):
                    return ''
                if abs(value - round(value)) < 1e-6:
                    return str(int(round(value)))
                return str(value)

            if isinstance(value, (np.integer,)):
                return str(int(value))
            if isinstance(value, (np.floating,)):
                num = float(value)
                if not math.isfinite(num):
                    return ''
                if abs(num - round(num)) < 1e-6:
                    return str(int(round(num)))
                return str(num)
        except Exception:
            pass
        return str(value)
    
    def find_detection_at_position(self, frame_num: int, x: int, y: int) -> Optional[int]:
        """查找指定位置的检测框索引"""
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem
            
            resolved = self._resolve_frame_id(frame_id)
            if not resolved:
                return None
            detections = self.detection_data.get(resolved, [])
            for i, detection in enumerate(detections):
                    # detection may be a dict or an object
                    bbox = None
                    if isinstance(detection, dict):
                        bbox = detection.get('bbox') or detection.get('bbox_ltwh')
                    else:
                        bbox = getattr(detection, 'bbox_ltwh', None) or getattr(detection, 'bbox', None)

                    if not bbox:
                        continue

                    try:
                        left, top, width, height = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                    except Exception:
                        continue

                    if left <= x <= left + width and top <= y <= top + height:
                        return i
        return None
    
    def save_changes_to_json(self, extra_entries: Optional[List[Dict[str, object]]] = None) -> bool:
        """将新增的人工标注（及可选的额外条目）以追加方式保存到 JSON/NDJSON 文件中。"""
        try:
            if not self.detection_json_path:
                return False

            path = Path(self.detection_json_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            structured_payload: Optional[Dict[str, object]] = None
            structured_data_list: Optional[List[Dict[str, object]]] = None

            def _extract_first_json_object_with_remainder(text: str) -> Tuple[Optional[str], str]:
                depth = 0
                in_str = False
                esc = False
                start = None
                for idx, ch in enumerate(text):
                    if start is None:
                        if ch == '{':
                            start = idx
                            depth = 1
                        continue
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == '\\':
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                        continue
                    if ch == '{':
                        depth += 1
                        continue
                    if ch == '}':
                        depth -= 1
                        if depth == 0:
                            return text[start:idx + 1], text[idx + 1:]
                return None, text

            def _parse_loose_structured_file(raw_text: str) -> Tuple[Optional[Dict[str, object]], Optional[List[Dict[str, object]]]]:
                columns_spec: Optional[List[object]] = None
                try:
                    match = re.search(r'"columns"\s*:\s*(\[[^\]]*\])', raw_text, re.S)
                    if match:
                        columns_spec = json.loads(match.group(1))
                except Exception:
                    columns_spec = None

                lines = raw_text.splitlines()
                data_lines: List[str] = []
                tail_lines: List[str] = []
                inside_data = False
                after_data = False

                for line in lines:
                    if not inside_data and not after_data:
                        if '"data"' in line:
                            inside_data = True
                            remainder = line.split('"data":', 1)[1]
                            remainder = remainder.lstrip()
                            if remainder.startswith('['):
                                remainder = remainder[1:]
                            if remainder.strip():
                                closing_idx = remainder.find(']')
                                if closing_idx != -1:
                                    chunk = remainder[:closing_idx]
                                    if chunk.strip():
                                        data_lines.append(chunk)
                                    inside_data = False
                                    after_data = True
                                else:
                                    data_lines.append(remainder)
                        continue
                    if inside_data:
                        closing_idx = line.find(']')
                        if closing_idx != -1:
                            chunk = line[:closing_idx]
                            if chunk.strip():
                                data_lines.append(chunk)
                            inside_data = False
                            after_data = True
                            remainder = line[closing_idx + 1:]
                            if remainder.strip():
                                tail_lines.append(remainder)
                            continue
                        data_lines.append(line)
                    else:
                        tail_lines.append(line)

                if inside_data or not data_lines:
                    return None, None

                data_entries: List[Dict[str, object]] = []
                for chunk in data_lines:
                    snippet = chunk.strip().rstrip(',')
                    if not snippet:
                        continue
                    try:
                        entry = json.loads(snippet)
                    except Exception:
                        continue
                    if isinstance(entry, dict):
                        data_entries.append(entry)

                tail_text = '\n'.join(tail_lines).strip()
                if tail_text:
                    decoder = json.JSONDecoder()
                    idx = 0
                    length = len(tail_text)
                    while idx < length:
                        while idx < length and tail_text[idx].isspace():
                            idx += 1
                        if idx >= length:
                            break
                        try:
                            obj, next_idx = decoder.raw_decode(tail_text, idx)
                        except json.JSONDecodeError:
                            newline = tail_text.find('\n', idx)
                            if newline == -1:
                                break
                            idx = newline + 1
                            continue
                        idx = next_idx
                        if isinstance(obj, dict):
                            data_entries.append(obj)

                payload: Dict[str, object] = {
                    'columns': columns_spec or [],
                    'data': data_entries,
                }
                return payload, payload['data']  # type: ignore[return-value]

            def _attempt_structured_load(existing_path: Path) -> Tuple[Optional[Dict[str, object]], Optional[List[Dict[str, object]]]]:
                try:
                    with existing_path.open('r', encoding='utf-8') as structured_file:
                        payload = json.load(structured_file)
                    if isinstance(payload, dict):
                        data_field = payload.get('data')
                        if isinstance(data_field, list):
                            return payload, data_field
                except json.JSONDecodeError:
                    try:
                        raw_text = existing_path.read_text(encoding='utf-8', errors='ignore')
                    except Exception:
                        raw_text = ''
                    if raw_text:
                        payload, data_field = _parse_loose_structured_file(raw_text)
                        if payload is not None and data_field is not None:
                            return payload, data_field
                    snippet, remainder = _extract_first_json_object_with_remainder(raw_text)
                    if snippet:
                        try:
                            payload = json.loads(snippet)
                        except Exception:
                            payload = None
                        if isinstance(payload, dict):
                            data_field = payload.get('data')
                            if isinstance(data_field, list):
                                if remainder.strip():
                                    decoder = json.JSONDecoder()
                                    idx = 0
                                    length = len(remainder)
                                    while idx < length:
                                        while idx < length and remainder[idx].isspace():
                                            idx += 1
                                        if idx >= length:
                                            break
                                        try:
                                            obj, next_idx = decoder.raw_decode(remainder, idx)
                                        except json.JSONDecodeError:
                                            newline = remainder.find('\n', idx)
                                            if newline == -1:
                                                break
                                            idx = newline + 1
                                            continue
                                        idx = next_idx
                                        if isinstance(obj, dict):
                                            data_field.append(obj)
                                return payload, data_field
                except Exception:
                    return None, None
                return None, None

            if path.exists():
                structured_payload, structured_data_list = _attempt_structured_load(path)
            else:
                name = path.name.lower()
                if 'saved_data' in name:
                    structured_payload = {
                        'columns': ['image_id', 'bbox_ltwh', 'bbox_conf', 'video_id', 'category_id', 'track_id'],
                        'data': []
                    }
                    structured_data_list = structured_payload['data']  # type: ignore[assignment]

            def _update_columns_meta(payload: Optional[Dict[str, object]], records: List[Dict[str, object]]) -> None:
                if not payload or not records:
                    return
                cols = payload.get('columns')
                if cols is None:
                    payload['columns'] = list(records[0].keys())
                    cols = payload['columns']
                if not isinstance(cols, list):
                    return
                existing = {str(col) for col in cols}
                for record in records:
                    for key in record.keys():
                        if key not in existing:
                            cols.append(key)
                            existing.add(key)

            def _get_conf(det) -> float:
                if isinstance(det, dict):
                    return float(det.get('bbox_conf', det.get('confidence', 0.0) or 0.0))
                return float(getattr(det, 'bbox_conf', getattr(det, 'confidence', 0.0) or 0.0))

            def _get_bbox(det) -> List[float]:
                if isinstance(det, dict):
                    source = det.get('bbox') or det.get('bbox_ltwh') or []
                else:
                    source = getattr(det, 'bbox_ltwh', getattr(det, 'bbox', []))
                return list(source) if source else []

            def _extract_track(det) -> Optional[object]:
                if isinstance(det, dict):
                    candidates = [det.get('track_id'), det.get('id'), det.get('trackId'), det.get('track'), det.get('tid')]
                else:
                    candidates = [getattr(det, 'track_id', None), getattr(det, 'id', None)]
                for value in candidates:
                    if value is None:
                        continue
                    if isinstance(value, str) and not value.strip():
                        continue
                    return value
                return None

            def _format_track_value(value: Optional[object]) -> Optional[object]:
                if value is None:
                    return None
                try:
                    if isinstance(value, (int, np.integer)):
                        return float(value)
                    if isinstance(value, (float, np.floating)):
                        if math.isfinite(float(value)):
                            return float(value)
                        return None
                    if isinstance(value, str):
                        stripped = value.strip()
                        if not stripped:
                            return None
                        num = float(stripped)
                        if math.isfinite(num):
                            return float(num)
                        return stripped
                except Exception:
                    return value
                return value

            def _image_key_from_entry(entry) -> str:
                if isinstance(entry, dict):
                    value = entry.get('image_id') or entry.get('image')
                else:
                    value = getattr(entry, 'image_id', None)
                return str(value) if value is not None else ''

            def _group_entries_by_image(entries: List[Dict[str, object]]) -> "OrderedDict[str, List[Dict[str, object]]]":
                grouped: "OrderedDict[str, List[Dict[str, object]]]" = OrderedDict()
                for entry in entries:
                    key = _image_key_from_entry(entry)
                    if key not in grouped:
                        grouped[key] = []
                    grouped[key].append(entry)
                return grouped

            def _merge_entries_with_existing(
                existing: List[Dict[str, object]],
                grouped: "OrderedDict[str, List[Dict[str, object]]]"
            ) -> List[Dict[str, object]]:
                if not grouped:
                    return existing[:]

                merged: List[Dict[str, object]] = []
                total = len(existing)
                for idx, item in enumerate(existing):
                    merged.append(item)
                    current_key = _image_key_from_entry(item)
                    next_key = _image_key_from_entry(existing[idx + 1]) if idx + 1 < total else None
                    if next_key != current_key:
                        additions = grouped.pop(current_key, [])
                        if additions:
                            merged.extend(additions)

                if grouped:
                    for additions in grouped.values():
                        merged.extend(additions)
                return merged

            def _image_key_from_line(text: str) -> str:
                stripped = text.strip().rstrip(',')
                if not stripped:
                    return ''
                try:
                    obj = json.loads(stripped)
                except Exception:
                    return ''
                if not isinstance(obj, dict):
                    return ''
                return _image_key_from_entry(obj)

            def _write_ndjson_with_insertion(
                target_path: Path,
                grouped: "OrderedDict[str, List[Dict[str, object]]]"
            ) -> None:
                if not grouped:
                    return

                if not target_path.exists() or target_path.stat().st_size == 0:
                    with target_path.open('w', encoding='utf-8') as dst:
                        for additions in grouped.values():
                            for entry in additions:
                                json.dump(entry, dst, ensure_ascii=False)
                                dst.write('\n')
                    return

                tmp_path = target_path.with_suffix(target_path.suffix + '.tmp')
                last_write_ended_with_newline = True

                def _write_line(stream, text: str) -> None:
                    nonlocal last_write_ended_with_newline
                    stream.write(text)
                    last_write_ended_with_newline = text.endswith(('\n', '\r'))

                def _write_entries(stream, entries: List[Dict[str, object]]) -> None:
                    nonlocal last_write_ended_with_newline
                    for entry in entries:
                        if not last_write_ended_with_newline:
                            stream.write('\n')
                        json.dump(entry, stream, ensure_ascii=False)
                        stream.write('\n')
                        last_write_ended_with_newline = True

                with target_path.open('r', encoding='utf-8') as src, tmp_path.open('w', encoding='utf-8') as dst:
                    prev_line: Optional[str] = None
                    prev_key: Optional[str] = None

                    for line in src:
                        current_key = _image_key_from_line(line)
                        if prev_line is not None:
                            _write_line(dst, prev_line)
                            if prev_key is not None and current_key != prev_key:
                                additions = grouped.pop(prev_key, [])
                                if additions:
                                    _write_entries(dst, additions)
                        prev_line = line
                        prev_key = current_key

                    if prev_line is not None:
                        _write_line(dst, prev_line)
                        if prev_key is not None:
                            additions = grouped.pop(prev_key, [])
                            if additions:
                                _write_entries(dst, additions)

                    if grouped:
                        for additions in grouped.values():
                            _write_entries(dst, additions)

                tmp_path.replace(target_path)

            def _entry_signature(image_id: Optional[str], bbox: Optional[List[float]], track_val: Optional[object]) -> Tuple[str, Optional[Tuple[float, float, float, float]], str]:
                img_key = str(image_id) if image_id is not None else ''
                if bbox and len(bbox) >= 4:
                    try:
                        bbox_key: Optional[Tuple[float, float, float, float]] = tuple(round(float(x), 4) for x in bbox[:4])
                    except Exception:
                        bbox_key = tuple(bbox[:4])  # type: ignore[arg-type]
                else:
                    bbox_key = None
                track_key = self._normalize_track_key(track_val)
                return (img_key, bbox_key, track_key)

            def _as_dict(det, image_id_fallback=None) -> Dict[str, object]:
                if isinstance(det, dict):
                    bbox = _get_bbox(det)
                    conf = det.get('confidence', det.get('bbox_conf', 0.0))
                    vid = det.get('video_id', '')
                    cat = det.get('category_id', det.get('class', self.default_category_id))
                    img_id = det.get('image_id', image_id_fallback)
                else:
                    bbox = _get_bbox(det)
                    conf = getattr(det, 'bbox_conf', getattr(det, 'confidence', 0.0))
                    vid = getattr(det, 'video_id', self.default_video_id if self.default_video_id is not None else '')
                    cat = getattr(det, 'category_id', getattr(det, 'class', self.default_category_id))
                    img_id = getattr(det, 'image_id', image_id_fallback)

                if (vid in (None, '', 'manual')) and self.default_video_id is not None:
                    vid = self.default_video_id

                if cat is None and self.default_category_id is not None:
                    cat = self.default_category_id
                try:
                    if cat is not None:
                        cat = float(cat)
                except Exception:
                    pass

                track_val = _extract_track(det)

                if len(bbox) < 4:
                    return {}

                entry: Dict[str, object] = {
                    'image_id': str(img_id) if img_id is not None else '',
                    'bbox_ltwh': [float(b) for b in bbox[:4]],
                    'bbox_conf': float(conf) if conf is not None else 0.0,
                    'video_id': str(vid) if vid is not None else '',
                    'category_id': cat,
                }

                formatted_track = _format_track_value(track_val)
                if formatted_track is not None:
                    entry['track_id'] = formatted_track

                return entry

            existing_keys: Set[Tuple[str, Optional[Tuple[float, float, float, float]], str]] = set()
            if structured_data_list is not None:
                for entry in structured_data_list:
                    if not isinstance(entry, dict):
                        continue
                    bbox = entry.get('bbox_ltwh') or entry.get('bbox')
                    track_val = entry.get('track_id') or entry.get('id') or entry.get('track')
                    existing_keys.add(_entry_signature(entry.get('image_id'), bbox, track_val))
            elif path.exists():
                try:
                    with path.open('r', encoding='utf-8') as f:
                        for raw_line in f:
                            line = raw_line.strip()
                            if not line or line in {']', '[', ','}:
                                continue
                            if line.endswith(','):
                                line = line[:-1].strip()
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                            except Exception:
                                try:
                                    data = json.loads(raw_line)
                                except Exception:
                                    continue
                                obj = data
                            if isinstance(obj, list):
                                for entry in obj:
                                    if isinstance(entry, dict):
                                        bbox = entry.get('bbox_ltwh') or entry.get('bbox')
                                        track_val = entry.get('track_id') or entry.get('id') or entry.get('track')
                                        existing_keys.add(_entry_signature(entry.get('image_id'), bbox, track_val))
                                continue
                            if not isinstance(obj, dict):
                                continue
                            bbox = obj.get('bbox_ltwh') or obj.get('bbox')
                            track_val = obj.get('track_id') or obj.get('id') or obj.get('track')
                            existing_keys.add(_entry_signature(obj.get('image_id'), bbox, track_val))
                except Exception as exc:
                    print(f"读取现有检测数据时出错，继续写入新条目: {exc}")

            new_entries: List[Dict[str, object]] = []

            for frame_id, dets in self.detection_data.items():
                for det in dets:
                    try:
                        conf = _get_conf(det)
                    except Exception:
                        conf = 0.0
                    if abs(conf - 1.0) > 1e-6:
                        continue

                    entry = _as_dict(det, image_id_fallback=frame_id)
                    if not entry:
                        continue
                    bbox = entry.get('bbox_ltwh') if isinstance(entry, dict) else None
                    track_val = entry.get('track_id') if isinstance(entry, dict) else None
                    signature = _entry_signature(entry.get('image_id') if isinstance(entry, dict) else None, bbox, track_val)
                    if signature in existing_keys:
                        continue

                    existing_keys.add(signature)
                    new_entries.append(entry)

            if extra_entries:
                for entry in extra_entries:
                    try:
                        if not isinstance(entry, dict):
                            continue
                        img_id = entry.get('image_id')
                        if img_id is None:
                            continue
                        bbox = entry.get('bbox_ltwh') or entry.get('bbox')
                        if not bbox or len(bbox) < 4:
                            continue
                        cleaned_entry: Dict[str, object] = {
                            'image_id': str(img_id),
                            'bbox_ltwh': [float(b) for b in bbox[:4]],
                            'bbox_conf': float(entry.get('bbox_conf', entry.get('confidence', 0.0)) or 0.0),
                            'video_id': str(entry.get('video_id', self.default_video_id if self.default_video_id is not None else 'tracking')),
                            'category_id': entry.get('category_id', self.default_category_id if self.default_category_id is not None else 0),
                        }
                        track_val = entry.get('track_id') or entry.get('id') or entry.get('track')
                        formatted_track = _format_track_value(track_val)
                        if formatted_track is not None:
                            cleaned_entry['track_id'] = formatted_track

                        signature = _entry_signature(cleaned_entry.get('image_id'), cleaned_entry.get('bbox_ltwh'), cleaned_entry.get('track_id'))
                        if signature in existing_keys:
                            continue
                        existing_keys.add(signature)
                        new_entries.append(cleaned_entry)
                    except Exception:
                        continue

            if not new_entries:
                print("没有新的检测条目需要保存，跳过写入。")
                return True

            grouped_new_entries = _group_entries_by_image(new_entries)

            if structured_data_list is not None and structured_payload is not None:
                merged_data = _merge_entries_with_existing(structured_data_list, grouped_new_entries)
                structured_payload['data'] = merged_data
                structured_data_list = merged_data
                _update_columns_meta(structured_payload, new_entries)
                with path.open('w', encoding='utf-8') as f:
                    json.dump(structured_payload, f, ensure_ascii=False, indent=2)
                self._manual_annotations_pending = False
                print(f"成功追加 {len(new_entries)} 条检测数据到: {self.detection_json_path}")
                return True

            _write_ndjson_with_insertion(path, grouped_new_entries)

            self._manual_annotations_pending = False
            print(f"成功追加 {len(new_entries)} 条检测数据到: {self.detection_json_path}")
            return True

        except Exception as e:
            print(f"保存检测数据失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _remove_entries_from_json(
        self,
        signatures: Set[Tuple[str, Optional[Tuple[float, float, float, float]], str]]
    ) -> bool:
        """Remove JSON entries matching provided signatures from detection_json_path."""
        if not self.detection_json_path or not signatures:
            return False

        path = Path(self.detection_json_path)
        if not path.exists():
            return False

        def _bbox_key_from(value) -> Optional[Tuple[float, float, float, float]]:
            if not value or len(value) < 4:
                return None
            try:
                return tuple(round(float(x), 4) for x in value[:4])
            except Exception:
                try:
                    return tuple(value[:4])  # type: ignore[arg-type]
                except Exception:
                    return None

        def _matches(img: str, bbox_val, track_val) -> bool:
            bbox_key = _bbox_key_from(bbox_val)
            track_key = self._normalize_track_key(track_val)
            candidates = {(img, bbox_key, track_key)}
            if track_key:
                candidates.add((img, bbox_key, ''))
            return any(candidate in signatures for candidate in candidates)

        removed_any = False
        try:
            with path.open('r', encoding='utf-8') as f:
                loaded = json.load(f)
        except Exception:
            loaded = None

        if isinstance(loaded, list):
            filtered: List[object] = []
            for entry in loaded:
                if isinstance(entry, dict):
                    img = str(entry.get('image_id') or entry.get('image') or '')
                    bbox = entry.get('bbox_ltwh') or entry.get('bbox')
                    track_val = entry.get('track_id') or entry.get('id') or entry.get('track')
                    if _matches(img, bbox, track_val):
                        removed_any = True
                        continue
                filtered.append(entry)

            if removed_any:
                with path.open('w', encoding='utf-8') as f:
                    json.dump(filtered, f, indent=2, ensure_ascii=False)
                print(f"已从 {self.detection_json_path} 中移除匹配条目")
            return removed_any

        if isinstance(loaded, dict):
            data_section = loaded.get('data') if isinstance(loaded, dict) else None
            if isinstance(data_section, list):
                kept_entries: List[object] = []
                for entry in data_section:
                    if isinstance(entry, dict):
                        img = str(entry.get('image_id') or entry.get('image') or '')
                        bbox = entry.get('bbox_ltwh') or entry.get('bbox')
                        track_val = entry.get('track_id') or entry.get('id') or entry.get('track')
                        if _matches(img, bbox, track_val):
                            removed_any = True
                            continue
                    kept_entries.append(entry)

                if removed_any:
                    loaded['data'] = kept_entries
                    with path.open('w', encoding='utf-8') as f:
                        json.dump(loaded, f, indent=2, ensure_ascii=False)
                    print(f"已从 {self.detection_json_path} 中移除匹配条目")
                return removed_any

            img = str(loaded.get('image_id') or loaded.get('image') or '')
            bbox = loaded.get('bbox_ltwh') or loaded.get('bbox')
            track_val = loaded.get('track_id') or loaded.get('id') or loaded.get('track')
            if _matches(img, bbox, track_val):
                with path.open('w', encoding='utf-8') as f:
                    json.dump([], f, indent=2, ensure_ascii=False)
                print(f"已清空 {self.detection_json_path} 中匹配的对象")
                return True
            return False

        # fallback: treat as JSON lines / concatenated objects
        kept: List[object] = []
        decoder = json.JSONDecoder()
        try:
            with path.open('r', encoding='utf-8') as f:
                buffer = ''
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    buffer += chunk
                    while True:
                        stripped = buffer.lstrip()
                        consumed = len(buffer) - len(stripped)
                        if consumed:
                            buffer = stripped
                        if not buffer:
                            break
                        try:
                            obj, idx = decoder.raw_decode(buffer)
                        except json.JSONDecodeError:
                            break
                        buffer = buffer[idx:]
                        if isinstance(obj, dict):
                            img = str(obj.get('image_id') or obj.get('image') or '')
                            bbox = obj.get('bbox_ltwh') or obj.get('bbox')
                            track_val = obj.get('track_id') or obj.get('id') or obj.get('track')
                            if _matches(img, bbox, track_val):
                                removed_any = True
                                continue
                        kept.append(obj)
        except Exception as exc:
            print(f"从 {self.detection_json_path} 读取流式 JSON 失败: {exc}")
            return False

        if removed_any:
            with path.open('w', encoding='utf-8') as f:
                for obj in kept:
                    json.dump(obj, f, ensure_ascii=False)
                    f.write('\n')
            print(f"已从流式 JSON 文件 {self.detection_json_path} 中移除匹配条目")
        return removed_any

    def _remove_single_frame_entry_from_file(self, image_key: str, detection_obj: object) -> bool:
        """Directly remove one detection entry from saved_data.json without creating new files."""
        if not self.detection_json_path:
            return False

        path = Path(self.detection_json_path)
        if not path.exists():
            return False

        def _bbox_key_from(value) -> Optional[Tuple[float, float, float, float]]:
            if not value or len(value) < 4:
                return None
            try:
                return tuple(round(float(x), 4) for x in value[:4])
            except Exception:
                try:
                    return tuple(value[:4])  # type: ignore[arg-type]
                except Exception:
                    return None

        def _extract_bbox_and_track(det: object) -> Tuple[Optional[Tuple[float, float, float, float]], str]:
            bbox_val = None
            track_val = None
            try:
                if isinstance(det, dict):
                    bbox_val = det.get('bbox') or det.get('bbox_ltwh')
                    track_val = det.get('track_id') or det.get('id') or det.get('track')
                else:
                    bbox_val = getattr(det, 'bbox_ltwh', getattr(det, 'bbox', None))
                    track_val = getattr(det, 'track_id', getattr(det, 'id', None))
            except Exception:
                bbox_val = None
                track_val = None
            return _bbox_key_from(bbox_val), self._normalize_track_key(track_val)

        target_bbox, target_track = _extract_bbox_and_track(detection_obj)
        if target_bbox is None:
            return False

        def _matches_entry(entry: object) -> bool:
            if not isinstance(entry, dict):
                return False
            img = str(entry.get('image_id') or entry.get('image') or '')
            if img != image_key:
                return False
            bbox_val = entry.get('bbox_ltwh') or entry.get('bbox')
            bbox_key = _bbox_key_from(bbox_val)
            if bbox_key != target_bbox:
                return False
            tid_val = entry.get('track_id') or entry.get('id') or entry.get('track')
            tid_key = self._normalize_track_key(tid_val)
            if target_track:
                return tid_key == target_track or (tid_key == '' and target_track == '')
            return True

        # 优先尝试一次性加载（JSON list/dict）
        try:
            with path.open('r', encoding='utf-8') as f:
                loaded = json.load(f)
        except Exception:
            loaded = None

        if isinstance(loaded, list):
            kept_list: List[object] = []
            removed = False
            for entry in loaded:
                if not removed and _matches_entry(entry):
                    removed = True
                    continue
                kept_list.append(entry)
            if removed:
                with path.open('w', encoding='utf-8') as f:
                    json.dump(kept_list, f, ensure_ascii=False, indent=2)
                print(f"已在 {self.detection_json_path} 中删除单帧数据 (JSON 数组模式)")
                return True
            return False

        if isinstance(loaded, dict):
            data_section = loaded.get('data')
            if isinstance(data_section, list):
                kept_entries: List[object] = []
                removed = False
                for entry in data_section:
                    if not removed and _matches_entry(entry):
                        removed = True
                        continue
                    kept_entries.append(entry)
                if removed:
                    loaded['data'] = kept_entries
                    with path.open('w', encoding='utf-8') as f:
                        json.dump(loaded, f, ensure_ascii=False, indent=2)
                    print(f"已在 {self.detection_json_path} 中删除单帧数据 (JSON data 列表模式)")
                    return True
                return False
            if _matches_entry(loaded):
                with path.open('w', encoding='utf-8') as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
                print(f"已清空 {self.detection_json_path} 中匹配的对象")
                return True
            return False

        # 若无法按 JSON 结构解析，则按行处理（NDJSON 或拼接对象）
        try:
            with path.open('r', encoding='utf-8') as src:
                lines = src.readlines()
        except Exception as exc:
            print(f"读取 saved_data.json 失败: {exc}")
            return False

        kept_lines: List[str] = []
        removed = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                kept_lines.append(line)
                continue
            try:
                entry = json.loads(stripped)
            except Exception:
                kept_lines.append(line)
                continue

            if not removed and _matches_entry(entry):
                removed = True
                continue
            kept_lines.append(line)

        if removed:
            try:
                with path.open('w', encoding='utf-8') as f:
                    f.writelines(kept_lines)
                print(f"已在 {self.detection_json_path} 中删除单帧数据 (行模式)")
                return True
            except Exception as exc:
                print(f"写回 saved_data.json 失败: {exc}")
                return False

        print("未在 saved_data.json 中找到匹配的单帧记录")
        return False
    
    
    
    
    def get_detections_for_frame(self, frame_num: int) -> List[DetectionData]:
        """获取指定帧的检测数据"""
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem
            resolved = self._resolve_frame_id(frame_id)
            if not resolved:
                return []
            return self.detection_data.get(resolved, [])
        return []

    def get_tracking_for_frame(self, frame_num: int) -> List[Dict]:
        """获取指定帧的跟踪检测数据。"""
        if 0 <= frame_num < self.total_frames:
            return self.tracking_detections_by_frame.get(frame_num, [])
        return []

    def get_track_id_occurrences(
        self,
        include_detection: bool = True,
        include_tracking: bool = True
    ) -> Dict[str, List[int]]:
        """返回每个 track_id 对应的帧索引列表。"""
        if not include_detection and not include_tracking:
            return {}

        if not self.frame_key_to_index:
            self._build_frame_key_lookup()

        occurrences: Dict[str, Set[int]] = {}

        if include_tracking:
            for frame_idx, dets in self.tracking_detections_by_frame.items():
                for det in dets:
                    tid = det.get('track_id') if isinstance(det, dict) else None
                    if tid is None:
                        continue
                    tid_key = str(tid)
                    if tid_key not in occurrences:
                        occurrences[tid_key] = set()
                    occurrences[tid_key].add(frame_idx)

        if include_detection:
            for frame_key, dets in self.detection_data.items():
                # 跟踪 detection_data 可能使用与图片不同的键，尝试解析为帧索引
                frame_idx = self.frame_key_to_index.get(frame_key)
                if frame_idx is None:
                    frame_idx = self._resolve_tracking_frame_index(frame_key)
                if frame_idx is None:
                    continue

                for det in dets:
                    if isinstance(det, dict):
                        tid = det.get('track_id') or det.get('id') or det.get('trackId') or det.get('track')
                    else:
                        tid = getattr(det, 'track_id', None)
                    if tid is None:
                        continue
                    tid_key = str(tid)
                    if tid_key not in occurrences:
                        occurrences[tid_key] = set()
                    occurrences[tid_key].add(frame_idx)

        return {tid: sorted(list(frames)) for tid, frames in occurrences.items() if frames}

    def get_track_first_frame(self, track_id: str) -> Optional[int]:
        """返回 track_id 首次出现的帧索引。"""
        occurrences = self.get_track_id_occurrences()
        frames = occurrences.get(str(track_id))
        if frames:
            return frames[0]
        return None

    def _convert_track_id_value(self, new_track_id: str, sample: Optional[object]) -> object:
        """根据样本类型将新的 track_id 转换为合适的类型。"""
        if sample is None:
            return new_track_id

        if isinstance(sample, bool):
            return bool(new_track_id)

        if isinstance(sample, int):
            try:
                return int(float(new_track_id))
            except Exception:
                return sample

        if isinstance(sample, float):
            try:
                return float(new_track_id)
            except Exception:
                return sample

        return str(new_track_id)

    def rename_track_id(
        self,
        old_track_id: str,
        new_track_id: str,
        include_detection: bool = True,
        include_tracking: bool = True
    ) -> bool:
        """将指定 track_id 重命名为新值。返回是否发生修改。"""
        if not new_track_id:
            return False

        changed = False
        old_key = self._normalize_track_key(old_track_id)
        new_key_norm = self._normalize_track_key(new_track_id)

        if include_tracking:
            for frame_idx, dets in self.tracking_detections_by_frame.items():
                frame_changed = False
                for det in dets:
                    tid = det.get('track_id') if isinstance(det, dict) else None
                    if tid is None:
                        continue
                    if self._normalize_track_key(tid) == old_key:
                        det['track_id'] = self._convert_track_id_value(new_track_id, tid)
                        changed = True
                        frame_changed = True
                if frame_changed:
                    try:
                        self.detections_updated.emit(f"tracking:{frame_idx}")
                    except Exception:
                        pass

        if include_detection:
            for frame_key, dets in self.detection_data.items():
                frame_changed = False
                for det in dets:
                    if isinstance(det, dict):
                        tid = det.get('track_id') or det.get('id') or det.get('trackId') or det.get('track')
                        if tid is None:
                            continue
                        if self._normalize_track_key(tid) == old_key:
                            new_value = self._convert_track_id_value(new_track_id, tid)
                            det['track_id'] = new_value
                            changed = True
                            frame_changed = True
                    else:
                        tid = getattr(det, 'track_id', None)
                        if tid is None:
                            continue
                        if self._normalize_track_key(tid) == old_key:
                            new_value = self._convert_track_id_value(new_track_id, tid)
                            try:
                                setattr(det, 'track_id', new_value)
                                changed = True
                                frame_changed = True
                            except Exception:
                                pass
                if frame_changed:
                    try:
                        self.detections_updated.emit(str(frame_key))
                    except Exception:
                        pass

        if changed:
            print(f"ImageSequencePlayer: track_id {old_key} 已重命名为 {new_track_id}")
            # 同步写回 saved_data.json（detection_json_path）以保持持久化
            self._update_detection_file_track_id(old_key, new_track_id)

        return changed

    def _update_detection_file_track_id(self, old_track_id: str, new_track_id: str) -> None:
        """将 detection_json_path（saved_data.json）中匹配的 track_id 更新为新值，保持数字格式（如 2.0）。"""
        if not self.detection_json_path:
            return
        path = Path(self.detection_json_path)
        if not path.exists():
            return

        old_norm = self._normalize_track_key(old_track_id)

        def _set_track_fields(entry: dict, new_val: object) -> bool:
            updated = False
            for key in ("track_id", "id", "track"):
                if key in entry:
                    if self._normalize_track_key(entry.get(key)) == old_norm:
                        entry[key] = new_val
                        updated = True
            return updated

        def _to_number(val: str):
            try:
                return float(val)
            except Exception:
                return val

        new_val = _to_number(new_track_id)
        old_key = old_norm

        # 优先尝试整体加载 JSON
        try:
            with path.open('r', encoding='utf-8') as f:
                content = f.read()
            parsed = json.loads(content)
        except Exception:
            parsed = None

        def _process_list(lst: list) -> Tuple[list, bool]:
            changed = False
            out = []
            for item in lst:
                if isinstance(item, dict):
                    if _set_track_fields(item, new_val):
                        changed = True
                    out.append(item)
                else:
                    out.append(item)
            return out, changed

        wrote = False
        if isinstance(parsed, list):
            updated_list, changed_any = _process_list(parsed)
            if changed_any:
                try:
                    with path.open('w', encoding='utf-8') as f:
                        json.dump(updated_list, f, ensure_ascii=False, indent=2)
                    wrote = True
                except Exception:
                    pass

        elif isinstance(parsed, dict):
            changed_any = False
            if 'data' in parsed and isinstance(parsed['data'], list):
                updated_data, changed_any = _process_list(parsed['data'])
                parsed['data'] = updated_data
            else:
                if _set_track_fields(parsed, new_val):
                    changed_any = True
            if changed_any:
                try:
                    with path.open('w', encoding='utf-8') as f:
                        json.dump(parsed, f, ensure_ascii=False, indent=2)
                    wrote = True
                except Exception:
                    pass

        if wrote:
            print(f"ImageSequencePlayer: detection_json_path 已同步 track_id {old_key} -> {new_track_id}")
            return

        # 回退：按行处理（NDJSON 或无法整体解析的场景）
        try:
            with path.open('r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception:
            return

        changed_any = False
        new_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                new_lines.append(line)
                continue
            try:
                obj = json.loads(stripped)
            except Exception:
                new_lines.append(line)
                continue
            if isinstance(obj, dict) and _set_track_fields(obj, new_val):
                changed_any = True
                new_lines.append(json.dumps(obj, ensure_ascii=False) + '\n')
            else:
                new_lines.append(line)

        if changed_any:
            try:
                with path.open('w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                print(f"ImageSequencePlayer: detection_json_path(行模式) 已同步 track_id {old_key} -> {new_track_id}")
            except Exception:
                pass
    # --- Playback API (used by VideoPlayerWidget) ---
    
    def play(self):
        """开始播放图片序列"""
        if not self.is_playing and self.total_frames > 0:
            interval = max(1, int(1000 / self.fps)) if self.fps > 0 else 200
            # start with a precise timer interval for smoother playback
            self.play_timer.start(interval)
            self.is_playing = True

    def pause(self):
        """暂停播放"""
        self.play_timer.stop()
        self.is_playing = False

    def stop(self):
        """停止并回到开头"""
        self.pause()
        self.current_frame = 0
        # notify callback/UI
        if self.frame_callback:
            try:
                self.frame_callback(self.current_frame)
            except Exception:
                pass

    def set_fps(self, fps: float):
        """动态设置播放帧率（FPS）。如果正在播放，会即时调整定时器间隔。"""
        try:
            f = float(fps)
            if f <= 0:
                return
            self.fps = f
            if self.is_playing:
                interval = max(1, int(1000 / self.fps))
                self.play_timer.start(interval)
            print(f"ImageSequencePlayer: FPS 设置为 {self.fps}")
        except Exception as e:
            print(f"ImageSequencePlayer: 无法设置 FPS: {e}")

    def set_playback_speed(self, speed: float) -> None:
        """按倍速调整播放（基于初始化 FPS）。"""
        try:
            if speed <= 0:
                return
            target_fps = self._base_fps * float(speed)
            self.set_fps(target_fps)
        except Exception as exc:
            print(f"ImageSequencePlayer: set_playback_speed 失败: {exc}")

    def shutdown_preloader(self, join_timeout: float = 1.0):
        """停止并清理后台预加载线程（如果存在）。"""
        try:
            if self._preloader_thread and self._preloader_thread.is_alive():
                self._preloader_stop = True
                # allow worker to finish quickly
                try:
                    # wake up worker
                    self._preload_queue.put_nowait(-1)
                except Exception:
                    pass
                try:
                    self._preloader_thread.join(timeout=join_timeout)
                except Exception:
                    pass
        except Exception:
            pass

    def next_frame(self):
        """前进到下一帧（由定时器或外部调用）"""
        if self.current_frame < self.total_frames - 1:
            self.current_frame += 1
            # 发出帧变化信号，供 UI 刷新

            try:
                self.frame_changed.emit(self.current_frame)
            except Exception:
                pass
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception:
                    pass
        else:
            # 到达末尾时停止播放
            self.pause()

    def previous_frame(self):
        """退回到上一帧"""
        if self.current_frame > 0:
            self.current_frame -= 1
            try:
                self.frame_changed.emit(self.current_frame)
            except Exception:
                pass
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception:
                    pass

    def seek_to_frame(self, frame_num: int):
        """跳转到指定帧并通知回调"""
        if 0 <= frame_num < self.total_frames:
            self.current_frame = frame_num
            try:
                self.frame_changed.emit(self.current_frame)
            except Exception:
                pass
            if self.frame_callback:
                try:
                    self.frame_callback(self.current_frame)
                except Exception:
                    pass

    def get_total_frames(self) -> int:
        return self.total_frames

    def get_current_frame(self) -> int:
        return self.current_frame
        
    def get_detections_for_frame(self, frame_num: int) -> List[DetectionData]:
        """获取指定帧的检测数据"""
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem  # 使用文件名作为ID
            resolved = self._resolve_frame_id(frame_id)
            if not resolved:
                return []
            return self.detection_data.get(resolved, [])
        return []
    
    def load_image(self, frame_num: int) -> Optional[np.ndarray]:
        """加载指定帧的图片"""
        if 0 <= frame_num < self.total_frames:
            # 优先从缓存返回（支持全量预加载或按需预加载）
            with self._cache_lock:
                if frame_num in self.image_cache:
                    return self.image_cache.get(frame_num)

            # 未缓存则从磁盘读取
            image_path = self.image_files[frame_num]
            frame = cv2.imread(str(image_path))
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # 缓存当前帧（以便后续快速访问）
                with self._cache_lock:
                    self.image_cache[frame_num] = rgb

                # 将前后 preload_radius 帧加入预加载队列（按需预加载模式）
                if not self.preload_all and self.preload_radius > 0:
                    start = max(0, frame_num - self.preload_radius)
                    end = min(self.total_frames - 1, frame_num + self.preload_radius)
                    for idx in range(start, end + 1):
                        with self._cache_lock:
                            if idx in self.image_cache:
                                continue
                        try:
                            # non-blocking enqueue
                            self._preload_queue.put_nowait(idx)
                        except Exception:
                            pass

                return rgb
        return None
    
    def add_manual_annotation(
        self,
        frame_num: int,
        x: int,
        y: int,
        width: int = 50,
        height: int = 100,
        track_id: Optional[Union[int, str]] = None,
        use_sam: bool = True,
    ) -> Optional[DetectionData]:
        """添加人工标注。

        Args:
            frame_num: 目标帧索引。
            x, y, width, height: 像素坐标的左上角与尺寸。
            track_id: 人工指定的 track_id。
            use_sam: 如果为 True，保持原有逻辑，自动触发 SAM 跟踪；
                如果为 False，仅在当前帧添加，不触发 SAM。
        """
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem

            normalized_track_id: Optional[str] = None
            if track_id is not None:
                normalized_track_id = str(track_id).strip()
                if not normalized_track_id:
                    normalized_track_id = None
            
            # 创建新的检测数据
            video_id_value = self.default_video_id if self.default_video_id is not None else "manual"
            category_value: Union[int, float, str]
            if self.default_category_id is not None:
                category_value = self.default_category_id
            else:
                category_value = 1.0
            try:
                category_value = float(category_value)
            except Exception:
                pass

            track_value: Optional[Union[int, float, str]] = None
            if normalized_track_id is not None:
                try:
                    num = float(normalized_track_id)
                    if math.isfinite(num):
                        track_value = num
                    else:
                        track_value = normalized_track_id
                except Exception:
                    track_value = normalized_track_id

            detection = DetectionData(
                image_id=frame_id,
                bbox_ltwh=[float(x), float(y), float(width), float(height)],
                bbox_conf=1.0,  # 人工标注置信度为1.0
                video_id=str(video_id_value),
                category_id=category_value,
                track_id=track_value
            )
            
            # 添加到检测数据
            if frame_id not in self.detection_data:
                self.detection_data[frame_id] = []
            
            self.detection_data[frame_id].append(detection)
            self._capture_default_metadata(detection)
            self.manual_annotation_counter += 1
            self._manual_annotations_pending = True
            
            if normalized_track_id is not None:
                print(f"添加人工标注: 帧{frame_num}, bbox={detection.bbox_ltwh}, track_id={normalized_track_id}")
            else:
                print(f"添加人工标注: 帧{frame_num}, bbox={detection.bbox_ltwh}, 未指定 track_id")
            
            # auto-persist the newly added annotation whenever possible
            if self.detection_json_path:
                saved = self.save_changes_to_json()
                if not saved:
                    print("自动保存人工标注失败，请稍后手动保存或检查文件路径。")
            else:
                print("自动保存人工标注失败：未配置检测数据文件路径。")

            if use_sam:
                self._dispatch_tracking_request(frame_num, detection, normalized_track_id)

            # 发送更新信号
            self.detections_updated.emit(frame_id)
            return detection
        
        return None
    
    def _dispatch_tracking_request(
        self,
        frame_idx: int,
        detection: DetectionData,
        track_identifier: Optional[Union[str, int, float]]
    ) -> None:
        """触发 curl 请求，将新的人工标注提交给跟踪服务。"""
        try:
            if detection is None:
                return

            bbox = getattr(detection, 'bbox_ltwh', None)
            if not bbox or len(bbox) < 4:
                return

            try:
                x, y, w, h = [float(v) for v in bbox[:4]]
            except Exception:
                return

            bbox_xyxy = [round(x, 4), round(y, 4), round(x + w, 4), round(y + h, 4)]

            def _coerce_obj_id(value: Optional[Union[str, int, float]]) -> Optional[Union[int, float, str]]:
                if value is None:
                    return None
                if isinstance(value, (int, np.integer)):
                    return int(value)
                if isinstance(value, (float, np.floating)):
                    num = float(value)
                    if not math.isfinite(num):
                        return None
                    if abs(num - round(num)) < 1e-6:
                        return int(round(num))
                    return num
                if isinstance(value, str):
                    stripped = value.strip()
                    if not stripped:
                        return None
                    try:
                        num = float(stripped)
                        if math.isfinite(num):
                            if abs(num - round(num)) < 1e-6:
                                return int(round(num))
                            return num
                    except Exception:
                        return stripped
                    return stripped
                return value

            obj_source = track_identifier if track_identifier is not None else getattr(detection, 'track_id', None)
            obj_id = _coerce_obj_id(obj_source)
            if obj_id is None:
                print("自动跟踪请求跳过：缺少 object_id")
                return

            payload = {
                "frame_idx": int(frame_idx),
                "obj_id": obj_id,
                "bbox": bbox_xyxy,
                "max_frame_num_to_track": 50,
                "max_frame_num_to_track_backward": 0,
            }

            payload_json = json.dumps(payload, ensure_ascii=False)
            escaped_payload = payload_json.replace("'", "''")
            curl_command = (
                "curl -Method POST \"http://localhost:8848/track\" "
                "-Headers @{ \"Content-Type\" = \"application/json\" } "
                f"-Body '{escaped_payload}'"
            )

            tracking_output_dir = Path("E:/Git_file/sam2/tmp/sam2_tracking_results")
            existing_snapshot: Dict[str, float] = {}
            start_time = time.time()
            if tracking_output_dir.exists():
                try:
                    for candidate in tracking_output_dir.glob("tracking_result*.json"):
                        try:
                            existing_snapshot[candidate.name] = candidate.stat().st_mtime
                        except Exception:
                            continue
                except Exception:
                    existing_snapshot = {}

            def _run_curl():
                try:
                    creation_flag = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                    subprocess.Popen(
                        ["powershell", "-NoProfile", "-Command", curl_command],
                        creationflags=creation_flag if creation_flag else 0,
                    )
                    print(
                        f"自动跟踪请求已发送: frame_idx={payload['frame_idx']}, obj_id={obj_id}, bbox={bbox_xyxy}"
                    )
                except Exception as exc:
                    print(f"自动跟踪请求失败: {exc}")

            threading.Thread(target=_run_curl, name="AutoTrackingCurl", daemon=True).start()

            def _watch_for_result():
                if not tracking_output_dir.exists():
                    return
                timeout_seconds = 120
                poll_interval = 2.0
                while time.time() - start_time <= timeout_seconds:
                    newest_path = None
                    newest_mtime = 0.0
                    try:
                        for candidate in tracking_output_dir.glob("tracking_result*.json"):
                            try:
                                mtime = candidate.stat().st_mtime
                            except Exception:
                                continue
                            if mtime < start_time - 0.5:
                                continue
                            if candidate.name not in existing_snapshot or mtime > existing_snapshot.get(candidate.name, 0.0):
                                if mtime > newest_mtime:
                                    newest_mtime = mtime
                                    newest_path = candidate
                    except Exception:
                        newest_path = None

                    if newest_path is not None:
                        print(f"自动检测到新的跟踪结果文件: {newest_path}")
                        try:
                            self.load_tracking_json(str(newest_path))
                        except Exception as exc:
                            print(f"自动加载跟踪结果失败: {exc}")
                        return
                    time.sleep(poll_interval)
                print("自动跟踪请求：在超时时间内未检测到新的跟踪结果文件")

            if tracking_output_dir.exists():
                threading.Thread(target=_watch_for_result, name="TrackingResultWatcher", daemon=True).start()
        except Exception as exc:
            print(f"自动跟踪流程异常: {exc}")

    
    def get_manual_annotations(self, frame_num: int) -> List[DetectionData]:
        """获取人工标注"""
        if 0 <= frame_num < self.total_frames:
            image_file = self.image_files[frame_num]
            frame_id = image_file.stem
            
            if frame_id in self.detection_data:
                return [d for d in self.detection_data[frame_id] if d.bbox_conf == 1.0]
        return []
