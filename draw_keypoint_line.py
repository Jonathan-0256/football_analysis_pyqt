#!/usr/bin/env python3
"""
Draw 'lines' entries from saved_image_data.json onto image files using OpenCV.

Behavior:
- Loads frames from saved_image_data.json (list or dict).
- For each selected frame, finds an image to draw on (either the frame's 'file_path' if it exists,
  or a provided --images-root directory where images are matched by basename of file_path).
- Draws each named line in frame['lines'] by connecting the listed points. Points are expected
  to be normalized coordinates (x,y in [0,1]) and are scaled to the image size.
- If a line contains only one point, a circle and label are drawn for that point.
- Outputs images to --out-dir with suffix _lines.png.

Usage examples:
  # draw for one frame (index 0) and use images found under images/ by basename
  python draw_keypoint_line.py --saved data/results/state/saved_image_data.json --images-root images/ --frame-index 0 --out-dir out_lines

  # draw single frame onto a single image file (helpful for testing)
  python draw_keypoint_line.py --saved data/results/state/saved_image_data.json --single-image E:\\\\full\\\\path\\\\image.jpg --image-id 2new000001 --out-dir out_lines

  # render all frames (be careful - many files)
  python draw_keypoint_line.py --saved data/results/state/saved_image_data.json --images-root images/ --all --out-dir out_lines

"""
import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np


def load_saved_frames(saved_path: Path) -> List[Dict[str, Any]]:
    if not saved_path or not saved_path.exists():
        return []
    text = saved_path.read_text(encoding='utf-8', errors='ignore')
    try:
        raw = json.loads(text)
    except Exception:
        # First, try to normalize comma-separated objects by wrapping them into an array and stripping trailing commas
        text_clean = re.sub(r",\s*}", "}", text)
        text_clean = re.sub(r",\s*]", "]", text_clean)
        pseudo = text_clean.strip().rstrip(',')
        if not pseudo.startswith('['):
            pseudo = f'[{pseudo}]'
        try:
            raw = json.loads(pseudo)
        except Exception:
            # Try blocks separated by blank lines (each block a JSON object), else fallback to JSONL
            items = []
            blocks = re.split(r"\n\s*\n", text_clean)
            for blk in blocks:
                s = blk.strip()
                if not s:
                    continue
                try:
                    items.append(json.loads(s))
                    continue
                except Exception:
                    # fallback per-line
                    for line in s.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            items.append(json.loads(line))
                        except Exception:
                            continue
            raw = items

    items = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                entry = dict(v)
                if 'image_id' not in entry and 'id' not in entry and 'file' not in entry:
                    entry['image_id'] = k
                items.append(entry)
    return items


def build_frame_maps(saved_path: Path = None, frames: List[Dict[str, Any]] = None):
    """Return (frame_lines, frame_id_map).

    frame_lines: mapping from integer frame index -> lines dict
    frame_id_map: mapping from frame id (string) -> frame index
    """
    if frames is None:
        if saved_path:
            frames = load_saved_frames(saved_path)
        else:
            frames = []
            
    frame_lines = {}
    frame_keypoints = {}
    frame_id_map = {}
    for entry in frames:
        try:
            idx = entry.get('frame')
            if idx is None:
                # try alternate keys
                idx = entry.get('frame_index')
            if idx is None:
                # try to parse trailing digits from id
                fid = str(entry.get('id') or entry.get('image_id') or '')
                m = re.search(r"(\d+)$", fid)
                if m:
                    idx = int(m.group(1)) - 1 if len(m.group(1)) > 0 else None
            if idx is None:
                continue
            idx = int(idx)
            lines = entry.get('lines') or {}
            frame_lines[idx] = lines
            keypoints = entry.get('keypoints') or {}
            frame_keypoints[idx] = keypoints
            fid = str(entry.get('id') or entry.get('image_id') or '')
            if fid:
                frame_id_map[fid] = idx
        except Exception:
            continue
    return frame_lines, frame_keypoints, frame_id_map


class FrameDataHandler:
    """
    Helper class to manage reading and writing frame line data.
    """
    def __init__(self, saved_path: Path):
        self.saved_path = Path(saved_path)
        self.frames = load_saved_frames(self.saved_path)
        # Use the loaded frames to build the map, avoiding double read
        self.frame_lines, self.frame_keypoints, self.frame_id_map = build_frame_maps(frames=self.frames)

    def save_line(self, frame_identifier: Any, line_name: str, points: List[Dict[str, float]]):
        """
        Save a line to the specified frame and write to disk.
        frame_identifier: can be integer index or string ID.
        """
        # Find target frame index
        target_idx = None
        if isinstance(frame_identifier, int):
            target_idx = frame_identifier
        else:
            s_id = str(frame_identifier)
            target_idx = self.frame_id_map.get(s_id)
            if target_idx is None:
                # Try to find by iterating if map failed (e.g. partial match logic in build_frame_maps)
                # But build_frame_maps logic is robust. If not in map, maybe it's not in frames.
                pass

        if target_idx is None or target_idx < 0 or target_idx >= len(self.frames):
            print(f"FrameDataHandler: Frame {frame_identifier} not found.")
            return

        frame = self.frames[target_idx]
        
        # Update in memory
        lines = frame.setdefault('lines', {})
        if not isinstance(lines, dict):
            lines = {}
            frame['lines'] = lines
        
        # Append or create
        existing = lines.setdefault(line_name, [])
        if isinstance(existing, list):
            existing.extend(points)
        else:
            lines[line_name] = list(points)
            
        # Update internal map cache
        self.frame_lines[target_idx] = lines
        
        # Write to disk
        try:
            # Write to a temp file first
            temp_path = self.saved_path.with_suffix('.tmp')
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(self.frames, f, indent=2, ensure_ascii=False)
            temp_path.replace(self.saved_path)
            print(f"FrameDataHandler: Saved line '{line_name}' to frame {target_idx} in {self.saved_path}")
        except Exception as e:
            print(f"FrameDataHandler: Failed to save file: {e}")


def find_image_for_frame(frame: Dict[str, Any], images_root: Path = None, single_image: Path = None) -> Path:
    # Priority: single_image (if provided and matches image id), then frame['file_path'] if exists, then images_root/basename
    if single_image and single_image.exists():
        return single_image

    fp = frame.get('file_path') or frame.get('file') or frame.get('image')
    if fp:
        p = Path(fp)
        if p.exists():
            return p
        # try basename under images_root
        if images_root:
            cand = images_root / p.name
            if cand.exists():
                return cand

    # fallback: if images_root contains a file named by frame index or id
    if images_root and images_root.exists():
        # try by id
        fid = str(frame.get('id') or frame.get('image_id') or '')
        if fid:
            # try files that startwith fid
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
                for c in images_root.glob(ext):
                    if c.name.startswith(fid):
                        return c
        # try by frame number
        fr = frame.get('frame')
        if fr is not None:
            for ext in ('jpg', 'jpeg', 'png', 'bmp'):
                cand = images_root / f"{int(fr):06d}.{ext}"
                if cand.exists():
                    return cand

    return None


def draw_lines_on_image(img: np.ndarray, lines_obj: Dict[str, List[Dict[str, float]]], color_map: Dict[str, tuple] = None) -> np.ndarray:
    h, w = img.shape[:2]
    if color_map is None:
        color_map = {}

    # default color palette
    palette = [
        (0, 0, 255),
        (0, 255, 0),
        (255, 0, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 255, 0),
        (128, 0, 128),
        (0, 128, 255),
    ]

    idx = 0
    for name, pts in (lines_obj or {}).items():
        color = color_map.get(name)
        if color is None:
            color = palette[idx % len(palette)]
            idx += 1

        # convert normalized pts to pixel coordinates
        coords = []
        for p in pts:
            try:
                x = float(p.get('x', 0))
                y = float(p.get('y', 0))
            except Exception:
                continue
            px = int(round(x * w))
            py = int(round(y * h))
            px = max(0, min(px, w - 1))
            py = max(0, min(py, h - 1))
            coords.append((px, py))

        if not coords:
            continue

        if len(coords) == 1:
            (x, y) = coords[0]
            cv2.circle(img, (x, y), radius=6, color=color, thickness=-1)
            cv2.putText(img, name, (x + 8, max(12, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        else:
            arr = np.array(coords, dtype=np.int32)
            cv2.polylines(img, [arr], isClosed=False, color=color, thickness=3, lineType=cv2.LINE_AA)
            for (x, y) in coords:
                cv2.circle(img, (x, y), radius=4, color=color, thickness=-1)
            # label at first point
            x0, y0 = coords[0]
            cv2.putText(img, name, (x0 + 6, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return img


def append_lines_to_frames(frames: List[Dict[str, Any]], indices: List[int], line_name: str, new_points: List[Dict[str, float]]):
    if not line_name or not new_points:
        return frames
    for i in indices:
        if i < 0 or i >= len(frames):
            continue
        frame = frames[i]
        if not isinstance(frame, dict):
            continue
        lines = frame.setdefault('lines', {})
        if not isinstance(lines, dict):
            continue
        existing = lines.setdefault(line_name, [])
        if isinstance(existing, list):
            existing.extend(new_points)
        else:
            lines[line_name] = list(new_points)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved', '-s', default='E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_image_data.json', help='saved_image_data.json path')
    parser.add_argument('--images-root', help='Directory containing image sequence; used to resolve frame file names')
    parser.add_argument('--single-image', help='Path to a single image to draw on (overrides per-frame file resolution)')
    parser.add_argument('--frame-index', type=int, help='Frame index (0-based) to draw')
    parser.add_argument('--image-id', help='Frame image id (matches frame["id"] or frame["image_id"])')
    parser.add_argument('--all', action='store_true', help='Render all frames')
    parser.add_argument('--out-dir', default='out_lines', help='Output directory')
    parser.add_argument('--append-line-name', help='Line name to append into selected frames')
    parser.add_argument('--append-line-points', help='JSON list of points to append, e.g. [{"x":0.1,"y":0.2}]')
    parser.add_argument('--save-updated', default='E:\\Git_file\\pyqt6_test\\data\\results\\state_30s-1\\saved_image_data-new.json', help='Path to write updated saved data; defaults to overwrite --saved')
    args = parser.parse_args()

    saved_path = Path(args.saved)
    frames = load_saved_frames(saved_path)
    if not frames:
        print(f'No frames loaded from {saved_path}')
        return

    images_root = Path(args.images_root) if args.images_root else None
    single_image = Path(args.single_image) if args.single_image else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    if args.all:
        selected = list(range(len(frames)))
    elif args.frame_index is not None:
        selected = [args.frame_index]
    elif args.image_id:
        for i, f in enumerate(frames):
            if str(f.get('id') or f.get('image_id') or '') == args.image_id:
                selected.append(i)
                break
    else:
        # default: first frame
        selected = [0]

    if args.append_line_name and args.append_line_points:
        try:
            new_points = json.loads(args.append_line_points)
        except Exception as exc:
            print(f'Failed to parse append-line-points: {exc}')
            return
        if not isinstance(new_points, list):
            print('append-line-points must be a JSON list of point objects')
            return
        frames = append_lines_to_frames(frames, selected, args.append_line_name, new_points)
        target_path = Path(args.save_updated) if args.save_updated else saved_path
        target_path.write_text(json.dumps(frames, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Updated saved data written to {target_path}')

    for i in selected:
        if i < 0 or i >= len(frames):
            print(f'skipping invalid frame index {i}')
            continue
        frame = frames[i]
        img_path = find_image_for_frame(frame, images_root=images_root, single_image=single_image)
        if img_path is None:
            print(f'No image found for frame index {i} (id={frame.get("id")}), skipping')
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f'Failed to read image {img_path}, skipping')
            continue

        lines_obj = frame.get('lines') or {}
        out_img = draw_lines_on_image(img, lines_obj)

        basename = Path(img_path).stem
        out_file = out_dir / f"{basename}_lines.png"
        cv2.imwrite(str(out_file), out_img)
        print(f'Wrote {out_file}')


if __name__ == '__main__':
    main()
