#!/usr/bin/env python3
"""Merge highly-overlapping bounding boxes within the same image."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

# 可以直接修改下面三个常量来指定默认的输入文件、输出文件和IoU阈值
# 当运行脚本时不传命令行参数，就会使用这些默认值
DEFAULT_INPUT_PATH = Path(r"E:\Git_file\pyqt6_test\data\results\state_30s-1\saved_data.json")
DEFAULT_OUTPUT_PATH = Path(r"E:\Git_file\pyqt6_test\data\results\state_30s-1\saved_data_dedup.json")
DEFAULT_IOU_THRESHOLD = 0.3

BBox = Sequence[float]
Detection = Dict[str, Any]


def ltwh_to_xyxy(bbox: BBox) -> List[float]:
    x1, y1, w, h = bbox
    return [x1, y1, x1 + w, y1 + h]


def xyxy_to_ltwh(bbox: BBox) -> List[float]:
    x1, y1, x2, y2 = bbox
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def intersection_xyxy(boxes: Iterable[BBox]) -> List[float] | None:
    boxes = list(boxes)
    if not boxes:
        return None

    x1 = max(box[0] for box in boxes)
    y1 = max(box[1] for box in boxes)
    x2 = min(box[2] for box in boxes)
    y2 = min(box[3] for box in boxes)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def intersection_two(box_a: BBox, box_b: BBox) -> List[float] | None:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_area(bbox: BBox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def iou_ltwh(box_a: BBox, box_b: BBox) -> float:
    a = ltwh_to_xyxy(box_a)
    b = ltwh_to_xyxy(box_b)
    inter = intersection_two(a, b)
    if inter is None:
        return 0.0
    inter_area = bbox_area(inter)
    union = bbox_area(a) + bbox_area(b) - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def connected_components(detections: List[Detection], threshold: float) -> List[List[int]]:
    comps: List[List[int]] = []
    n = len(detections)
    visited = [False] * n
    for idx in range(n):
        if visited[idx]:
            continue
        stack = [idx]
        component: List[int] = []
        while stack:
            current = stack.pop()
            if visited[current]:
                continue
            visited[current] = True
            component.append(current)
            for other in range(n):
                if visited[other] or other == current:
                    continue
                if iou_ltwh(detections[current]["bbox_ltwh"], detections[other]["bbox_ltwh"]) > threshold:
                    stack.append(other)
        comps.append(component)
    return comps


def merge_component(detections: List[Detection], component: List[int]) -> List[Detection]:
    if len(component) <= 1:
        return [detections[component[0]]]

    members = [detections[i] for i in component]
    xyxys = [ltwh_to_xyxy(det["bbox_ltwh"]) for det in members]
    overlap = intersection_xyxy(xyxys)

    if overlap is None:
        # Fall back to intersection of the best-overlapping pair if the global intersection disappears.
        best_pair_overlap: List[float] | None = None
        best_iou = -1.0
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                score = iou_ltwh(members[i]["bbox_ltwh"], members[j]["bbox_ltwh"])
                if score > best_iou:
                    best_iou = score
                    best_pair_overlap = intersection_two(xyxys[i], xyxys[j])
        overlap = best_pair_overlap

    anchor = max(members, key=lambda det: det.get("bbox_conf", 0.0))
    merged = deepcopy(anchor)
    if overlap is not None:
        merged["bbox_ltwh"] = xyxy_to_ltwh(overlap)
    return [merged]


def dedupe_detections(detections: List[Detection], threshold: float) -> List[Detection]:
    merged: List[Detection] = []
    for component in connected_components(detections, threshold):
        merged.extend(merge_component(detections, component))
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remove redundant bounding boxes per image")
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the JSON-lines detection file; optional if DEFAULT_INPUT_PATH is set",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Where to store the cleaned JSON-lines file (defaults to <input>_dedup.json or DEFAULT_OUTPUT_PATH)",
    )
    parser.add_argument(
        "-t",
        "--iou-threshold",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help="IoU threshold used to consider boxes redundant (default: 0.5)",
    )
    return parser.parse_args()


def load_detections(path: Path) -> tuple[List[str], Dict[str, List[Detection]]]:
    order: List[str] = []
    per_image: Dict[str, List[Detection]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = str(record.get("image_id"))
            if image_id not in per_image:
                order.append(image_id)
            per_image[image_id].append(record)
    return order, per_image


def main() -> None:
    args = parse_args()
    input_path = args.input or (Path(DEFAULT_INPUT_PATH) if DEFAULT_INPUT_PATH else None)
    if not input_path:
        raise SystemExit("请在命令行提供输入文件，或在脚本顶部设置 DEFAULT_INPUT_PATH")
    output_path: Path
    if args.output:
        output_path = args.output
    elif DEFAULT_OUTPUT_PATH:
        output_path = Path(DEFAULT_OUTPUT_PATH)
    else:
        output_path = input_path.with_name(f"{input_path.stem}_dedup{input_path.suffix}")

    image_order, per_image = load_detections(input_path)

    total_before = sum(len(v) for v in per_image.values())
    total_after = 0

    with output_path.open("w", encoding="utf-8") as outfile:
        for image_id in image_order:
            cleaned = dedupe_detections(per_image[image_id], args.iou_threshold)
            total_after += len(cleaned)
            for det in cleaned:
                outfile.write(json.dumps(det, ensure_ascii=True))
                outfile.write("\n")

    print(f"Processed {len(image_order)} images")
    print(f"Detections before: {total_before}")
    print(f"Detections after: {total_after}")
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
