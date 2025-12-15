import bisect
import glob
import json
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import screeninfo  # pip install screeninfo

def load_enhanced_data(folder_path):
    """加载 enhanced.json 文件"""
    enhanced_file = glob.glob(os.path.join(folder_path, "*_Enhanced.json"))[0]
    print(enhanced_file)
    if not os.path.exists(enhanced_file):
        raise FileNotFoundError(f"enhanced.json not found in {folder_path}")
    with open(enhanced_file, 'r') as f:
        return json.load(f)

def get_video_path(folder_path):
    """查找文件夹中的mp4视频文件"""
    for file in os.listdir(folder_path):
        if file.endswith('.mp4'):
            return os.path.join(folder_path, file)
    raise FileNotFoundError(f"No .mp4 video found in {folder_path}")

def get_kickoff_times(enhanced_data):
    """从 enhanced_data 中提取 KICK OFF 事件的时间"""
    kickoff_times = []
    for row in enhanced_data['rows']:
        if row['row_name'] == 'KICK OFF':  # KICK OFF times: [141.995, 4065.59333333, 7797.63166667, 8957.778333329998]
            for clip in row['clips']:
                # kickoff_times.append(clip['time_start'])
                kickoff_times.append(clip['qualifiers']['qualifiers_array'][0]['time'])
    return sorted(kickoff_times)

def get_relevant_stage(video_time, intervals):
    """查找 video_time 属于哪个 kickoff 区间"""
    for start, end, stage_idx in intervals:
        if start <= video_time <= end:
            return stage_idx, start, end
    return None, None, None

def build_intervals(kickoff_times, folder_path):
    """
    根据 kickoff_times 和 parse_filename 分区间
    返回: [(start_time, end_time, stage_key), ...]
    """
    intervals = []
    files_by_stage = defaultdict(list)

    centroids_files = glob.glob(os.path.join(folder_path, 'centroids', '*football.samples.centroids'))
    # 按 num1 分类文件
    for f in centroids_files:
        parsed = parse_filename(f)
        if parsed:
            num1, num2, num3 = parsed
            files_by_stage[num1].append((f, num2, num3))

    for i, ko_time in enumerate(kickoff_times, start=1):
        stage_files = files_by_stage[i]
        if not stage_files:
            continue

        # ✅ 按 (num2, num3) 排序，而不是字符串排序
        stage_files.sort(key=lambda x: (x[1], x[2]))

        # 找最后一个文件的最后一个时间
        last_file = stage_files[-1][0]
        print('last file:\t', last_file)
        with open(last_file, "r") as f:
            data = json.load(f)
        people = data.get("samples", {}).get("people", [])
        last_time = 0.0
        for p in people:
            if "centroid" in p:
                if p["centroid"]:
                    last_time = max(last_time, p["centroid"][-1]["time"])

        file_count = len(stage_files)
        end_time = ko_time + (file_count - 1) * 60 + last_time
        intervals.append((ko_time, end_time, i))

    return intervals

def find_nearest_pos(pos_data, query_time):
    """找到 pos_data 中最接近 query_time 的 pos"""
    times = sorted(list(pos_data.keys()))
    print('最大时间点：\t:', times[-1])
    idx = bisect.bisect_left(times, query_time)

    if idx == 0:
        return pos_data[times[0]]
    if idx == len(times):   # 超出最大time则无数据
        if abs(query_time - times[-1]) > 1:
            print('超出：', abs(query_time - times[-1]))
            return []
        else:
            return pos_data[times[-1]]

    before_time = times[idx - 1]
    after_time = times[idx]
    # 比较哪个更接近
    if abs(before_time - query_time) <= abs(after_time - query_time):
        print('最接近的时间:\t', before_time, '球员数:\t', len(pos_data[before_time]))
        return pos_data[before_time]
    else:
        print('最接近的时间:\t', after_time, '球员数:\t', len(pos_data[after_time]))
        return pos_data[after_time]

def parse_filename(filename: str):
    """
    解析文件名，返回 (num1, num2, num3)
    """
    pattern = r"_(\d+)_(\d+)(?:_(\d+))?\.football\.samples\.centroids$"
    match = re.search(pattern, filename)
    time_box = [0, 45, 90, 105]
    if not match:
        return None
    num1 = int(match.group(1))
    num2 = int(match.group(2)) - time_box[num1 - 1]
    num3 = int(match.group(3)) if match.group(3) else 0
    return num1, num2, num3

def load_all_centroids_data(folder_path, kickoff_times):
    """
    加载所有 football.samples.centroids 文件并拼接。
    由于每个文件是60秒，我们假设文件名是 football.samples.centroids.000.json, .001.json 等。
    或者，如果只有一个文件，则直接加载。
    """
    all_centroids_data = dict()

    for i in kickoff_times:
        all_centroids_data[i] = defaultdict(list)
    print(all_centroids_data)

    centroids_file = glob.glob(os.path.join(folder_path, 'centroids', f'*football.samples.centroids'))
    if not centroids_file:
        return all_centroids_data
    print(f"Loading centroids file: {len(centroids_file)}")

    for file in centroids_file:
        print(f"Loading single centroids file: {file}")
        parsed = parse_filename(file)
        if parsed:
            num1, num2, num3 = parsed
            # 第几阶段
            stage_time = kickoff_times[num1 - 1]
            with open(file, 'r') as f:
                data = json.load(f)
                # # 数据
                # position = data['samples']['people']['centroid']['pos']
                # time = data['samples']['people']['centroid']['time']

            people = data.get("samples", {}).get("people", [])

            for person in people:
                track_id = person.get("trackId")
                person_id = person.get("personId", {}).get("heId")
                centroids = person.get("centroid", [])

                for c in centroids:
                    abs_time = stage_time + (num2 - 1 + num3) * 60 + float(c["time"])
                    all_centroids_data[stage_time][abs_time].append(c['pos'])

    return all_centroids_data

def draw_field_and_players(player_positions, window_width, window_height):
    """
    绘制足球场线和球员位置。
    player_positions: 一个列表，包含字典，每个字典有 'pos' 和 'role'。
    """

    # ========== 足球场地线 (已调整到中心为原点) ==========
    lines_coords = [
        [[0., 54.16, 0.], [16.5, 54.16, 0.]],
        [[16.5, 13.84, 0.], [16.5, 54.16, 0.]],
        [[16.5, 13.84, 0.], [0., 13.84, 0.]],
        [[88.5, 54.16, 0.], [105., 54.16, 0.]],
        [[88.5, 13.84, 0.], [88.5, 54.16, 0.]],
        [[88.5, 13.84, 0.], [105., 13.84, 0.]],

        [[52.5, 0., 0.], [52.5, 68, 0.]],
        [[0., 68., 0.], [105., 68., 0.]],
        [[0., 0., 0.], [0., 68., 0.]],
        [[105., 0., 0.], [105., 68., 0.]],
        [[0., 0., 0.], [105., 0., 0.]],
        [[0., 43.16, 0.], [5.5, 43.16, 0.]],
        [[5.5, 43.16, 0.], [5.5, 24.84, 0.]],
        [[5.5, 24.84, 0.], [0., 24.84, 0.]],
        [[99.5, 43.16, 0.], [105., 43.16, 0.]],
        [[99.5, 43.16, 0.], [99.5, 24.84, 0.]],
        [[99.5, 24.84, 0.], [105., 24.84, 0.]]
    ]

    # 球场中心
    center_x, center_y = 52.5, 34.0

    # 转换球场线到中心为原点
    lines_coords_shifted = []
    for line in lines_coords:
        (x1, y1, _), (x2, y2, _) = line
        lines_coords_shifted.append([
            [x1 - center_x, y1 - center_y],
            [x2 - center_x, y2 - center_y]
        ])

    # 圆心和半径
    circle_center_x, circle_center_y = 0, 0  # 场地中心坐标系下的圆心
    circle_radius = 18.3 / 2  # 半径 = 直径 / 2
    # 参数方程生成圆上的点
    theta = np.linspace(0, 2 * np.pi, 100)
    x_circle = circle_center_x + circle_radius * np.cos(theta)
    y_circle = circle_center_y + circle_radius * np.sin(theta)
    circle_coords_shifted = [[x, y] for x, y in zip(x_circle, y_circle)]

    # img = np.zeros((window_height, window_width, 3), dtype=np.uint8)  # 黑色背景
    img = np.full((window_height, window_width, 3), 255, dtype=np.uint8)  # 白色背景

    # 绘制足球场线
    # 调整比例和偏移，将球场坐标系映射到图像坐标系
    # 假设球场宽度 68米，高度 105米 (中心为原点，所以范围是 -34到34, -52.5到52.5)
    # 我们希望将球场中心 (0,0) 映射到图像中心 (window_width/2, window_height/2)
    # 假设图像的横轴对应球场的X轴，纵轴对应球场的Y轴

    # 确定缩放比例
    field_width_meters = 68.0  # Y轴范围
    field_height_meters = 105.0  # X轴范围

    # 图像的有效绘制区域可以稍微留白
    padding_x = 50
    padding_y = 50

    scale_x = (window_width - 2 * padding_x) / field_height_meters
    scale_y = (window_height - 2 * padding_y) / field_width_meters
    scale = min(scale_x, scale_y)  # 使用较小的比例防止超出边界

    # 绘制场线
    for line in lines_coords_shifted:
        (x1, y1), (x2, y2) = line

        # 将球场坐标转换为图像坐标
        # x_image = (x_field + field_height_meters / 2) * scale_x_actual + padding_x
        # y_image = (y_field + field_width_meters / 2) * scale_y_actual + padding_y

        # 因为我们是中心为原点，所以转换公式是：
        # image_x = (field_x * scale) + image_center_x
        # image_y = (field_y * scale) + image_center_y

        # 考虑到图像坐标系Y轴向下，球场坐标系Y轴向上，需要翻转Y轴
        img_x1 = int(x1 * scale + window_width / 2)
        img_y1 = int(-y1 * scale + window_height / 2)  # Y轴翻转
        img_x2 = int(x2 * scale + window_width / 2)
        img_y2 = int(-y2 * scale + window_height / 2)  # Y轴翻转

        cv2.line(img, (img_x1, img_y1), (img_x2, img_y2), (0, 0, 0), 2)  # 白色线

    # 绘制中圈
    circle_points = []
    for x, y in circle_coords_shifted:
        img_x = int(x * scale + window_width / 2)
        img_y = int(-y * scale + window_height / 2)  # Y轴翻转
        circle_points.append((img_x, img_y))

    if len(circle_points) > 1:
        for i in range(len(circle_points) - 1):
            cv2.line(img, circle_points[i], circle_points[i + 1], (0, 0, 0), 2)
        cv2.line(img, circle_points[-1], circle_points[0], (0, 0, 0), 2)  # 闭合圆

    # 绘制球员位置
    if player_positions:
        for player in player_positions:
            pos_x, pos_y = player

            img_x = int(pos_x * scale + window_width / 2)
            img_y = int(-pos_y * scale + window_height / 2)  # Y轴翻转

            # color = (0, 0, 255) if player['role'] == 'Outfielder' else (255, 0, 0)  # 红色代表球员，蓝色代表守门员
            cv2.circle(img, (img_x, img_y), 5, (0 ,0, 255), -1)  # 绘制实心圆点

    return img

def main(folder_path):
    # folder_path = input("请输入比赛数据文件夹的路径 (例如: /path/to/match_data): ")
    if not os.path.isdir(folder_path):
        print(f"Error: 文件夹 '{folder_path}' 不存在。")
        return

    try:
        enhanced_data = load_enhanced_data(folder_path)
        kickoff_times = get_kickoff_times(enhanced_data)    # KICK OFF times: [144.995, 4068.593333, 7800.631667, 8960.778333]
        if not kickoff_times:
            print("Warning: enhanced.json 中未找到 'KICK OFF' 事件。时间匹配可能不准确。")
        print(f"KICK OFF times: {kickoff_times}")
        intervals = build_intervals(kickoff_times, folder_path)
        print('各阶段时间区间：', intervals) # [(144.995, 3204.988407, 1), (4068.593333, 7488.581129, 2), (7800.631667, 8820.625074, 3), (8960.778333, 9994.767597, 4)]

        all_centroids_data = load_all_centroids_data(folder_path, kickoff_times)
        video_path = get_video_path(folder_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    except Exception as e:
        print(f"An unexpected error occurred during data loading: {e}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: 无法打开视频文件 {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频帧率: {fps:.2f} FPS")
    print(f"视频总帧数: {total_frames}")

    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 获取屏幕分辨率（选择第一个屏幕）
    screen = screeninfo.get_monitors()[0]
    screen_w, screen_h = screen.width, screen.height

    window_name = "Video + Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_FULLSCREEN)

    while True:
        frame_input = input(f"请输入帧号 (0 - {total_frames - 1})，或输入 'q' 退出: ")
        if frame_input.lower() == 'q':
            break

        try:
            target_frame_number = int(frame_input)
            if not (0 <= target_frame_number < total_frames):
                print(f"错误: 帧号必须在 0 到 {total_frames - 1} 之间。")
                continue
        except ValueError:
            print("错误: 请输入有效的整数帧号或 'q'。")
            continue

        # --- 读取视频帧 ---
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_number)
        ret, frame = cap.read()
        if not ret:
            print(f"无法读取帧 {target_frame_number}。")
            continue

        # --- 计算球员位置 ---
        video_time = target_frame_number / fps

        stage_idx, start_time, end_time = get_relevant_stage(video_time, intervals)

        if stage_idx is not None:
            # 在有效区间
            player_positions = find_nearest_pos(
                all_centroids_data[kickoff_times[stage_idx - 1]],
                video_time
            )
        else:
            # 不在任何有效区间
            player_positions = []
            print(f'当前帧对应视频时间{video_time}不在有效范围{intervals}中')

        # --- 绘制球场和球员 ---
        tracking_img = draw_field_and_players(player_positions, video_width, video_height)

        # --- 等比缩放并自动适应屏幕 ---
        # 两个图像左右拼接，总宽度 = 2 * video_width, 高度 = video_height
        combined_width = video_width * 2
        combined_height = video_height

        scale_w = screen_w / combined_width
        scale_h = screen_h / combined_height
        scale = min(scale_w, scale_h, 1.0)  # 不放大超过原尺寸

        display_w = int(combined_width * scale)
        display_h = int(combined_height * scale)

        # 缩放左右图像
        frame_resized = cv2.resize(frame, (int(video_width * scale), int(video_height * scale)))
        tracking_resized = cv2.resize(tracking_img, (int(video_width * scale), int(video_height * scale)))

        # 拼接
        combined_img = np.hstack((frame_resized, tracking_resized))

        # 显示
        cv2.imshow(window_name, combined_img)

        key = cv2.waitKey(1)
        if key == 27:  # ESC 退出
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # 📂 比赛数据文件夹说明
    # 每个比赛对应一个独立文件夹，运行程序时需输入该文件夹路径，即folder_path。
    # 文件夹中应包含以下内容：
    # 1. Enhanced.json文件，如20240131_CF_44_IRN-SYR_FIFA_Enhanced.json
    #    - 比赛的事件数据文件，包含开球(KICK OFF)等时间信息。
    # 2. 视频文件
    #    - 对应该场比赛的完整视频文件（如 CF_2024 IRN - SYR Camera1.mp4）。
    # 3. centroids文件夹，其中包含对应该场比赛的全部.centroids 文件
    #    - 模型推理或追踪生成的球员位置数据文件。
    #    - 解压后放置在比赛文件夹中，例如：
    #      2024_93i7thp7zi0ympyt6l8aa1r2i_9elrf2mw5xz8plrkjqqp8j3tg_1_1.football.samples
    #      ...
    #      2024_93i7thp7zi0ympyt6l8aa1r2i_9elrf2mw5xz8plrkjqqp8j3tg_1_45_1.football.samples
    #      ...

    folder_path = r'D:\A-Hxxxxx\footballdata\47 IR Iran 2-1 Japan'
    main(folder_path)