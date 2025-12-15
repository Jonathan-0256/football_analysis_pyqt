import cv2
import os
from PIL import Image

def extract_frames(video_path, output_dir):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("无法打开视频文件")
        return

    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    frame_id = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV 读出来的是 BGR，需要转成 RGB
        filename = os.path.join(output_dir, f"{frame_id:06d}.jpg")
        cv2.imwrite(filename, frame)
        frame_id += 1

    cap.release()
    print(f"提取完成，总共保存了 {frame_id-1} 帧")

# 使用示例
extract_frames("E:\\Git_file\\pyqt6_test\\data\\videos\\1211-1.mp4", "D:\\A-HXXXXX\\football\\test\\1211\\frames\\")