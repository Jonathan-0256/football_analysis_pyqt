import pickle
import json
import zipfile
import os

# --- 输入设置 ---
zip_file_path = r'E:\Git_file\pyqt6_test\1205\sn-gamestate_rebuild_1.pklz'  # <--- 替换成你的文件名
output_directory = r'E:\Git_file\pyqt6_test\1205'  # <--- 设置一个文件夹来存放所有新保存的文件 

# --- 确保输出文件夹存在 ---
if not os.path.exists(output_directory):
    os.makedirs(output_directory)
    print(f"创建新文件夹: {output_directory}")

# --- Part 1: 读取数据 (和之前的步骤一样) ---
print("\n--- 开始从压缩包读取数据 ---")
try:
    with zipfile.ZipFile(zip_file_path, 'r') as zf:
        # 读取 summary.json
        with zf.open('summary.json') as f:
            summary_data = json.load(f)
        print("-> 'summary.json' 读取成功")

        # 读取 new.pkl
        with zf.open('1128.pkl') as f:
            data_from_new_pkl = pickle.load(f)
        print("-> 'new.pkl' 读取成功")

        # 读取 new_image.pkl
        with zf.open('1128_image.pkl') as f:
            data_from_new_image_pkl = pickle.load(f)
        print("-> 'new_image.pkl' 读取成功")

    print("--- 所有数据读取完毕 ---\n")

    # --- Part 2: 将读取的数据保存到新文件 ---
    print("--- 开始将数据保存为新文件 ---")

    # 1. 保存 JSON 数据
    json_output_path = os.path.join(output_directory, 'saved_summary.json')
    # 使用 'w' (写入文本模式)
    # indent=4 让JSON文件格式更美观，易于阅读
    # ensure_ascii=False 确保中文等非英文字符正常显示
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)
    print(f"-> JSON 数据已保存至: {json_output_path}")

    # 2. 保存第一个 PKL 数据
    pkl1_output_path = os.path.join(output_directory, 'saved_data.pkl')
    # 使用 'wb' (写入二进制模式)
    with open(pkl1_output_path, 'wb') as f:
        pickle.dump(data_from_new_pkl, f)
    print(f"-> 第一个 Pickle 数据已保存至: {pkl1_output_path}")

    # 3. 保存第二个 PKL 数据
    pkl2_output_path = os.path.join(output_directory, 'saved_image_data.pkl')
    # 同样使用 'wb' 模式
    with open(pkl2_output_path, 'wb') as f:
        pickle.dump(data_from_new_image_pkl, f)
    print(f"-> 第二个 Pickle 数据已保存至: {pkl2_output_path}")

    print("--- 所有文件保存完毕 ---")


except Exception as e:
    print(f"在处理过程中发生错误: {e}")