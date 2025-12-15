import pickle
# 别忘了导入 pandas
import pandas as pd 

# --- 1. 定义文件路径 ---
pkl_file_path = r'E:\Git_file\pyqt6_test\1205\saved_image_data.pkl'
json_file_path = r'E:\Git_file\pyqt6_test\1205\saved_image_data.json'



# --- 2. 从 .pkl 文件加载 DataFrame ---
with open(pkl_file_path, 'rb') as pkl_file:
    # 加载的对象是一个 DataFrame
    df = pickle.load(pkl_file)

# --- 3. 【关键步骤】使用 DataFrame 自带的 .to_json() 方法 ---
# 直接将 DataFrame 转换并保存为 json 文件
# orient='records' 是一个非常常用的格式，它会把每一行转成一个字典
# lines=True 让每个字典占一行，格式更清晰
df.to_json(json_file_path, orient='records', lines=True, force_ascii=False, indent=4)

print(f"成功将 DataFrame 从 '{pkl_file_path}' 转换为 '{json_file_path}'!")