"""将 SoccerNetGS 数据集中的图片文件名前缀统一加上 "2new"。"""

from pathlib import Path


def prefix_image_names(target_dir: Path, prefix: str = "21211") -> None:
	"""如果图片文件缺少指定前缀，则添加该前缀。"""

	# 检查目标路径是否存在并且是文件夹
	if not target_dir.exists() or not target_dir.is_dir():
		raise FileNotFoundError(f"目录不存在: {target_dir}")

	# 按照名称排序遍历目录中的条目，确保处理顺序一致
	for image_path in sorted(target_dir.iterdir()):
		# 过滤掉文件夹或其他非普通文件
		if not image_path.is_file():
			continue
		# 只处理常见图片格式
		if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
			continue
		# 已经有前缀的文件无需再次重命名
		if image_path.name.startswith(prefix):
			continue

		# 拼接新的文件名，前缀 + 原始文件名
		new_path = image_path.with_name(f"{prefix}{image_path.name}")
		# 避免覆盖已存在的同名文件
		if new_path.exists():
			raise FileExistsError(
				f"无法重命名 {image_path.name} -> {new_path.name}，目标文件已存在"
			)

		# 执行重命名操作
		image_path.rename(new_path)


def main() -> None:
	# 需要批量重命名的图片所在目录
	base_dir = Path(r"E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1")
	# 对目录中的图片执行前缀重命名
	prefix_image_names(base_dir)
	# 在控制台输出提示，确认脚本执行完毕
	print("重命名完成")


if __name__ == "__main__":
	# 仅在脚本被直接运行时执行 main 函数
	main()
