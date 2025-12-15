#!/usr/bin/env python3
"""将图片文件名前缀从 "2new" 替换为 "21128" 的小工具。

示例:
    python switch_char.py --dir "E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1" --old 2new --new 21128

脚本特性：
- 仅修改以旧前缀开头的文件名（默认旧前缀为 `2new`）。
- 支持 `--dry-run` 打印将要执行的重命名而不修改磁盘。
- 默认对图片扩展名进行过滤（.jpg/.jpeg/.png）。
"""

from pathlib import Path
import argparse
import sys


def replace_prefix_in_filenames(
    target_dir: Path,
    old_prefix: str,
    new_prefix: str,
    dry_run: bool = True,
    overwrite: bool = False,
):
    """在 `target_dir` 中将文件名中所有出现的 `old_prefix` 替换为 `new_prefix`。

    行为说明：
    - 默认只做 dry-run（不修改磁盘），传入 `dry_run=False` 或使用 `--apply` 才会执行。
    - 如果目标文件已存在，默认跳过该文件并打印警告；传入 `overwrite=True` 可在重命名前删除目标文件以强制覆盖。
    - 只处理常见图片扩展名以避免不小心修改其他文件。
    """

    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"目录不存在: {target_dir}")

    exts = {".jpg", ".jpeg", ".png"}
    changed = []

    for p in sorted(target_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        name = p.name
        # 只处理文件名中包含旧字符串的文件（不限于前缀）
        if old_prefix not in name:
            continue

        # 将文件名中所有匹配的旧前缀替换为新前缀
        new_name = name.replace(old_prefix, new_prefix)
        target = p.with_name(new_name)

        if target.exists():
            if overwrite:
                # 删除已存在的目标文件以便覆盖
                target.unlink()
            else:
                print(f"警告：目标文件已存在，已跳过：{target}")
                continue

        changed.append((p, target))

    if not changed:
        print("未找到符合条件的文件（没有以指定旧前缀开头的图片）。")
        return

    # 列出将要执行的重命名
    print("将要执行的重命名操作:")
    for src, dst in changed:
        print(f"  {src.name} -> {dst.name}")

    if dry_run:
        print("dry-run 模式：未对磁盘做任何修改。")
        return

    # 执行重命名
    for src, dst in changed:
        src.rename(dst)

    print(f"完成：共重命名 {len(changed)} 个文件。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="将图片文件名前缀从旧前缀替换为新前缀")
    parser.add_argument(
        "--dir",
        default=r"E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1",
        help="目标目录，默认为 E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1",
    )
    parser.add_argument("--old", default="2new", help="旧字符串，默认为 '2new'，将在文件名中全局替换")
    parser.add_argument("--new", default="21128", help="新字符串，默认为 '21128'")
    parser.add_argument("--apply", action="store_true", help="如果提供则实际执行重命名，否则默认 dry-run")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="如果目标文件已存在则覆盖它（危险），默认是跳过冲突",
    )

    args = parser.parse_args(argv)

    target = Path(args.dir)
    try:
        replace_prefix_in_filenames(
            target, args.old, args.new, dry_run=not args.apply, overwrite=args.overwrite
        )
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
