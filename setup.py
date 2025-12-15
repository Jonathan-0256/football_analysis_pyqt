#!/usr/bin/env python3
"""
安装脚本
用于打包和分发应用
"""

from setuptools import setup, find_packages
from pathlib import Path

# 读取README文件
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding='utf-8') if readme_file.exists() else ""

# 读取requirements文件
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    with open(requirements_file, 'r', encoding='utf-8') as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name="football-analysis-tool",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="专业的足球比赛视频分析桌面应用程序",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/football-analysis-tool",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Video",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: User Interfaces",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.4.0",
        ],
        "gpu": [
            "torch>=2.0.0",
            "torchvision>=0.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "football-analysis=main:main",
        ],
        "gui_scripts": [
            "football-analysis-gui=main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": [
            "*.md",
            "*.json",
            "*.yaml",
            "*.yml",
            "*.txt",
            "*.cfg",
            "*.ini",
        ],
    },
    exclude_package_data={
        "": [
            "*.pyc",
            "__pycache__",
            "*.pyo",
            "*.pyd",
            "*.so",
            "*.dylib",
        ],
    },
    zip_safe=False,
)


if __name__ == "__main__":
    setup()