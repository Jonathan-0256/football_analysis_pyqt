#!/usr/bin/env python3
"""
配置文件
集中管理应用的所有配置项
"""

import logging
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class AppConfig:
    """应用配置类"""
    
    # 应用信息
    APP_NAME: str = "足球比赛视频分析工具"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "专业的足球比赛视频分析桌面应用程序"
    
    # 路径配置
    BASE_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = BASE_DIR / "data"
    VIDEOS_DIR: Path = DATA_DIR / "videos"
    RESULTS_DIR: Path = DATA_DIR / "results"
    EXPORTS_DIR: Path = DATA_DIR / "exports"
    CONFIG_DIR: Path = BASE_DIR / "config"
    LOGS_DIR: Path = BASE_DIR / "logs"
    CACHE_DIR: Path = DATA_DIR / "cache"
    
    # 视频处理配置
    SUPPORTED_VIDEO_FORMATS: list = field(default_factory=lambda: [
        '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'
    ])
    MAX_VIDEO_SIZE: int = 2 * 1024 * 1024 * 1024  # 2GB
    DEFAULT_FPS: float = 25.0
    FRAME_SKIP: int = 1  # 跳帧处理
    
    # 检测配置
    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
    DEFAULT_NMS_THRESHOLD: float = 0.4
    DEFAULT_TRACKING_ALGORITHM: str = "deepsort"
    
    # 场地配置 (标准足球场)
    FIELD_LENGTH: float = 105.0  # 米
    FIELD_WIDTH: float = 68.0    # 米
    GOAL_WIDTH: float = 7.32     # 米
    PENALTY_AREA_LENGTH: float = 16.5  # 米
    PENALTY_AREA_WIDTH: float = 40.3   # 米
    
    # 显示配置
    DEFAULT_WINDOW_WIDTH: int = 1600
    DEFAULT_WINDOW_HEIGHT: int = 900
    MIN_WINDOW_WIDTH: int = 1280
    MIN_WINDOW_HEIGHT: int = 720
    
    VIDEO_DISPLAY_WIDTH: int = 800
    VIDEO_DISPLAY_HEIGHT: int = 450
    
    # 轨迹配置
    MAX_TRAJECTORY_LENGTH: int = 200
    TRAJECTORY_OPACITY: float = 0.7
    
    # 颜色配置
    TEAM_COLORS: Dict[str, str] = field(default_factory=lambda: {
        'team_a': '#89b4fa',    # 蓝色
        'team_b': '#f38ba8',    # 红色
        'unknown': '#a6e3a1',   # 绿色
        'referee': '#f9e2af',   # 黄色
        'ball': '#fab387',      # 橙色
        'manual': '#f38ba8'     # 粉红色
    })
    
    # API配置
    API_BASE_URL: str = "http://localhost:8000"
    API_TIMEOUT: int = 30
    WEBSOCKET_TIMEOUT: int = 60
    
    # 数据库配置
    DATABASE_PATH: Path = DATA_DIR / "analysis.db"
    MAX_CONNECTIONS: int = 10
    
    # 缓存配置
    CACHE_ENABLED: bool = True
    CACHE_SIZE_LIMIT: int = 1024 * 1024 * 500  # 500MB
    CACHE_TTL: int = 3600  # 1小时
    
    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE: Path = LOGS_DIR / "football_analysis.log"
    LOG_MAX_SIZE: int = 10 * 1024 * 1024  # 10MB
    LOG_BACKUP_COUNT: int = 5
    
    # 导出配置
    EXPORT_FORMATS: list = field(default_factory=lambda: ['csv', 'json', 'excel'])
    EXPORT_BATCH_SIZE: int = 1000
    
    # 性能配置
    USE_GPU: bool = True
    GPU_MEMORY_LIMIT: int = 1024  # MB
    NUM_WORKERS: int = 4
    
    # 界面配置
    UI_THEME: str = "dark"  # dark, light
    LANGUAGE: str = "zh_CN"  # zh_CN, en_US
    SHOW_TOOLTIPS: bool = True
    ENABLE_ANIMATIONS: bool = True
    
    def __post_init__(self):
        """初始化后处理"""
        self.ensure_directories()
        
    def ensure_directories(self):
        """确保必要的目录存在"""
        directories = [
            self.DATA_DIR,
            self.VIDEOS_DIR,
            self.RESULTS_DIR,
            self.EXPORTS_DIR,
            self.CONFIG_DIR,
            self.LOGS_DIR,
            self.CACHE_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            
    def get_team_color(self, team_id: int) -> str:
        """获取队伍颜色"""
        color_map = {
            1: self.TEAM_COLORS['team_a'],
            2: self.TEAM_COLORS['team_b'],
            0: self.TEAM_COLORS['unknown']
        }
        return color_map.get(team_id, self.TEAM_COLORS['unknown'])
        
    def is_video_format_supported(self, filename: str) -> bool:
        """检查视频格式是否支持"""
        ext = Path(filename).suffix.lower()
        return ext in self.SUPPORTED_VIDEO_FORMATS
        
    def get_config_file_path(self, filename: str) -> Path:
        """获取配置文件路径"""
        return self.CONFIG_DIR / filename
        
    def save_config(self, config_name: str, data: Dict[str, Any]):
        """保存配置到文件"""
        config_file = self.get_config_file_path(f"{config_name}.json")
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
    def load_config(self, config_name: str) -> Optional[Dict[str, Any]]:
        """从文件加载配置"""
        config_file = self.get_config_file_path(f"{config_name}.json")
        if config_file.exists():
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None


# 全局配置实例
config = AppConfig()


def load_environment_config():
    """从环境变量加载配置"""
    # API配置
    if os.getenv('API_BASE_URL'):
        config.API_BASE_URL = os.getenv('API_BASE_URL')
        
    if os.getenv('API_TIMEOUT'):
        config.API_TIMEOUT = int(os.getenv('API_TIMEOUT'))
        
    # 日志配置
    if os.getenv('LOG_LEVEL'):
        config.LOG_LEVEL = os.getenv('LOG_LEVEL')
        
    # 性能配置
    if os.getenv('USE_GPU'):
        config.USE_GPU = os.getenv('USE_GPU').lower() == 'true'
        
    if os.getenv('NUM_WORKERS'):
        config.NUM_WORKERS = int(os.getenv('NUM_WORKERS'))
        
    # 数据库配置
    if os.getenv('DATABASE_PATH'):
        config.DATABASE_PATH = Path(os.getenv('DATABASE_PATH'))
        
    logger.info("从环境变量加载配置完成")


def setup_logging():
    """设置日志系统"""
    import logging.handlers
    
    # 确保日志目录存在
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 创建日志记录器
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # 创建格式化器
    formatter = logging.Formatter(config.LOG_FORMAT)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.LOG_LEVEL))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器（带轮转）
    file_handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_SIZE,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding='utf-8'
    )
    file_handler.setLevel(getattr(logging, config.LOG_LEVEL))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    logger.info("日志系统设置完成")


# 初始化配置
if __name__ != "__main__":
    # 只有在被导入时才执行初始化
    load_environment_config()
    setup_logging()
    
    # 创建日志记录器
    logger = logging.getLogger(__name__)
    logger.info("应用配置初始化完成")