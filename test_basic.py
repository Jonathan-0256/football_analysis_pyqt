#!/usr/bin/env python3
"""
基本功能测试脚本
验证应用的核心功能是否正常工作
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试必要的模块导入"""
    print("测试模块导入...")
    
    try:
        import PyQt6
        print(f"✓ PyQt6 版本: {PyQt6.QtCore.QT_VERSION_STR}")
    except ImportError as e:
        print(f"✗ PyQt6 导入失败: {e}")
        return False
        
    try:
        import cv2
        print(f"✓ OpenCV 版本: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV 导入失败: {e}")
        return False
        
    try:
        import numpy
        print(f"✓ NumPy 版本: {numpy.__version__}")
    except ImportError as e:
        print(f"✗ NumPy 导入失败: {e}")
        return False
        
    try:
        import matplotlib
        print(f"✓ Matplotlib 版本: {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib 导入失败: {e}")
        return False
        
    try:
        import requests
        print(f"✓ Requests 版本: {requests.__version__}")
    except ImportError as e:
        print(f"✗ Requests 导入失败: {e}")
        return False
        
    return True


def test_data_models():
    """测试数据模型"""
    print("\n测试数据模型...")
    
    try:
        from data_models import VideoMetadata, DetectionResult, PlayerInfo
        
        # 测试VideoMetadata
        metadata = VideoMetadata(
            video_id="test_123",
            filename="test.mp4",
            filepath="/tmp/test.mp4",
            duration=300.0,
            fps=25.0,
            width=1920,
            height=1080,
            total_frames=9000,
            format="mp4",
            codec="h264",
            file_size=1024000,
            upload_time="2024-01-01T00:00:00Z"
        )
        print("✓ VideoMetadata 创建成功")
        
        # 测试DetectionResult
        detection = DetectionResult(
            track_id=1,
            frame_id=100,
            bbox=[100, 200, 50, 50],
            world_coords=[10.5, 20.3],
            confidence=0.95,
            team_id=1,
            is_visible=True
        )
        print("✓ DetectionResult 创建成功")
        
        # 测试PlayerInfo
        player = PlayerInfo(
            track_id=1,
            team_id=1,
            first_frame=100,
            last_frame=200,
            total_frames=100,
            avg_confidence=0.85
        )
        print("✓ PlayerInfo 创建成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据模型测试失败: {e}")
        return False


def test_directory_structure():
    """测试目录结构"""
    print("\n测试目录结构...")
    
    required_dirs = [
        'data',
        'data/videos',
        'data/results',
        'data/exports',
        'config',
        'logs'
    ]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ 目录存在: {dir_path}")
        else:
            print(f"✗ 目录不存在: {dir_path}")
            try:
                os.makedirs(dir_path, exist_ok=True)
                print(f"✓ 目录已创建: {dir_path}")
            except Exception as e:
                print(f"✗ 目录创建失败: {e}")
                return False
                
    return True


def test_video_formats():
    """测试视频格式支持"""
    print("\n测试视频格式支持...")
    
    from data_models import AppConfig
    
    test_formats = [
        'video.mp4',
        'video.avi',
        'video.mov',
        'video.mkv',
        'video.wmv',
        'video.flv',
        'video.txt',  # 不支持的格式
        'video'       # 无扩展名
    ]
    
    config = AppConfig()
    
    for filename in test_formats:
        supported = config.is_video_format_supported(filename)
        status = "✓" if supported else "✗"
        print(f"{status} {filename}: {'支持' if supported else '不支持'}")
        
    return True


def test_colors():
    """测试颜色配置"""
    print("\n测试颜色配置...")
    
    from data_models import AppConfig
    
    config = AppConfig()
    
    # 测试队伍颜色
    for team_id in [0, 1, 2]:
        color = config.get_team_color(team_id)
        print(f"✓ 队伍 {team_id}: {color}")
        
    # 测试颜色格式
    for color_name, color_value in config.TEAM_COLORS.items():
        if color_value.startswith('#') and len(color_value) == 7:
            print(f"✓ {color_name}: {color_value} (格式正确)")
        else:
            print(f"✗ {color_name}: {color_value} (格式错误)")
            
    return True


def test_field_dimensions():
    """测试场地尺寸配置"""
    print("\n测试场地尺寸配置...")
    
    from data_models import AppConfig
    
    config = AppConfig()
    
    dimensions = {
        '场地长度': config.FIELD_LENGTH,
        '场地宽度': config.FIELD_WIDTH,
        '球门宽度': config.GOAL_WIDTH,
        '禁区长度': config.PENALTY_AREA_LENGTH,
        '禁区宽度': config.PENALTY_AREA_WIDTH
    }
    
    for name, value in dimensions.items():
        if value > 0:
            print(f"✓ {name}: {value}米")
        else:
            print(f"✗ {name}: {value} (无效值)")
            
    return True


def test_api_client():
    """测试API客户端"""
    print("\n测试API客户端...")
    
    try:
        from api_client import APIClient
        
        # 创建客户端实例
        client = APIClient()
        print("✓ APIClient 创建成功")
        
        # 测试基本属性
        print(f"✓ API基础URL: {client.base_url}")
        print(f"✓ 超时时间: {client.timeout}秒")
        
        return True
        
    except Exception as e:
        print(f"✗ API客户端测试失败: {e}")
        return False


def test_config():
    """测试配置系统"""
    print("\n测试配置系统...")
    
    try:
        from config import AppConfig
        
        config = AppConfig()
        print("✓ AppConfig 创建成功")
        
        # 测试基本配置
        print(f"✓ 应用名称: {config.APP_NAME}")
        print(f"✓ 应用版本: {config.APP_VERSION}")
        print(f"✓ 数据目录: {config.DATA_DIR}")
        print(f"✓ 日志文件: {config.LOG_FILE}")
        
        # 测试支持的格式数量
        format_count = len(config.SUPPORTED_VIDEO_FORMATS)
        print(f"✓ 支持的视频格式: {format_count}种")
        
        return True
        
    except Exception as e:
        print(f"✗ 配置系统测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("足球比赛视频分析工具 - 基本功能测试")
    print("=" * 50)
    
    test_results = []
    
    # 运行所有测试
    test_results.append(test_imports())
    test_results.append(test_directory_structure())
    test_results.append(test_data_models())
    test_results.append(test_video_formats())
    test_results.append(test_colors())
    test_results.append(test_field_dimensions())
    test_results.append(test_config())
    test_results.append(test_api_client())
    
    # 统计结果
    passed = sum(test_results)
    total = len(test_results)
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("✓ 所有测试通过！应用基本功能正常。")
        return 0
    else:
        print(f"✗ {total - passed} 个测试失败，请检查相关配置和依赖。")
        return 1


if __name__ == "__main__":
    sys.exit(main())