#!/usr/bin/env python3
"""
足球比赛视频分析工具 - 主入口
"""

import sys
import os
import argparse
import logging
import subprocess
import socket
import time
import atexit
from pathlib import Path
from typing import Optional

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QDir

# 导入主窗口
from main_window import MainWindow

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('football_analysis.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

SAM2_SERVER_HOST = os.environ.get('SAM2_SERVER_HOST', '127.0.0.1')
SAM2_SERVER_PORT = int(os.environ.get('SAM2_SERVER_PORT', '8848'))
sam2_server_process: Optional[subprocess.Popen] = None


def _wait_for_port(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def launch_sam2_server() -> bool:
    global sam2_server_process
    if sam2_server_process and sam2_server_process.poll() is None:
        logger.info("SAM2 服务器已在运行 (PID %s)", sam2_server_process.pid)
        return False

    if _wait_for_port(SAM2_SERVER_HOST, SAM2_SERVER_PORT, timeout=0.5):
        logger.info("检测到 SAM2 服务器已在 %s:%s 运行，跳过启动。", SAM2_SERVER_HOST, SAM2_SERVER_PORT)
        return False

    sam2_path = project_root.parent / "sam2" / "sam2-server.py"
    if not sam2_path.exists():
        logger.error("未找到 sam2-server.py: %s", sam2_path)
        return False

    python_executable = sys.executable
    try:
        sam2_server_process = subprocess.Popen(
            [python_executable, str(sam2_path)],
            cwd=str(sam2_path.parent),
        )
        logger.info("启动 SAM2 服务器 (PID %s)...", sam2_server_process.pid)
    except Exception as exc:
        logger.error("启动 SAM2 服务器失败: %s", exc)
        sam2_server_process = None
        return False

    if _wait_for_port(SAM2_SERVER_HOST, SAM2_SERVER_PORT):
        logger.info("SAM2 服务器已就绪: http://%s:%s", SAM2_SERVER_HOST, SAM2_SERVER_PORT)
    else:
        logger.warning("SAM2 服务器未在预期时间内响应，请检查日志。")
    return True


def stop_sam2_server() -> None:
    global sam2_server_process
    if not sam2_server_process:
        return

    if sam2_server_process.poll() is None:
        logger.info("正在关闭 SAM2 服务器 (PID %s)...", sam2_server_process.pid)
        sam2_server_process.terminate()
        try:
            sam2_server_process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            sam2_server_process.kill()
    sam2_server_process = None


atexit.register(stop_sam2_server)


def setup_environment():
    """设置运行环境"""
    # 创建必要的目录
    directories = [
        'data',
        'data/videos',
        'data/results',
        'data/exports',
        'data/cache',
        'config',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        
    # 设置Qt插件路径
    if hasattr(sys, '_MEIPASS'):
        # PyInstaller打包环境
        QDir.addSearchPath('plugins', os.path.join(sys._MEIPASS, 'plugins'))
        
    # 设置OpenCV日志级别
    os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
    
    logger.info("环境设置完成")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='足球比赛视频分析工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
    python main.py                    # 启动GUI界面
    python main.py --video example.mp4 # 直接加载视频文件
    python main.py --server            # 只启动后端服务器
    python main.py --help              # 显示帮助信息
        """
    )
    
    parser.add_argument(
        '--video', '-v',
        type=str,
        help='启动时加载的视频文件路径'
    )
    
    parser.add_argument(
        '--server', '-s',
        action='store_true',
        help='只启动后端服务器模式'
    )
    
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='服务器监听地址 (默认: 0.0.0.0)'
    )
    
    parser.add_argument(
        '--port', '-p',
        type=int,
        default=8000,
        help='服务器监听端口 (默认: 8000)'
    )
    
    parser.add_argument(
        '--debug', '-d',
        action='store_true',
        help='启用调试模式'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        default='INFO',
        help='日志级别 (默认: INFO)'
    )
    
    return parser.parse_args()


def start_server(host: str, port: int, debug: bool = False):
    """启动后端服务器"""
    try:
        import uvicorn
        from backend_server import app
        
        logger.info(f"启动后端服务器: {host}:{port}")
        
        uvicorn.run(
            "backend_server:app",
            host=host,
            port=port,
            reload=debug,
            log_level="debug" if debug else "info"
        )
        
    except ImportError:
        logger.error("无法导入uvicorn，请安装: pip install uvicorn")
        sys.exit(1)
    except Exception as e:
        logger.error(f"启动服务器失败: {e}")
        sys.exit(1)


def start_gui(video_path: str = None):
    """启动GUI界面"""
    server_started_here = launch_sam2_server()
    try:
        # 创建Qt应用
        app = QApplication(sys.argv)

        # 设置中文支持
        font = app.font()
        font.setFamily("SimHei")  # 设置中文字体
        app.setFont(font)
    
        # 设置应用属性
        app.setApplicationName("足球比赛视频分析工具")
        app.setOrganizationName("SportsAnalysis")
        app.setApplicationDisplayName("足球比赛视频分析工具 v1.0")
        
        # 设置应用样式
        app.setStyle('Fusion')
        
        # 创建主窗口
        window = MainWindow()
        
        image_dir = "E:\\Git_file\\pyqt6_test\\data\\SoccerNetGS\\1211\\img1"
        if os.path.exists(image_dir):
            print(f"测试加载图片序列: {image_dir}")
            
        # 如果指定了视频文件，直接加载
        if video_path and os.path.exists(video_path):
            logger.info(f"启动时加载视频: {video_path}")
            window.load_video(video_path)
            
    
        # 显示窗口
        window.show()
        
        # 运行应用
        return app.exec()

    except Exception as e:
        logger.error(f"启动GUI失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        if server_started_here:
            stop_sam2_server()


def main():
    """主函数"""
    try:
        # 解析命令行参数
        args = parse_arguments()
        
        # 设置日志级别
        logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
        
        # 设置环境
        setup_environment()
        
        logger.info("=" * 60)
        logger.info("足球比赛视频分析工具 v1.0 启动")
        logger.info("=" * 60)
        
        # 根据模式启动应用
        if args.server:
            # 服务器模式
            logger.info("运行模式: 后端服务器")
            start_server(args.host, args.port, args.debug)
            
        else:
            # GUI模式
            logger.info("运行模式: GUI界面")
            
            # 检查PyQt6是否可用
            try:
                from PyQt6.QtCore import QT_VERSION_STR
                logger.info(f"PyQt6版本: {QT_VERSION_STR}")
            except ImportError as e:
                logger.error(f"PyQt6导入失败: {e}")
                logger.error("请安装PyQt6: pip install PyQt6")
                return 1
                
            # 检查OpenCV是否可用
            try:
                import cv2
                logger.info(f"OpenCV版本: {cv2.__version__}")
            except ImportError as e:
                logger.error(f"OpenCV导入失败: {e}")
                logger.error("请安装OpenCV: pip install opencv-python")
                return 1
                
            # 启动GUI
            return start_gui(args.video)
            
    except KeyboardInterrupt:
        logger.info("用户中断程序")
        return 0
    except Exception as e:
        logger.error(f"程序异常退出: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())