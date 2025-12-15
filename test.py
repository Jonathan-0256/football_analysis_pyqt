from PyQt6.QtWidgets import (
    QApplication, QDialog, QPushButton, QHBoxLayout, QMessageBox
)
import sys
 
if __name__ == "__main__":
    app = QApplication(sys.argv)
 
    window = QDialog()
    window.resize(400, 300)
    #弹出窗口
    def show_msg():
        QMessageBox.information(window, "信息提示", "你点击了我")
 
    hbox = QHBoxLayout()
    button = QPushButton("点击我")
    button.clicked.connect(show_msg)
 
    hbox.addWidget(button)
    window.setLayout(hbox)
#展示窗口
    window.show()
 
    sys.exit(app.exec())
    
    # def load_image_sequence(self, image_dir: str):
    #     """加载图片序列"""
    #     try:
    #         if not os.path.exists(image_dir):
    #             QMessageBox.warning(self, "警告", "图片目录不存在")
    #             return
                
    #         # 创建图片序列播放器
    #         self.image_player = ImageSequencePlayer(image_dir, fps=5.0)
            
    #         # 更新UI
    #         self.total_frames = self.image_player.get_total_frames()
    #         self.progress_slider.setMaximum(self.total_frames - 1)
    #         self.frame_info_label.setText(f"帧: 0 / {self.total_frames}")
            
    #         # 启用控件
    #         self.enable_video_controls(True)
    #         self.detect_button.setEnabled(True)
            
    #         # 显示第一帧
    #         self.show_image_frame(0)
            
    #         self.status_label.setText(f"已加载图片序列: {image_dir}")
    #         self.log_message(f"成功加载图片序列: {image_dir}")
            
    #     except Exception as e:
    #         QMessageBox.critical(self, "错误", f"加载图片序列时出错: {str(e)}")
    #         self.log_message(f"加载图片序列错误: {str(e)}")