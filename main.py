#!/usr/bin/env python3
"""
京剧脸谱识别分类系统
====================

基于 Python + PyQt5 + ResNet50 + OpenCV + SQLite

功能:
- 本地图片导入和识别
- 脸谱角色行当判定（生、旦、净、丑）
- 色彩纹理解析
- 历史识别记录回溯
- 模型训练
- 脸谱档案管理

作者: 京剧脸谱识别系统
日期: 2026
"""

import sys
from pathlib import Path

from config import BASE_DIR


def check_dependencies():
    missing_packages = []
    
    try:
        import PyQt5
    except ImportError:
        missing_packages.append("PyQt5")
    
    try:
        import torch
    except ImportError:
        missing_packages.append("torch torchvision")
    
    try:
        import cv2
    except ImportError:
        missing_packages.append("opencv-python")
    
    try:
        import numpy
    except ImportError:
        missing_packages.append("numpy")
    
    try:
        import PIL
    except ImportError:
        missing_packages.append("pillow")
    
    if missing_packages:
        print("=" * 50)
        print("缺少必要的依赖包!")
        print("=" * 50)
        print("\n请运行以下命令安装缺失的包:")
        print(f"\npip install {' '.join(missing_packages)}")
        print("\n或者安装所有依赖:")
        print(f"pip install -r {BASE_DIR / 'requirements.txt'}")
        print("=" * 50)
        return False
    
    return True


def main():
    print("=" * 60)
    print("          京剧脸谱识别分类系统")
    print("          Peking Opera Face Recognition System")
    print("=" * 60)
    print(f"\n项目目录: {BASE_DIR}")
    print(f"Python 版本: {sys.version}")
    print("\n正在加载系统...")
    
    if not check_dependencies():
        input("\n按回车键退出...")
        sys.exit(1)
    
    try:
        from gui import FaceRecognitionApp
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QFont
        
        app = QApplication(sys.argv)
        app.setFont(QFont("Microsoft YaHei", 9))
        
        window = FaceRecognitionApp()
        window.show()
        
        print("\n系统启动成功!")
        print("\n使用说明:")
        print("1. 脸谱识别: 导入图片或生成示例，点击识别按钮")
        print("2. 色彩纹理解析: 识别后自动显示颜色和纹理分析")
        print("3. 历史记录: 查看所有识别记录和统计")
        print("4. 脸谱档案: 管理京剧脸谱人物档案")
        print("5. 模型训练: 可选择快速训练或自定义训练参数")
        print("\n=" * 60)
        
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"\n系统启动失败: {e}")
        import traceback
        traceback.print_exc()
        input("\n按回车键退出...")
        sys.exit(1)


if __name__ == "__main__":
    main()
