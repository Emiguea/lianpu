import sys
import os
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTabWidget, QTableWidget,
    QTableWidgetItem, QGroupBox, QSplitter, QMessageBox, QScrollArea,
    QComboBox, QSpinBox, QProgressBar, QTextEdit, QFrame, QSizePolicy,
    QHeaderView, QDialog, QLineEdit, QFormLayout, QDialogButtonBox
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor, QPalette
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject, QThread

import cv2
import numpy as np

from config import CLASSES, CLASS_DESCRIPTIONS, COLOR_MEANINGS, MODEL_DIR
from model import ResNet50Model, get_default_model_path
from image_processor import ImagePreprocessor, ColorFeatureExtractor
from database import DatabaseManager
from dataset_generator import SyntheticFaceGenerator


class WorkerSignals(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)


class RecognitionWorker(QThread):
    def __init__(self, model: ResNet50Model, image: np.ndarray,
                 color_extractor: ColorFeatureExtractor):
        super().__init__()
        self.model = model
        self.image = image
        self.color_extractor = color_extractor
        self.signals = WorkerSignals()
    
    def run(self):
        try:
            prediction = self.model.predict(self.image)
            color_analysis = self.color_extractor.analyze_face_pattern(self.image)
            texture_features = self.color_extractor.extract_texture_features(self.image)
            
            result = {
                'prediction': prediction,
                'color_analysis': color_analysis,
                'texture_features': texture_features
            }
            
            self.signals.finished.emit(result)
        except Exception as e:
            self.signals.error.emit(str(e))


class TrainingWorker(QThread):
    def __init__(self, num_epochs: int):
        super().__init__()
        self.num_epochs = num_epochs
        self.signals = WorkerSignals()
    
    def run(self):
        try:
            from train import train_model, evaluate_model
            from dataset_generator import generate_default_dataset
            
            self.signals.progress.emit(5, "生成模拟数据集...")
            generate_default_dataset(50)
            
            def callback(epoch, total, train_loss, train_acc, val_loss, val_acc):
                progress = 10 + int((epoch + 1) / total * 80)
                msg = f"训练中 Epoch {epoch+1}/{total} - 准确率: {train_acc:.4f}"
                self.signals.progress.emit(progress, msg)
            
            self.signals.progress.emit(10, "开始训练...")
            model, history = train_model(
                num_epochs=self.num_epochs,
                freeze_epochs=3,
                callback=callback
            )
            
            self.signals.progress.emit(90, "评估模型...")
            eval_result = evaluate_model(model)
            
            self.signals.progress.emit(100, "训练完成！")
            self.signals.finished.emit({
                'history': history,
                'eval_result': eval_result
            })
            
        except Exception as e:
            self.signals.error.emit(str(e))


class FaceRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("京剧脸谱识别分类系统")
        self.setGeometry(100, 100, 1400, 900)
        self.setMinimumSize(1200, 800)
        
        self.current_image: Optional[np.ndarray] = None
        self.current_image_path: Optional[str] = None
        self.model: Optional[ResNet50Model] = None
        self.preprocessor: ImagePreprocessor = ImagePreprocessor()
        self.color_extractor: ColorFeatureExtractor = ColorFeatureExtractor()
        self.db_manager: DatabaseManager = DatabaseManager()
        self.dataset_generator: SyntheticFaceGenerator = SyntheticFaceGenerator()
        
        self._init_ui()
        self._load_model()
        self._apply_styles()
    
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        header = self._create_header()
        main_layout.addWidget(header)
        
        self.tab_widget = QTabWidget()
        self.tab_widget.setFont(QFont("Microsoft YaHei", 11))
        
        self.recognition_tab = self._create_recognition_tab()
        self.analysis_tab = self._create_analysis_tab()
        self.history_tab = self._create_history_tab()
        self.profile_tab = self._create_profile_tab()
        self.training_tab = self._create_training_tab()
        
        self.tab_widget.addTab(self.recognition_tab, "脸谱识别")
        self.tab_widget.addTab(self.analysis_tab, "色彩纹理解析")
        self.tab_widget.addTab(self.history_tab, "历史记录")
        self.tab_widget.addTab(self.profile_tab, "脸谱档案")
        self.tab_widget.addTab(self.training_tab, "模型训练")
        
        main_layout.addWidget(self.tab_widget)
        
        status_bar = self._create_status_bar()
        main_layout.addWidget(status_bar)
    
    def _create_header(self) -> QFrame:
        header = QFrame()
        header.setFrameStyle(QFrame.StyledPanel)
        header.setMaximumHeight(80)
        
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 10, 20, 10)
        
        title_label = QLabel("京剧脸谱识别分类系统")
        title_label.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        title_label.setStyleSheet("color: #8B0000;")
        
        subtitle_label = QLabel("基于 ResNet50 + OpenCV + PyQt5")
        subtitle_label.setFont(QFont("Microsoft YaHei", 10))
        subtitle_label.setStyleSheet("color: #666666;")
        
        title_layout = QVBoxLayout()
        title_layout.addWidget(title_label)
        title_layout.addWidget(subtitle_label)
        
        layout.addLayout(title_layout)
        layout.addStretch()
        
        btn_train = QPushButton("快速训练")
        btn_train.setFont(QFont("Microsoft YaHei", 10))
        btn_train.setMinimumWidth(100)
        btn_train.clicked.connect(self._quick_train)
        layout.addWidget(btn_train)
        
        btn_exit = QPushButton("退出")
        btn_exit.setFont(QFont("Microsoft YaHei", 10))
        btn_exit.setMinimumWidth(80)
        btn_exit.clicked.connect(self.close)
        layout.addWidget(btn_exit)
        
        return header
    
    def _create_recognition_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setSpacing(15)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)
        
        controls_group = QGroupBox("操作控制")
        controls_layout = QVBoxLayout(controls_group)
        
        btn_load = QPushButton("📁 导入图片")
        btn_load.setFont(QFont("Microsoft YaHei", 11))
        btn_load.setMinimumHeight(40)
        btn_load.clicked.connect(self._load_image)
        controls_layout.addWidget(btn_load)
        
        btn_generate = QPushButton("🎭 生成示例脸谱")
        btn_generate.setFont(QFont("Microsoft YaHei", 11))
        btn_generate.setMinimumHeight(40)
        btn_generate.clicked.connect(self._generate_sample_face)
        controls_layout.addWidget(btn_generate)
        
        self.class_combo = QComboBox()
        self.class_combo.addItems(["随机"] + CLASSES)
        self.class_combo.setFont(QFont("Microsoft YaHei", 10))
        controls_layout.addWidget(QLabel("生成类型:"))
        controls_layout.addWidget(self.class_combo)
        
        btn_recognize = QPushButton("🔍 开始识别")
        btn_recognize.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        btn_recognize.setMinimumHeight(50)
        btn_recognize.setStyleSheet("background-color: #8B0000; color: white;")
        btn_recognize.clicked.connect(self._start_recognition)
        controls_layout.addWidget(btn_recognize)
        
        controls_layout.addStretch()
        left_layout.addWidget(controls_group)
        
        self.recognition_progress = QProgressBar()
        self.recognition_progress.setVisible(False)
        left_layout.addWidget(self.recognition_progress)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        
        image_group = QGroupBox("图片显示")
        image_layout = QVBoxLayout(image_group)
        
        self.image_label = QLabel()
        self.image_label.setMinimumSize(400, 400)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #f5f5f5;
                border: 2px dashed #cccccc;
                border-radius: 5px;
            }
        """)
        self.image_label.setText("请导入图片或生成示例脸谱")
        self.image_label.setFont(QFont("Microsoft YaHei", 12))
        
        image_layout.addWidget(self.image_label)
        right_layout.addWidget(image_group)
        
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout(result_group)
        
        self.result_label = QLabel("等待识别...")
        self.result_label.setFont(QFont("Microsoft YaHei", 12))
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)
        
        self.detail_result = QTextEdit()
        self.detail_result.setFont(QFont("Microsoft YaHei", 10))
        self.detail_result.setReadOnly(True)
        self.detail_result.setMaximumHeight(200)
        result_layout.addWidget(self.detail_result)
        
        right_layout.addWidget(result_group)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([300, 800])
        
        layout.addWidget(splitter)
        
        return tab
    
    def _create_analysis_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        color_group = QGroupBox("颜色分析")
        color_layout = QVBoxLayout(color_group)
        
        self.color_table = QTableWidget()
        self.color_table.setColumnCount(3)
        self.color_table.setHorizontalHeaderLabels(["颜色", "占比", "含义"])
        self.color_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.color_table.setMinimumHeight(250)
        color_layout.addWidget(self.color_table)
        
        left_layout.addWidget(color_group)
        
        pattern_group = QGroupBox("脸谱类型分析")
        pattern_layout = QVBoxLayout(pattern_group)
        
        self.pattern_result = QTextEdit()
        self.pattern_result.setFont(QFont("Microsoft YaHei", 10))
        self.pattern_result.setReadOnly(True)
        pattern_layout.addWidget(self.pattern_result)
        
        left_layout.addWidget(pattern_group)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        texture_group = QGroupBox("纹理特征")
        texture_layout = QVBoxLayout(texture_group)
        
        self.texture_table = QTableWidget()
        self.texture_table.setColumnCount(2)
        self.texture_table.setHorizontalHeaderLabels(["特征", "数值"])
        self.texture_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        texture_layout.addWidget(self.texture_table)
        
        right_layout.addWidget(texture_group)
        
        color_meaning_group = QGroupBox("京剧脸谱颜色含义参考")
        color_meaning_layout = QVBoxLayout(color_meaning_group)
        
        color_meaning_text = QTextEdit()
        color_meaning_text.setFont(QFont("Microsoft YaHei", 10))
        color_meaning_text.setReadOnly(True)
        
        meaning_text = "京剧脸谱颜色含义:\n\n"
        for color, meaning in COLOR_MEANINGS.items():
            meaning_text += f"● {color}: {meaning}\n"
        
        color_meaning_text.setText(meaning_text)
        color_meaning_layout.addWidget(color_meaning_text)
        
        right_layout.addWidget(color_meaning_group)
        
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([500, 500])
        
        layout.addWidget(splitter)
        
        return tab
    
    def _create_history_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        
        toolbar = QHBoxLayout()
        
        btn_refresh = QPushButton("🔄 刷新")
        btn_refresh.clicked.connect(self._refresh_history)
        toolbar.addWidget(btn_refresh)
        
        toolbar.addWidget(QLabel("角色过滤:"))
        self.history_filter = QComboBox()
        self.history_filter.addItems(["全部"] + CLASSES)
        self.history_filter.currentTextChanged.connect(self._filter_history)
        toolbar.addWidget(self.history_filter)
        
        btn_clear = QPushButton("🗑️ 清空记录")
        btn_clear.clicked.connect(self._clear_history)
        toolbar.addWidget(btn_clear)
        
        toolbar.addStretch()
        
        self.history_count_label = QLabel("共 0 条记录")
        toolbar.addWidget(self.history_count_label)
        
        layout.addLayout(toolbar)
        
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(6)
        self.history_table.setHorizontalHeaderLabels([
            "ID", "识别时间", "预测角色", "置信度", "图片路径", "详情"
        ])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.history_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.history_table.doubleClicked.connect(self._show_history_detail)
        
        layout.addWidget(self.history_table)
        
        stats_group = QGroupBox("统计信息")
        stats_layout = QHBoxLayout(stats_group)
        
        self.stats_labels = {}
        for cls in CLASSES:
            label = QLabel(f"{cls}: 0")
            label.setFont(QFont("Microsoft YaHei", 11))
            self.stats_labels[cls] = label
            stats_layout.addWidget(label)
        
        stats_layout.addStretch()
        layout.addWidget(stats_group)
        
        self._refresh_history()
        
        return tab
    
    def _create_profile_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        
        toolbar = QHBoxLayout()
        
        btn_add = QPushButton("➕ 添加档案")
        btn_add.clicked.connect(self._add_profile)
        toolbar.addWidget(btn_add)
        
        btn_edit = QPushButton("✏️ 编辑")
        btn_edit.clicked.connect(self._edit_profile)
        toolbar.addWidget(btn_edit)
        
        btn_delete = QPushButton("🗑️ 删除")
        btn_delete.clicked.connect(self._delete_profile)
        toolbar.addWidget(btn_delete)
        
        toolbar.addWidget(QLabel("角色过滤:"))
        self.profile_filter = QComboBox()
        self.profile_filter.addItems(["全部"] + CLASSES)
        self.profile_filter.currentTextChanged.connect(self._filter_profiles)
        toolbar.addWidget(self.profile_filter)
        
        toolbar.addStretch()
        
        search_layout = QHBoxLayout()
        search_layout.addWidget(QLabel("搜索:"))
        self.profile_search = QLineEdit()
        self.profile_search.setPlaceholderText("输入关键词搜索...")
        self.profile_search.textChanged.connect(self._search_profiles)
        search_layout.addWidget(self.profile_search)
        toolbar.addLayout(search_layout)
        
        layout.addLayout(toolbar)
        
        self.profile_table = QTableWidget()
        self.profile_table.setColumnCount(6)
        self.profile_table.setHorizontalHeaderLabels([
            "ID", "名称", "角色类型", "主要颜色", "脸谱类型", "描述"
        ])
        self.profile_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.profile_table.setSelectionBehavior(QTableWidget.SelectRows)
        
        layout.addWidget(self.profile_table)
        
        info_group = QGroupBox("角色行当说明")
        info_layout = QVBoxLayout(info_group)
        
        info_text = QTextEdit()
        info_text.setFont(QFont("Microsoft YaHei", 10))
        info_text.setReadOnly(True)
        info_text.setMaximumHeight(150)
        
        info_content = "京剧角色行当说明:\n\n"
        for role, desc in CLASS_DESCRIPTIONS.items():
            info_content += f"【{role}】 {desc}\n\n"
        
        info_text.setText(info_content)
        info_layout.addWidget(info_text)
        
        layout.addWidget(info_group)
        
        self._refresh_profiles()
        
        return tab
    
    def _create_training_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        
        settings_group = QGroupBox("训练设置")
        settings_layout = QFormLayout(settings_group)
        
        self.epoch_spin = QSpinBox()
        self.epoch_spin.setRange(1, 100)
        self.epoch_spin.setValue(10)
        self.epoch_spin.setFont(QFont("Microsoft YaHei", 10))
        settings_layout.addRow("训练轮数:", self.epoch_spin)
        
        self.images_spin = QSpinBox()
        self.images_spin.setRange(10, 200)
        self.images_spin.setValue(50)
        self.images_spin.setFont(QFont("Microsoft YaHei", 10))
        settings_layout.addRow("每类图片数:", self.images_spin)
        
        btn_start = QPushButton("🚀 开始训练")
        btn_start.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        btn_start.setMinimumHeight(50)
        btn_start.setStyleSheet("background-color: #2E8B57; color: white;")
        btn_start.clicked.connect(self._start_training)
        settings_layout.addRow(btn_start)
        
        btn_stop = QPushButton("⏹️ 停止训练")
        btn_stop.setFont(QFont("Microsoft YaHei", 10))
        btn_stop.clicked.connect(self._stop_training)
        btn_stop.setEnabled(False)
        self.btn_stop_train = btn_stop
        settings_layout.addRow(btn_stop)
        
        layout.addWidget(settings_group)
        
        progress_group = QGroupBox("训练进度")
        progress_layout = QVBoxLayout(progress_group)
        
        self.train_progress = QProgressBar()
        self.train_progress.setMinimumHeight(30)
        progress_layout.addWidget(self.train_progress)
        
        self.train_status_label = QLabel("等待开始训练...")
        self.train_status_label.setFont(QFont("Microsoft YaHei", 11))
        progress_layout.addWidget(self.train_status_label)
        
        layout.addWidget(progress_group)
        
        log_group = QGroupBox("训练日志")
        log_layout = QVBoxLayout(log_group)
        
        self.train_log = QTextEdit()
        self.train_log.setFont(QFont("Consolas", 9))
        self.train_log.setReadOnly(True)
        log_layout.addWidget(self.train_log)
        
        layout.addWidget(log_group)
        
        model_info_group = QGroupBox("模型信息")
        model_info_layout = QVBoxLayout(model_info_group)
        
        self.model_info_label = QLabel()
        self.model_info_label.setFont(QFont("Microsoft YaHei", 10))
        self._update_model_info()
        model_info_layout.addWidget(self.model_info_label)
        
        layout.addWidget(model_info_group)
        
        return tab
    
    def _create_status_bar(self) -> QFrame:
        status_bar = QFrame()
        status_bar.setFrameStyle(QFrame.StyledPanel)
        status_bar.setMaximumHeight(40)
        
        layout = QHBoxLayout(status_bar)
        layout.setContentsMargins(10, 5, 10, 5)
        
        self.status_model = QLabel("模型状态: 未加载")
        self.status_model.setFont(QFont("Microsoft YaHei", 9))
        layout.addWidget(self.status_model)
        
        layout.addStretch()
        
        self.status_time = QLabel(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.status_time.setFont(QFont("Microsoft YaHei", 9))
        layout.addWidget(self.status_time)
        
        self._update_status_timer = QTimer()
        self._update_status_timer.timeout.connect(self._update_status_time)
        self._update_status_timer.start(1000)
        
        return status_bar
    
    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #fafafa;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 11pt;
                border: 1px solid #cccccc;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #f0f0f0;
                border: 1px solid #cccccc;
                border-radius: 4px;
                padding: 5px 15px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
            QPushButton:pressed {
                background-color: #d0d0d0;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                selection-background-color: #8B0000;
                selection-color: white;
            }
            QTableWidget::item {
                padding: 5px;
            }
            QHeaderView::section {
                background-color: #f0f0f0;
                padding: 5px;
                border: 1px solid #cccccc;
                font-weight: bold;
            }
            QTabWidget::pane {
                border: 1px solid #cccccc;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #cccccc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 15px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #fafafa;
                border-bottom: 1px solid #fafafa;
            }
            QTabBar::tab:hover:!selected {
                background-color: #d0d0d0;
            }
        """)
    
    def _load_model(self):
        try:
            model_path = get_default_model_path()
            if model_path.exists():
                self.model = ResNet50Model(num_classes=len(CLASSES))
                self.model.load_model(str(model_path))
                self.status_model.setText("模型状态: 已加载")
                self.status_model.setStyleSheet("color: green;")
            else:
                self.model = ResNet50Model(num_classes=len(CLASSES), pretrained=True)
                self.status_model.setText("模型状态: 已初始化（使用预训练权重）")
                self.status_model.setStyleSheet("color: darkorange;")
        except Exception as e:
            self.status_model.setText(f"模型状态: 加载失败 - {str(e)}")
            self.status_model.setStyleSheet("color: red;")
    
    def _update_status_time(self):
        self.status_time.setText(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    def _update_model_info(self):
        model_path = get_default_model_path()
        info_text = f"""
模型保存路径: {model_path}
模型是否存在: {'是' if model_path.exists() else '否'}
模型类别: {', '.join(CLASSES)}
        """
        self.model_info_label.setText(info_text)
    
    def _display_image(self, image: np.ndarray):
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        h, w = image.shape[:2]
        bytes_per_line = 3 * w
        q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)
    
    def _load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif)"
        )
        
        if file_path:
            try:
                image = cv2.imread(file_path)
                if image is None:
                    QMessageBox.warning(self, "错误", "无法读取图片文件")
                    return
                
                self.current_image = image
                self.current_image_path = file_path
                self._display_image(image)
                self.result_label.setText("图片已加载，点击'开始识别'进行识别")
                self.detail_result.clear()
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载图片失败: {str(e)}")
    
    def _generate_sample_face(self):
        try:
            selected_class = self.class_combo.currentText()
            if selected_class == "随机":
                class_name = np.random.choice(CLASSES)
            else:
                class_name = selected_class
            
            image, actual_class = self.dataset_generator.generate_single_test_image(class_name)
            self.current_image = image
            self.current_image_path = None
            
            self._display_image(image)
            self.result_label.setText(f"已生成【{actual_class}】类示例脸谱，点击'开始识别'进行识别")
            self.detail_result.clear()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"生成示例失败: {str(e)}")
    
    def _start_recognition(self):
        if self.current_image is None:
            QMessageBox.warning(self, "提示", "请先导入图片或生成示例脸谱")
            return
        
        if self.model is None:
            QMessageBox.warning(self, "提示", "模型未加载，请先训练模型")
            return
        
        self.recognition_progress.setVisible(True)
        self.recognition_progress.setRange(0, 0)
        self.result_label.setText("正在识别中...")
        
        self.recognition_worker = RecognitionWorker(
            self.model, self.current_image, self.color_extractor
        )
        self.recognition_worker.signals.finished.connect(self._on_recognition_finished)
        self.recognition_worker.signals.error.connect(self._on_recognition_error)
        self.recognition_worker.start()
    
    def _on_recognition_finished(self, result: Dict):
        self.recognition_progress.setVisible(False)
        
        prediction = result['prediction']
        color_analysis = result['color_analysis']
        texture_features = result['texture_features']
        
        predicted_role = prediction['predicted_role']
        confidence = prediction['confidence']
        
        result_text = f"""
识别结果:
  预测角色: 【{predicted_role}】
  置信度: {confidence:.2%}

角色说明: {CLASS_DESCRIPTIONS.get(predicted_role, '暂无说明')}
        """
        self.result_label.setText(result_text.strip())
        
        detail_text = f"""
=== 详细识别结果 ===

【模型预测】
"""
        for role, prob in prediction['class_probabilities'].items():
            detail_text += f"  {role}: {prob:.2%}\n"
        
        detail_text += f"\n【颜色分析】\n"
        detail_text += f"  主色调: {color_analysis['dominant_color']}\n"
        detail_text += f"  主色调占比: {color_analysis['dominant_color_ratio']:.2%}\n"
        
        if color_analysis['face_pattern']:
            pattern = color_analysis['face_pattern']
            detail_text += f"\n【脸谱类型】\n"
            detail_text += f"  类型: {pattern['pattern_name']}\n"
            detail_text += f"  描述: {pattern['description']}\n"
            detail_text += f"  典型人物: {', '.join(pattern['typical_characters'])}\n"
            detail_text += f"  置信度: {pattern['confidence']:.2%}\n"
        
        self.detail_result.setText(detail_text)
        
        self._update_color_table(color_analysis['color_percentages'])
        self._update_texture_table(texture_features)
        self._update_pattern_analysis(color_analysis)
        
        try:
            self.db_manager.add_recognition_record(
                image_path=self.current_image_path or "生成的示例",
                predicted_role=predicted_role,
                confidence=confidence,
                color_analysis=color_analysis,
                pattern_analysis=color_analysis.get('face_pattern', {})
            )
            self._refresh_history()
        except Exception as e:
            print(f"保存识别记录失败: {e}")
        
        self.tab_widget.setCurrentIndex(1)
    
    def _on_recognition_error(self, error_msg: str):
        self.recognition_progress.setVisible(False)
        QMessageBox.critical(self, "识别错误", f"识别过程中发生错误: {error_msg}")
        self.result_label.setText("识别失败")
    
    def _update_color_table(self, color_percentages: Dict[str, float]):
        sorted_colors = sorted(color_percentages.items(), key=lambda x: x[1], reverse=True)
        
        self.color_table.setRowCount(len(sorted_colors))
        
        for row, (color_name, percentage) in enumerate(sorted_colors):
            color_item = QTableWidgetItem(color_name)
            
            color_map = {
                "红色": QColor(255, 0, 0),
                "黑色": QColor(0, 0, 0),
                "白色": QColor(255, 255, 255),
                "蓝色": QColor(0, 0, 255),
                "绿色": QColor(0, 128, 0),
                "黄色": QColor(255, 255, 0),
                "紫色": QColor(128, 0, 128),
                "金色": QColor(255, 215, 0),
                "银色": QColor(192, 192, 192),
            }
            
            if color_name in color_map:
                color_item.setBackground(color_map[color_name])
                if color_name in ["黑色", "蓝色", "紫色"]:
                    color_item.setForeground(QColor(255, 255, 255))
            
            self.color_table.setItem(row, 0, color_item)
            self.color_table.setItem(row, 1, QTableWidgetItem(f"{percentage:.2%}"))
            self.color_table.setItem(row, 2, QTableWidgetItem(COLOR_MEANINGS.get(color_name, "")))
    
    def _update_texture_table(self, texture_features: Dict):
        features = [
            ("梯度均值", texture_features.get('gradient_mean', 0)),
            ("梯度标准差", texture_features.get('gradient_std', 0)),
            ("边缘密度", texture_features.get('edge_density', 0)),
            ("纹理方差", texture_features.get('texture_variance', 0)),
        ]
        
        self.texture_table.setRowCount(len(features))
        
        for row, (name, value) in enumerate(features):
            self.texture_table.setItem(row, 0, QTableWidgetItem(name))
            if isinstance(value, float):
                self.texture_table.setItem(row, 1, QTableWidgetItem(f"{value:.4f}"))
            else:
                self.texture_table.setItem(row, 1, QTableWidgetItem(str(value)))
    
    def _update_pattern_analysis(self, color_analysis: Dict):
        pattern = color_analysis.get('face_pattern', {})
        
        if not pattern:
            self.pattern_result.setText("无法分析脸谱类型")
            return
        
        text = f"""
脸谱类型分析结果:

类型: {pattern.get('pattern_name', '未知')}
置信度: {pattern.get('confidence', 0):.2%}

描述: {pattern.get('description', '暂无描述')}

典型人物: {', '.join(pattern.get('typical_characters', ['无']))}

=== 颜色分布 ===
"""
        for color, percentage in color_analysis.get('color_percentages', {}).items():
            if percentage > 0.01:
                text += f"  {color}: {percentage:.2%}\n"
        
        self.pattern_result.setText(text)
    
    def _refresh_history(self):
        try:
            records = self.db_manager.get_all_recognition_records(limit=100)
            
            self.history_table.setRowCount(len(records))
            
            for row, record in enumerate(records):
                self.history_table.setItem(row, 0, QTableWidgetItem(str(record['id'])))
                self.history_table.setItem(row, 1, QTableWidgetItem(record['created_at']))
                self.history_table.setItem(row, 2, QTableWidgetItem(record['predicted_role']))
                self.history_table.setItem(row, 3, QTableWidgetItem(f"{record['confidence']:.2%}"))
                self.history_table.setItem(row, 4, QTableWidgetItem(record['image_path'] or ""))
                self.history_table.setItem(row, 5, QTableWidgetItem("双击查看"))
                
                for col in range(6):
                    item = self.history_table.item(row, col)
                    if item:
                        item.setData(Qt.UserRole, record)
            
            self.history_count_label.setText(f"共 {len(records)} 条记录")
            
            stats = self.db_manager.get_recognition_statistics()
            role_dist = stats.get('role_distribution', {})
            for cls in CLASSES:
                count = role_dist.get(cls, 0)
                self.stats_labels[cls].setText(f"{cls}: {count}")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"刷新历史记录失败: {str(e)}")
    
    def _filter_history(self, role: str):
        if role == "全部":
            for row in range(self.history_table.rowCount()):
                self.history_table.showRow(row)
        else:
            for row in range(self.history_table.rowCount()):
                item = self.history_table.item(row, 2)
                if item and item.text() == role:
                    self.history_table.showRow(row)
                else:
                    self.history_table.hideRow(row)
    
    def _show_history_detail(self, index):
        row = index.row()
        item = self.history_table.item(row, 0)
        if not item:
            return
        
        record = item.data(Qt.UserRole)
        if not record:
            return
        
        dialog = QDialog(self)
        dialog.setWindowTitle("识别记录详情")
        dialog.setMinimumSize(500, 400)
        
        layout = QVBoxLayout(dialog)
        
        text_edit = QTextEdit()
        text_edit.setFont(QFont("Microsoft YaHei", 10))
        text_edit.setReadOnly(True)
        
        detail_text = f"""
识别记录详情
============

ID: {record['id']}
识别时间: {record['created_at']}
预测角色: {record['predicted_role']}
置信度: {record['confidence']:.2%}
图片路径: {record['image_path'] or '生成的示例'}

"""
        
        color_analysis = record.get('color_analysis')
        if color_analysis:
            detail_text += "【颜色分析】\n"
            detail_text += f"  主色调: {color_analysis.get('dominant_color', '未知')}\n"
            detail_text += f"  主色调占比: {color_analysis.get('dominant_color_ratio', 0):.2%}\n"
            
            color_percentages = color_analysis.get('color_percentages', {})
            for color, pct in sorted(color_percentages.items(), key=lambda x: x[1], reverse=True):
                if pct > 0.01:
                    detail_text += f"  {color}: {pct:.2%}\n"
        
        pattern_analysis = record.get('pattern_analysis')
        if pattern_analysis:
            detail_text += f"\n【脸谱类型】\n"
            detail_text += f"  类型: {pattern_analysis.get('pattern_name', '未知')}\n"
            detail_text += f"  描述: {pattern_analysis.get('description', '暂无')}\n"
        
        text_edit.setText(detail_text)
        layout.addWidget(text_edit)
        
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(dialog.accept)
        layout.addWidget(btn_close)
        
        dialog.exec_()
    
    def _clear_history(self):
        reply = QMessageBox.question(
            self,
            "确认删除",
            "确定要清空所有识别记录吗？此操作不可恢复。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                records = self.db_manager.get_all_recognition_records(limit=10000)
                for record in records:
                    self.db_manager.delete_recognition_record(record['id'])
                self._refresh_history()
                QMessageBox.information(self, "成功", "已清空所有识别记录")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"清空记录失败: {str(e)}")
    
    def _refresh_profiles(self, filter_role: str = None):
        try:
            if filter_role and filter_role != "全部":
                profiles = self.db_manager.get_all_face_profiles(role_type=filter_role)
            else:
                profiles = self.db_manager.get_all_face_profiles()
            
            self.profile_table.setRowCount(len(profiles))
            
            for row, profile in enumerate(profiles):
                self.profile_table.setItem(row, 0, QTableWidgetItem(str(profile['id'])))
                self.profile_table.setItem(row, 1, QTableWidgetItem(profile['name']))
                self.profile_table.setItem(row, 2, QTableWidgetItem(profile['role_type']))
                self.profile_table.setItem(row, 3, QTableWidgetItem(profile['main_colors'] or ""))
                self.profile_table.setItem(row, 4, QTableWidgetItem(profile['pattern_type'] or ""))
                self.profile_table.setItem(row, 5, QTableWidgetItem(profile['description'] or ""))
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"刷新脸谱档案失败: {str(e)}")
    
    def _filter_profiles(self, role: str):
        self._refresh_profiles(role)
    
    def _search_profiles(self, keyword: str):
        try:
            if keyword:
                profiles = self.db_manager.search_face_profiles(keyword)
            else:
                profiles = self.db_manager.get_all_face_profiles()
            
            self.profile_table.setRowCount(len(profiles))
            
            for row, profile in enumerate(profiles):
                self.profile_table.setItem(row, 0, QTableWidgetItem(str(profile['id'])))
                self.profile_table.setItem(row, 1, QTableWidgetItem(profile['name']))
                self.profile_table.setItem(row, 2, QTableWidgetItem(profile['role_type']))
                self.profile_table.setItem(row, 3, QTableWidgetItem(profile['main_colors'] or ""))
                self.profile_table.setItem(row, 4, QTableWidgetItem(profile['pattern_type'] or ""))
                self.profile_table.setItem(row, 5, QTableWidgetItem(profile['description'] or ""))
                
        except Exception as e:
            pass
    
    def _add_profile(self):
        dialog = ProfileDialog(self, "添加脸谱档案")
        if dialog.exec_() == QDialog.Accepted:
            data = dialog.get_data()
            try:
                self.db_manager.add_face_profile(
                    name=data['name'],
                    role_type=data['role_type'],
                    description=data['description'],
                    main_colors=data['main_colors'],
                    pattern_type=data['pattern_type']
                )
                self._refresh_profiles()
                QMessageBox.information(self, "成功", "脸谱档案添加成功")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"添加失败: {str(e)}")
    
    def _edit_profile(self):
        selected_rows = self.profile_table.selectedItems()
        if not selected_rows:
            QMessageBox.warning(self, "提示", "请先选择要编辑的档案")
            return
        
        row = selected_rows[0].row()
        id_item = self.profile_table.item(row, 0)
        if not id_item:
            return
        
        profile_id = int(id_item.text())
        profile = self.db_manager.get_face_profile(profile_id)
        
        if not profile:
            QMessageBox.warning(self, "提示", "无法获取档案信息")
            return
        
        dialog = ProfileDialog(self, "编辑脸谱档案", profile)
        if dialog.exec_() == QDialog.Accepted:
            data = dialog.get_data()
            try:
                self.db_manager.update_face_profile(
                    profile_id,
                    name=data['name'],
                    role_type=data['role_type'],
                    description=data['description'],
                    main_colors=data['main_colors'],
                    pattern_type=data['pattern_type']
                )
                self._refresh_profiles()
                QMessageBox.information(self, "成功", "脸谱档案更新成功")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"更新失败: {str(e)}")
    
    def _delete_profile(self):
        selected_rows = self.profile_table.selectedItems()
        if not selected_rows:
            QMessageBox.warning(self, "提示", "请先选择要删除的档案")
            return
        
        row = selected_rows[0].row()
        id_item = self.profile_table.item(row, 0)
        name_item = self.profile_table.item(row, 1)
        
        if not id_item:
            return
        
        profile_id = int(id_item.text())
        profile_name = name_item.text() if name_item else "该档案"
        
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除【{profile_name}】的档案吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                self.db_manager.delete_face_profile(profile_id)
                self._refresh_profiles()
                QMessageBox.information(self, "成功", "档案已删除")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除失败: {str(e)}")
    
    def _quick_train(self):
        reply = QMessageBox.question(
            self,
            "快速训练",
            "快速训练将生成模拟数据集并训练模型。\n\n是否继续？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.tab_widget.setCurrentIndex(4)
            self._start_training()
    
    def _start_training(self):
        self.btn_stop_train.setEnabled(True)
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)
        self.train_status_label.setText("准备训练...")
        self.train_log.clear()
        
        num_epochs = self.epoch_spin.value()
        
        self.training_worker = TrainingWorker(num_epochs)
        self.training_worker.signals.progress.connect(self._on_training_progress)
        self.training_worker.signals.finished.connect(self._on_training_finished)
        self.training_worker.signals.error.connect(self._on_training_error)
        self.training_worker.start()
    
    def _stop_training(self):
        if hasattr(self, 'training_worker') and self.training_worker.isRunning():
            self.training_worker.terminate()
            self.train_status_label.setText("训练已停止")
            self.btn_stop_train.setEnabled(False)
    
    def _on_training_progress(self, value: int, msg: str):
        self.train_progress.setValue(value)
        self.train_status_label.setText(msg)
        self.train_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    
    def _on_training_finished(self, result: Dict):
        self.btn_stop_train.setEnabled(False)
        self.train_progress.setValue(100)
        
        eval_result = result.get('eval_result', {})
        val_acc = eval_result.get('val_acc', 0)
        
        msg = f"训练完成！最终验证准确率: {val_acc:.4f}"
        self.train_status_label.setText(msg)
        self.train_log.append(f"\n{'='*50}")
        self.train_log.append(msg)
        self.train_log.append("=" * 50)
        
        self._load_model()
        self._update_model_info()
        
        QMessageBox.information(self, "训练完成", msg)
    
    def _on_training_error(self, error_msg: str):
        self.btn_stop_train.setEnabled(False)
        self.train_status_label.setText(f"训练失败: {error_msg}")
        self.train_log.append(f"\n错误: {error_msg}")
        QMessageBox.critical(self, "训练错误", f"训练过程中发生错误:\n{error_msg}")


class ProfileDialog(QDialog):
    def __init__(self, parent=None, title: str = "脸谱档案", profile: Dict = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(400)
        
        layout = QVBoxLayout(self)
        
        form_layout = QFormLayout()
        
        self.name_edit = QLineEdit()
        self.name_edit.setFont(QFont("Microsoft YaHei", 10))
        form_layout.addRow("名称:", self.name_edit)
        
        self.role_combo = QComboBox()
        self.role_combo.addItems(CLASSES)
        self.role_combo.setFont(QFont("Microsoft YaHei", 10))
        form_layout.addRow("角色类型:", self.role_combo)
        
        self.color_edit = QLineEdit()
        self.color_edit.setFont(QFont("Microsoft YaHei", 10))
        self.color_edit.setPlaceholderText("如: 红色、黑色、白色...")
        form_layout.addRow("主要颜色:", self.color_edit)
        
        self.pattern_edit = QLineEdit()
        self.pattern_edit.setFont(QFont("Microsoft YaHei", 10))
        self.pattern_edit.setPlaceholderText("如: 红脸、黑脸、白脸...")
        form_layout.addRow("脸谱类型:", self.pattern_edit)
        
        self.desc_edit = QTextEdit()
        self.desc_edit.setFont(QFont("Microsoft YaHei", 10))
        self.desc_edit.setMaximumHeight(100)
        form_layout.addRow("描述:", self.desc_edit)
        
        layout.addLayout(form_layout)
        
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
        if profile:
            self.name_edit.setText(profile.get('name', ''))
            role_type = profile.get('role_type', '')
            idx = self.role_combo.findText(role_type)
            if idx >= 0:
                self.role_combo.setCurrentIndex(idx)
            self.color_edit.setText(profile.get('main_colors', ''))
            self.pattern_edit.setText(profile.get('pattern_type', ''))
            self.desc_edit.setText(profile.get('description', ''))
    
    def get_data(self) -> Dict:
        return {
            'name': self.name_edit.text().strip(),
            'role_type': self.role_combo.currentText(),
            'main_colors': self.color_edit.text().strip(),
            'pattern_type': self.pattern_edit.text().strip(),
            'description': self.desc_edit.toPlainText().strip()
        }


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    
    window = FaceRecognitionApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
