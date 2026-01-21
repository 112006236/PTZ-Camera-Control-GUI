# widgets/usb_camera_widget.py
from PyQt6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QMessageBox, QSizePolicy
)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
import cv2

class USBCameraWidget(QWidget):
    def __init__(self, camera_controller):
        super().__init__()
        self.camera = camera_controller
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.build_ui()
        self.refresh()

    def build_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.combo = QComboBox()
        refresh_btn = QPushButton("Refresh")
        connect_btn = QPushButton("Connect")

        refresh_btn.clicked.connect(self.refresh)
        connect_btn.clicked.connect(self.connect)

        top.addWidget(self.combo)
        top.addWidget(refresh_btn)
        top.addWidget(connect_btn)

        self.video = QLabel("No Camera Connected")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setStyleSheet("background:black; color:white;")
        self.video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout.addLayout(top)
        layout.addWidget(self.video)

    def refresh(self):
        self.combo.clear()
        for idx in self.camera.list_cameras():
            self.combo.addItem(f"Camera {idx}", idx)

    def connect(self):
        index = self.combo.currentData()
        if not self.camera.connect(index):
            QMessageBox.warning(self, "Error", "Cannot open camera")
            return
        self.timer.start(33)

    def update_frame(self):
        frame = self.camera.read()
        if frame is None:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        img = QImage(frame.data, w, h, w * 3, QImage.Format.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(img).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio
        ))
