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
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItem("Auto resolution", None)
        self.resolution_combo.addItem("640 x 480", (640, 480))
        self.resolution_combo.addItem("1280 x 720", (1280, 720))
        self.resolution_combo.addItem("1920 x 1080", (1920, 1080))
        self.resolution_combo.addItem("3840 x 2160", (3840, 2160))
        refresh_btn = QPushButton("Refresh")
        connect_btn = QPushButton("Connect")

        refresh_btn.clicked.connect(self.refresh)
        connect_btn.clicked.connect(self.connect)

        top.addWidget(self.combo)
        top.addWidget(self.resolution_combo)
        top.addWidget(refresh_btn)
        top.addWidget(connect_btn)

        self.video = QLabel("No Camera Connected")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setStyleSheet("background:black; color:white;")
        self.video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout.addLayout(top)
        layout.addWidget(self.video)

    def refresh(self):
        selected_index = self.camera.connected_index
        if self.camera.cap is not None and self.camera.cap.isOpened():
            self.sync_from_camera()
            return

        self.combo.clear()
        for idx in self.camera.list_cameras():
            self.combo.addItem(f"Camera {idx}", idx)
        if selected_index is not None:
            combo_index = self.combo.findData(selected_index)
            if combo_index >= 0:
                self.combo.setCurrentIndex(combo_index)

    def sync_from_camera(self):
        camera_index = self.camera.connected_index
        if camera_index is not None:
            combo_index = self.combo.findData(camera_index)
            if combo_index < 0:
                self.combo.addItem(f"Camera {camera_index}", camera_index)
                combo_index = self.combo.findData(camera_index)
            self.combo.setCurrentIndex(combo_index)

        requested = self.camera.requested_resolution
        resolution_index = self.resolution_combo.findData(requested)
        if resolution_index >= 0:
            self.resolution_combo.setCurrentIndex(resolution_index)

        resolution = self.camera.get_resolution()
        if resolution is not None:
            self.video.setText(f"Connected at {resolution[0]}x{resolution[1]}")

    def connect(self):
        index = self.combo.currentData()
        requested = self.resolution_combo.currentData()
        connected = (
            self.camera.connect(index, *requested)
            if requested is not None
            else self.camera.connect(index)
        )
        if not connected:
            QMessageBox.warning(self, "Error", "Cannot open camera")
            return

        resolution = self.camera.get_resolution()
        width, height = resolution or (0, 0)
        if requested is not None and resolution != requested:
            requested_width, requested_height = requested
            QMessageBox.warning(
                self,
                "Camera Resolution Mismatch",
                f"Requested {requested_width}x{requested_height}, but the camera returned "
                f"{width}x{height}.\n\nChoose another resolution or use Auto resolution."
            )
        self.video.setText(f"Connected at {width}x{height}")
        self.timer.start(33)

    def showEvent(self, event):
        super().showEvent(event)
        if self.camera.cap is not None and self.camera.cap.isOpened():
            self.sync_from_camera()
            self.timer.start(33)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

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
