from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QGroupBox, QVBoxLayout,
    QLabel, QScrollArea, QPushButton
)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import Qt
from widgets.usb_camera_widget import USBCameraWidget

from pages.intrinsic_calibration_page import IntrinsicCalibrationPage
from pages.extrinsic_calibration_page import ExtrinsicCalibrationPage


class CalibrationPage(QWidget):
    def __init__(self, usb_controller, visca_controller, config_manager=None):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.config = config_manager
        self.build_ui()

    def build_ui(self):
        main_layout = QHBoxLayout(self)

        video_group = QGroupBox("Live USB Camera Feed")
        video_layout = QVBoxLayout(video_group)
        video_layout.addWidget(USBCameraWidget(self.usb))

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        title = QLabel("Calibration Tools")
        title.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(title)

        # VISCA connection info
        self.visca_info_label = QLabel()
        self.visca_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_visca_info()
        right_layout.addWidget(self.visca_info_label)

        scroll = QScrollArea()
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)

        # ---------- Intrinsic ----------
        intrinsic_card = QGroupBox("Intrinsic Calibration")
        intrinsic_layout = QVBoxLayout(intrinsic_card)

        intrinsic_layout.addWidget(QLabel(
            "Calibrate lens distortion and camera matrix using a chessboard pattern."
        ))

        btn_intrinsic = QPushButton("Start Intrinsic Calibration")
        btn_intrinsic.setStyleSheet("background:#3498db;color:white;padding:12px;")
        btn_intrinsic.clicked.connect(self.open_intrinsic_page)

        intrinsic_layout.addWidget(btn_intrinsic)
        intrinsic_layout.addStretch()

        # ---------- Extrinsic ----------
        extrinsic_card = QGroupBox("Extrinsic Calibration")
        extrinsic_layout = QVBoxLayout(extrinsic_card)

        extrinsic_layout.addWidget(QLabel(
            "Calibrate pose between camera and PTZ head."
        ))

        btn_extrinsic = QPushButton("Start Extrinsic Calibration")
        btn_extrinsic.setStyleSheet("background:#e74c3c;color:white;padding:12px;")
        btn_extrinsic.clicked.connect(self.open_extrinsic_page)

        extrinsic_layout.addWidget(btn_extrinsic)
        extrinsic_layout.addStretch()

        scroll_layout.addWidget(intrinsic_card)
        scroll_layout.addWidget(extrinsic_card)
        scroll_layout.addStretch()

        scroll.setWidget(scroll_content)
        scroll.setWidgetResizable(True)
        right_layout.addWidget(scroll)

        main_layout.addWidget(video_group, 4)
        main_layout.addWidget(right_panel, 2)

    # ---- visca status ----

    def _update_visca_info(self):
        ip = None
        port = None
        connected = False
        if self.visca and self.visca.camera_ip:
            ip = self.visca.camera_ip
            port = self.visca.port
            connected = self.visca.sock is not None
        if not ip and self.config:
            cfg = self.config.get_visca_config()
            ip = cfg.get("ip", "—")
            port = cfg.get("port", "—")
        if connected:
            text = f"🟢 VISCA Connected  |  IP: {ip}  |  Port: {port}"
            style = "background:#1e8449; color:white; padding:5px; font-weight:bold;"
        elif ip:
            text = f"🔴 VISCA Not Connected  |  Saved IP: {ip}  |  Port: {port}"
            style = "background:#922b21; color:white; padding:5px; font-weight:bold;"
        else:
            text = "⚫ VISCA Not Configured"
            style = "background:#616a6b; color:white; padding:5px; font-weight:bold;"
        self.visca_info_label.setText(text)
        self.visca_info_label.setStyleSheet(style)

    def showEvent(self, event):
        super().showEvent(event)
        self._update_visca_info()

    # ---- navigation ----
    def open_intrinsic_page(self):
        parent = self.parent()
        page = IntrinsicCalibrationPage(
            self.usb,
            go_back_callback=lambda: parent.setCurrentWidget(self)
        )

        parent.addWidget(page)
        parent.setCurrentWidget(page)
    
    def open_extrinsic_page(self):
        parent = self.parent()
        page = ExtrinsicCalibrationPage(
            self.usb,
            self.visca,
            self.config,
            go_back_callback=lambda: parent.setCurrentWidget(self),
            go_control_callback=lambda: parent.setCurrentIndex(1)
        )

        parent.addWidget(page)
        parent.setCurrentWidget(page)
