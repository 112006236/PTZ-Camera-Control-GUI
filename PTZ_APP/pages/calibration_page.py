from pathlib import Path

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QGroupBox, QVBoxLayout,
    QLabel, QScrollArea, QPushButton, QFrame
)
from PyQt6.QtCore import QTimer, Qt
from widgets.usb_camera_widget import USBCameraWidget

from pages.intrinsic_calibration_page import IntrinsicCalibrationPage
from pages.extrinsic_calibration_page import ExtrinsicCalibrationPage
from pages.extrinsic_calibration_test_page import ExtrinsicCalibrationTestPage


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
        self.usb_widget = USBCameraWidget(
            self.usb,
            show_resolution_overlay=True,
            show_controls=False,
        )
        video_layout.addWidget(self.usb_widget)

        right_panel = QWidget()
        right_panel.setObjectName("calibrationToolsPanel")
        right_panel.setStyleSheet(
            "QWidget#calibrationToolsPanel { background:#f7f8fa; }"
        )
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(12)

        # VISCA connection info
        self.visca_info_label = QLabel()
        self.visca_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_visca_info()
        right_layout.addWidget(self.visca_info_label)

        scroll = QScrollArea()
        scroll.setObjectName("calibrationScroll")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(
            "QScrollArea#calibrationScroll { background:#f7f8fa; border:none; }"
            "QScrollArea#calibrationScroll > QWidget > QWidget { "
            "background:#f7f8fa; }"
        )
        scroll_content = QWidget()
        scroll_content.setObjectName("calibrationScrollContent")
        scroll_content.setStyleSheet(
            "QWidget#calibrationScrollContent { background:#f7f8fa; }"
        )
        scroll_layout = QVBoxLayout(scroll_content)

        # ---------- Intrinsic ----------
        intrinsic_card = QGroupBox("Intrinsic Calibration")
        intrinsic_layout = QVBoxLayout(intrinsic_card)

        btn_intrinsic = QPushButton("Start Intrinsic Calibration")
        btn_intrinsic.setStyleSheet("background:#3498db;color:white;padding:12px;")
        btn_intrinsic.clicked.connect(self.open_intrinsic_page)

        btn_import_intrinsic = QPushButton("Import Intrinsic Snapshots")
        btn_import_intrinsic.setToolTip(
            "Copy chessboard snapshots from another profile into the active profile"
        )
        btn_import_intrinsic.clicked.connect(
            lambda: self.open_intrinsic_page(import_snapshots=True)
        )

        intrinsic_layout.addWidget(btn_intrinsic)
        intrinsic_layout.addWidget(btn_import_intrinsic)
        intrinsic_layout.addStretch()

        # ---------- Extrinsic ----------
        extrinsic_card = QGroupBox("Extrinsic Calibration")
        extrinsic_layout = QVBoxLayout(extrinsic_card)

        btn_extrinsic = QPushButton("Create New Calibration")
        btn_extrinsic.setStyleSheet("background:#e74c3c;color:white;padding:12px;")
        btn_extrinsic.clicked.connect(self.open_extrinsic_page)

        self.extrinsic_status_label = QLabel()
        self.extrinsic_status_label.setWordWrap(True)
        self.btn_test_saved_extrinsic = QPushButton("Test Saved Calibration")
        self.btn_test_saved_extrinsic.setStyleSheet("""
            QPushButton {
                background:#16a085; color:white; padding:12px;
            }
            QPushButton:disabled {
                background:#7f8c8d; color:#d5d8dc;
            }
        """)
        self.btn_test_saved_extrinsic.clicked.connect(
            self.open_saved_extrinsic_page
        )

        extrinsic_layout.addWidget(btn_extrinsic)
        extrinsic_layout.addWidget(self.btn_test_saved_extrinsic)
        extrinsic_layout.addWidget(self.extrinsic_status_label)
        extrinsic_layout.addStretch()

        scroll_layout.addWidget(intrinsic_card)
        scroll_layout.addWidget(extrinsic_card)
        scroll_layout.addStretch()

        scroll.setWidget(scroll_content)
        scroll.setWidgetResizable(True)
        right_layout.addWidget(scroll)

        main_layout.addWidget(video_group, 4)
        main_layout.addWidget(right_panel, 2)
        self._update_saved_extrinsic_state()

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
        self._update_saved_extrinsic_state()

    def _active_profile_extrinsic(self):
        if not self.config:
            return None, None
        profile_name = self.config.get_active_camera_profile()
        if not profile_name:
            return None, None
        profile = self.config.get_camera_profiles().get(profile_name, {})
        path_value = profile.get("active_extrinsic")
        path = Path(path_value) if path_value else None
        return profile_name, path

    def _update_saved_extrinsic_state(self):
        profile_name, path = self._active_profile_extrinsic()
        available = path is not None and path.is_file()
        profile = (
            self.config.get_camera_profiles().get(profile_name, {})
            if self.config and profile_name
            else {}
        )
        has_saved_choices = any(
            Path(entry.get("file", "")).is_file()
            for entry in profile.get("extrinsics", {}).values()
            if isinstance(entry, dict)
        )
        self.btn_test_saved_extrinsic.setEnabled(has_saved_choices)
        if available:
            self.extrinsic_status_label.setText(
                f'Active profile: {profile_name}\nSaved calibration: {path.name}'
            )
            self.btn_test_saved_extrinsic.setToolTip(
                "Choose a saved calibration preview and open its live projection test"
            )
        elif profile_name:
            self.extrinsic_status_label.setText(
                f'Active profile: {profile_name}\nNo saved extrinsic calibration.'
            )
            self.btn_test_saved_extrinsic.setToolTip(
                "Create an extrinsic calibration for this profile first"
            )
        else:
            self.extrinsic_status_label.setText("No active camera profile.")
            self.btn_test_saved_extrinsic.setToolTip(
                "Select a camera profile first"
            )

    # ---- navigation ----
    def open_intrinsic_page(self, checked=False, import_snapshots=False):
        parent = self.parent()
        page = IntrinsicCalibrationPage(
            self.usb,
            self.config,
            go_back_callback=lambda: parent.setCurrentWidget(self),
            go_extrinsic_callback=self.open_extrinsic_page,
            go_control_callback=lambda: parent.setCurrentIndex(1),
        )

        parent.addWidget(page)
        parent.setCurrentWidget(page)
        if import_snapshots:
            page.set_step(1)
            QTimer.singleShot(0, page.import_profile_snapshots)
    
    def open_extrinsic_page(self):
        parent = self.parent()
        page = ExtrinsicCalibrationPage(
            self.usb,
            self.visca,
            self.config,
            go_back_callback=lambda: parent.setCurrentWidget(self),
            go_control_callback=lambda: parent.setCurrentIndex(1),
            go_saved_test_callback=self.open_saved_extrinsic_page,
        )

        parent.addWidget(page)
        parent.setCurrentWidget(page)

    def open_saved_extrinsic_page(self):
        parent = self.parent()
        page = ExtrinsicCalibrationTestPage(
            self.usb,
            self.visca,
            self.config,
            go_back_callback=lambda: parent.setCurrentWidget(self),
            go_control_callback=lambda: parent.setCurrentIndex(1),
        )
        parent.addWidget(page)
        parent.setCurrentWidget(page)
