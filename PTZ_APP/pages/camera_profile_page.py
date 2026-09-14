import json
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QVBoxLayout, QWidget,
)

from widgets.usb_camera_widget import USBCameraWidget


class CameraProfilePage(QWidget):
    """Camera profile management, preview, and calibration summaries."""

    def __init__(self, usb_controller, profile_panel, config_manager):
        super().__init__()
        self.config = config_manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        content = QHBoxLayout()

        camera_group = QGroupBox("Camera Feed")
        camera_layout = QVBoxLayout(camera_group)
        self.camera_feed = USBCameraWidget(
            usb_controller, show_resolution_overlay=True, show_controls=False,
        )
        camera_layout.addWidget(self.camera_feed)

        (self.intrinsic_card, self.intrinsic_summary, self.intrinsic_status_dot,
         self.intrinsic_status_text, self.btn_intrinsic) = (
            self._result_card("Intrinsic Calibration Results", "View Intrinsic Results")
        )
        (self.extrinsic_card, self.extrinsic_summary, self.extrinsic_status_dot,
         self.extrinsic_status_text, self.btn_extrinsic) = (
            self._result_card("Extrinsic Calibration Results", "View Extrinsic Results")
        )
        self.btn_intrinsic.clicked.connect(self.show_intrinsic_results)
        self.btn_extrinsic.clicked.connect(self.show_extrinsic_results)

        right_panel = QWidget()
        right_panel.setMinimumWidth(400)
        right_panel.setMaximumWidth(520)
        right_column = QVBoxLayout(right_panel)
        right_column.setContentsMargins(0, 0, 0, 0)
        right_column.setSpacing(10)
        profile_panel.setMinimumWidth(400)
        profile_panel.setMaximumWidth(520)
        right_column.addWidget(profile_panel, 2)
        right_column.addWidget(self.intrinsic_card, 1)
        right_column.addWidget(self.extrinsic_card, 1)

        content.addWidget(camera_group, 3)
        content.addWidget(right_panel, 2)
        layout.addLayout(content, 1)

        self.config.active_profile_changed.connect(self.refresh_calibration_results)
        self.refresh_calibration_results()

    @staticmethod
    def _result_card(title, button_text):
        card = QGroupBox(title)
        card.setMinimumHeight(180)
        card.setStyleSheet("""
            QGroupBox {
                background:#ffffff; color:#1f2328;
                border:1px solid #d4d8dd; border-radius:10px;
                margin-top:14px; padding-top:8px; font-weight:700;
            }
            QGroupBox::title {
                subcontrol-origin:margin; subcontrol-position:top center;
                padding:0 14px; background:#f7f8fa; color:#1f2328;
            }
        """)
        card_layout = QVBoxLayout(card)
        summary = QLabel("No calibration available")
        summary.setWordWrap(True)
        status_row = QHBoxLayout()
        status_label = QLabel("Status:")
        status_dot = QLabel()
        status_dot.setFixedSize(14, 14)
        status_text = QLabel("Not ready")
        status_row.addWidget(status_label)
        status_row.addWidget(status_dot)
        status_row.addWidget(status_text)
        status_row.addStretch()
        button = QPushButton(button_text)
        button.setMinimumHeight(36)
        card_layout.addWidget(summary, 1)
        card_layout.addLayout(status_row)
        card_layout.addWidget(button)
        CameraProfilePage._set_status(status_dot, status_text, False)
        return card, summary, status_dot, status_text, button

    @staticmethod
    def _set_status(dot, text, ready):
        color = "#2ecc71" if ready else "#aeb6bf"
        border = "#239b56" if ready else "#7f8c8d"
        dot.setStyleSheet(
            f"background:{color}; border:1px solid {border}; border-radius:7px;"
        )
        text.setText("Ready" if ready else "Not ready")
        text.setStyleSheet(
            "color:#207744; font-weight:700;" if ready
            else "color:#616a6b; font-weight:700;"
        )

    def _active_profile(self):
        name = self.config.get_active_camera_profile()
        profile = self.config.get_camera_profiles().get(name, {}) if name else {}
        return name, profile

    @staticmethod
    def _network_configured(profile):
        return bool(
            profile
            and profile.get("camera_ip")
            and profile.get("visca_port")
            and profile.get("listen_ip")
            and profile.get("camera_index") is not None
        )

    def _require_profile_configuration(self, profile):
        if self._network_configured(profile):
            return True
        QMessageBox.information(
            self,
            "Camera Configuration Required",
            "Configure the camera and network settings first, then save them to the active profile.",
        )
        return False

    @staticmethod
    def _intrinsic_ready(intrinsic):
        if not isinstance(intrinsic, dict):
            return False
        required_files = (
            intrinsic.get("camera_matrix_file"),
            intrinsic.get("dist_coeffs_file"),
        )
        return bool(
            all(value and Path(value).is_file() for value in required_files)
            and intrinsic.get("width")
            and intrinsic.get("height")
            and intrinsic.get("reprojection_error") is not None
        )

    @staticmethod
    def _extrinsic_ready(path_value):
        path = Path(path_value) if path_value else None
        if path is None or not path.is_file():
            return False
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return False
        return all(bool(data.get(key)) for key in ("K", "dist", "rvec", "tvec"))

    @staticmethod
    def _format_resolution(value, fallback_width=None, fallback_height=None):
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return f"{value[0]} x {value[1]}"
        if fallback_width and fallback_height:
            return f"{fallback_width} x {fallback_height}"
        return "--"

    @staticmethod
    def _format_angle(value):
        return f"{float(value):.2f} deg" if value is not None else "--"

    def _active_extrinsic_entry(self, profile, active_path):
        if not active_path:
            return None, None
        requested = str(Path(active_path).resolve()).casefold()
        for key, entry in profile.get("extrinsics", {}).items():
            if not isinstance(entry, dict) or not entry.get("file"):
                continue
            if str(Path(entry["file"]).resolve()).casefold() == requested:
                return key, entry
        return None, None

    @staticmethod
    def _extrinsic_preview_path(entry, calibration_path):
        for key in ("preview_image", "source_frame"):
            value = entry.get(key) if isinstance(entry, dict) else None
            if value and Path(value).is_file():
                return Path(value)
        path = Path(calibration_path) if calibration_path else None
        if path is None or not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        for key in ("preview_image", "source_frame"):
            value = data.get(key)
            if value and Path(value).is_file():
                return Path(value)
        return None

    def refresh_calibration_results(self, _profile_name=None):
        name, profile = self._active_profile()
        intrinsic = profile.get("intrinsic") if profile else None
        intrinsic = intrinsic if isinstance(intrinsic, dict) else None
        intrinsic_ready = self._intrinsic_ready(intrinsic)
        self._set_status(
            self.intrinsic_status_dot, self.intrinsic_status_text, intrinsic_ready
        )
        if intrinsic:
            chessboard = intrinsic.get("chessboard_size") or []
            board = f"{chessboard[0]} x {chessboard[1]}" if len(chessboard) >= 2 else "--"
            error = intrinsic.get("reprojection_error")
            error_text = f"{float(error):.4f} px" if error is not None else "--"
            resolution = self._format_resolution(
                None, intrinsic.get("width"), intrinsic.get("height")
            )
            self.intrinsic_summary.setText(
                f"Profile: {name}\nResolution: {resolution}\n"
                f"Reprojection error: {error_text}\nChessboard: {board}\n"
                f"Images used: {intrinsic.get('images_used', '--')}"
            )
            self.btn_intrinsic.setEnabled(True)
        else:
            self.intrinsic_summary.setText(
                f"Profile: {name or 'None'}\n"
                f"Camera configuration: {'Configured' if self._network_configured(profile) else 'None'}\n"
                "Intrinsic calibration: None"
            )
            self.btn_intrinsic.setEnabled(bool(name))

        active_path = profile.get("active_extrinsic") if profile else None
        extrinsic_ready = self._extrinsic_ready(active_path)
        self._set_status(
            self.extrinsic_status_dot, self.extrinsic_status_text, extrinsic_ready
        )
        active_key, entry = self._active_extrinsic_entry(profile, active_path)
        if active_path and Path(active_path).is_file():
            entry = entry or {}
            error = entry.get("mean_reprojection_error")
            error_text = f"{float(error):.2f} px" if error is not None else "--"
            self.extrinsic_summary.setText(
                f"Profile: {name}\nActive file: {active_key or Path(active_path).name}\n"
                f"Reprojection error: {error_text}\n"
                f"Landmarks: {entry.get('num_points', '--')}\n"
                f"Start angle: {self._format_angle(entry.get('init_angle'))}\n"
                f"Resolution: {self._format_resolution(entry.get('image_size'))}"
            )
            self.btn_extrinsic.setEnabled(True)
        else:
            self.extrinsic_summary.setText(
                f"Profile: {name or 'None'}\n"
                f"Camera configuration: {'Configured' if self._network_configured(profile) else 'None'}\n"
                "Extrinsic calibration: None"
            )
            self.btn_extrinsic.setEnabled(bool(name))

    @staticmethod
    def _load_array(path_value):
        path = Path(path_value) if path_value else None
        if path is None or not path.is_file():
            return "File not available"
        return np.array2string(np.load(path), precision=6, suppress_small=False)

    def show_intrinsic_results(self):
        name, profile = self._active_profile()
        if not self._require_profile_configuration(profile):
            return
        intrinsic = profile.get("intrinsic") or {}
        if not intrinsic:
            QMessageBox.information(
                self, "No Intrinsic Calibration",
                "No intrinsic calibration result has been saved to this profile.",
            )
            return
        details = (
            f"Camera profile: {name}\n"
            f"Resolution: {intrinsic.get('width', '--')} x {intrinsic.get('height', '--')}\n"
            f"Chessboard: {intrinsic.get('chessboard_size', '--')}\n"
            f"Images used: {intrinsic.get('images_used', '--')}\n"
            f"Reprojection error: {intrinsic.get('reprojection_error', '--')} px\n"
            f"Created: {intrinsic.get('created_at', '--')}\n\n"
            f"Camera matrix (K):\n{self._load_array(intrinsic.get('camera_matrix_file'))}\n\n"
            f"Distortion coefficients:\n{self._load_array(intrinsic.get('dist_coeffs_file'))}"
        )
        self._show_details("Intrinsic Calibration Results", details)

    def show_extrinsic_results(self):
        name, profile = self._active_profile()
        if not self._require_profile_configuration(profile):
            return
        path_value = profile.get("active_extrinsic")
        path = Path(path_value) if path_value else None
        if path is None or not path.is_file():
            QMessageBox.information(
                self, "No Extrinsic Calibration",
                "No extrinsic calibration result has been saved to this profile.",
            )
            return
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            self._show_details("Extrinsic Calibration Results", f"Could not read file:\n{exc}")
            return
        details = (
            f"Camera profile: {name}\nActive file: {path.name}\n"
            f"Resolution: {self._format_resolution(data.get('image_size'))}\n"
            f"Landmarks: {data.get('num_points', len(data.get('point_indices', [])))}\n"
            f"Start angle: {self._format_angle(data.get('init_angle'))}\n"
            f"Reprojection error: {data.get('mean_reprojection_error', '--')} px\n\n"
            f"Rotation vector (rvec):\n{data.get('rvec', '--')}\n\n"
            f"Translation vector (tvec):\n{data.get('tvec', '--')}\n\n"
            f"Point indices:\n{data.get('point_indices', '--')}"
        )
        preview_path = self._extrinsic_preview_path({}, path)
        self._show_details("Extrinsic Calibration Results", details, preview_path)

    def _show_details(self, title, details, image_path=None):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(680, 620)
        dialog.setStyleSheet("""
            QDialog { background:#f7f8fa; color:#1f2328; }
            QPlainTextEdit {
                background:#ffffff; color:#1f2328; border:1px solid #d4d8dd;
                border-radius:7px; padding:8px;
            }
        """)
        dialog_layout = QVBoxLayout(dialog)
        if image_path:
            thumbnail = QLabel()
            thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumbnail.setFixedHeight(250)
            thumbnail.setStyleSheet("background:#101113; border-radius:7px;")
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                thumbnail.setPixmap(
                    pixmap.scaled(
                        620, 240,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                dialog_layout.addWidget(thumbnail)
        output = QPlainTextEdit()
        output.setReadOnly(True)
        output.setPlainText(details)
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        dialog_layout.addWidget(output, 1)
        dialog_layout.addWidget(close_button)
        dialog.exec()

    def showEvent(self, event):
        super().showEvent(event)
        self.camera_feed.sync_from_camera()
        self.camera_feed.timer.start(33)
        self.refresh_calibration_results()

    def hideEvent(self, event):
        self.camera_feed.timer.stop()
        super().hideEvent(event)
