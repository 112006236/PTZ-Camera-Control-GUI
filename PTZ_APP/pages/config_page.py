# pages/config_page.py
import json
from pathlib import Path

import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QGroupBox, QVBoxLayout,
    QLabel, QComboBox, QPushButton, QMessageBox, QInputDialog,
    QDialog, QPlainTextEdit,
)
from widgets.usb_camera_widget import USBCameraWidget
from widgets.visca_widget import ViscaWidget

class ConfigPage(QWidget):
    """
    Configuration page for USB Camera and VISCA Camera settings.
    Now includes ConfigManager for persistent settings storage.
    """
    
    def __init__(self, usb_controller, visca_controller, config_manager):
        """
        Initialize ConfigPage
        
        Args:
            usb_controller: USBCameraController instance
            visca_controller: ViscaController instance
            config_manager: ConfigManager instance for persistent storage
        """
        super().__init__()
        
        self.usb_controller = usb_controller
        self.visca_controller = visca_controller
        self.config_manager = config_manager
        self.pending_profile_name = None
        
        self.build_ui()

    def build_ui(self):
        """Build the user interface"""
        layout = QVBoxLayout(self)

        self.profile_group = QGroupBox("Camera Profiles")
        profile_layout = QVBoxLayout(self.profile_group)
        create_row = QHBoxLayout()
        profile_actions = QHBoxLayout()

        self.create_profile_button = QPushButton("Create New Profile")
        self.create_profile_button.clicked.connect(self.create_profile)
        self.new_profile_label = QLabel("No new profile")

        self.profile_selector = QComboBox()
        self.profile_selector.addItem("No saved profiles")
        self.profile_selector.currentIndexChanged.connect(self.load_selected_profile)
        self.active_profile_status_label = QLabel("Active profile: none")
        self.active_profile_status_label.setWordWrap(True)

        self.save_profile_button = QPushButton("Save Profile")
        self.save_profile_button.setEnabled(False)
        self.save_profile_button.clicked.connect(self.save_profile)
        self.update_profile_button = QPushButton("Update Selected Profile")
        self.update_profile_button.setToolTip(
            "Update the selected camera profile without replacing its calibration results or notes"
        )
        self.update_profile_button.clicked.connect(self.update_profile)
        self.delete_profile_button = QPushButton("Delete Profile")
        self.delete_profile_button.clicked.connect(self.delete_profile)
        self.profile_info_button = QPushButton("Profile Info")
        self.profile_info_button.clicked.connect(self.show_profile_info)
        self.load_profile_button = QPushButton("Load & Connect")
        self.load_profile_button.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #229954; }
            QPushButton:disabled { background-color: #95a5a6; }
        """)
        self.load_profile_button.clicked.connect(self.load_and_connect_profile)

        profile_buttons = (
            self.create_profile_button,
            self.save_profile_button,
            self.update_profile_button,
            self.delete_profile_button,
            self.profile_info_button,
            self.load_profile_button,
        )
        for button in profile_buttons:
            button.setMinimumHeight(36)

        create_row.addWidget(self.create_profile_button)
        create_row.addWidget(self.save_profile_button)
        create_row.addStretch()

        profile_actions.addWidget(self.profile_info_button)
        profile_actions.addWidget(self.update_profile_button)
        profile_actions.addWidget(self.delete_profile_button)

        profile_layout.addWidget(QLabel("Create Profile"))
        profile_layout.addLayout(create_row)
        profile_layout.addWidget(self.new_profile_label)
        profile_layout.addSpacing(12)
        profile_layout.addWidget(QLabel("Select Profile"))
        profile_layout.addWidget(self.profile_selector)
        profile_layout.addWidget(self.active_profile_status_label)
        profile_layout.addLayout(profile_actions)
        profile_layout.addWidget(self.load_profile_button)
        profile_layout.addStretch()

        camera_layout = QHBoxLayout()

        # USB Camera Group
        usb_group = QGroupBox("USB Camera Configuration")
        usb_layout = QVBoxLayout(usb_group)
        self.usb_widget = USBCameraWidget(
            self.usb_controller,
            show_resolution_overlay=True,
        )
        usb_layout.addWidget(self.usb_widget)

        # VISCA controls contain their own three titled groups.
        visca_group = QWidget()
        visca_layout = QVBoxLayout(visca_group)
        
        # Pass config_manager to ViscaWidget for persistent settings
        self.visca_widget = ViscaWidget(self.visca_controller, self.config_manager)
        visca_layout.addWidget(self.visca_widget)

        # Add groups to main layout
        # USB camera takes up 3/5 of the space, VISCA takes 2/5
        camera_layout.addWidget(usb_group, 3)
        camera_layout.addWidget(visca_group, 2)
        layout.addLayout(camera_layout, 1)

        save_configuration_row = QHBoxLayout()
        save_configuration_row.addStretch()
        self.save_configuration_button = QPushButton("Save All Configuration")
        self.save_configuration_button.setMinimumHeight(42)
        self.save_configuration_button.setMinimumWidth(240)
        self.save_configuration_button.setToolTip(
            "Save the USB camera, resolution, VISCA network, and pan-limit settings"
        )
        self.save_configuration_button.clicked.connect(self.save_configuration)
        save_configuration_row.addWidget(self.save_configuration_button)
        layout.addLayout(save_configuration_row)

        self.refresh_profiles()
        self.config_manager.active_profile_changed.connect(
            self.sync_active_profile
        )
        self.sync_active_profile(
            self.config_manager.get_active_camera_profile() or ""
        )

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_active_profile(
            self.config_manager.get_active_camera_profile() or ""
        )

    def sync_active_profile(self, profile_name):
        """Refresh profile fields and controls after another page connects."""
        profile = self.config_manager.get_camera_profiles().get(profile_name, {})
        self.refresh_profiles(profile_name or None)
        if profile:
            self.visca_widget.set_profile_settings(profile)
            self.usb_widget.set_profile_settings(profile)

        usb_connected = bool(
            getattr(self.usb_controller, "cap", None) is not None
            and self.usb_controller.cap.isOpened()
        )
        visca_connected = bool(
            self.visca_controller and self.visca_controller.sock is not None
        )
        profile_text = profile_name or "none"
        self.active_profile_status_label.setText(
            f"Active profile: {profile_text} | "
            f"USB: {'connected' if usb_connected else 'not connected'} | "
            f"VISCA: {'connected' if visca_connected else 'not connected'}"
        )
        self.active_profile_status_label.setStyleSheet(
            "background:#e8f5ed; color:#20613c; border:1px solid #83c59d; "
            "padding:7px; font-weight:bold;"
            if profile_name and usb_connected and visca_connected
            else "background:#f2f3f4; color:#4d5656; border:1px solid #c7cdd1; "
                 "padding:7px; font-weight:bold;"
        )
        self.visca_widget.sync_connection_state()

    def refresh_profiles(self, selected_name=None):
        names = sorted(self.config_manager.get_camera_profiles(), key=str.lower)
        self.profile_selector.blockSignals(True)
        self.profile_selector.clear()
        if not names:
            self.profile_selector.addItem("No saved profiles", None)
            self.update_profile_button.setEnabled(False)
            self.delete_profile_button.setEnabled(False)
            self.profile_info_button.setEnabled(False)
            self.load_profile_button.setEnabled(False)
            self.profile_selector.blockSignals(False)
            return
        self.profile_selector.addItem("Select a profile...", None)
        for name in names:
            self.profile_selector.addItem(name, name)
        self.update_profile_button.setEnabled(True)
        self.delete_profile_button.setEnabled(True)
        self.profile_info_button.setEnabled(True)
        self.load_profile_button.setEnabled(True)
        if selected_name:
            index = self.profile_selector.findData(selected_name)
            if index >= 0:
                self.profile_selector.setCurrentIndex(index)
        self.profile_selector.blockSignals(False)

    def load_selected_profile(self):
        name = self.profile_selector.currentData()
        if not name:
            return
        profile = self.config_manager.get_camera_profiles().get(name)
        if not profile:
            return
        self.config_manager.set_active_camera_profile(name)
        active_extrinsic = profile.get("active_extrinsic")
        if active_extrinsic:
            self.config_manager.set_active_camera_json(active_extrinsic)
        self.pending_profile_name = None
        self.new_profile_label.setText("No new profile")
        self.save_profile_button.setEnabled(False)
        self.visca_widget.set_profile_settings(profile)
        self.usb_widget.set_profile_settings(profile)
        self.load_and_connect_profile()

    def create_profile(self):
        name, accepted = QInputDialog.getText(
            self,
            "Create Camera Profile",
            "Profile name:",
        )
        name = name.strip()
        if not accepted:
            return
        if not name:
            QMessageBox.warning(self, "Profile Name Required", "Enter a profile name.")
            return
        if name in self.config_manager.get_camera_profiles():
            QMessageBox.warning(
                self,
                "Profile Already Exists",
                "Choose another name, or select the existing profile and use Update Profile.",
            )
            return

        empty_profile = {
            "camera_index": None,
            "resolution_width": None,
            "resolution_height": None,
            "camera_ip": None,
            "visca_port": None,
            "listen_ip": None,
            "manual_left_limit_angle": None,
            "manual_right_limit_angle": None,
            "intrinsic": None,
            "active_extrinsic": None,
            "extrinsics": {},
            "notes": "",
        }
        if not self.config_manager.save_camera_profile(name, empty_profile):
            QMessageBox.warning(
                self, "Create Failed", "The new camera profile could not be created."
            )
            return
        if not self.config_manager.set_active_camera_profile(name):
            QMessageBox.warning(
                self, "Activation Failed", "The profile was created but could not be activated."
            )
            return

        self.pending_profile_name = None
        self.new_profile_label.setText(f"Active new profile: {name}")
        self.save_profile_button.setEnabled(False)
        self.visca_widget.clear_profile_settings()
        self.usb_widget.clear_profile_settings()
        self.refresh_profiles(name)
        self.sync_active_profile(name)
        QMessageBox.information(
            self,
            "New Profile Active",
            f"'{name}' is now the active camera profile.\n\n"
            "Camera configuration: None\n"
            "Intrinsic calibration: None\n"
            "Extrinsic calibration: None\n\n"
            "Configure the camera and network settings next, then update this profile.",
        )

    def _collect_profile(self):
        visca = self.visca_widget.get_profile_settings()
        if not visca["camera_ip"]:
            QMessageBox.warning(self, "Invalid Camera IP", "Enter the camera IP address first.")
            return None
        try:
            port = int(visca["visca_port"])
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid VISCA Port", "Enter a port from 1 to 65535.")
            return None

        profile = self.usb_widget.get_profile_settings()
        if profile["camera_index"] is None:
            QMessageBox.warning(self, "Camera Required", "Select a USB camera first.")
            return None
        profile.update({
            "camera_ip": visca["camera_ip"],
            "visca_port": port,
            "listen_ip": visca["listen_ip"],
            "manual_left_limit_angle": visca.get("manual_left_limit_angle"),
            "manual_right_limit_angle": visca.get("manual_right_limit_angle"),
        })
        return profile

    def save_profile(self):
        name = self.pending_profile_name
        if not name:
            QMessageBox.warning(self, "Create Profile", "Press Create Profile and enter a name first.")
            return

        profile = self._collect_profile()
        if profile is None:
            return

        if not self.config_manager.save_camera_profile(name, profile):
            QMessageBox.warning(self, "Save Failed", "The camera profile could not be saved.")
            return
        if not self.config_manager.set_active_camera_profile(name):
            QMessageBox.warning(
                self,
                "Profile Activation Failed",
                "The profile was saved, but it could not be selected for calibration.",
            )
            return

        self.pending_profile_name = None
        self.new_profile_label.setText("No new profile")
        self.save_profile_button.setEnabled(False)
        self.refresh_profiles(name)
        QMessageBox.information(
            self,
            "Profile Saved",
            self._profile_summary(name, profile),
        )

    def update_profile(self):
        name = self.profile_selector.currentData()
        if not name:
            QMessageBox.warning(
                self, "Select Profile",
                "Choose the profile where the current configuration should be saved.",
            )
            return

        profile = self._collect_profile()
        if profile is None:
            return
        if not self.config_manager.save_camera_profile(name, profile):
            QMessageBox.warning(
                self, "Save Failed", "The configuration could not be saved to the profile."
            )
            return

        self.refresh_profiles(name)
        QMessageBox.information(
            self,
            "Configuration Saved",
            "The current configuration was saved to this profile.\n"
            "Existing intrinsic calibration, extrinsic calibrations, and notes "
            "were preserved.\n\n"
            + self._profile_summary(name, profile),
        )

    def save_configuration(self):
        """Persist every editable device setting shown on this page."""
        settings = self._collect_profile()
        if settings is None:
            return

        width = settings.get("resolution_width")
        height = settings.get("resolution_height")
        if width is None or height is None:
            connected_resolution = self.usb_controller.get_resolution()
            width, height = connected_resolution or (640, 480)

        usb_saved = self.config_manager.set_usb_camera_config(
            settings["camera_index"], width, height
        )
        visca_saved = self.config_manager.set_visca_config(
            settings["camera_ip"],
            settings["visca_port"],
            listen_ip=settings["listen_ip"],
            command_profile="default",
        )
        left_saved = self.config_manager.set_manual_pan_limit(
            "left", settings.get("manual_left_limit_angle")
        )
        right_saved = self.config_manager.set_manual_pan_limit(
            "right", settings.get("manual_right_limit_angle")
        )

        active_profile = self.config_manager.get_active_camera_profile()
        profile_saved = True
        if active_profile:
            profile_saved = self.config_manager.save_camera_profile(
                active_profile, settings
            )

        if not all((usb_saved, visca_saved, left_saved, right_saved, profile_saved)):
            QMessageBox.warning(
                self,
                "Save Failed",
                "One or more configuration settings could not be saved.",
            )
            return

        if active_profile:
            self.refresh_profiles(active_profile)

        QMessageBox.information(
            self,
            "Configuration Saved",
            "All Configuration page settings were saved successfully.\n\n"
            f"Camera index: {settings['camera_index']}\n"
            f"Resolution: {width} x {height}\n"
            f"Camera IP: {settings['camera_ip']}\n"
            f"VISCA port: {settings['visca_port']}\n"
            f"Laptop listen IP: {settings['listen_ip']}\n"
            f"Left pan limit: {settings.get('manual_left_limit_angle')}\n"
            f"Right pan limit: {settings.get('manual_right_limit_angle')}\n"
            f"Camera profile: {active_profile or 'No active profile'}",
        )

    def delete_profile(self):
        name = self.profile_selector.currentData()
        if not name:
            QMessageBox.warning(self, "Select Profile", "Choose a profile to delete first.")
            return

        answer = QMessageBox.question(
            self,
            "Delete Camera Profile",
            f"Are you sure you want to delete the profile '{name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        if not self.config_manager.delete_camera_profile(name):
            QMessageBox.warning(self, "Delete Failed", "The camera profile could not be deleted.")
            return

        self.pending_profile_name = None
        self.new_profile_label.setText("No new profile")
        self.save_profile_button.setEnabled(False)
        self.refresh_profiles()
        QMessageBox.information(
            self,
            "Profile Deleted",
            f"The profile '{name}' was deleted.",
        )

    def load_and_connect_profile(self):
        name = self.profile_selector.currentData()
        if not name:
            QMessageBox.warning(self, "Select Profile", "Choose a profile to load first.")
            return

        profile = self.config_manager.get_camera_profiles().get(name)
        if not profile:
            QMessageBox.warning(self, "Profile Missing", "The selected profile was not found.")
            return

        requested_fps = None

        if not self.usb_widget.connect_with_current_settings(
            require_exact=True,
            fps=requested_fps,
            profile_settings=profile,
        ):
            return

        if not self.visca_widget.connect():
            self.usb_widget.disconnect()
            return

        if not self.usb_widget.ensure_profile_resolution(fps=requested_fps):
            self.visca_widget.disconnect()
            return

        for side in ("left", "right"):
            key = f"manual_{side}_limit_angle"
            if key in profile:
                self.config_manager.set_manual_pan_limit(side, profile.get(key))

        resolution = self.usb_controller.get_resolution()
        self.sync_active_profile(name)
        QMessageBox.information(
            self,
            "Profile Connected",
            self._profile_summary(name, profile, resolution),
        )

    def show_profile_info(self):
        name = self.profile_selector.currentData()
        if not name:
            QMessageBox.warning(self, "Select Profile", "Choose a profile first.")
            return

        profile = self.config_manager.get_camera_profiles().get(name)
        if not profile:
            QMessageBox.warning(self, "Profile Missing", "The selected profile was not found.")
            return

        calibration_path = (
            profile.get("active_extrinsic")
            or self.config_manager.get_active_camera_json()
        )
        calibration_data = None
        calibration_text = "No active calibration JSON is configured."
        if calibration_path:
            path = Path(calibration_path)
            try:
                with open(path, "r") as f:
                    calibration_data = json.load(f)
                calibration_text = json.dumps(calibration_data, indent=2)
            except Exception as e:
                calibration_text = f"Could not load {path}:\n{e}"

        trace_text = self._calibration_trace(calibration_data)
        intrinsic_text = self._intrinsic_calibration_summary(profile)

        info_text = (
            f"LATEST INTRINSIC CALIBRATION\n"
            f"{intrinsic_text}\n\n"
            f"PROFILE DATA (stored in config.json)\n"
            f"{json.dumps(profile, indent=2)}\n\n"
            f"CALIBRATION TRACE\n"
            f"{trace_text}\n\n"
            f"ACTIVE CALIBRATION JSON\n"
            f"Path: {calibration_path or '--'}\n"
            f"{calibration_text}"
        )

        dialog = QDialog(self)
        dialog.setWindowTitle(f"Camera Profile Info - {name}")
        dialog.resize(760, 700)
        dialog_layout = QVBoxLayout(dialog)

        summary_label = QLabel(self._profile_summary(name, profile))
        summary_label.setStyleSheet(
            "background:#1a5276; color:white; padding:8px; font-weight:bold;"
        )
        summary_label.setWordWrap(True)

        json_view = QPlainTextEdit()
        json_view.setReadOnly(True)
        json_view.setPlainText(info_text)

        notes_label = QLabel("Profile Notes")
        notes_label.setStyleSheet("font-weight:bold;")
        notes_editor = QPlainTextEdit()
        notes_editor.setPlaceholderText(
            "Add installation details, court position, zoom, calibration reminders, or other notes."
        )
        notes_editor.setPlainText(str(profile.get("notes", "")))
        notes_editor.setMaximumHeight(130)

        button_row = QHBoxLayout()
        save_notes_button = QPushButton("Save Notes")
        close_button = QPushButton("Close")
        button_row.addStretch()
        button_row.addWidget(save_notes_button)
        button_row.addWidget(close_button)

        def save_notes():
            if self.config_manager.set_camera_profile_notes(
                name, notes_editor.toPlainText().strip()
            ):
                QMessageBox.information(dialog, "Notes Saved", "Profile notes were saved.")
            else:
                QMessageBox.warning(dialog, "Save Failed", "Profile notes could not be saved.")

        save_notes_button.clicked.connect(save_notes)
        close_button.clicked.connect(dialog.accept)

        dialog_layout.addWidget(summary_label)
        dialog_layout.addWidget(json_view, 1)
        dialog_layout.addWidget(notes_label)
        dialog_layout.addWidget(notes_editor)
        dialog_layout.addLayout(button_row)
        dialog.exec()

    @staticmethod
    def _intrinsic_calibration_summary(profile):
        intrinsic = profile.get("intrinsic") if isinstance(profile, dict) else None
        if not isinstance(intrinsic, dict):
            return "No intrinsic calibration has been saved to this profile."

        width = intrinsic.get("width", "--")
        height = intrinsic.get("height", "--")
        chessboard = intrinsic.get("chessboard_size") or []
        chessboard_text = (
            f"{chessboard[0]}x{chessboard[1]}"
            if len(chessboard) >= 2
            else "--"
        )
        error = intrinsic.get("reprojection_error")
        error_text = f"{float(error):.4f} px" if error is not None else "--"

        lines = [
            f"Saved: {intrinsic.get('created_at', '--')}",
            f"Image resolution: {width}x{height}",
            f"Chessboard size: {chessboard_text}",
            f"Images used: {intrinsic.get('images_used', '--')}",
            f"Reprojection error: {error_text}",
        ]

        matrix_path = intrinsic.get("camera_matrix_file")
        if matrix_path:
            try:
                matrix = np.load(Path(matrix_path))
                lines.extend([
                    "Camera matrix:",
                    f"  fx = {float(matrix[0, 0]):.6f}",
                    f"  fy = {float(matrix[1, 1]):.6f}",
                    f"  cx = {float(matrix[0, 2]):.6f}",
                    f"  cy = {float(matrix[1, 2]):.6f}",
                ])
            except Exception as exc:
                lines.append(f"Camera matrix: could not load {matrix_path} ({exc})")
        else:
            lines.append("Camera matrix: no file is configured")

        dist_path = intrinsic.get("dist_coeffs_file")
        if dist_path:
            try:
                coefficients = np.load(Path(dist_path)).reshape(-1)
                names = ("k1", "k2", "p1", "p2", "k3")
                values = ", ".join(
                    f"{name} = {float(value):.6f}"
                    for name, value in zip(names, coefficients)
                )
                lines.append(f"Distortion coefficients: {values}")
            except Exception as exc:
                lines.append(
                    f"Distortion coefficients: could not load {dist_path} ({exc})"
                )
        else:
            lines.append("Distortion coefficients: no file is configured")

        return "\n".join(lines)

    @staticmethod
    def _calibration_trace(calibration_data):
        if not isinstance(calibration_data, dict):
            return "Calibration data is not available."

        correspondences = calibration_data.get("point_correspondences")
        mean_error = calibration_data.get("mean_reprojection_error")
        if not correspondences:
            return (
                "This is an older calibration file. It does not contain the original "
                "clicked pixels or per-point reprojection trace."
            )

        lines = [
            f"Mean reprojection error: {float(mean_error):.3f} px"
            if mean_error is not None
            else "Mean reprojection error: --"
        ]
        for item in correspondences:
            index = item.get("point_index", "--")
            world = item.get("world_point_3d", [])
            clicked = item.get("clicked_pixel_2d", [])
            projected = item.get("projected_pixel_2d", [])
            error = item.get("reprojection_error_px")
            error_text = f"{float(error):.3f}px" if error is not None else "--"
            lines.append(
                f"Point #{index}: 3D {world} | clicked {clicked} | "
                f"projected {projected} | error {error_text}"
            )
        return "\n".join(lines)

    @staticmethod
    def _profile_summary(name, profile, actual_resolution=None):
        width = profile.get("resolution_width")
        height = profile.get("resolution_height")
        saved_resolution = f"{width} x {height}" if width and height else "Auto"
        lines = [
            f"Profile: {name}",
            f"Camera index: {profile.get('camera_index', '--')}",
            f"Camera IP: {profile.get('camera_ip', '--')}",
            f"VISCA port: {profile.get('visca_port', '--')}",
            f"Laptop listen IP: {profile.get('listen_ip', '--')}",
            f"Saved resolution: {saved_resolution}",
            "Left pan limit: "
            f"{profile.get('manual_left_limit_angle', '--')}",
            "Right pan limit: "
            f"{profile.get('manual_right_limit_angle', '--')}",
        ]
        if actual_resolution:
            lines.append(f"Connected resolution: {actual_resolution[0]} x {actual_resolution[1]}")
        return "\n".join(lines)
