# pages/control_page.py
import os
import cv2
from datetime import datetime
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QSlider, QSpinBox, QFormLayout,
    QFileDialog, QMessageBox
)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap, QFont


class ControlPage(QWidget):
    """
    PTZ Camera Control Page
    
    Features:
    - Live camera feed
    - Start/Stop recording
    - PTZ controls (Pan, Tilt, Zoom)
    - Recording status indicator
    """

    def __init__(self, usb_controller, visca_controller=None, config_manager=None, go_back_callback=None):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.config = config_manager
        self.go_back_callback = go_back_callback

        # ================= RECORDING STATE =================
        self.is_recording = False
        self.video_writer = None
        self.recording_path = None
        self.frame_count = 0
        self.recordings_dir = Path("./recordings")
        self.recordings_dir.mkdir(exist_ok=True)

        # ================= TIMER =================
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.build_ui()
        self.timer.start(33)  # ~30 FPS

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # Title
        title = QLabel("PTZ Camera Control & Recording")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("background: #2c3e50; color: white; padding: 10px;")

        # VISCA Connection Info Bar
        self.visca_info_label = QLabel()
        self.visca_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_visca_info()

        # Camera feed (larger)
        self.video_label = QLabel("Camera Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background: black; color: white; border: 3px solid #34495e;")
        self.video_label.setMinimumSize(640, 400)

        # Recording status
        self.status_label = QLabel("⚫ Not Recording")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("""
            background: #95a5a6;
            color: white;
            padding: 8px;
            font-size: 14px;
            font-weight: bold;
            border-radius: 5px;
        """)

        # Frame counter
        self.frame_counter_label = QLabel("Frames: 0")
        self.frame_counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_counter_label.setStyleSheet("font-size: 14px; color: #7f8c8d; padding: 5px;")

        # Control panel at bottom
        control_panel = QWidget()
        control_layout = QHBoxLayout(control_panel)
        control_layout.setSpacing(15)

        # Recording controls group
        recording_group = QGroupBox("Recording Controls")
        recording_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 14px; }")
        recording_layout = QHBoxLayout()
        recording_layout.setSpacing(10)

        self.btn_record = QPushButton("🔴 Start Recording")
        self.btn_record.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
                min-width: 180px;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        self.btn_record.clicked.connect(self.toggle_recording)

        self.btn_open_folder = QPushButton("📁 Open Recordings Folder")
        self.btn_open_folder.setStyleSheet("""
            QPushButton {
                padding: 10px 20px;
                font-size: 13px;
                font-weight: bold;
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                min-width: 180px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        self.btn_open_folder.clicked.connect(self.open_recordings_folder)

        recording_layout.addWidget(self.btn_record)
        recording_layout.addWidget(self.btn_open_folder)
        recording_group.setLayout(recording_layout)

        # Back button
        self.btn_back = QPushButton("← Back")
        self.btn_back.setStyleSheet("""
            QPushButton {
                padding: 10px 20px;
                font-size: 13px;
                font-weight: bold;
                background-color: #95a5a6;
                color: white;
                border-radius: 5px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        self.btn_back.clicked.connect(self.go_back)

        control_layout.addWidget(recording_group)
        control_layout.addStretch()
        control_layout.addWidget(self.btn_back)

        # Add all to main layout (vertical)
        main_layout.addWidget(title)
        main_layout.addWidget(self.visca_info_label)
        main_layout.addWidget(self.video_label, 1)  # Stretch factor to take most space
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(self.frame_counter_label)
        main_layout.addWidget(control_panel)

    # ------------------------------------------------------------------
    # VISCA STATUS
    # ------------------------------------------------------------------

    def _update_visca_info(self):
        """Refresh the VISCA connection info bar from config and controller."""
        ip = None
        port = None
        connected = False

        # Check live controller state first
        if self.visca and self.visca.camera_ip:
            ip = self.visca.camera_ip
            port = self.visca.port
            connected = self.visca.sock is not None

        # Fall back to config if controller has no IP yet
        if not ip and self.config:
            visca_cfg = self.config.get_visca_config()
            ip = visca_cfg.get("ip", "—")
            port = visca_cfg.get("port", "—")

        if connected:
            text = f"🟢 VISCA Connected  |  IP: {ip}  |  Port: {port}"
            style = "background:#1e8449; color:white; padding:6px; font-weight:bold;"
        elif ip:
            text = f"🔴 VISCA Not Connected  |  Saved IP: {ip}  |  Port: {port}"
            style = "background:#922b21; color:white; padding:6px; font-weight:bold;"
        else:
            text = "⚫ VISCA Not Configured — go to Configuration page"
            style = "background:#616a6b; color:white; padding:6px; font-weight:bold;"

        self.visca_info_label.setText(text)
        self.visca_info_label.setStyleSheet(style)

    def showEvent(self, event):
        """Refresh VISCA info whenever this page becomes visible."""
        super().showEvent(event)
        self._update_visca_info()

    # ------------------------------------------------------------------
    # CAMERA
    # ------------------------------------------------------------------

    def update_frame(self):
        frame = self.usb.read()
        if frame is not None:
            # Display frame
            self.display_frame(frame)

            # Record if recording
            if self.is_recording and self.video_writer is not None:
                self.video_writer.write(frame)
                self.frame_count += 1
                self.frame_counter_label.setText(f"Frames: {self.frame_count}")

    def display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)

    # ------------------------------------------------------------------
    # RECORDING
    # ------------------------------------------------------------------

    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        frame = self.usb.read()
        if frame is None:
            QMessageBox.warning(self, "Error", "Cannot read from camera!")
            return

        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.mp4"
        self.recording_path = self.recordings_dir / filename

        # Get frame dimensions
        height, width = frame.shape[:2]

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            str(self.recording_path),
            fourcc,
            30.0,
            (width, height)
        )

        if not self.video_writer.isOpened():
            QMessageBox.critical(self, "Error", "Failed to create video writer!")
            self.video_writer = None
            return

        self.is_recording = True
        self.frame_count = 0

        # Update UI
        self.btn_record.setText("⏹ Stop Recording")
        self.btn_record.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        self.status_label.setText(f"🔴 Recording: {filename}")
        self.status_label.setStyleSheet("""
            background: #e74c3c;
            color: white;
            padding: 8px;
            font-size: 14px;
            font-weight: bold;
            border-radius: 5px;
        """)

    def stop_recording(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        self.is_recording = False

        # Update UI
        self.btn_record.setText("🔴 Start Recording")
        self.btn_record.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        self.status_label.setText("⚫ Not Recording")
        self.status_label.setStyleSheet("""
            background: #95a5a6;
            color: white;
            padding: 8px;
            font-size: 14px;
            font-weight: bold;
            border-radius: 5px;
        """)

        # Show success message
        QMessageBox.information(
            self,
            "Recording Saved",
            f"Recording saved successfully!\n\n"
            f"File: {self.recording_path.name}\n"
            f"Frames: {self.frame_count}\n"
            f"Location: {self.recording_path.parent}"
        )

    def open_recordings_folder(self):
        """Open the recordings folder in file explorer"""
        import subprocess
        import platform
        
        folder_path = str(self.recordings_dir.absolute())
        
        try:
            if platform.system() == "Windows":
                os.startfile(folder_path)
            elif platform.system() == "Darwin":  # macOS
                subprocess.run(["open", folder_path])
            else:  # Linux
                subprocess.run(["xdg-open", folder_path])
        except Exception as e:
            QMessageBox.information(
                self,
                "Recordings Folder",
                f"Recordings are saved in:\n{folder_path}"
            )

    # ------------------------------------------------------------------
    # NAVIGATION
    # ------------------------------------------------------------------

    def go_back(self):
        # Stop recording if active
        if self.is_recording:
            reply = QMessageBox.question(
                self,
                "Recording in Progress",
                "Recording is in progress. Stop recording and go back?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_recording()
            else:
                return

        if self.go_back_callback:
            self.go_back_callback()

    def closeEvent(self, event):
        """Handle window close event"""
        self.timer.stop()
        if self.is_recording:
            self.stop_recording()
        super().closeEvent(event)