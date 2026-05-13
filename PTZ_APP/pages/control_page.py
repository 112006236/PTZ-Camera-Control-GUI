# pages/control_page.py
import os
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QMessageBox, QCheckBox, QFileDialog
)
from PyQt6.QtCore import QTimer, Qt, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QFont


class ControlPage(QWidget):
    """
    PTZ Camera Control Page

    Fixes applied:
    - [FIX-1] ReceiveWorker.angle_updated connected to DetectionWorker.set_angle
              so the court overlay follows the camera pan.
    - [FIX-2] CommandWorker sends VISCA_QUERY_POS every 30 ms (in command_worker.py).
    - [FIX-3] Status overlay (Filter/Overlay/Rec) stamped on every frame.
    - [FIX-4] Timer NOT started in __init__. Started in showEvent, stopped in
              hideEvent — fixes USB camera conflict caused by QStackedWidget
              instantiating all pages simultaneously at startup.
    """

    def __init__(self, usb_controller, visca_controller=None, config_manager=None, go_back_callback=None):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.config = config_manager
        self.go_back_callback = go_back_callback

        self.debug = True
        self.filter_court = True
        self.ai_running = False
        self.no_calib_mode = False   # when True, bypass calibration file entirely

        self.detection_worker = None
        self.command_worker = None
        self.receive_worker = None

        self.is_recording = False
        self.video_writer = None
        self.recording_path = None
        self.frame_count = 0
        self.recordings_dir = Path("./recordings")
        self.recordings_dir.mkdir(exist_ok=True)

        # [FIX-4] Create timer but do NOT start it here.
        # showEvent / hideEvent manage start / stop so the camera is only
        # held while this page is actually on screen.
        self.timer = QTimer()
        self.timer.timeout.connect(self._timer_update_frame)

        self.build_ui()

    # ------------------------------------------------------------------
    # UI BUILD
    # ------------------------------------------------------------------

    def build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        title = QLabel("PTZ Camera Control & Recording")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("background: #2c3e50; color: white; padding: 10px;")

        self.visca_info_label = QLabel()
        self.visca_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_visca_info()

        self.calib_info_label = QLabel()
        self.calib_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_calib_info()

        self.video_label = QLabel("Camera Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background: black; color: white; border: 3px solid #34495e;")
        self.video_label.setMinimumSize(640, 400)

        self.status_label = QLabel("⚫ Not Recording")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("""
            background: #95a5a6; color: white; padding: 8px;
            font-size: 14px; font-weight: bold; border-radius: 5px;
        """)

        self.frame_counter_label = QLabel("Frames: 0")
        self.frame_counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_counter_label.setStyleSheet("font-size: 14px; color: #7f8c8d; padding: 5px;")

        control_panel = QWidget()
        control_layout = QHBoxLayout(control_panel)
        control_layout.setSpacing(15)

        # Calibration file group
        calib_group = QGroupBox("Calibration File")
        calib_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 14px; }")
        calib_layout = QHBoxLayout()
        self.btn_select_calib = QPushButton("📂 Select camera.json")
        self.btn_select_calib.setStyleSheet(self._btn_style("#8e44ad", "#6c3483"))
        self.btn_select_calib.setToolTip(
            "Select which extrinsic calibration file to use for AI tracking.\n"
            "Files are saved in calibration_data/ by the Extrinsic Calibration page."
        )
        self.btn_select_calib.clicked.connect(self.select_camera_json)

        self.chk_no_calib = QCheckBox("No Calibration (test mode)")
        self.chk_no_calib.setChecked(False)
        self.chk_no_calib.setStyleSheet("font-size: 13px; padding: 4px; color: #f39c12;")
        self.chk_no_calib.setToolTip(
            "Bypass extrinsic calibration entirely.\n"
            "Court overlay and court filtering will be disabled.\n"
            "YOLO detection and pan control still run normally.\n"
            "Useful for testing without a calibrated setup."
        )
        self.chk_no_calib.toggled.connect(self._on_no_calib_toggled)

        calib_layout.addWidget(self.btn_select_calib)
        calib_layout.addWidget(self.chk_no_calib)
        calib_group.setLayout(calib_layout)

        # AI Controls group
        ai_group = QGroupBox("AI Tracking")
        ai_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 14px; }")
        ai_layout = QHBoxLayout()
        self.btn_ai = QPushButton("▶ Start AI Tracking")
        self.btn_ai.setStyleSheet(self._btn_style("#27ae60", "#1e8449"))
        self.btn_ai.clicked.connect(self.toggle_ai)
        self.chk_debug = QCheckBox("Debug Overlay")
        self.chk_debug.setChecked(self.debug)
        self.chk_debug.setStyleSheet("font-size: 13px; padding: 4px;")
        self.chk_debug.toggled.connect(self._on_debug_toggled)
        self.chk_filter = QCheckBox("Court Filter")
        self.chk_filter.setChecked(self.filter_court)
        self.chk_filter.setStyleSheet("font-size: 13px; padding: 4px;")
        self.chk_filter.toggled.connect(self._on_filter_toggled)
        ai_layout.addWidget(self.btn_ai)
        ai_layout.addWidget(self.chk_debug)
        ai_layout.addWidget(self.chk_filter)
        ai_group.setLayout(ai_layout)

        # Recording controls group
        recording_group = QGroupBox("Recording Controls")
        recording_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 14px; }")
        recording_layout = QHBoxLayout()
        self.btn_record = QPushButton("🔴 Start Recording")
        self.btn_record.setStyleSheet(self._btn_style("#e74c3c", "#c0392b", min_width=180))
        self.btn_record.clicked.connect(self.toggle_recording)
        self.btn_open_folder = QPushButton("📁 Open Recordings Folder")
        self.btn_open_folder.setStyleSheet(self._btn_style("#3498db", "#2980b9", min_width=180))
        self.btn_open_folder.clicked.connect(self.open_recordings_folder)
        recording_layout.addWidget(self.btn_record)
        recording_layout.addWidget(self.btn_open_folder)
        recording_group.setLayout(recording_layout)

        self.btn_back = QPushButton("← Back")
        self.btn_back.setStyleSheet(self._btn_style("#95a5a6", "#7f8c8d", min_width=120))
        self.btn_back.clicked.connect(self.go_back)

        control_layout.addWidget(calib_group)
        control_layout.addWidget(ai_group)
        control_layout.addWidget(recording_group)
        control_layout.addStretch()
        control_layout.addWidget(self.btn_back)

        main_layout.addWidget(title)
        main_layout.addWidget(self.visca_info_label)
        main_layout.addWidget(self.calib_info_label)
        main_layout.addWidget(self.video_label, 1)
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(self.frame_counter_label)
        main_layout.addWidget(control_panel)

    @staticmethod
    def _btn_style(bg, hover, min_width=None):
        w = f"min-width: {min_width}px;" if min_width else ""
        return f"""
            QPushButton {{
                background-color: {bg}; color: white;
                padding: 10px 20px; font-size: 13px;
                font-weight: bold; border-radius: 5px; {w}
            }}
            QPushButton:hover {{ background-color: {hover}; }}
        """

    # ------------------------------------------------------------------
    # PAGE VISIBILITY — camera acquire / release  [FIX-4]
    # ------------------------------------------------------------------

    def showEvent(self, event):
        """
        Page became visible. Refresh info bars and start the preview timer
        only if AI workers are not already driving the feed.
        """
        super().showEvent(event)
        self._update_visca_info()
        self._update_calib_info()
        # Start preview timer only when AI is not running.
        # If AI is running, DetectionWorker is already sending frame_ready signals.
        if not self.ai_running:
            self.timer.start(33)

    def hideEvent(self, event):
        """
        Page became hidden (user switched tab). Stop the preview timer so
        usb.read() is no longer called and the camera is free for other pages.
        AI workers intentionally keep running in the background.
        """
        super().hideEvent(event)
        self.timer.stop()

    # ------------------------------------------------------------------
    # STATUS BARS
    # ------------------------------------------------------------------

    def _update_visca_info(self):
        ip, port, connected = None, None, False
        if self.visca and self.visca.camera_ip:
            ip = self.visca.camera_ip
            port = self.visca.port
            connected = self.visca.sock is not None
        if not ip and self.config:
            cfg = self.config.get_visca_config()
            ip = cfg.get("ip", "—")
            port = cfg.get("port", "—")
        if connected:
            text  = f"🟢 VISCA Connected  |  IP: {ip}  |  Port: {port}"
            style = "background:#1e8449; color:white; padding:6px; font-weight:bold;"
        elif ip:
            text  = f"🔴 VISCA Not Connected  |  Saved IP: {ip}  |  Port: {port}"
            style = "background:#922b21; color:white; padding:6px; font-weight:bold;"
        else:
            text  = "⚫ VISCA Not Configured — go to Configuration page"
            style = "background:#616a6b; color:white; padding:6px; font-weight:bold;"
        self.visca_info_label.setText(text)
        self.visca_info_label.setStyleSheet(style)

    def _update_calib_info(self):
        if self.no_calib_mode:
            text  = "🧪 Test Mode — No Calibration  |  Court overlay & filtering disabled"
            style = "background:#6d4c00; color:#f39c12; padding:6px; font-weight:bold; border: 1px solid #f39c12;"
        else:
            active_path = "camera.json"
            if self.config:
                active_path = self.config.get_active_camera_json()
            exists = Path(active_path).exists()
            name   = Path(active_path).name
            if exists:
                text  = f"📷 Calibration: {name}  |  ✅ File found"
                style = "background:#1a5276; color:white; padding:6px; font-weight:bold;"
            else:
                text  = f"📷 Calibration: {name}  |  ⚠ File not found — court overlay disabled (optional)"
                style = "background:#784212; color:white; padding:6px; font-weight:bold;"
        self.calib_info_label.setText(text)
        self.calib_info_label.setStyleSheet(style)

    # ------------------------------------------------------------------
    # CALIBRATION FILE SELECTION
    # ------------------------------------------------------------------

    def select_camera_json(self):
        if self.ai_running:
            QMessageBox.warning(self, "AI Running",
                                "Please stop AI tracking before changing the calibration file.")
            return

        start_dir = "calibration_data" if Path("calibration_data").exists() else "."
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Camera Calibration File", start_dir, "JSON Files (*.json)"
        )
        if not path:
            return

        try:
            import json
            with open(path, 'r') as f:
                data = json.load(f)
            required = {"K", "rvec", "tvec", "init_angle"}
            missing  = required - set(data.keys())
            if missing:
                QMessageBox.critical(self, "Invalid Calibration File",
                                     f"Missing fields: {', '.join(missing)}")
                return
        except Exception as e:
            QMessageBox.critical(self, "Invalid File", f"Could not read file:\n{e}")
            return

        if self.config:
            self.config.set_active_camera_json(path)
        self._update_calib_info()
        QMessageBox.information(self, "Calibration File Updated",
                                f"Active file set to:\n{Path(path).name}\n\n"
                                f"Takes effect next time AI tracking starts.")

    # ------------------------------------------------------------------
    # AI TRACKING
    # ------------------------------------------------------------------

    def toggle_ai(self):
        try:
            if not self.ai_running:
                self._start_workers()
            else:
                self._stop_workers()
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "AI Tracking Error",
                f"Unexpected error:\n\n{traceback.format_exc()}")

    def _get_network_config(self):
        send_ip, port = None, None
        if self.visca and self.visca.camera_ip:
            send_ip = self.visca.camera_ip
            port    = self.visca.port
        elif self.config:
            cfg     = self.config.get_visca_config()
            send_ip = cfg.get("ip")
            port    = cfg.get("port")
        if not send_ip or not port:
            return None
        return send_ip, int(port)

    def _start_workers(self):
        from workers.detection_worker import DetectionWorker
        from workers.command_worker   import CommandWorker
        from workers.receive_worker   import ReceiveWorker

        net = self._get_network_config()
        if net is None:
            QMessageBox.warning(self, "Not Configured",
                                "VISCA IP/port not set. Go to Configuration page.")
            return

        # Resolve calibration path — None means "run without calibration"
        if self.no_calib_mode:
            active_json = None
        else:
            active_json = "camera.json"
            if self.config:
                active_json = self.config.get_active_camera_json()
            if not Path(active_json).exists():
                reply = QMessageBox.question(
                    self, "No Calibration File Found",
                    f"Calibration file not found:\n{active_json}\n\n"
                    f"Without it, court overlay and court filtering will be disabled.\n"
                    f"VISCA pan tracking will still work.\n\n"
                    f"Start AI tracking anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.No:
                    return
                active_json = None   # signal to DetectionWorker: no calibration

        send_ip, port = net

        self.command_worker   = CommandWorker(send_ip, port)
        self.receive_worker   = ReceiveWorker(port)
        self.detection_worker = DetectionWorker(self.usb, camera_json_path=active_json)

        # Disable court filter UI if no calibration — court polygon won't exist
        if active_json is None:
            self.chk_filter.setChecked(False)
            self.chk_filter.setEnabled(False)
        else:
            self.chk_filter.setEnabled(True)

        self.detection_worker.set_debug(self.debug)
        self.detection_worker.set_filter_court(self.filter_court)

        # [FIX-1] Wire angle: ReceiveWorker → DetectionWorker
        self.receive_worker.angle_updated.connect(self.detection_worker.set_angle)
        # Wire speed: DetectionWorker → CommandWorker
        self.detection_worker.speed_updated.connect(self.command_worker.set_speed)
        # Wire frames: DetectionWorker → display
        self.detection_worker.frame_ready.connect(self._on_frame_ready)

        # Stop preview timer — DetectionWorker now owns the camera
        self.timer.stop()

        self.command_worker.start()
        self.receive_worker.start()
        self.detection_worker.start()

        self.ai_running = True
        self.btn_ai.setText("⏹ Stop AI Tracking")
        self.btn_ai.setStyleSheet(self._btn_style("#e74c3c", "#c0392b"))
        self.btn_select_calib.setEnabled(False)
        self.chk_no_calib.setEnabled(False)   # lock mode while running
        print(f"✓ AI tracking started  |  calibration: {active_json}")

    def _stop_workers(self):
        if self.detection_worker:
            self.detection_worker.frame_ready.disconnect(self._on_frame_ready)
            self.detection_worker.stop()
            self.detection_worker = None
        if self.command_worker:
            self.command_worker.stop()
            self.command_worker = None
        if self.receive_worker:
            self.receive_worker.stop()
            self.receive_worker = None

        self.ai_running = False
        self.btn_ai.setText("▶ Start AI Tracking")
        self.btn_ai.setStyleSheet(self._btn_style("#27ae60", "#1e8449"))
        self.btn_select_calib.setEnabled(not self.no_calib_mode)
        self.chk_filter.setEnabled(not self.no_calib_mode)
        self.chk_no_calib.setEnabled(True)

        # [FIX-4] Only restart preview timer if this page is currently visible
        if self.isVisible():
            self.timer.start(33)

        print("✓ AI tracking stopped")

    # ------------------------------------------------------------------
    # TOGGLE CALLBACKS
    # ------------------------------------------------------------------

    def _on_debug_toggled(self, checked: bool):
        self.debug = checked
        if self.detection_worker:
            self.detection_worker.set_debug(checked)

    def _on_filter_toggled(self, checked: bool):
        self.filter_court = checked
        if self.detection_worker:
            self.detection_worker.set_filter_court(checked)

    def _on_no_calib_toggled(self, checked: bool):
        self.no_calib_mode = checked
        # Grey out the file selector and court filter when bypassing calibration
        self.btn_select_calib.setEnabled(not checked)
        if checked:
            self.chk_filter.setChecked(False)
            self.chk_filter.setEnabled(False)
        else:
            self.chk_filter.setEnabled(True)
        self._update_calib_info()

    # ------------------------------------------------------------------
    # FRAME DISPLAY
    # ------------------------------------------------------------------

    def _timer_update_frame(self):
        """Preview path: read frame directly when AI is not running."""
        frame = self.usb.read()
        if frame is not None:
            self._write_and_display(frame)

    @pyqtSlot(np.ndarray)
    def _on_frame_ready(self, frame: np.ndarray):
        """AI path: frame arrives from DetectionWorker signal."""
        self._write_and_display(frame)

    def _write_and_display(self, frame: np.ndarray):
        """
        [FIX-3] Stamp status overlay, write to disk if recording, display.
        Matches ptz_control.py's status bar drawn before every cv2.imshow().
        """
        status_text = (
            f"Filter: {'ON' if self.filter_court else 'OFF'} | "
            f"Overlay: {'ON' if self.debug else 'OFF'} | "
            f"Rec: {'ON' if self.is_recording else 'OFF'}"
        )
        cv2.putText(frame, status_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if self.is_recording and self.video_writer is not None:
            self.video_writer.write(frame)
            self.frame_count += 1
            self.frame_counter_label.setText(f"Frames: {self.frame_count}")

        self.display_frame(frame)

    def display_frame(self, frame: np.ndarray):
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
        try:
            if not self.is_recording:
                self.start_recording()
            else:
                self.stop_recording()
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Recording Error",
                f"Unexpected error:\n\n{traceback.format_exc()}")

    def start_recording(self):
        frame = self.usb.read()
        if frame is None:
            QMessageBox.warning(self, "Error", "Cannot read from camera!")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename  = f"recording_{timestamp}.mp4"
        self.recording_path = self.recordings_dir / filename

        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            str(self.recording_path), fourcc, 30.0, (width, height)
        )
        if not self.video_writer.isOpened():
            QMessageBox.critical(self, "Error", "Failed to create video writer!")
            self.video_writer = None
            return

        self.is_recording = True
        self.frame_count  = 0
        self.btn_record.setText("⏹ Stop Recording")
        self.btn_record.setStyleSheet(self._btn_style("#95a5a6", "#7f8c8d", min_width=180))
        self.status_label.setText(f"🔴 Recording: {filename}")
        self.status_label.setStyleSheet("""
            background: #e74c3c; color: white; padding: 8px;
            font-size: 14px; font-weight: bold; border-radius: 5px;
        """)

    def stop_recording(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        self.is_recording = False
        self.btn_record.setText("🔴 Start Recording")
        self.btn_record.setStyleSheet(self._btn_style("#e74c3c", "#c0392b", min_width=180))
        self.status_label.setText("⚫ Not Recording")
        self.status_label.setStyleSheet("""
            background: #95a5a6; color: white; padding: 8px;
            font-size: 14px; font-weight: bold; border-radius: 5px;
        """)
        QMessageBox.information(
            self, "Recording Saved",
            f"File: {self.recording_path.name}\n"
            f"Frames: {self.frame_count}\n"
            f"Location: {self.recording_path.parent}"
        )

    def open_recordings_folder(self):
        import subprocess, platform
        folder_path = str(self.recordings_dir.absolute())
        try:
            if platform.system() == "Windows":
                os.startfile(folder_path)
            elif platform.system() == "Darwin":
                subprocess.run(["open", folder_path])
            else:
                subprocess.run(["xdg-open", folder_path])
        except Exception:
            QMessageBox.information(self, "Recordings Folder",
                                    f"Recordings are saved in:\n{folder_path}")

    # ------------------------------------------------------------------
    # NAVIGATION
    # ------------------------------------------------------------------

    def go_back(self):
        if self.is_recording:
            reply = QMessageBox.question(
                self, "Recording in Progress",
                "Recording is in progress. Stop and go back?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_recording()
            else:
                return
        if self.ai_running:
            self._stop_workers()
        if self.go_back_callback:
            self.go_back_callback()

    def closeEvent(self, event):
        self.timer.stop()
        if self.ai_running:
            self._stop_workers()
        if self.is_recording:
            self.stop_recording()
        super().closeEvent(event)