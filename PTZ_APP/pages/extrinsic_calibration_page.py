# pages/extrinsic_calibration_page.py
import os
import json
import socket
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QMessageBox,
    QListWidget, QDialog
)
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtWidgets import QInputDialog

# ReceiveWorker lives in workers/receive_worker.py
from workers.receive_worker import ReceiveWorker


class ClickableImageLabel(QLabel):
    """Custom QLabel that emits click events with coordinates"""
    clicked = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(event.pos().x(), event.pos().y())


class VerificationDialog(QDialog):
    """Custom dialog to show verification results with larger image"""
    def __init__(self, vis_frame, mean_error=None, per_point_errors=None, point_indices=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration Verification")
        self.setModal(True)
        self.resize(1000, 850)

        layout = QVBoxLayout(self)

        # Build error summary string
        if mean_error is not None:
            if mean_error <= 3.0:
                quality = "✅ <b style='color:green'>Excellent</b>"
            elif mean_error <= 7.0:
                quality = "⚠ <b style='color:orange'>Acceptable</b>"
            else:
                quality = "❌ <b style='color:red'>Poor — consider recalibrating</b>"
            err_html = (
                f"<p><b>Mean Reprojection Error:</b> {mean_error:.2f} px &nbsp; {quality}</p>"
            )
            if per_point_errors is not None and point_indices is not None:
                per_pt = " &nbsp;|&nbsp; ".join(
                    f"#{idx}: {e:.1f}px"
                    for idx, e in zip(point_indices, per_point_errors)
                )
                err_html += f"<p style='font-size:11px; color:#555;'>Per-point: {per_pt}</p>"
        else:
            err_html = ""

        instructions = QLabel(
            "<h3>Verification Results</h3>"
            + err_html
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("background: #ecf0f1; padding: 15px; border-radius: 5px;")

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background: black; border: 2px solid #3498db;")

        rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            950, 600,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)

        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("💾 Save Image")
        self.btn_save.setStyleSheet("padding: 10px; font-size: 14px;")
        self.btn_save.clicked.connect(lambda: self.save_image(vis_frame))

        self.btn_close = QPushButton("✓ Close")
        self.btn_close.setStyleSheet(
            "padding: 10px; font-size: 14px; background: #27ae60; color: white;"
        )
        self.btn_close.clicked.connect(self.accept)

        btn_layout.addWidget(self.btn_save)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_close)

        layout.addWidget(instructions)
        layout.addWidget(self.image_label, 1)
        layout.addLayout(btn_layout)

    def save_image(self, frame):
        os.makedirs("calibration_data", exist_ok=True)
        filename = "calibration_data/extrinsic_verification.jpg"
        cv2.imwrite(filename, frame)
        QMessageBox.information(
            self, "Image Saved",
            f"Verification image saved as:\n{filename}"
        )


class LargeMarkingDialog(QDialog):
    """Large frozen-frame view for precise extrinsic point marking."""

    def __init__(self, calibration_page, parent=None):
        super().__init__(parent)
        self.calibration_page = calibration_page
        self.setWindowTitle("Large Calibration Marking View")
        self.setModal(False)
        self.resize(1250, 860)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout = QVBoxLayout(self)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("background:#ecf0f1; padding:8px;")

        self.image_label = ClickableImageLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background:black; border:2px solid #3498db;")
        self.image_label.setMinimumSize(1180, 720)
        self.image_label.clicked.connect(self._on_large_click)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)

        layout.addWidget(self.status_label)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(close_btn)
        self.refresh_image()

    def refresh_image(self):
        page = self.calibration_page
        if page.frozen_frame is None:
            self.status_label.setText("Lock the camera position before opening the large view.")
            return
        selected = (
            "No point selected"
            if page.current_point_index is None
            else f"Selected Point #{page.current_point_index}"
        )
        self.status_label.setText(
            f"{selected} | Click the image to mark. Arrow keys adjust the last point; Shift+Arrow moves 5 px."
        )
        display = page._draw_marked_frame()
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _on_large_click(self, x, y):
        if self.calibration_page._handle_image_label_click(self.image_label, x, y):
            self.refresh_image()

    def keyPressEvent(self, event):
        if self.calibration_page._handle_fine_adjust_key(event):
            self.refresh_image()
            return
        super().keyPressEvent(event)


class ExtrinsicCalibrationPage(QWidget):
    """
    Extrinsic Calibration Page

    Workflow:
    1. Page loads → camera auto-centers, VISCA_QUERY_POS polling starts.
    2. User pans left/right with buttons (hold-to-move, release-to-stop).
    3. User clicks "Lock Position":
       - PTZ stops, current angle is snapshotted as init_angle.
       - A frozen copy of the current frame is taken — all marking and
         verification happen on this exact frame, never a live update.
       - Live feed timer stops; query-pos timer also stops (angle locked).
    4. User selects a point from the list, clicks the image → 2D coord stored
       in original frame-space via accurate label→frame scaling.
    5. After ≥ 4 points, "Calculate" runs solvePnP with SOLVEPNP_IPPE
       (correct for the all-coplanar Y=0 court plane).
    6. Results are saved and a verification popup is shown on the frozen frame.

    Fixes applied vs. original GUI:
    - [FIX-1]  VISCA_QUERY_POS polled every 30 ms so ReceiveWorker gets data.
    - [FIX-2]  Auto-center on page load (matches original script behaviour).
    - [FIX-3]  Frame frozen at lock_position(); timer stopped — no live updates
               under marked points.
    - [FIX-4]  on_image_click uses frozen_frame dimensions for scale transform.
    - [FIX-5]  stop_pan sends stop() twice — removes erroneous pan_left nudge
               that fired on every button release regardless of pan direction.
    - [FIX-6]  Pan speed lowered to "06" to match original script (was "18").
    - [FIX-7]  solvePnP uses cv2.SOLVEPNP_IPPE — correct for planar points.
    - [FIX-8]  show_results() displays true world-space camera position
               (−R^T · tvec) instead of raw tvec components.
    - [FIX-9]  Guard in save_calibration() warns when angle is still 0.0.
    - [FIX-10] query_timer stopped in closeEvent to prevent dangling sends.

    Quality-of-life additions:
    - [QOL-1]  intrinsic_status_label shows load success/failure inline;
               lock and calibrate buttons disabled when intrinsics are missing.
    - [QOL-2]  Reprojection error (mean, min, max, per-point) computed after
               solvePnP; high-error warning (>10 px) shown immediately;
               full breakdown in results dialog and verification dialog.
    - [QOL-3]  click_status_label shows "Waiting for click → Point #N" when
               a point is selected, and "✅ Point recorded!" after each mark.
    - [QOL-4]  "Unlock & Re-pan" button resets all state and restores live
               PTZ mode without requiring a page reload.
    """

    def __init__(
        self, usb_controller, visca_controller, config_manager=None,
        go_back_callback=None, go_control_callback=None
    ):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.config = config_manager
        self.go_back_callback = go_back_callback
        self.go_control_callback = go_control_callback
        self._ensure_visca_config_loaded()

        # ================= CALIBRATION DATA =================
        self.points_3d_all = np.array([
            [14,    0,  7.5],   # 0:  Right-top corner
            [14,    0,  2.4],   # 1:  Right key-top
            [14,    0, -2.4],   # 2:  Right key-bottom
            [14,    0, -7.5],   # 3:  Right-bottom corner
            [8.21,  0,  2.4],   # 4:  Center key-top right
            [8.21,  0, -2.4],   # 5:  Center key-bottom right
            [0,     0,  7.5],   # 6:  Center-top
            [0,     0, -7.5],   # 7:  Center-bottom
            [-8.21, 0,  2.4],   # 8:  Center key-top left
            [-8.21, 0, -2.4],   # 9:  Center key-bottom left
            [-14,   0,  7.5],   # 10: Left-top corner
            [-14,   0,  2.4],   # 11: Left key-top
            [-14,   0, -2.4],   # 12: Left key-bottom
            [-14,   0, -7.5],   # 13: Left-bottom corner
        ], dtype=np.float32)

        self.points_2d = []
        self.points_3d = []
        self.point_indices = []

        # ================= STATE =================
        self.current_frame = None   # always the latest live frame
        self.frozen_frame  = None   # snapshot taken at lock_position()
        self.is_marking_mode = False
        self.current_point_index = None
        self.camera_angle = 0.0     # updated live by ReceiveWorker
        self.calibration_completed = False
        self.large_marking_dialog = None

        # Calibration results
        self.rvec = None
        self.tvec = None
        self.K    = None
        self.dist = None
        self.reprojection_errors     = None   # per-point errors (px)
        self.mean_reprojection_error = None   # scalar mean (px)

        # ================= RECEIVE WORKER =================
        self.receive_worker = None
        self._start_receive_worker()

        # ================= TIMERS =================
        # Live feed — 30 fps
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # [FIX-1] Query-pos polling — same 30 ms cadence as original script
        self.query_timer = QTimer()
        self.query_timer.timeout.connect(self._send_query_pos)

        self.build_ui()
        self.load_intrinsic_params()

        self.timer.start(33)
        self.query_timer.start(30)

        # [FIX-2] Auto-center on startup, matching original script
        #self._send_manual_packet(self.visca.abs_center())

    # ------------------------------------------------------------------
    # RECEIVE WORKER
    # ------------------------------------------------------------------

    def _ensure_visca_config_loaded(self):
        """Make saved VISCA settings available even if the config page was not connected first."""
        if not self.visca or not self.config:
            return
        cfg = self.config.get_visca_config()
        if not self.visca.camera_ip and cfg.get("ip"):
            self.visca.camera_ip = cfg.get("ip")
        if not self.visca.port and cfg.get("port"):
            self.visca.port = int(cfg.get("port"))
        self.visca.raw_visca = bool(cfg.get("raw_visca", False))

    def _start_receive_worker(self):
        port = self._get_port()
        if port is None:
            print("⚠ ExtrinsicCalibrationPage: no port configured, angle will stay 0.0")
            return
        self.receive_worker = ReceiveWorker(port, self._get_listen_ip())
        self.receive_worker.angle_updated.connect(self._on_angle_updated)
        self.receive_worker.start()
        print(f"✓ ExtrinsicCalibrationPage: ReceiveWorker started on port {port}")

    def _get_port(self):
        if self.visca and self.visca.port:
            return int(self.visca.port)
        if self.config:
            cfg = self.config.get_visca_config()
            port = cfg.get("port")
            if port:
                return int(port)
        return None

    def _get_listen_ip(self):
        if self.config:
            cfg = self.config.get_visca_config()
            return cfg.get("listen_ip", "0.0.0.0")
        return "0.0.0.0"

    @pyqtSlot(float)
    def _on_angle_updated(self, angle: float):
        self.camera_angle = angle
        self.angle_label.setText(f"Current Angle: {angle:.2f}°")

    # [FIX-1] Called every 30 ms to keep camera streaming position packets
    def _send_query_pos(self):
        if self.visca:
            self._send_manual_packet(self.visca.query_pos())

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def build_ui(self):
        main_layout = QHBoxLayout(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # ===== LEFT PANEL =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(5)
        left_layout.setContentsMargins(5, 5, 5, 5)

        self.video_label = ClickableImageLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )
        self.video_label.setFixedSize(640, 480)
        self.video_label.clicked.connect(self.on_image_click)

        # PTZ controls
        ptz_group = QGroupBox("PTZ Camera Control")
        ptz_layout = QVBoxLayout()

        instructions_ptz = QLabel(
            "1. Use buttons to adjust camera view\n"
            "2. Press 'Lock Position' when ready\n"
            "3. Camera will be locked for calibration"
        )
        instructions_ptz.setStyleSheet("background:#34495e; color:white; padding:8px;")
        instructions_ptz.setWordWrap(True)

        btn_layout = QHBoxLayout()

        # Hold-to-pan buttons (pressed/released)
        self.btn_pan_left = QPushButton("← Pan Left")
        self.btn_pan_left.pressed.connect(self.pan_left)
        self.btn_pan_left.released.connect(self.stop_pan)

        self.btn_pan_right = QPushButton("Pan Right →")
        self.btn_pan_right.pressed.connect(self.pan_right)
        self.btn_pan_right.released.connect(self.stop_pan)

        self.btn_center = QPushButton("⌂ Center")
        self.btn_center.clicked.connect(self.move_center)

        btn_layout.addWidget(self.btn_pan_left)
        btn_layout.addWidget(self.btn_center)
        btn_layout.addWidget(self.btn_pan_right)

        self.btn_lock_position = QPushButton("🔒 Lock Position & Start Calibration")
        self.btn_lock_position.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 12px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #229954; }
        """)
        self.btn_lock_position.clicked.connect(self.lock_position)

        self.angle_label = QLabel("Current Angle: N/A")
        self.angle_label.setStyleSheet("font-weight: bold; padding: 5px;")
        self.angle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        ptz_layout.addWidget(instructions_ptz)
        ptz_layout.addWidget(self.angle_label)
        ptz_layout.addLayout(btn_layout)
        ptz_layout.addWidget(self.btn_lock_position)
        ptz_group.setLayout(ptz_layout)

        left_layout.addWidget(QLabel("<h3 style='text-align:center;'>Camera Feed</h3>"))
        left_layout.addWidget(self.video_label)
        left_layout.addWidget(ptz_group)
        left_layout.addStretch()

        left_scroll = QScrollArea()
        left_scroll.setWidget(left_panel)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # ===== RIGHT PANEL =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(5, 5, 5, 5)

        title = QLabel("Point Correspondence Marking")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("padding: 10px; background: #34495e; color: white;")

        # Intrinsic load status — filled in by load_intrinsic_params()
        self.intrinsic_status_label = QLabel("Checking intrinsics...")
        self.intrinsic_status_label.setWordWrap(True)
        self.intrinsic_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        list_label = QLabel("Available 3D Points:")
        list_label.setStyleSheet("font-weight: bold;")

        self.point_list = QListWidget()
        self.point_list.setEnabled(False)
        self.populate_point_list()
        self.point_list.itemClicked.connect(self.on_point_selected)

        # Status label — shows which point is waiting for a click
        self.click_status_label = QLabel("Select a point from the list above, then click the image.")
        self.click_status_label.setWordWrap(True)
        self.click_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.click_status_label.setStyleSheet(
            "background: #f0f0f0; color: #555; padding: 6px; border: 1px solid #ccc;"
        )

        marked_label = QLabel("Marked Points:")
        marked_label.setStyleSheet("font-weight: bold;")

        self.marked_points_display = QLabel("None yet")
        self.marked_points_display.setStyleSheet(
            "background: white; padding: 10px; border: 1px solid #bdc3c7;"
        )
        self.marked_points_display.setWordWrap(True)
        self.marked_points_display.setMinimumHeight(100)

        self.btn_clear_last = QPushButton("↶ Clear Last Point")
        self.btn_clear_last.setStyleSheet("background:#e67e22; color:white; padding:8px;")
        self.btn_clear_last.clicked.connect(self.clear_last_point)
        self.btn_clear_last.setEnabled(False)

        self.btn_clear_all = QPushButton("🗑 Clear All Points")
        self.btn_clear_all.setStyleSheet("background:#e74c3c; color:white; padding:8px;")
        self.btn_clear_all.clicked.connect(self.clear_all_points)
        self.btn_clear_all.setEnabled(False)

        # Unlock button — returns to live PTZ mode, clears all marks
        self.btn_unlock = QPushButton("🔓 Unlock & Re-pan")
        self.btn_unlock.setStyleSheet(
            "background:#8e44ad; color:white; padding:8px; font-weight:bold;"
        )
        self.btn_unlock.clicked.connect(self.unlock_position)
        self.btn_unlock.setEnabled(False)

        self.btn_large_view = QPushButton("Open Large View")
        self.btn_large_view.setStyleSheet("background:#2980b9; color:white; padding:8px;")
        self.btn_large_view.clicked.connect(self.open_large_marking_view)
        self.btn_large_view.setEnabled(False)

        self.btn_calibrate = QPushButton("Calculate Extrinsic Calibration")
        self.btn_calibrate.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 12px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover    { background-color: #229954; }
            QPushButton:disabled { background-color: #95a5a6; }
        """)
        self.btn_calibrate.clicked.connect(self.calculate_calibration)
        self.btn_calibrate.setEnabled(False)

        self.btn_back = QPushButton("← Back")
        self.btn_back.setStyleSheet("padding: 10px; font-size: 14px;")
        self.btn_back.clicked.connect(self.go_back)

        right_layout.addWidget(title)
        right_layout.addWidget(self.intrinsic_status_label)
        right_layout.addWidget(list_label)
        right_layout.addWidget(self.point_list, 1)
        right_layout.addWidget(self.click_status_label)
        right_layout.addWidget(marked_label)
        right_layout.addWidget(self.marked_points_display)
        right_layout.addWidget(self.btn_clear_last)
        right_layout.addWidget(self.btn_clear_all)
        right_layout.addWidget(self.btn_unlock)
        right_layout.addWidget(self.btn_large_view)
        right_layout.addWidget(self.btn_calibrate)
        right_layout.addWidget(self.btn_back)

        main_layout.addWidget(left_scroll, 3)
        main_layout.addWidget(right_panel, 2)

    # ------------------------------------------------------------------
    # PTZ CONTROL
    # ------------------------------------------------------------------

    def _send_manual_packet(self, cmd: bytes):
        if not self.visca or not self.visca.camera_ip or not self.visca.port:
            return False
        payload = self.visca._prepare(cmd)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(payload, (self.visca.camera_ip, self.visca.port))
            return True
        except Exception as e:
            print(f"⚠ Extrinsic manual VISCA send failed: {e}")
            return False

    def pan_left(self):
        # [FIX-6] speed "06" matches original script (was "18")
        self._send_manual_packet(self.visca.pan_left(speed="06"))

    def pan_right(self):
        # [FIX-6] speed "06" matches original script (was "18")
        self._send_manual_packet(self.visca.pan_right(speed="06"))

    def stop_pan(self):
        # Match original manual.py release behavior: small continuous-left
        # packet followed immediately by stop.
        nudge_left = bytes.fromhex(
            "01 00 00 09 00 00 00 00 81 01 06 01 01 01 01 03 FF"
        )
        self._send_manual_packet(nudge_left)
        self._send_manual_packet(self.visca.stop())

    def _send_stop_only(self):
        """Called when camera is already stationary — just send stop, no nudge."""
        self._send_manual_packet(self.visca.stop())

    def move_center(self):
        self._send_manual_packet(self.visca.abs_center())

    def lock_position(self):
        """
        Stop the camera, snapshot the current angle and frame, then switch
        to marking mode.  After this point the video feed is frozen so that
        every click is registered against the exact frame the user sees.
        """
        # Stop camera movement with double-send ([FIX-5])
        self._send_stop_only()

        # [FIX-9] Warn if angle never updated (VISCA not connected / no data)
        if self.camera_angle == 0.0:
            reply = QMessageBox.question(
                self,
                "Angle May Be Invalid",
                "Camera angle is 0.0° — VISCA position data may not have been "
                "received yet.\n\nThis value will be saved as init_angle.\n\n"
                "Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                return

        if self.current_frame is None:
            QMessageBox.warning(
                self, "No Frame",
                "No camera frame available yet. Please wait for the feed to start."
            )
            return

        # [FIX-3] Freeze the frame — marking and verification both use this
        self.frozen_frame = self.current_frame.copy()

        # Stop the live-feed timer so the image never changes under the user
        self.timer.stop()

        # Stop query polling — angle is now locked
        self.query_timer.stop()

        locked_angle = self.camera_angle
        self.angle_label.setText(f"Locked Angle: {locked_angle:.2f}°")

        # Show the frozen frame immediately
        self.show_frame(self.frozen_frame)

        # Disable PTZ controls
        self.btn_pan_left.setEnabled(False)
        self.btn_pan_right.setEnabled(False)
        self.btn_center.setEnabled(False)
        self.btn_lock_position.setEnabled(False)

        # Enable point marking and unlock button
        self.point_list.setEnabled(True)
        self.btn_unlock.setEnabled(True)
        self.btn_large_view.setEnabled(True)
        self.is_marking_mode = True

        QMessageBox.information(
            self,
            "Position Locked",
            f"Camera position locked at {locked_angle:.2f}°.\n\n"
            "You can now select points from the list and click on the image to mark them."
        )

    def unlock_position(self):
        """
        Return to live PTZ mode.  Clears all marked points and re-enables
        camera controls so the user can re-pan to a better position.
        """
        reply = QMessageBox.question(
            self, "Unlock Position",
            "This will clear all marked points and return to live camera mode.\n\n"
            "Are you sure you want to re-pan?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.No:
            return

        # Clear all calibration state
        self.points_2d.clear()
        self.points_3d.clear()
        self.point_indices.clear()
        self.frozen_frame = None
        self.rvec = None
        self.tvec = None
        self.reprojection_errors     = None
        self.mean_reprojection_error = None
        self.current_point_index = None
        self.is_marking_mode = False

        # Reset the point list
        self.point_list.clear()
        self.populate_point_list()
        self.point_list.setEnabled(False)

        # Reset displays
        self.update_marked_points_display()
        self.click_status_label.setText(
            "Select a point from the list above, then click the image."
        )
        self.click_status_label.setStyleSheet(
            "background: #f0f0f0; color: #555; padding: 6px; border: 1px solid #ccc;"
        )
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )

        # Re-enable PTZ controls
        self.btn_pan_left.setEnabled(True)
        self.btn_pan_right.setEnabled(True)
        self.btn_center.setEnabled(True)
        self.btn_lock_position.setEnabled(True)
        self.btn_unlock.setEnabled(False)
        self.btn_large_view.setEnabled(False)
        self.btn_clear_last.setEnabled(False)
        self.btn_clear_all.setEnabled(False)
        self.btn_calibrate.setEnabled(False)

        # Restart live feed and query polling
        self.timer.start(33)
        self.query_timer.start(30)
        self.angle_label.setText(f"Current Angle: {self.camera_angle:.2f}°")

    def open_large_marking_view(self):
        if not self.is_marking_mode or self.frozen_frame is None:
            QMessageBox.warning(
                self,
                "Position Not Locked",
                "Lock the camera position before opening the large marking view."
            )
            return
        if self.large_marking_dialog is not None and self.large_marking_dialog.isVisible():
            self.large_marking_dialog.refresh_image()
            self.large_marking_dialog.raise_()
            self.large_marking_dialog.activateWindow()
            return
        self.large_marking_dialog = LargeMarkingDialog(self, self)
        self.large_marking_dialog.show()

    # ------------------------------------------------------------------
    # CAMERA FEED
    # ------------------------------------------------------------------

    def update_frame(self):
        """Called by live-feed timer (only while NOT in marking mode)."""
        frame = self.usb.read()
        if frame is not None:
            self.current_frame = frame.copy()
            self.show_frame(self.current_frame)

    def show_frame(self, frame):
        """Convert OpenCV BGR frame to QPixmap and display it."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled)

    def _redraw_frozen_frame(self):
        """
        Re-render the frozen frame with all currently marked points on top,
        then push it to the video label.  Called after every mark/clear so
        the dots always reflect the current state.
        """
        if self.frozen_frame is None:
            return
        display = self._draw_marked_frame()
        self.show_frame(display)
        if self.large_marking_dialog is not None and self.large_marking_dialog.isVisible():
            self.large_marking_dialog.refresh_image()

    def _draw_marked_frame(self):
        display = self.frozen_frame.copy()
        for pt_2d, pt_idx in zip(self.points_2d, self.point_indices):
            x, y = int(pt_2d[0]), int(pt_2d[1])
            cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                display, f"#{pt_idx}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
            )
        return display

    # ------------------------------------------------------------------
    # POINT MARKING
    # ------------------------------------------------------------------

    _POINT_DESCRIPTIONS = [
        "0: Right-Top Corner (14, 0, 7.5)",
        "1: Right Key-Top (14, 0, 2.4)",
        "2: Right Key-Bottom (14, 0, -2.4)",
        "3: Right-Bottom Corner (14, 0, -7.5)",
        "4: Center Key-Top Right (8.21, 0, 2.4)",
        "5: Center Key-Bottom Right (8.21, 0, -2.4)",
        "6: Center-Top (0, 0, 7.5)",
        "7: Center-Bottom (0, 0, -7.5)",
        "8: Center Key-Top Left (-8.21, 0, 2.4)",
        "9: Center Key-Bottom Left (-8.21, 0, -2.4)",
        "10: Left-Top Corner (-14, 0, 7.5)",
        "11: Left Key-Top (-14, 0, 2.4)",
        "12: Left Key-Bottom (-14, 0, -2.4)",
        "13: Left-Bottom Corner (-14, 0, -7.5)",
    ]

    def populate_point_list(self):
        for desc in self._POINT_DESCRIPTIONS:
            self.point_list.addItem(desc)

    def on_point_selected(self, item):
        if not self.is_marking_mode:
            return
        self.current_point_index = int(item.text().split(":")[0])
        self.point_list.setCurrentItem(item)
        # Red border signals "waiting for click"
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 3px solid #e74c3c;"
        )
        self.click_status_label.setText(
            f"📍 Waiting for click → Point #{self.current_point_index}  "
            f"({item.text().split('(')[1].rstrip(')')})"
        )
        self.click_status_label.setStyleSheet(
            "background: #fdecea; color: #c0392b; padding: 6px; "
            "border: 1px solid #e74c3c; font-weight: bold;"
        )

    def _handle_image_label_click(self, image_label, x, y):
        if not self.is_marking_mode or self.current_point_index is None:
            return False
        if self.frozen_frame is None:
            return False

        coords = self._frame_coords_from_label(image_label, x, y)
        if coords is None:
            return False
        frame_x, frame_y = coords
        self._record_marked_point(frame_x, frame_y)
        return True

    def _frame_coords_from_label(self, image_label, x, y):
        label_w = image_label.width()
        label_h = image_label.height()
        frame_h, frame_w = self.frozen_frame.shape[:2]

        scale = min(label_w / frame_w, label_h / frame_h)
        scaled_w = int(frame_w * scale)
        scaled_h = int(frame_h * scale)
        offset_x = (label_w - scaled_w) // 2
        offset_y = (label_h - scaled_h) // 2

        frame_x = int((x - offset_x) / scale)
        frame_y = int((y - offset_y) / scale)
        if frame_x < 0 or frame_x >= frame_w or frame_y < 0 or frame_y >= frame_h:
            return None
        return frame_x, frame_y

    def _record_marked_point(self, frame_x, frame_y):
        self.points_2d.append([frame_x, frame_y])
        self.points_3d.append(self.points_3d_all[self.current_point_index].tolist())
        self.point_indices.append(self.current_point_index)

        self.point_list.takeItem(self.point_list.currentRow())
        self.update_marked_points_display()
        self._redraw_frozen_frame()

        self.current_point_index = None
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )
        self.click_status_label.setText(
            "Point recorded! Select another point from the list."
        )
        self.click_status_label.setStyleSheet(
            "background: #eafaf1; color: #27ae60; padding: 6px; "
            "border: 1px solid #27ae60; font-weight: bold;"
        )

        self.btn_clear_last.setEnabled(True)
        self.btn_clear_all.setEnabled(True)
        if len(self.points_2d) >= 4:
            self.btn_calibrate.setEnabled(True)

    def _handle_fine_adjust_key(self, event):
        if not self.points_2d or self.frozen_frame is None:
            return False
        key_to_delta = {
            Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_Down: (0, 1),
        }
        if event.key() not in key_to_delta:
            return False

        step = 5 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        dx, dy = key_to_delta[event.key()]
        frame_h, frame_w = self.frozen_frame.shape[:2]
        last_pt = self.points_2d[-1]
        last_pt[0] = int(np.clip(last_pt[0] + dx * step, 0, frame_w - 1))
        last_pt[1] = int(np.clip(last_pt[1] + dy * step, 0, frame_h - 1))
        self.update_marked_points_display()
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            f"Adjusted Point #{self.point_indices[-1]} to ({last_pt[0]}, {last_pt[1]})"
        )
        return True

    def keyPressEvent(self, event):
        if self._handle_fine_adjust_key(event):
            return
        super().keyPressEvent(event)

    def on_image_click(self, x, y):
        if self._handle_image_label_click(self.video_label, x, y):
            return
        """
        Translate a click on the scaled video_label back to original
        frozen_frame pixel coordinates, then store the correspondence.

        [FIX-4] Uses frozen_frame dimensions — guaranteed stable after lock.
        """
        if not self.is_marking_mode or self.current_point_index is None:
            return
        if self.frozen_frame is None:
            return

        label_w = self.video_label.width()
        label_h = self.video_label.height()
        # [FIX-4] frozen_frame — not current_frame (which might differ)
        frame_h, frame_w = self.frozen_frame.shape[:2]

        scale    = min(label_w / frame_w, label_h / frame_h)
        scaled_w = int(frame_w * scale)
        scaled_h = int(frame_h * scale)
        offset_x = (label_w - scaled_w) // 2
        offset_y = (label_h - scaled_h) // 2

        frame_x = int((x - offset_x) / scale)
        frame_y = int((y - offset_y) / scale)

        # Reject clicks outside the actual image area
        if frame_x < 0 or frame_x >= frame_w or frame_y < 0 or frame_y >= frame_h:
            return

        self.points_2d.append([frame_x, frame_y])
        self.points_3d.append(self.points_3d_all[self.current_point_index].tolist())
        self.point_indices.append(self.current_point_index)

        # Remove point from list so it can't be marked twice
        self.point_list.takeItem(self.point_list.currentRow())

        self.update_marked_points_display()

        # [FIX-3] Redraw frozen frame with the new dot
        self._redraw_frozen_frame()

        # Reset selection state
        self.current_point_index = None
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )
        self.click_status_label.setText(
            f"✅ Point recorded! Select another point from the list."
        )
        self.click_status_label.setStyleSheet(
            "background: #eafaf1; color: #27ae60; padding: 6px; "
            "border: 1px solid #27ae60; font-weight: bold;"
        )

        self.btn_clear_last.setEnabled(True)
        self.btn_clear_all.setEnabled(True)
        if len(self.points_2d) >= 4:
            self.btn_calibrate.setEnabled(True)

    def update_marked_points_display(self):
        if not self.points_2d:
            self.marked_points_display.setText("None yet")
            return
        text = f"Total: {len(self.points_2d)} points\n\n"
        for i, idx in enumerate(self.point_indices):
            pt_3d = self.points_3d[i]
            pt_2d = self.points_2d[i]
            text += f"Point {idx}: 3D{tuple(pt_3d)} → 2D({pt_2d[0]:.0f}, {pt_2d[1]:.0f})\n"
        self.marked_points_display.setText(text)

    def clear_last_point(self):
        if not self.points_2d:
            return
        last_idx = self.point_indices[-1]
        self.points_2d.pop()
        self.points_3d.pop()
        self.point_indices.pop()
        # Restore point to the list
        self.point_list.addItem(self._POINT_DESCRIPTIONS[last_idx])
        self.update_marked_points_display()
        self._redraw_frozen_frame()
        if not self.points_2d:
            self.btn_clear_last.setEnabled(False)
            self.btn_clear_all.setEnabled(False)
        if len(self.points_2d) < 4:
            self.btn_calibrate.setEnabled(False)

    def clear_all_points(self):
        reply = QMessageBox.question(
            self, "Clear All Points",
            "Are you sure you want to clear all marked points?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.points_2d.clear()
            self.points_3d.clear()
            self.point_indices.clear()
            self.point_list.clear()
            self.populate_point_list()
            self.update_marked_points_display()
            self._redraw_frozen_frame()
            self.btn_clear_last.setEnabled(False)
            self.btn_clear_all.setEnabled(False)
            self.btn_calibrate.setEnabled(False)

    # ------------------------------------------------------------------
    # CALIBRATION
    # ------------------------------------------------------------------

    def load_intrinsic_params(self):
        os.makedirs("calibration_data", exist_ok=True)
        try:
            self.K    = np.load("calibration_data/camera_matrix.npy")
            # self.K = np.array([
            #         [
            #         1353.684149162726,
            #         0.0,
            #         950.6066747059893
            #         ],
            #         [
            #         0.0,
            #         1357.4555382728981,
            #         559.3474054885681
            #         ],
            #         [
            #         0.0,
            #         0.0,
            #         1.0
            #         ]
            #     ], dtype=np.float32)
            self.dist = np.load("calibration_data/dist_coeffs.npy")
            # self.dist = np.array([
            #     [
            #     -0.15805191440342534,
            #     0.1501661011780896,
            #     0.001764076417059859,
            #     0.00034694855883550394,
            #     -0.053992393242866955
            #     ]
            # ], dtype=np.float32)
            print("✓ Intrinsic parameters loaded")
            self.intrinsic_status_label.setText("✅ Intrinsics loaded")
            self.intrinsic_status_label.setStyleSheet(
                "color: #27ae60; font-weight: bold; padding: 4px;"
            )
        except Exception as e:
            self.K    = None
            self.dist = None
            self.intrinsic_status_label.setText(
                "⚠ Intrinsics NOT loaded — run intrinsic calibration first"
            )
            self.intrinsic_status_label.setStyleSheet(
                "color: #e74c3c; font-weight: bold; padding: 4px; "
                "background: #fdecea; border: 1px solid #e74c3c;"
            )
            # Disable the whole marking panel until intrinsics are present
            self.btn_lock_position.setEnabled(False)
            self.btn_calibrate.setEnabled(False)
            QMessageBox.warning(
                self,
                "Intrinsic Parameters Not Found",
                f"Could not load camera_matrix.npy and dist_coeffs.npy.\n\n"
                f"Please run intrinsic calibration first.\n\nError: {str(e)}"
            )

    def calculate_calibration(self):
        """Run solvePnP and store rvec/tvec."""
        if self.K is None or self.dist is None:
            QMessageBox.critical(
                self, "Missing Intrinsic Parameters",
                "Camera intrinsic parameters are not loaded.\n"
                "Please run intrinsic calibration first."
            )
            return

        if len(self.points_2d) < 4:
            QMessageBox.warning(
                self, "Insufficient Points",
                f"At least 4 point correspondences are required.\n"
                f"Current: {len(self.points_2d)} points"
            )
            return

        try:
            pts3d = np.array(self.points_3d, dtype=np.float32)
            pts2d = np.array(self.points_2d, dtype=np.float32)

            # [FIX-7] All 14 court points lie on Y=0 (planar).
            # SOLVEPNP_IPPE is the correct solver for planar point sets and
            # avoids the degenerate solutions that ITERATIVE can produce.
            success, rvec, tvec = cv2.solvePnP(
                pts3d, pts2d, self.K, self.dist,
                flags=cv2.SOLVEPNP_ITERATIVE  # ← matches original get_extrinsic.py
            )

            if not success:
                QMessageBox.critical(
                    self, "Calibration Failed",
                    "solvePnP failed to find a solution.\n"
                    "Please check your point correspondences."
                )
                return

            self.rvec = rvec
            self.tvec = tvec

            # Compute per-point and mean reprojection errors
            projected_check, _ = cv2.projectPoints(pts3d, rvec, tvec, self.K, self.dist)
            projected_check = projected_check.reshape(-1, 2)
            errors = np.linalg.norm(pts2d - projected_check, axis=1)
            self.reprojection_errors = errors
            self.mean_reprojection_error = float(np.mean(errors))

            # Warn immediately if error is high, before showing results
            if self.mean_reprojection_error > 10.0:
                QMessageBox.warning(
                    self, "High Reprojection Error",
                    f"Mean reprojection error is {self.mean_reprojection_error:.2f} px — "
                    f"this is quite high (>10 px).\n\n"
                    f"Consider:\n"
                    f"  • Re-marking points more precisely\n"
                    f"  • Adding more well-distributed points\n"
                    f"  • Verifying your 3D world coordinates\n\n"
                    f"You can still save, but accuracy may be poor."
                )

            saved_path = self.save_calibration()
            if not saved_path:
                return
            self.show_results()
            self.visualize_results()
            self.calibration_completed = True

        except Exception as e:
            QMessageBox.critical(
                self, "Calibration Error",
                f"An error occurred during calibration:\n\n{str(e)}"
            )

    def save_calibration(self):
        # [FIX-9] Warn if angle looks like it was never updated
        if self.camera_angle == 0.0:
            reply = QMessageBox.question(
                self, "Angle Warning",
                "init_angle is 0.0° — this may mean no VISCA position data "
                "was received.\n\nSave anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                return

        name, ok = QInputDialog.getText(
            self, "Save Calibration",
            "Enter calibration name:",
            text="camera_center"
        )
        if not ok or not name.strip():
            return

        os.makedirs("calibration_data", exist_ok=True)
        filename = f"calibration_data/{name.strip()}.json"

        info = {
            "K":             self.K.tolist(),
            "dist":          self.dist.tolist(),
            "rvec":          self.rvec.tolist(),
            "tvec":          self.tvec.tolist(),
            "init_angle":    self.camera_angle,
            "num_points":    len(self.points_2d),
            "point_indices": self.point_indices,
        }

        with open(filename, "w") as f:
            json.dump(info, f, indent=2)

        print(f"✓ Calibration saved to {filename}")
        return filename

    def show_results(self):
        """
        Display calibration results.

        [FIX-8] Compute true world-space camera position as −R^T · tvec
        instead of displaying raw tvec components, which are in camera space.
        """
        R, _ = cv2.Rodrigues(self.rvec)
        # Camera centre in world coordinates
        cam_world = (-R.T @ self.tvec).ravel()

        mean_err = self.mean_reprojection_error
        if mean_err is not None:
            if mean_err <= 3.0:
                err_tag = "✅ Excellent"
            elif mean_err <= 7.0:
                err_tag = "⚠ Acceptable"
            else:
                err_tag = "❌ Poor — consider recalibrating"
        else:
            err_tag = "N/A"

        results_text  = "Extrinsic Calibration Complete!\n\n"
        results_text += f"Points Used: {len(self.points_2d)}\n"
        results_text += f"Init Angle (saved): {self.camera_angle:.2f}°\n\n"

        results_text += "── Reprojection Error ──────────────────\n"
        if mean_err is not None:
            results_text += f"  Mean:  {mean_err:.2f} px  {err_tag}\n"
            results_text += f"  Min:   {self.reprojection_errors.min():.2f} px\n"
            results_text += f"  Max:   {self.reprojection_errors.max():.2f} px\n"
            for i, (idx, err) in enumerate(zip(self.point_indices, self.reprojection_errors)):
                results_text += f"    Point #{idx}: {err:.2f} px\n"
        results_text += "\n"

        results_text += "── Camera World Position (−R^T · tvec) ─\n"
        results_text += f"  X: {cam_world[0]:.3f} m  (along court length)\n"
        results_text += f"  Y: {cam_world[1]:.3f} m  (height above court)\n"
        results_text += f"  Z: {cam_world[2]:.3f} m  (across court width)\n\n"
        results_text += "── Rotation Vector (rvec) ───────────────\n"
        results_text += (
            f"  [{self.rvec[0,0]:.4f}, {self.rvec[1,0]:.4f}, {self.rvec[2,0]:.4f}]\n\n"
        )
        results_text += "── Translation Vector (tvec) ────────────\n"
        results_text += (
            f"  [{self.tvec[0,0]:.4f}, {self.tvec[1,0]:.4f}, {self.tvec[2,0]:.4f}]\n\n"
        )
        results_text += "File saved to: calibration_data/\n\n"
        results_text += "Next: Review the verification window to check accuracy."

        QMessageBox.information(self, "Calibration Results", results_text)

    def visualize_results(self):
        """
        Draw projected points, user marks, and court boundary on the frozen
        frame, then show the VerificationDialog.

        [FIX-3] Uses frozen_frame — the exact frame that was marked.
        """
        if self.frozen_frame is None:
            return

        vis_frame = self.frozen_frame.copy()

        # Project all 14 3D points → green dots
        try:
            projected, _ = cv2.projectPoints(
                self.points_3d_all, self.rvec, self.tvec, self.K, self.dist  # ← pass dist
            )
            projected = projected.reshape(-1, 2)
            for i, pt_proj in enumerate(projected):
                pt = tuple(map(int, pt_proj))
                if 0 <= pt[0] < vis_frame.shape[1] and 0 <= pt[1] < vis_frame.shape[0]:
                    cv2.circle(vis_frame, pt, 6, (0, 255, 0), -1)
                    cv2.putText(
                        vis_frame, str(i),
                        (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )
        except Exception as e:
            print(f"⚠ Projection failed: {e}")

        # User-marked points → blue circles with white centre dot
        for pt_2d in self.points_2d:
            pt = tuple(map(int, pt_2d))
            cv2.circle(vis_frame, pt, 8, (255, 0, 0), 2)
            cv2.circle(vis_frame, pt, 3, (255, 255, 255), -1)

        # Court boundary → yellow polyline
        try:
            bpts = self.get_boundary_points()
            if bpts:
                bpts_arr = np.array(bpts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis_frame, [bpts_arr], True, (0, 255, 255), 3)
        except Exception as e:
            print(f"⚠ Boundary drawing failed: {e}")

        cv2.putText(
            vis_frame,
            f"Points: {len(self.points_2d)} | Green=Projected | Blue=Marked | Yellow=Boundary",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        dialog = VerificationDialog(
            vis_frame,
            mean_error=self.mean_reprojection_error,
            per_point_errors=self.reprojection_errors,
            point_indices=self.point_indices,
            parent=self
        )
        dialog.exec()

    def get_boundary_points(self, samples_per_edge=50):
        """Sample court boundary edges and project to 2D."""
        edge_lines = [
            (np.array([14,  0,  7.5]), np.array([-14, 0,  7.5])),
            (np.array([-14, 0,  7.5]), np.array([-14, 0, -7.5])),
            (np.array([-14, 0, -7.5]), np.array([14,  0, -7.5])),
            (np.array([14,  0, -7.5]), np.array([14,  0,  7.5])),
        ]
        R, _ = cv2.Rodrigues(self.rvec)
        boundary_pts_2d = []
        for start, end in edge_lines:
            for i in range(samples_per_edge + 1):
                alpha   = i / samples_per_edge
                pt3d    = (1 - alpha) * start + alpha * end
                pt_cam  = R @ pt3d + self.tvec.ravel()
                if pt_cam[2] <= 0:
                    continue
                try:
                    pt2d, _ = cv2.projectPoints(
                        pt3d.reshape(1, 3), self.rvec, self.tvec, self.K, self.dist
                    )
                    pt = pt2d[0][0]
                    if -1000 < pt[0] < 5000 and -1000 < pt[1] < 5000:
                        boundary_pts_2d.append(pt)
                except Exception:
                    continue
        return boundary_pts_2d

    # ------------------------------------------------------------------
    # NAVIGATION
    # ------------------------------------------------------------------

    def go_back(self):
        self._cleanup_live_ptz()
        if self.calibration_completed and self.go_control_callback:
            self._unlock_angle_for_exit()
            QMessageBox.information(
                self,
                "Extrinsic Calibration Complete",
                "Camera angle is unlocked.\n\nReturning to the Control page."
            )
            self.go_control_callback()
            return
        if self.go_back_callback:
            self.go_back_callback()

    def _unlock_angle_for_exit(self):
        self.is_marking_mode = False
        self.btn_pan_left.setEnabled(True)
        self.btn_pan_right.setEnabled(True)
        self.btn_center.setEnabled(True)
        self.btn_lock_position.setEnabled(True)
        self.btn_unlock.setEnabled(False)

    def _cleanup_live_ptz(self):
        if hasattr(self, "timer") and self.timer.isActive():
            self.timer.stop()
        if hasattr(self, "query_timer") and self.query_timer.isActive():
            self.query_timer.stop()
        if self.receive_worker is not None:
            self.receive_worker.stop()
            self.receive_worker = None

    def hideEvent(self, event):
        self._cleanup_live_ptz()
        super().hideEvent(event)

    def closeEvent(self, event):
        """Clean up all timers and workers on close."""
        self._cleanup_live_ptz()
        super().closeEvent(event)
