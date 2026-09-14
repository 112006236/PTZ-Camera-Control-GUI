# pages/extrinsic_calibration_page.py
import os
import json
import re
import socket
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QMessageBox, QFrame,
    QButtonGroup, QDialog, QFileDialog, QSizePolicy, QStackedWidget
)
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap,
    QShortcut
)
from PyQt6.QtWidgets import QInputDialog

# ReceiveWorker lives in workers/receive_worker.py
from workers.receive_worker import ReceiveWorker
from workers.court_detection_worker import CourtDetectionWorker
from dinocalib_overlay import (
    draw_extrinsic_court,
    draw_full_court as draw_saved_court,
)
from utils import pan as calculate_panned_extrinsics
from ui_theme import apply_button_role


class ClickableImageLabel(QLabel):
    """Custom QLabel that emits click events with coordinates"""
    clicked = pyqtSignal(int, int)
    pointer_pressed = pyqtSignal(int, int)
    pointer_moved = pyqtSignal(int, int)
    pointer_released = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self._letterbox_source = None

    def set_letterboxed_pixmap(self, pixmap):
        """Display the complete image and leave unused label space black."""
        self._letterbox_source = pixmap
        self._refresh_letterboxed_pixmap()

    def _refresh_letterboxed_pixmap(self):
        if self._letterbox_source is None or self._letterbox_source.isNull():
            return
        target = self.contentsRect().size()
        if target.width() <= 0 or target.height() <= 0:
            return
        QLabel.setPixmap(
            self,
            self._letterbox_source.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_letterboxed_pixmap()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pointer_pressed.emit(event.pos().x(), event.pos().y())
            self.clicked.emit(event.pos().x(), event.pos().y())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.pointer_moved.emit(event.pos().x(), event.pos().y())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pointer_released.emit(event.pos().x(), event.pos().y())


class CourtPointDiagram(QWidget):
    """Top-down basketball court used to select calibration landmarks."""

    point_selected = pyqtSignal(int)

    def __init__(self, court_points, descriptions, parent=None):
        super().__init__(parent)
        self.court_points = np.asarray(court_points, dtype=np.float32)
        self.descriptions = list(descriptions)
        self.available_indices = set(range(len(self.court_points)))
        self.marked_indices = set()
        self.selected_index = None
        self._screen_points = {}
        self.setFixedHeight(270)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def reset_points(self):
        self.available_indices = set(range(len(self.court_points)))
        self.marked_indices.clear()
        self.selected_index = None
        self.update()

    def select_point(self, index):
        if index not in self.available_indices:
            return
        self.selected_index = int(index)
        self.update()

    def mark_point(self, index):
        self.available_indices.discard(index)
        self.marked_indices.add(index)
        if self.selected_index == index:
            self.selected_index = None
        self.update()

    def restore_point(self, index):
        self.marked_indices.discard(index)
        self.available_indices.add(index)
        self.update()

    def _court_rect(self):
        margin = 24.0
        available_w = max(1.0, self.width() - margin * 2)
        available_h = max(1.0, self.height() - margin * 2)
        court_ratio = 28.0 / 15.0
        if available_w / available_h > court_ratio:
            court_h = available_h
            court_w = court_h * court_ratio
        else:
            court_w = available_w
            court_h = court_w / court_ratio
        left = (self.width() - court_w) / 2.0
        top = (self.height() - court_h) / 2.0
        return left, top, court_w, court_h

    @staticmethod
    def _map_court_point(x, z, rect):
        left, top, width, height = rect
        px = left + ((float(x) + 14.0) / 28.0) * width
        py = top + ((7.5 - float(z)) / 15.0) * height
        return px, py

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._court_rect()
        left, top, width, height = rect

        painter.fillRect(self.rect(), QColor("#17212b"))
        painter.setPen(QPen(QColor("#f4f6f7"), 2))
        painter.setBrush(QBrush(QColor("#b87333")))
        painter.drawRect(int(left), int(top), int(width), int(height))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        center_x, _ = self._map_court_point(0, 0, rect)
        painter.drawLine(int(center_x), int(top), int(center_x), int(top + height))

        scale_x = width / 28.0
        scale_z = height / 15.0
        circle_r = 1.8
        painter.drawEllipse(
            int(center_x - circle_r * scale_x),
            int(top + height / 2 - circle_r * scale_z),
            int(circle_r * 2 * scale_x),
            int(circle_r * 2 * scale_z),
        )

        right_key_x, right_key_top = self._map_court_point(8.21, 2.4, rect)
        right_edge_x, right_key_bottom = self._map_court_point(14, -2.4, rect)
        painter.drawRect(
            int(right_key_x), int(right_key_top),
            int(right_edge_x - right_key_x), int(right_key_bottom - right_key_top),
        )
        left_edge_x, left_key_top = self._map_court_point(-14, 2.4, rect)
        left_key_x, left_key_bottom = self._map_court_point(-8.21, -2.4, rect)
        painter.drawRect(
            int(left_edge_x), int(left_key_top),
            int(left_key_x - left_edge_x), int(left_key_bottom - left_key_top),
        )

        self._screen_points.clear()
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        for index, point in enumerate(self.court_points):
            px, py = self._map_court_point(point[0], point[2], rect)
            self._screen_points[index] = (px, py)
            if index in self.marked_indices:
                color = QColor("#27ae60")
            elif index == self.selected_index:
                color = QColor("#e67e22")
            elif self.isEnabled():
                color = QColor("#3498db")
            else:
                color = QColor("#7f8c8d")
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(QBrush(color))
            painter.drawEllipse(int(px - 11), int(py - 11), 22, 22)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(
                int(px - 11), int(py - 11), 22, 22,
                Qt.AlignmentFlag.AlignCenter, str(index),
            )

    def _point_at(self, x, y):
        nearest = None
        nearest_distance = 18.0
        for index, (px, py) in self._screen_points.items():
            if index not in self.available_indices:
                continue
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if distance <= nearest_distance:
                nearest = index
                nearest_distance = distance
        return nearest

    def mousePressEvent(self, event):
        if not self.isEnabled() or event.button() != Qt.MouseButton.LeftButton:
            return
        index = self._point_at(event.position().x(), event.position().y())
        if index is not None:
            self.select_point(index)
            self.point_selected.emit(index)

    def mouseMoveEvent(self, event):
        index = self._point_at(event.position().x(), event.position().y())
        self.setToolTip(self.descriptions[index] if index is not None else "")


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
        self.image_label.pointer_pressed.connect(
            lambda x, y: self.calibration_page._start_point_drag(self.image_label, x, y)
        )
        self.image_label.pointer_moved.connect(
            lambda x, y: self._move_dragged_point(x, y)
        )
        self.image_label.pointer_released.connect(
            lambda x, y: self.calibration_page._finish_point_drag()
        )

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

    def _move_dragged_point(self, x, y):
        if self.calibration_page._drag_marked_point(self.image_label, x, y):
            self.refresh_image()

    def keyPressEvent(self, event):
        if self.calibration_page._handle_undo_shortcut(event):
            self.refresh_image()
            return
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
    4. User selects a landmark from the court diagram and clicks the image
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

    OUTLIER_ERROR_THRESHOLD_PX = 10.0

    def __init__(
        self, usb_controller, visca_controller, config_manager=None,
        go_back_callback=None, go_control_callback=None,
        go_saved_test_callback=None,
    ):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.config = config_manager
        self.go_back_callback = go_back_callback
        self.go_control_callback = go_control_callback
        self.go_saved_test_callback = go_saved_test_callback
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
        self.point_sources = []

        # ================= STATE =================
        self.current_frame = None   # always the latest live frame
        self.frozen_frame  = None   # snapshot taken at lock_position()
        self.is_marking_mode = False
        self.current_point_index = None
        self.camera_angle = 0.0     # updated live by ReceiveWorker
        self.calibration_completed = False
        self.keyboard_pan_active = False
        self.detection_mode = "automatic"
        self.large_marking_dialog = None
        self.test_image_path = None
        self.court_detection_worker = None
        self.auto_detection_overlay = None
        self.auto_detection_result = None
        self.loaded_detection_homography = None
        self.adjusted_detection_homography = None
        self.dragged_point_position = None
        self.active_adjustment_position = None
        self.drag_start_point = None
        self.position_undo_stack = []
        self.projection_calibration = None
        self.projection_calibration_path = None
        self.calibration_test_frame = None
        self.readjusted_from_path = None

        # Calibration results
        self.rvec = None
        self.tvec = None
        self.K    = None
        self.dist = None
        self.intrinsic_image_size = None
        self.intrinsic_source = None
        self.intrinsic_profile_name = None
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
        self._ensure_camera_connection()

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
        self.visca.raw_visca = False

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
        if hasattr(self, "test_angle_label"):
            self.test_angle_label.setText(f"Current Angle: {angle:.2f}°")
        self._update_projection_status()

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
        self.video_label.setMinimumSize(480, 270)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.video_label.clicked.connect(self.on_image_click)
        self.video_label.pointer_pressed.connect(
            lambda x, y: self._start_point_drag(self.video_label, x, y)
        )
        self.video_label.pointer_moved.connect(
            lambda x, y: self._drag_marked_point(self.video_label, x, y)
        )
        self.video_label.pointer_released.connect(
            lambda x, y: self._finish_point_drag()
        )

        self.camera_source_label = QLabel("Camera: not connected")
        self.camera_source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_source_label.setStyleSheet(
            "background:#17212b; color:white; padding:5px; font-weight:bold;"
        )

        # PTZ controls
        ptz_group = QGroupBox("PTZ Camera Control")
        ptz_layout = QVBoxLayout()

        btn_layout = QHBoxLayout()

        # Hold-to-pan buttons (pressed/released)
        self.btn_pan_left = QPushButton("← Pan Left")
        self.btn_pan_left.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_pan_left.pressed.connect(self.pan_left)
        self.btn_pan_left.released.connect(self.stop_pan)

        self.btn_pan_right = QPushButton("Pan Right →")
        self.btn_pan_right.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_pan_right.pressed.connect(self.pan_right)
        self.btn_pan_right.released.connect(self.stop_pan)

        self.btn_center = QPushButton("⌂ Center")
        self.btn_center.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_center.clicked.connect(self.move_center)

        btn_layout.addWidget(self.btn_pan_left)
        btn_layout.addWidget(self.btn_center)
        btn_layout.addWidget(self.btn_pan_right)

        side_view_layout = QHBoxLayout()
        self.btn_fast_left_view = QPushButton("Fast to Left Court Side")
        self.btn_fast_left_view.setToolTip(
            "Move directly toward the full left-side court view"
        )
        self.btn_fast_left_view.clicked.connect(self.move_fast_left_view)
        self.btn_fast_right_view = QPushButton("Fast to Right Court Side")
        self.btn_fast_right_view.setToolTip(
            "Move directly toward the full right-side court view"
        )
        self.btn_fast_right_view.clicked.connect(self.move_fast_right_view)
        side_view_layout.addWidget(self.btn_fast_left_view)
        side_view_layout.addWidget(self.btn_fast_right_view)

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
        self.btn_lock_position.clicked.connect(self.toggle_position_lock)

        self.angle_label = QLabel("Current Angle: N/A")
        self.angle_label.setStyleSheet("font-weight: bold; padding: 5px;")
        self.angle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        ptz_layout.addWidget(self.angle_label)
        ptz_layout.addLayout(btn_layout)
        ptz_layout.addLayout(side_view_layout)
        ptz_layout.addWidget(self.btn_lock_position)
        ptz_group.setLayout(ptz_layout)
        self.ptz_group = ptz_group

        projection_group = QGroupBox("Saved Calibration Projection Test")
        projection_layout = QVBoxLayout(projection_group)
        self.projection_status_label = QLabel(
            "Load an extrinsic calibration, then pan left, center, or right "
            "to preview the automatic-tracking court projection."
        )
        self.projection_status_label.setWordWrap(True)
        self.projection_status_label.setStyleSheet(
            "background:#17212b; color:#bdc3c7; padding:7px;"
        )
        projection_buttons = QHBoxLayout()
        self.btn_load_projection = QPushButton("Load Extrinsic Calibration")
        self.btn_load_projection.clicked.connect(
            self.load_extrinsic_projection_test
        )
        self.btn_stop_projection = QPushButton("Stop Projection")
        self.btn_stop_projection.clicked.connect(
            self.stop_extrinsic_projection_test
        )
        self.btn_stop_projection.setEnabled(False)
        projection_buttons.addWidget(self.btn_load_projection)
        projection_buttons.addWidget(self.btn_stop_projection)
        projection_layout.addWidget(self.projection_status_label)
        projection_layout.addLayout(projection_buttons)

        left_layout.addWidget(QLabel("<h3 style='text-align:center;'>Camera Feed</h3>"))
        left_layout.addWidget(self.camera_source_label)
        left_layout.addWidget(self.video_label)
        left_layout.addWidget(ptz_group)
        left_layout.addWidget(projection_group)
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

        diagram_label = QLabel("Select a Court Landmark:")
        diagram_label.setStyleSheet("font-weight: bold;")

        self.court_diagram = CourtPointDiagram(
            self.points_3d_all, self._POINT_DESCRIPTIONS
        )
        self.court_diagram.setEnabled(False)
        self.court_diagram.point_selected.connect(self.on_point_selected)

        # Status label — shows which point is waiting for a click
        self.click_status_label = QLabel(
            "Select a numbered landmark on the court, then click the matching point in the image."
        )
        self.click_status_label.setWordWrap(True)
        self.click_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.click_status_label.setStyleSheet(
            "background: #f0f0f0; color: #555; padding: 6px; border: 1px solid #ccc;"
        )

        marked_label = QLabel("Marked Points:")
        marked_label.setStyleSheet("font-weight: bold;")

        self.marked_points_display = QLabel("0 / 14 points marked")
        self.marked_points_display.setStyleSheet(
            "background: white; color: #1f2933; padding: 10px; "
            "border: 1px solid #bdc3c7;"
        )
        self.marked_points_display.setWordWrap(True)
        self.marked_points_display.setMinimumHeight(100)
        self.marked_points_display.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.marked_points_display.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.btn_clear_last = QPushButton("Undo Position Change")
        self.btn_clear_last.setToolTip("Undo the last drag or arrow-key adjustment (Ctrl+Z)")
        self.btn_clear_last.setStyleSheet("background:#e67e22; color:white; padding:8px;")
        self.btn_clear_last.clicked.connect(self.undo_position_change)
        self.btn_clear_last.setEnabled(False)
        self.undo_position_shortcut = QShortcut(
            QKeySequence.StandardKey.Undo, self
        )
        self.undo_position_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.undo_position_shortcut.activated.connect(self.undo_position_change)

        self.btn_remove_point = QPushButton("Remove Selected Point")
        self.btn_remove_point.setToolTip(
            "Select a numbered landmark on the image, then remove it from calibration"
        )
        self.btn_remove_point.setStyleSheet(
            "background:#c0392b; color:white; padding:8px;"
        )
        self.btn_remove_point.clicked.connect(self.remove_selected_point)
        self.btn_remove_point.setEnabled(False)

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

        self.btn_load_test_image = QPushButton("Load Test Image")
        self.btn_load_test_image.setStyleSheet(
            "background:#34495e; color:white; padding:8px; font-weight:bold;"
        )
        self.btn_load_test_image.clicked.connect(self.load_test_image)

        self.btn_load_detection_result = QPushButton("Load Detection Result")
        self.btn_load_detection_result.setStyleSheet(
            "background:#2c3e50; color:white; padding:8px; font-weight:bold;"
        )
        self.btn_load_detection_result.clicked.connect(self.load_detection_result)

        self.btn_auto_detection = QPushButton("Auto Detection")
        self.btn_auto_detection.setStyleSheet(
            "background:#16a085; color:white; padding:8px; font-weight:bold;"
        )
        self.btn_auto_detection.clicked.connect(self.run_auto_detection)
        self.btn_auto_detection.setEnabled(False)

        self.auto_detection_status_label = QLabel(
            "Lock the camera position to test automatic court detection."
        )
        self.auto_detection_status_label.setWordWrap(True)
        self.auto_detection_status_label.setStyleSheet(
            "background:#17212b; color:#bdc3c7; padding:6px;"
        )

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
        right_layout.addWidget(diagram_label)
        right_layout.addWidget(self.court_diagram)
        right_layout.addWidget(self.click_status_label)
        right_layout.addWidget(marked_label)
        right_layout.addWidget(self.marked_points_display)
        right_layout.addWidget(self.btn_clear_last)
        right_layout.addWidget(self.btn_remove_point)
        right_layout.addWidget(self.btn_unlock)
        right_layout.addWidget(self.btn_large_view)
        right_layout.addWidget(self.btn_load_test_image)
        right_layout.addWidget(self.btn_load_detection_result)
        right_layout.addWidget(self.btn_auto_detection)
        right_layout.addWidget(self.auto_detection_status_label)
        right_layout.addWidget(self.btn_calibrate)
        right_layout.addWidget(self.btn_back)
        right_layout.addStretch()

        right_scroll = QScrollArea()
        right_scroll.setWidget(right_panel)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        right_scroll.setMinimumWidth(430)

        # The existing controls are reused inside a guided four-step workflow.
        # Keeping the same widget instances preserves all existing signal wiring.
        wizard_sidebar = QWidget()
        wizard_sidebar.setFixedWidth(235)
        sidebar_layout = QVBoxLayout(wizard_sidebar)
        sidebar_layout.setContentsMargins(5, 5, 5, 5)
        sidebar_layout.setSpacing(6)

        wizard_title = QLabel("Extrinsic Calibration")
        wizard_title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        wizard_title.setStyleSheet("padding: 10px 4px;")
        sidebar_layout.addWidget(wizard_title)

        step_names = [
            "Step 1: Set Camera Angle",
            "Step 2: Detect, Adjust & Calculate",
            "Step 3: Test Calibration",
        ]
        self.guided_step_buttons = []
        for index, step_name in enumerate(step_names):
            button = QPushButton(step_name)
            button.setCheckable(True)
            button.setMinimumHeight(54)
            button.clicked.connect(
                lambda _checked=False, step=index: self._set_guided_step(step)
            )
            sidebar_layout.addWidget(button)
            self.guided_step_buttons.append(button)
        sidebar_layout.addStretch()

        wizard_content = QWidget()
        wizard_content.setObjectName("extrinsicWorkflowContent")
        wizard_content.setStyleSheet(
            "QWidget#extrinsicWorkflowContent { background:#f7f8fa; }"
        )
        content_layout = QVBoxLayout(wizard_content)
        content_layout.setContentsMargins(5, 5, 5, 5)
        content_layout.setSpacing(8)

        feed_title = QLabel("Camera Feed")
        feed_title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        feed_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(feed_title)
        content_layout.addWidget(self.camera_source_label)

        self.guided_stack = QStackedWidget()
        self.guided_stack.setObjectName("extrinsicGuidedStack")
        self.guided_stack.setStyleSheet(
            "QStackedWidget#extrinsicGuidedStack { "
            "background:#f7f8fa; border:none; }"
        )

        step_one = QWidget()
        step_one.setObjectName("extrinsicStepOne")
        step_one.setStyleSheet(
            "QWidget#extrinsicStepOne { background:#f7f8fa; }"
        )
        step_one_layout = QVBoxLayout(step_one)
        # Kept only for legacy internal enable/disable calls. Reparent it so
        # Qt does not delete it with the discarded pre-wizard right panel.
        self.btn_unlock.setParent(self)
        self.btn_unlock.hide()
        step_one_layout.addStretch()
        self.guided_stack.addWidget(step_one)

        step_two_content = QWidget()
        step_two_content.setObjectName("extrinsicStepTwoContent")
        step_two_content.setStyleSheet(
            "QWidget#extrinsicStepTwoContent { background:#f7f8fa; color:#1f2328; }"
            "QWidget#extrinsicStepTwoContent QLabel { color:#1f2328; }"
        )
        step_two_layout = QVBoxLayout(step_two_content)
        step_two_layout.addWidget(title)
        step_two_layout.addWidget(self.intrinsic_status_label)
        step_two_layout.addWidget(diagram_label)
        step_two_layout.addWidget(self.court_diagram)
        step_two_layout.addWidget(self.click_status_label)
        step_two_layout.addWidget(marked_label)
        step_two_layout.addWidget(self.marked_points_display)

        mode_group = QGroupBox("Detection Mode")
        mode_layout = QHBoxLayout(mode_group)
        self.btn_mode_automatic = QPushButton("Automatic")
        self.btn_mode_manual = QPushButton("Manual")
        self.detection_mode_buttons = QButtonGroup(self)
        self.detection_mode_buttons.setExclusive(True)
        for button in (self.btn_mode_automatic, self.btn_mode_manual):
            button.setCheckable(True)
            mode_layout.addWidget(button)
            self.detection_mode_buttons.addButton(button)
        self.btn_mode_automatic.setChecked(True)
        self.btn_mode_automatic.clicked.connect(
            lambda: self._set_detection_mode("automatic")
        )
        self.btn_mode_manual.clicked.connect(
            lambda: self._set_detection_mode("manual")
        )
        step_two_layout.insertWidget(2, mode_group)

        self.detection_group = QGroupBox("Automatic Court Detection")
        detection_layout = QVBoxLayout(self.detection_group)
        detection_layout.addWidget(self.btn_auto_detection)
        detection_layout.addWidget(self.auto_detection_status_label)
        step_two_layout.addWidget(self.detection_group)

        self.adjustment_group = QGroupBox("Detected Landmark Adjustments")
        adjustment_layout = QHBoxLayout(self.adjustment_group)
        adjustment_layout.addWidget(self.btn_clear_last)
        adjustment_layout.addWidget(self.btn_remove_point)
        step_two_layout.addWidget(self.adjustment_group)

        self.manual_group = QGroupBox("Manual Landmark Marking")
        manual_layout = QHBoxLayout(self.manual_group)
        self.btn_undo_manual_point = QPushButton("Undo Last Point")
        self.btn_undo_manual_point.setEnabled(False)
        self.btn_undo_manual_point.clicked.connect(self._undo_last_manual_point)
        self.btn_clear_manual_points = QPushButton("Clear Points")
        self.btn_clear_manual_points.setEnabled(False)
        self.btn_clear_manual_points.clicked.connect(self._clear_manual_points)
        self.btn_preview_manual_overlay = QPushButton("Preview Court Overlay")
        self.btn_preview_manual_overlay.setEnabled(False)
        self.btn_preview_manual_overlay.setToolTip(
            "Fit a temporary court homography from the marked points without calculating camera pose."
        )
        self.btn_preview_manual_overlay.clicked.connect(
            self.preview_manual_court_overlay
        )
        manual_layout.addWidget(self.btn_undo_manual_point)
        manual_layout.addWidget(self.btn_clear_manual_points)
        manual_layout.addWidget(self.btn_preview_manual_overlay)
        step_two_layout.addWidget(self.manual_group)
        step_two_layout.addWidget(self.btn_large_view)

        calibration_group = QGroupBox("Calculate Calibration")
        calibration_layout = QVBoxLayout(calibration_group)
        calibration_help = QLabel(
            "Review the landmarks, then calculate and save the camera pose."
        )
        calibration_help.setWordWrap(True)
        calibration_layout.addWidget(calibration_help)
        calibration_layout.addWidget(self.btn_calibrate)
        step_two_layout.addWidget(calibration_group)

        self.btn_load_test_image.hide()
        self.btn_load_detection_result.hide()
        self._apply_detection_mode_ui()
        step_two_layout.addStretch()

        step_two_scroll = QScrollArea()
        step_two_scroll.setObjectName("extrinsicStepScroll")
        step_two_scroll.setFrameShape(QFrame.Shape.NoFrame)
        step_two_scroll.setStyleSheet(
            "QScrollArea#extrinsicStepScroll { background:#f7f8fa; border:none; }"
            "QScrollArea#extrinsicStepScroll > QWidget > QWidget { "
            "background:#f7f8fa; }"
        )
        step_two_scroll.setWidget(step_two_content)
        step_two_scroll.setWidgetResizable(True)
        step_two_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.guided_stack.addWidget(step_two_scroll)

        step_four = QWidget()
        step_four.setObjectName("extrinsicStepThree")
        step_four.setStyleSheet(
            "QWidget#extrinsicStepThree { background:#f7f8fa; }"
        )
        step_four_layout = QVBoxLayout(step_four)
        step_four_help = QLabel(
            "Load a saved extrinsic calibration and pan the camera to verify "
            "that the court projection follows the real court."
        )
        step_four_help.setWordWrap(True)
        step_four_help.setStyleSheet(
            "background:#34495e; color:white; padding:10px;"
        )
        step_four_layout.addWidget(step_four_help)
        step_four_layout.addWidget(self.projection_status_label)

        self.test_angle_label = QLabel("Current Angle: N/A")
        self.test_angle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.test_angle_label.setStyleSheet("font-weight:bold; padding:8px;")

        self.final_test_controls = QWidget()
        final_test_layout = QVBoxLayout(self.final_test_controls)
        final_test_layout.setContentsMargins(0, 0, 0, 0)
        final_test_layout.setSpacing(8)
        final_test_layout.addWidget(self.test_angle_label)

        test_pan_layout = QHBoxLayout()
        self.btn_test_pan_left = QPushButton("← Pan Left")
        self.btn_test_pan_left.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_test_pan_left.pressed.connect(self.pan_left)
        self.btn_test_pan_left.released.connect(self.stop_pan)
        self.btn_test_center = QPushButton("⌂ Center")
        self.btn_test_center.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_test_center.clicked.connect(self.move_center)
        self.btn_test_pan_right = QPushButton("Pan Right →")
        self.btn_test_pan_right.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_test_pan_right.pressed.connect(self.pan_right)
        self.btn_test_pan_right.released.connect(self.stop_pan)
        test_pan_layout.addWidget(self.btn_test_pan_left)
        test_pan_layout.addWidget(self.btn_test_center)
        test_pan_layout.addWidget(self.btn_test_pan_right)
        final_test_layout.addLayout(test_pan_layout)

        final_actions = QHBoxLayout()
        self.btn_return_to_adjust = QPushButton("Readjust Saved Points")
        self.btn_return_to_adjust.setStyleSheet(
            "background:#2980b9; color:white; padding:12px; font-weight:bold;"
        )
        self.btn_return_to_adjust.clicked.connect(self.return_to_adjustments)
        self.btn_recalibrate = QPushButton("Recalibrate")
        self.btn_recalibrate.setStyleSheet(
            "background:#e67e22; color:white; padding:12px; font-weight:bold;"
        )
        self.btn_recalibrate.clicked.connect(self.start_recalibration)
        self.btn_open_ptz_control = QPushButton("Open PTZ Control")
        self.btn_open_ptz_control.setStyleSheet(
            "background:#27ae60; color:white; padding:12px; font-weight:bold;"
        )
        self.btn_open_ptz_control.clicked.connect(self.open_ptz_control)
        self.btn_open_saved_test = QPushButton("Test Saved Calibration")
        self.btn_open_saved_test.setStyleSheet(
            "background:#16a085; color:white; padding:12px; font-weight:bold;"
        )
        self.btn_open_saved_test.clicked.connect(self.open_saved_test_page)
        final_actions.addWidget(self.btn_return_to_adjust)
        final_actions.addWidget(self.btn_recalibrate)
        final_actions.addWidget(self.btn_open_saved_test)
        final_actions.addWidget(self.btn_open_ptz_control)
        final_test_layout.addLayout(final_actions)
        self.btn_load_projection.setParent(self)
        self.btn_stop_projection.setParent(self)
        self.btn_load_projection.hide()
        self.btn_stop_projection.hide()
        step_four_layout.addStretch()
        self.guided_stack.addWidget(step_four)

        # Keep the preview and the current step beside each other. Stacking
        # both vertically caused the step controls to overlap the fixed-size
        # camera preview on full-screen displays with Windows DPI scaling.
        workflow_layout = QHBoxLayout()
        workflow_layout.setSpacing(12)
        camera_column = QWidget()
        camera_column.setObjectName("extrinsicCameraColumn")
        camera_column.setStyleSheet(
            "QWidget#extrinsicCameraColumn { background:#f7f8fa; }"
        )
        camera_column_layout = QVBoxLayout(camera_column)
        camera_column_layout.setContentsMargins(0, 0, 0, 0)
        camera_column_layout.setSpacing(8)
        # Let the preview claim all remaining stage space. The label renders
        # with KeepAspectRatio, so any unused area becomes a black letterbox.
        camera_column_layout.addWidget(self.video_label, 1)
        camera_column_layout.addWidget(self.ptz_group)
        camera_column_layout.addWidget(self.final_test_controls)
        workflow_layout.addWidget(camera_column, 3)
        self.guided_stack.setMinimumWidth(380)
        self.guided_stack.setMaximumWidth(540)
        workflow_layout.addWidget(self.guided_stack, 2)
        content_layout.addLayout(workflow_layout, 1)

        navigation_layout = QHBoxLayout()
        self.btn_previous_step = QPushButton("Previous")
        self.btn_previous_step.clicked.connect(self._previous_guided_step)
        self.btn_next_step = QPushButton("Next")
        self.btn_next_step.setStyleSheet(
            "background:#2980b9; color:white; padding:10px; font-weight:bold;"
        )
        self.btn_next_step.clicked.connect(self._next_guided_step)
        navigation_layout.addWidget(self.btn_previous_step)
        navigation_layout.addStretch()
        navigation_layout.addWidget(self.btn_next_step)
        self.btn_back.hide()
        content_layout.addLayout(navigation_layout)

        main_layout.addWidget(wizard_sidebar)
        main_layout.addWidget(wizard_content, 1)
        self._set_guided_step(0, enforce_requirements=False)

    def _set_guided_step(self, step, enforce_requirements=True):
        """Show one calibration stage while preserving the existing workflow."""
        step = max(0, min(int(step), self.guided_stack.count() - 1))
        if self.keyboard_pan_active and step not in (0, 2):
            self.keyboard_pan_active = False
            self.stop_pan()

        if enforce_requirements and step == 1:
            if self.frozen_frame is None or not self.is_marking_mode:
                QMessageBox.information(
                    self,
                    "Lock Camera Position",
                    "Lock the camera position in Step 1 before detecting or "
                    "marking court landmarks.",
                )
                return False

        if enforce_requirements and step == 2 and not self.calibration_completed:
            QMessageBox.information(
                self,
                "Calibration Required",
                "Calculate and save the calibration in Step 2 before opening "
                "the live projection test.",
            )
            return False

        if step == 2 and self.calibration_completed:
            self._start_current_projection_test()

        self.guided_stack.setCurrentIndex(step)
        self.guided_stack.setVisible(step != 0)
        self.ptz_group.setVisible(step == 0)
        self.final_test_controls.setVisible(step == 2)
        for index, button in enumerate(self.guided_step_buttons):
            active = index == step
            button.setChecked(active)

        last_step = self.guided_stack.count() - 1
        self.btn_previous_step.setVisible(step > 0 and step != last_step)
        self.btn_next_step.setVisible(step < self.guided_stack.count() - 1)
        self.btn_next_step.setText("Test Calibration" if step == 1 else "Next")
        apply_button_role(self.btn_next_step)
        if step in (0, 2):
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        return True

    def _next_guided_step(self):
        current = self.guided_stack.currentIndex()
        if current == 1 and not self.calibration_completed:
            QMessageBox.information(
                self,
                "Calculate Calibration",
                "Calculate and save the calibration result before continuing "
                "to the projection test.",
            )
            return
        self._set_guided_step(current + 1)

    def _start_current_projection_test(self):
        """Switch from the frozen calibration frame to a live pose test."""
        if self.projection_calibration is None:
            return
        if self.frozen_frame is not None:
            self.calibration_test_frame = self.frozen_frame.copy()
        self.frozen_frame = None
        self.is_marking_mode = False
        self.current_point_index = None
        self.loaded_detection_homography = None
        self.btn_test_pan_left.setEnabled(True)
        self.btn_test_pan_right.setEnabled(True)
        self.btn_test_center.setEnabled(True)
        self.timer.start(33)
        self.query_timer.start(30)
        self._update_projection_status()
        self.update_frame()

    def return_to_adjustments(self):
        """Reload the just-saved calibration and reopen its points in Step 2."""
        saved_path = Path(self.projection_calibration_path or "")
        if not saved_path.is_file():
            QMessageBox.warning(
                self,
                "Saved Calibration Unavailable",
                "The saved calibration JSON is no longer available.",
            )
            return
        try:
            with saved_path.open("r", encoding="utf-8") as handle:
                saved = json.load(handle)
            missing = {"points_2d", "points_3d", "point_indices"} - set(saved)
            if missing:
                raise ValueError(
                    "Missing saved correspondence fields: "
                    + ", ".join(sorted(missing))
                )
            source_value = saved.get("source_frame")
            source_path = Path(source_value) if source_value else None
            if source_path and not source_path.is_file():
                candidate = saved_path.parent / source_path.name
                source_path = candidate if candidate.is_file() else source_path
            restored_frame = (
                cv2.imread(str(source_path))
                if source_path and source_path.is_file()
                else None
            )
            if restored_frame is None and self.calibration_test_frame is not None:
                restored_frame = self.calibration_test_frame.copy()
            if restored_frame is None:
                raise ValueError("The saved frozen source frame is unavailable.")

            restored_2d = np.asarray(saved["points_2d"], dtype=float).reshape(-1, 2)
            restored_3d = np.asarray(saved["points_3d"], dtype=float).reshape(-1, 3)
            restored_indices = [int(value) for value in saved["point_indices"]]
            if not (
                len(restored_2d) == len(restored_3d) == len(restored_indices)
                and len(restored_2d) >= 4
            ):
                raise ValueError("The saved point correspondence counts are invalid.")
            reference_angle = float(saved["init_angle"])
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Cannot Readjust Calibration",
                f"The saved calibration could not be restored:\n\n{exc}",
            )
            return

        self.stop_extrinsic_projection_test()
        self.timer.stop()
        self.query_timer.stop()
        self.camera_angle = reference_angle
        self.frozen_frame = restored_frame
        self.points_2d = restored_2d.astype(float).tolist()
        self.points_3d = restored_3d.astype(float).tolist()
        self.point_indices = restored_indices
        restored_sources = saved.get("point_sources")
        self.point_sources = (
            [str(source) for source in restored_sources]
            if isinstance(restored_sources, list)
            and len(restored_sources) == len(self.point_indices)
            else ["saved"] * len(self.point_indices)
        )
        self.K = np.asarray(saved["K"], dtype=float).reshape(3, 3)
        self.dist = np.asarray(
            saved.get("dist", np.zeros((1, 5))), dtype=float
        )
        self.rvec = np.asarray(saved["rvec"], dtype=float).reshape(3, 1)
        self.tvec = np.asarray(saved["tvec"], dtype=float).reshape(3, 1)
        self.reprojection_errors = np.asarray(
            saved.get("reprojection_errors", []), dtype=float
        )
        self.mean_reprojection_error = saved.get("mean_reprojection_error")
        self.readjusted_from_path = saved_path.as_posix()
        saved_homography = saved.get("auto_detection_adjusted_homography")
        if saved_homography is not None:
            saved_homography = np.asarray(saved_homography, dtype=float).reshape(3, 3)
        self.auto_detection_result = {"homography": saved_homography}
        self.adjusted_detection_homography = saved_homography
        self.auto_detection_overlay = (
            draw_saved_court(self.frozen_frame, saved_homography)
            if saved_homography is not None
            else draw_extrinsic_court(
                self.frozen_frame, self.K, self.dist, self.rvec, self.tvec
            )
        )
        self.position_undo_stack.clear()
        self.active_adjustment_position = None
        self.dragged_point_position = None
        self.court_diagram.reset_points()
        for point_index in self.point_indices:
            self.court_diagram.mark_point(point_index)
        self.update_marked_points_display()
        self.is_marking_mode = True
        self.calibration_completed = False
        self.btn_lock_position.setText("🔓 Unlock & Re-pan")
        apply_button_role(self.btn_lock_position)
        self.btn_large_view.setEnabled(True)
        self.court_diagram.setEnabled(True)
        self.btn_calibrate.setEnabled(len(self.points_2d) >= 4)
        self._apply_detection_mode_ui()
        self._redraw_frozen_frame()
        self._set_guided_step(1, enforce_requirements=False)

    def start_recalibration(self):
        answer = QMessageBox.question(
            self,
            "Start New Calibration",
            "Clear the current landmarks and start a new calibration?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.projection_calibration is not None:
            self.stop_extrinsic_projection_test()
        self._unlock_angle_for_exit()
        self.rvec = None
        self.tvec = None
        self.reprojection_errors = None
        self.mean_reprojection_error = None
        self.calibration_completed = False
        self.calibration_test_frame = None
        self.readjusted_from_path = None
        self.timer.start(33)
        self.query_timer.start(30)
        self.angle_label.setText(f"Current Angle: {self.camera_angle:.2f}°")
        self._set_guided_step(0, enforce_requirements=False)

    def _previous_guided_step(self):
        current = self.guided_stack.currentIndex()
        if current == 1 and (self.frozen_frame is not None or self.is_marking_mode):
            self.unlock_position()
        self._set_guided_step(
            current - 1,
            enforce_requirements=False,
        )

    # ------------------------------------------------------------------
    # PTZ CONTROL
    # ------------------------------------------------------------------

    def load_extrinsic_projection_test(
        self, filename=None, show_confirmation=True
    ):
        if self.frozen_frame is not None or self.is_marking_mode:
            QMessageBox.warning(
                self,
                "Camera Position Locked",
                "Unlock the calibration position before starting the live "
                "projection test.",
            )
            return

        start_path = Path("calibration_data")
        if self.config:
            active_path = Path(self.config.get_active_camera_json())
            if active_path.is_file():
                start_path = active_path
            elif active_path.parent.is_dir():
                start_path = active_path.parent
        if filename is None:
            filename, _ = QFileDialog.getOpenFileName(
                self,
                "Load Extrinsic Calibration",
                str(start_path),
                "Calibration JSON (*.json)",
            )
        if not filename:
            return False
        filename = str(filename)

        try:
            with open(filename, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            missing = {"K", "rvec", "tvec", "init_angle"} - set(data)
            if missing:
                raise ValueError(
                    "Missing required fields: " + ", ".join(sorted(missing))
                )
            calibration = {
                "K": np.asarray(data["K"], dtype=float).reshape(3, 3),
                "dist": np.asarray(
                    data.get("dist", np.zeros((1, 5))), dtype=float
                ),
                "rvec": np.asarray(data["rvec"], dtype=float).reshape(3, 1),
                "tvec": np.asarray(data["tvec"], dtype=float).reshape(3, 1),
                "init_angle": float(
                    np.asarray(data["init_angle"], dtype=float).reshape(-1)[0]
                ),
                "image_size": data.get("image_size"),
            }
            arrays = (
                calibration["K"], calibration["dist"],
                calibration["rvec"], calibration["tvec"],
            )
            if not all(np.isfinite(array).all() for array in arrays):
                raise ValueError("Calibration contains non-finite numeric values.")
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Invalid Extrinsic Calibration",
                f"The calibration file could not be loaded:\n\n{exc}",
            )
            return False

        frame = self.current_frame
        if frame is None:
            frame = self.usb.read()
            if frame is not None:
                self.current_frame = frame.copy()
        if frame is None:
            QMessageBox.warning(
                self,
                "Camera Feed Unavailable",
                "Connect the USB camera before starting the projection test.",
            )
            return False

        saved_size = calibration["image_size"]
        if isinstance(saved_size, (list, tuple)) and len(saved_size) >= 2:
            saved_width, saved_height = int(saved_size[0]), int(saved_size[1])
            frame_height, frame_width = frame.shape[:2]
            if (saved_width, saved_height) != (frame_width, frame_height):
                answer = QMessageBox.question(
                    self,
                    "Calibration Resolution Mismatch",
                    f"Calibration resolution: {saved_width} x {saved_height}\n"
                    f"Live frame resolution: {frame_width} x {frame_height}\n\n"
                    "The projection may be inaccurate. Continue anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return False

        self.projection_calibration = calibration
        self.projection_calibration_path = str(filename)
        self.loaded_detection_homography = None
        self.btn_stop_projection.setEnabled(True)
        self.btn_lock_position.setEnabled(False)
        self.timer.start(33)
        self.query_timer.start(30)
        self._update_projection_status()
        self.update_frame()
        if show_confirmation:
            QMessageBox.information(
                self,
                "Projection Test Loaded",
                f"Loaded: {Path(filename).name}\n"
                f"Reference angle: {calibration['init_angle']:.2f}°\n\n"
                "Use Pan Left, Center, and Pan Right to verify the live court projection.",
            )
        return True

    def open_saved_calibration_test(self, filename):
        """Load a profile calibration and open the final guided step."""
        if not self.load_extrinsic_projection_test(
            filename, show_confirmation=False
        ):
            return False
        self.calibration_completed = True
        self.calibration_test_frame = None
        self.btn_return_to_adjust.setEnabled(False)
        self.btn_return_to_adjust.setToolTip(
            "The original frozen frame is not available in a saved JSON test"
        )
        self._set_guided_step(2, enforce_requirements=False)
        return True

    def stop_extrinsic_projection_test(self):
        self.projection_calibration = None
        self.projection_calibration_path = None
        self.btn_lock_position.setEnabled(True)
        self.projection_status_label.setText(
            "Complete calibration to preview the automatic-tracking court "
            "projection."
        )

    def _update_projection_status(self):
        if not self.projection_calibration:
            return
        reference_angle = self.projection_calibration["init_angle"]
        delta = float(self.camera_angle) - reference_angle
        filename = (
            Path(self.projection_calibration_path).name
            if self.projection_calibration_path
            else "calibration"
        )
        self.projection_status_label.setText(
            f"{filename} | Reference: {reference_angle:.2f}° | "
            f"Current: {float(self.camera_angle):.2f}° | Pan delta: {delta:+.2f}°"
        )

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

    def move_fast_left_view(self):
        """Send one fast absolute move toward the left court-side view."""
        self._send_manual_packet(self.visca.pan_left(speed="18"))

    def move_fast_right_view(self):
        """Send one fast absolute move toward the right court-side view."""
        self._send_manual_packet(self.visca.pan_right(speed="18"))

    def toggle_position_lock(self):
        if self.frozen_frame is not None or self.is_marking_mode:
            self.unlock_position()
        else:
            self.lock_position()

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
        self.test_image_path = None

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
        self.btn_fast_left_view.setEnabled(False)
        self.btn_fast_right_view.setEnabled(False)
        self.btn_lock_position.setEnabled(True)
        self.btn_lock_position.setText("🔓 Unlock & Re-pan")
        apply_button_role(self.btn_lock_position)

        # Enable point marking and unlock button
        self.court_diagram.setEnabled(True)
        self.btn_unlock.setEnabled(True)
        self.btn_large_view.setEnabled(True)
        self.btn_auto_detection.setEnabled(True)
        self.is_marking_mode = True
        self._apply_detection_mode_ui()

        QMessageBox.information(
            self,
            "Position Locked",
            f"Camera position locked at {locked_angle:.2f}°.\n\n"
            "You can now select landmarks on the court diagram and click their matching positions in the image."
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
        self.point_sources.clear()
        self.frozen_frame = None
        self.test_image_path = None
        self.auto_detection_overlay = None
        self.auto_detection_result = None
        self.loaded_detection_homography = None
        self.adjusted_detection_homography = None
        self.dragged_point_position = None
        self.active_adjustment_position = None
        self.drag_start_point = None
        self.position_undo_stack.clear()
        self.rvec = None
        self.tvec = None
        self.reprojection_errors     = None
        self.mean_reprojection_error = None
        self.current_point_index = None
        self.is_marking_mode = False

        # Reset the court landmark diagram
        self.court_diagram.reset_points()
        self.court_diagram.setEnabled(False)

        # Reset displays
        self.update_marked_points_display()
        self.click_status_label.setText(
            "Select a numbered landmark on the court, then click the matching point in the image."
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
        self.btn_fast_left_view.setEnabled(True)
        self.btn_fast_right_view.setEnabled(True)
        self.btn_lock_position.setEnabled(True)
        self.btn_lock_position.setText("🔒 Lock Position & Start Calibration")
        apply_button_role(self.btn_lock_position)
        self.btn_unlock.setEnabled(False)
        self.btn_large_view.setEnabled(False)
        self.btn_auto_detection.setEnabled(False)
        self.auto_detection_status_label.setText(
            "Lock the camera position to test automatic court detection."
        )
        self.btn_clear_last.setEnabled(False)
        self.btn_remove_point.setEnabled(False)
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

    def load_test_image(self):
        """Use a still court image as the frozen frame for DINOCalib testing."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Basketball Court Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;All Files (*)",
        )
        if not filename:
            return

        frame, error_text = self._read_image_file(filename)

        if frame is None:
            QMessageBox.critical(self, "Image Load Failed", error_text)
            return

        self._activate_test_frame(
            frame,
            filename,
            "Test image loaded. Press Auto Detection to run DINOCalib.",
        )

    @staticmethod
    def _read_image_file(filename):
        try:
            image_data = np.fromfile(str(filename), dtype=np.uint8)
            frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        except Exception as exc:
            return None, str(exc)
        if frame is None:
            return None, "Unsupported or damaged image file."
        return frame, None

    def _activate_test_frame(self, frame, source_path, status_text):
        """Display a still frame without enabling manual solvePnP calibration."""

        if self.projection_calibration is not None:
            self.stop_extrinsic_projection_test()
        self.timer.stop()
        self.query_timer.stop()
        self.points_2d.clear()
        self.points_3d.clear()
        self.point_indices.clear()
        self.point_sources.clear()
        self.dragged_point_position = None
        self.active_adjustment_position = None
        self.drag_start_point = None
        self.position_undo_stack.clear()
        self.current_point_index = None
        self.auto_detection_overlay = None
        self.auto_detection_result = None
        self.loaded_detection_homography = None
        self.adjusted_detection_homography = None
        self.frozen_frame = frame.copy()
        self.test_image_path = str(source_path)
        self.is_marking_mode = True

        self.court_diagram.reset_points()
        # Test-image mode validates DINOCalib only; it does not create a manual
        # solvePnP calibration from an unrelated still image.
        self.court_diagram.setEnabled(False)
        self.update_marked_points_display()
        self.show_frame(self.frozen_frame)

        height, width = frame.shape[:2]
        self.camera_source_label.setText(
            f"Test image | {width} x {height} | {Path(source_path).name}"
        )
        self.angle_label.setText("Test Image Mode")
        self.auto_detection_status_label.setText(status_text)

        self.btn_pan_left.setEnabled(False)
        self.btn_pan_right.setEnabled(False)
        self.btn_center.setEnabled(False)
        self.btn_fast_left_view.setEnabled(False)
        self.btn_fast_right_view.setEnabled(False)
        self.btn_lock_position.setEnabled(True)
        self.btn_lock_position.setText("🔓 Unlock & Re-pan")
        apply_button_role(self.btn_lock_position)
        self.btn_unlock.setEnabled(True)
        self.btn_large_view.setEnabled(True)
        self.btn_auto_detection.setEnabled(True)
        self.btn_clear_last.setEnabled(False)
        self.btn_remove_point.setEnabled(False)
        self.btn_calibrate.setEnabled(False)

    @staticmethod
    def _resolve_detection_path(saved_value, json_path):
        if not saved_value or saved_value == "frozen_camera_frame":
            return None
        saved_path = Path(saved_value)
        candidates = [saved_path]
        if not saved_path.is_absolute():
            candidates.extend([
                Path.cwd() / saved_path,
                json_path.parent / saved_path.name,
            ])
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        return None

    def load_detection_result(self):
        """Load a saved homography and project it over the current PTZ feed."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select DINOCalib Detection JSON",
            str(Path("calibration_data") / "auto_detection"),
            "JSON Files (*.json);;All Files (*)",
        )
        if not filename:
            return

        json_path = Path(filename)
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            homography = np.asarray(
                data["homography_template_to_image"], dtype=float
            )
            if homography.shape != (3, 3) or not np.isfinite(homography).all():
                raise ValueError("Invalid homography matrix")
        except Exception as exc:
            QMessageBox.critical(
                self, "Detection Result Failed",
                f"The selected file is not a valid DINOCalib result.\n\n{exc}",
            )
            return

        if self.usb.cap is None or not self.usb.cap.isOpened():
            self._ensure_camera_connection()
        frame = self.usb.read()
        if frame is None:
            QMessageBox.warning(
                self,
                "PTZ Camera Required",
                "Connect the USB camera before loading a detection result.",
            )
            return

        self.frozen_frame = None
        self.test_image_path = None
        self.is_marking_mode = False
        self.auto_detection_overlay = None
        self.auto_detection_result = data
        self.loaded_detection_homography = homography
        self.adjusted_detection_homography = None
        self.current_frame = frame.copy()

        self.court_diagram.reset_points()
        self.court_diagram.setEnabled(False)
        self.btn_pan_left.setEnabled(True)
        self.btn_pan_right.setEnabled(True)
        self.btn_center.setEnabled(True)
        self.btn_fast_left_view.setEnabled(True)
        self.btn_fast_right_view.setEnabled(True)
        self.btn_lock_position.setEnabled(True)
        self.btn_lock_position.setText("🔒 Lock Position & Start Calibration")
        apply_button_role(self.btn_lock_position)
        self.btn_unlock.setEnabled(False)
        self.btn_large_view.setEnabled(False)
        self.btn_auto_detection.setEnabled(False)
        self.timer.start(33)
        self.query_timer.start(30)
        self.show_frame(draw_saved_court(frame, homography))
        self.auto_detection_status_label.setText(
            f"Projecting {json_path.name} over the current live PTZ feed."
        )

        QMessageBox.information(
            self,
            "Detection Result Loaded",
            "The saved court homography is now projected over the live PTZ feed.\n\n"
            f"Detected keypoints: {data.get('detected_keypoints', '--')}\n"
            f"RANSAC inliers: {data.get('ransac_inliers', '--')}\n\n"
            "The camera pose and zoom must match the image used to create this JSON.",
        )

    def run_auto_detection(self):
        """Run DINOCalib on the exact frame frozen by lock_position()."""
        if self.frozen_frame is None or not self.is_marking_mode:
            QMessageBox.warning(
                self, "Position Not Locked",
                "Lock the camera position before running automatic court detection."
            )
            return
        if self.court_detection_worker is not None and self.court_detection_worker.isRunning():
            return

        self.btn_auto_detection.setEnabled(False)
        self.btn_auto_detection.setText("Detecting Court...")
        self.btn_unlock.setEnabled(False)
        self.auto_detection_status_label.setText("Preparing DINOCalib...")

        self.court_detection_worker = CourtDetectionWorker(self.frozen_frame, parent=self)
        self.court_detection_worker.status_updated.connect(
            self.auto_detection_status_label.setText
        )
        self.court_detection_worker.detection_finished.connect(
            self._on_auto_detection_finished
        )
        self.court_detection_worker.detection_failed.connect(
            self._on_auto_detection_failed
        )
        self.court_detection_worker.finished.connect(self._finish_auto_detection_run)
        self.court_detection_worker.start()

    def _on_auto_detection_finished(self, result):
        self.auto_detection_result = result
        self.auto_detection_overlay = result["overlay"].copy()
        auto_landmarks = self._apply_auto_detected_landmarks(result["homography"])
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()

        output_dir = Path("calibration_data") / "auto_detection"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"court_detection_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(output_path), self._draw_marked_frame())
        json_path = output_path.with_suffix(".json")
        frame_height, frame_width = self.frozen_frame.shape[:2]
        homography_template_to_image = np.asarray(result["homography"], dtype=float)
        homography_image_to_template = np.linalg.pinv(homography_template_to_image)
        if abs(homography_image_to_template[2, 2]) > 1e-12:
            homography_image_to_template /= homography_image_to_template[2, 2]
        debug_data = {
            "created_at": datetime.now().isoformat(),
            "source": self.test_image_path or "frozen_camera_frame",
            "frame_size": {
                "width": int(frame_width),
                "height": int(frame_height),
            },
            "model": {
                "weights": result["weights_path"],
                "backbone": result["backbone"],
                "device": result["device"],
            },
            "confidence_threshold": float(result["confidence_threshold"]),
            "detected_keypoints": int(result["detected_count"]),
            "ransac_inliers": int(result["inlier_count"]),
            "model_ransac_inliers": int(result["model_inlier_count"]),
            "detection_quality": result["quality_metrics"],
            "coordinate_mapping": result["coordinate_mapping"],
            "original_14_landmarks": auto_landmarks,
            "auto_marked_landmark_count": int(len(auto_landmarks)),
            "homography_template_to_image": homography_template_to_image.tolist(),
            "homography_image_to_template": homography_image_to_template.tolist(),
            "points": result["point_records"],
            "overlay_image": str(output_path),
        }
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(debug_data, handle, indent=2)

        quality = result["quality_metrics"]
        median_error = quality["median_reprojection_error_px"]
        median_text = "N/A" if median_error is None else f"{median_error:.1f} px"
        warning_text = (
            "None" if not quality["warnings"] else " ".join(quality["warnings"])
        )
        self.click_status_label.setText(
            f"DINOCalib placed {len(auto_landmarks)}/14 original landmarks. "
            "Drag numbered points on the image to correct them, then calculate calibration."
        )
        self.click_status_label.setStyleSheet(
            "background:#eafaf1; color:#1e8449; padding:6px; "
            "border:1px solid #27ae60; font-weight:bold;"
        )
        self.auto_detection_status_label.setText(
            f"Court detected: {result['detected_count']} keypoints, "
            f"{result['inlier_count']} RANSAC inliers, "
            f"auto-marked {len(auto_landmarks)}/14 original landmarks, "
            f"quality {quality['status'].replace('_', ' ')}, "
            f"median error {median_text}, "
            f"confidence {result['confidence_threshold']:.2f} "
            f"({result['device'].upper()}). "
            f"Saved: {output_path} and {json_path}"
        )
        QMessageBox.information(
            self,
            "Automatic Court Detection",
            "DINOCalib detected and projected the court on the frozen frame.\n\n"
            f"Detected keypoints: {result['detected_count']}\n"
            f"RANSAC inliers: {result['inlier_count']}\n"
            f"Original landmarks placed: {len(auto_landmarks)}/14\n"
            f"Inlier ratio: {quality['inlier_ratio']:.1%}\n"
            f"Frame coverage: {quality['coverage_ratio']:.1%}\n"
            f"Median projection error: {median_text}\n"
            f"Quality: {quality['status'].replace('_', ' ').title()}\n"
            f"Warnings: {warning_text}\n"
            f"Confidence threshold: {result['confidence_threshold']:.2f}\n"
            f"Debug image: {output_path}\n"
            f"Debug JSON: {json_path}\n\n"
            "Drag any numbered landmark on the image to correct it, then calculate calibration."
        )

    def _on_auto_detection_failed(self, message):
        self.auto_detection_status_label.setText(f"Automatic detection failed: {message}")
        QMessageBox.critical(self, "Automatic Detection Failed", message)

    def _finish_auto_detection_run(self):
        self.btn_auto_detection.setText("Auto Detection")
        self.btn_auto_detection.setEnabled(self.frozen_frame is not None)
        self.btn_unlock.setEnabled(self.frozen_frame is not None)
        self.court_detection_worker = None

    # ------------------------------------------------------------------
    # CAMERA FEED
    # ------------------------------------------------------------------

    def _ensure_camera_connection(self):
        """Reuse the Configuration connection or reopen its active profile mode."""
        if self.usb.cap is not None and self.usb.cap.isOpened():
            self._update_camera_source_label()
            return True

        settings = None
        profile_name = None
        if self.config:
            profile_name = self.config.get_active_camera_profile()
            if profile_name:
                settings = self.config.get_camera_profiles().get(profile_name)
            if not settings:
                settings = self.config.get_usb_camera_config()

        settings = settings or {}
        camera_index = settings.get("camera_index", settings.get("device_index"))
        width = settings.get("resolution_width")
        height = settings.get("resolution_height")
        if camera_index is None:
            self.camera_source_label.setText("Camera: no saved index")
            return False

        connected = self.usb.connect(camera_index, width, height)
        if not connected:
            self.camera_source_label.setText(f"Camera {camera_index}: connection failed")
            return False

        self._update_camera_source_label(profile_name)
        return True

    def _update_camera_source_label(self, profile_name=None):
        if profile_name is None and self.config:
            profile_name = self.config.get_active_camera_profile()
        resolution = self.usb.get_resolution()
        index = self.usb.connected_index
        resolution_text = (
            f"{resolution[0]} x {resolution[1]}" if resolution else "unknown resolution"
        )
        profile_text = f" | Profile: {profile_name}" if profile_name else ""
        self.camera_source_label.setText(
            f"Camera index: {index} | {resolution_text}{profile_text}"
        )

    def update_frame(self):
        """Called by live-feed timer (only while NOT in marking mode)."""
        frame = self.usb.read()
        if frame is not None:
            self.current_frame = frame.copy()
            display_frame = self.current_frame
            if self.projection_calibration is not None:
                calibration = self.projection_calibration
                angle_delta = (
                    float(self.camera_angle) - calibration["init_angle"]
                )
                panned_rvec, panned_tvec = calculate_panned_extrinsics(
                    angle_delta,
                    calibration["rvec"],
                    calibration["tvec"],
                )
                display_frame = draw_extrinsic_court(
                    self.current_frame,
                    calibration["K"],
                    calibration["dist"],
                    panned_rvec,
                    panned_tvec,
                )
            elif self.loaded_detection_homography is not None:
                display_frame = draw_saved_court(
                    self.current_frame, self.loaded_detection_homography
                )
            self.show_frame(display_frame)

    def show_frame(self, frame):
        """Convert OpenCV BGR frame to QPixmap and display it."""
        display_frame = frame.copy()
        frame_h, frame_w = display_frame.shape[:2]
        resolution_text = f"{frame_w} x {frame_h}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(
            resolution_text, font, font_scale, thickness
        )
        cv2.rectangle(
            display_frame,
            (8, 8),
            (18 + text_w, 18 + text_h + baseline),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            display_frame,
            resolution_text,
            (13, 13 + text_h),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        self._update_camera_source_label()
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.set_letterboxed_pixmap(pixmap)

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
        base_frame = (
            self.auto_detection_overlay
            if self.auto_detection_overlay is not None
            else self.frozen_frame
        )
        display = base_frame.copy()
        for position, (pt_2d, pt_idx) in enumerate(
            zip(self.points_2d, self.point_indices)
        ):
            x, y = int(pt_2d[0]), int(pt_2d[1])
            selected = position == self.active_adjustment_position
            cv2.circle(display, (x, y), 5, (0, 0, 255), -1, cv2.LINE_AA)
            if selected:
                cv2.circle(display, (x, y), 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                display, f"#{pt_idx}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
            )
        return display

    def _refresh_adjusted_court_overlay(self, force=False):
        """Refit and redraw the court from the current editable landmarks."""
        if self.frozen_frame is None:
            return False
        if (
            self.detection_mode == "manual"
            and not force
            and self.adjusted_detection_homography is None
        ):
            return False
        if len(self.points_2d) < 4:
            self.adjusted_detection_homography = None
            original_homography = (
                self.auto_detection_result.get("homography")
                if self.auto_detection_result
                else None
            )
            self.auto_detection_overlay = (
                draw_saved_court(self.frozen_frame, original_homography)
                if original_homography is not None
                else self.frozen_frame.copy()
            )
            return False

        template_w, template_h = 919.0, 492.0
        frame_h, frame_w = self.frozen_frame.shape[:2]
        source_points = []
        destination_points = []
        for point_index, image_point in zip(self.point_indices, self.points_2d):
            world_x, _, world_z = (
                float(value) for value in self.points_3d_all[point_index]
            )
            source_points.append([
                (world_x + 14.0) * 100.0 * template_w / 2800.0,
                (7.5 - world_z) * 100.0 * template_h / 1500.0,
            ])
            destination_points.append([
                float(image_point[0]) * 1280.0 / frame_w,
                float(image_point[1]) * 720.0 / frame_h,
            ])

        # Give the handle being edited more influence while the other points
        # continue to anchor the global projective court shape.
        if (
            self.active_adjustment_position is not None
            and self.active_adjustment_position < len(source_points)
        ):
            selected_source = source_points[self.active_adjustment_position]
            selected_destination = destination_points[self.active_adjustment_position]
            for _ in range(7):
                source_points.append(list(selected_source))
                destination_points.append(list(selected_destination))

        homography, _ = cv2.findHomography(
            np.asarray(source_points, dtype=np.float64),
            np.asarray(destination_points, dtype=np.float64),
            method=0,
        )
        if homography is None or not np.isfinite(homography).all():
            return False
        if abs(homography[2, 2]) > 1e-12:
            homography /= homography[2, 2]

        self.adjusted_detection_homography = homography
        self.auto_detection_overlay = draw_saved_court(
            self.frozen_frame, homography
        )
        return True

    def preview_manual_court_overlay(self):
        """Preview a planar court fit without solving rvec or tvec."""
        if self.detection_mode != "manual" or len(self.points_2d) < 4:
            QMessageBox.information(
                self,
                "More Landmarks Required",
                "Mark at least four court landmarks before previewing the court overlay.",
            )
            return
        if not self._refresh_adjusted_court_overlay(force=True):
            QMessageBox.warning(
                self,
                "Overlay Preview Failed",
                "A court homography could not be estimated from the selected landmarks. Check their positions and distribution.",
            )
            return
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            "Temporary homography preview shown. Camera rvec and tvec have not been calculated."
        )

    # ------------------------------------------------------------------
    # POINT MARKING
    # ------------------------------------------------------------------

    def _set_detection_mode(self, mode):
        if mode == self.detection_mode:
            self._apply_detection_mode_ui()
            return
        self.detection_mode = mode
        self._apply_detection_mode_ui()
        if mode == "manual" and self.points_2d:
            missing = 14 - len(set(self.point_indices))
            self.click_status_label.setText(
                f"Kept {len(self.points_2d)} detected landmarks. "
                f"Select and mark the {missing} missing court point(s) manually."
            )

    def _apply_detection_mode_ui(self):
        automatic = self.detection_mode == "automatic"
        self.btn_mode_automatic.setChecked(automatic)
        self.btn_mode_manual.setChecked(not automatic)
        self.detection_group.setVisible(automatic)
        self.adjustment_group.setVisible(automatic)
        self.manual_group.setVisible(not automatic)
        self.court_diagram.setEnabled(
            self.is_marking_mode and not automatic
        )
        self.btn_auto_detection.setEnabled(
            self.is_marking_mode and automatic
        )
        self.btn_mode_automatic.setStyleSheet("")
        self.btn_mode_manual.setStyleSheet("")
        self.update_marked_points_display()

    def _clear_marked_points(self):
        self.points_2d.clear()
        self.points_3d.clear()
        self.point_indices.clear()
        self.point_sources.clear()
        self.position_undo_stack.clear()
        self.current_point_index = None
        self.active_adjustment_position = None
        self.dragged_point_position = None
        self.auto_detection_overlay = None
        self.auto_detection_result = None
        self.loaded_detection_homography = None
        self.adjusted_detection_homography = None
        self.court_diagram.reset_points()
        self.btn_calibrate.setEnabled(False)
        self.btn_remove_point.setEnabled(False)
        self._update_undo_button()
        self.update_marked_points_display()
        if self.frozen_frame is not None:
            self._redraw_frozen_frame()

    def _undo_last_manual_point(self):
        if self.detection_mode != "manual" or "manual" not in self.point_sources:
            return
        position = len(self.point_sources) - 1 - self.point_sources[::-1].index("manual")
        point_index = self.point_indices.pop(position)
        self.points_2d.pop(position)
        self.points_3d.pop(position)
        self.point_sources.pop(position)
        self.current_point_index = None
        self.active_adjustment_position = None
        self.court_diagram.restore_point(point_index)
        self.btn_calibrate.setEnabled(len(self.points_2d) >= 4)
        self.update_marked_points_display()
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            f"Removed the last marked point: Point #{point_index}."
        )

    def _clear_manual_points(self):
        if self.detection_mode != "manual" or "manual" not in self.point_sources:
            return
        answer = QMessageBox.question(
            self,
            "Clear Manual Points",
            "Clear all manually marked landmarks?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            manual_positions = [
                position for position, source in enumerate(self.point_sources)
                if source == "manual"
            ]
            for position in reversed(manual_positions):
                point_index = self.point_indices.pop(position)
                self.points_2d.pop(position)
                self.points_3d.pop(position)
                self.point_sources.pop(position)
                self.court_diagram.restore_point(point_index)
            self.current_point_index = None
            self.active_adjustment_position = None
            self.btn_calibrate.setEnabled(len(self.points_2d) >= 4)
            self.update_marked_points_display()
            self._refresh_adjusted_court_overlay()
            self._redraw_frozen_frame()
            self.click_status_label.setText(
                "Manual points cleared. Automatically detected landmarks were kept."
            )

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
    _POINT_DISPLAY_NAMES = [
        "Right baseline - top corner",
        "Right lane - top edge at baseline",
        "Right lane - bottom edge at baseline",
        "Right baseline - bottom corner",
        "Right free-throw line - top corner",
        "Right free-throw line - bottom corner",
        "Half-line - top end",
        "Half-line - bottom end",
        "Left free-throw line - top corner",
        "Left free-throw line - bottom corner",
        "Left baseline - top corner",
        "Left lane - top edge at baseline",
        "Left lane - bottom edge at baseline",
        "Left baseline - bottom corner",
    ]

    def on_point_selected(self, index):
        if not self.is_marking_mode:
            return
        self.current_point_index = int(index)
        self.court_diagram.select_point(self.current_point_index)
        point = self.points_3d_all[self.current_point_index]
        # Red border signals "waiting for click"
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 3px solid #e74c3c;"
        )
        self.click_status_label.setText(
            f"Waiting for image click: Point #{self.current_point_index} "
            f"({point[0]:g}, {point[1]:g}, {point[2]:g})"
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

    def _start_point_drag(self, image_label, x, y):
        if not self.is_marking_mode or not self.points_2d or self.frozen_frame is None:
            return False
        coords = self._frame_coords_from_label(image_label, x, y)
        if coords is None:
            return False

        label_scale = min(
            image_label.width() / self.frozen_frame.shape[1],
            image_label.height() / self.frozen_frame.shape[0],
        )
        selection_radius = max(10.0, 18.0 / max(label_scale, 1e-6))
        distances = [
            float(np.linalg.norm(np.asarray(point, dtype=float) - np.asarray(coords)))
            for point in self.points_2d
        ]
        nearest = int(np.argmin(distances))
        if distances[nearest] > selection_radius:
            return False

        self.dragged_point_position = nearest
        self.active_adjustment_position = nearest
        self.drag_start_point = list(self.points_2d[nearest])
        self.current_point_index = None
        self.btn_remove_point.setEnabled(True)
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            f"Selected Point #{self.point_indices[nearest]}. Drag to adjust or press "
            "Remove Selected Point."
        )
        return True

    def _drag_marked_point(self, image_label, x, y):
        if self.dragged_point_position is None:
            return False
        coords = self._frame_coords_from_label(image_label, x, y)
        if coords is None:
            return False
        self.points_2d[self.dragged_point_position] = [int(coords[0]), int(coords[1])]
        self.update_marked_points_display()
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()
        return True

    def _finish_point_drag(self):
        if self.dragged_point_position is None:
            return False
        position = self.dragged_point_position
        self.dragged_point_position = None
        point = self.points_2d[position]
        if self.drag_start_point is not None and point != self.drag_start_point:
            self.position_undo_stack.append({
                "point_index": int(self.point_indices[position]),
                "previous_pixel": list(self.drag_start_point),
            })
        self.drag_start_point = None
        self._update_undo_button()
        self.click_status_label.setText(
            f"Adjusted Point #{self.point_indices[position]} to ({point[0]}, {point[1]})."
        )
        return True

    def _project_original_landmarks(self, homography):
        """Project the original 14 PTZ landmarks through a DINOCalib homography."""
        if self.frozen_frame is None:
            return []

        frame_h, frame_w = self.frozen_frame.shape[:2]
        template_w, template_h = 919.0, 492.0
        coord_w, coord_h = 1280.0, 720.0
        projected_landmarks = []
        support_records = []
        if self.auto_detection_result:
            support_records = [
                record
                for record in self.auto_detection_result.get("point_records", [])
                if record.get("ransac_inlier") and record.get("image_pixel") is not None
            ]
        support_threshold_px = max(
            35.0, 0.025 * float(np.hypot(frame_w, frame_h))
        )
        support_threshold_cm = 35.0

        for index, world_point in enumerate(self.points_3d_all):
            world_x, _, world_z = (float(value) for value in world_point)
            dino_x_cm = (world_x + 14.0) * 100.0
            dino_y_cm = (7.5 - world_z) * 100.0
            template_point = np.array([
                dino_x_cm * template_w / 2800.0,
                dino_y_cm * template_h / 1500.0,
                1.0,
            ])
            projected = np.asarray(homography, dtype=float) @ template_point
            if not np.isfinite(projected).all() or abs(projected[2]) <= 1e-12:
                continue
            coord_x, coord_y = projected[:2] / projected[2]
            frame_x = float(coord_x * frame_w / coord_w)
            frame_y = float(coord_y * frame_h / coord_h)
            if 0 <= frame_x < frame_w and 0 <= frame_y < frame_h:
                nearest_support = None
                nearest_distance = None
                if support_records:
                    matching_support = []
                    for record in support_records:
                        court_point = record.get("court_point_dinocalib_cm")
                        if court_point is None:
                            matching_support.append(record)
                            continue
                        court_distance = float(np.linalg.norm(
                            np.asarray(court_point[:2], dtype=float)
                            - np.asarray([dino_x_cm, dino_y_cm], dtype=float)
                        ))
                        if court_distance <= support_threshold_cm:
                            matching_support.append(record)
                    if not matching_support:
                        continue
                    distances = [
                        float(np.linalg.norm(
                            np.asarray(record["image_pixel"], dtype=float)
                            - np.asarray([frame_x, frame_y], dtype=float)
                        ))
                        for record in matching_support
                    ]
                    support_position = int(np.argmin(distances))
                    nearest_distance = distances[support_position]
                    nearest_support = matching_support[support_position]
                    if nearest_distance > support_threshold_px:
                        continue
                elif self.auto_detection_result:
                    continue

                projected_landmarks.append({
                    "point_index": int(index),
                    "world_point_3d": world_point.astype(float).tolist(),
                    "dino_template_cm": [float(dino_x_cm), float(dino_y_cm)],
                    "image_pixel_2d": [float(frame_x), float(frame_y)],
                    "supporting_dino_point_index": (
                        None
                        if nearest_support is None
                        else int(nearest_support["point_index"])
                    ),
                    "support_distance_px": (
                        None if nearest_distance is None else float(nearest_distance)
                    ),
                })
        return projected_landmarks

    def _apply_auto_detected_landmarks(self, homography):
        landmarks = self._project_original_landmarks(homography)
        self.points_2d.clear()
        self.points_3d.clear()
        self.point_indices.clear()
        self.point_sources.clear()
        self.position_undo_stack.clear()
        self.drag_start_point = None
        self.court_diagram.reset_points()

        for landmark in landmarks:
            index = landmark["point_index"]
            pixel = landmark["image_pixel_2d"]
            self.points_2d.append([int(round(pixel[0])), int(round(pixel[1]))])
            self.points_3d.append(self.points_3d_all[index].astype(float).tolist())
            self.point_indices.append(index)
            self.point_sources.append("automatic")
            self.court_diagram.mark_point(index)

        self.active_adjustment_position = None
        self.update_marked_points_display()
        has_points = bool(self.points_2d)
        self._update_undo_button()
        self.btn_remove_point.setEnabled(False)
        self.btn_calibrate.setEnabled(
            len(self.points_2d) >= 4 and self.test_image_path is None
        )
        return landmarks

    def _record_marked_point(self, frame_x, frame_y):
        self.points_2d.append([frame_x, frame_y])
        self.points_3d.append(self.points_3d_all[self.current_point_index].tolist())
        self.point_indices.append(self.current_point_index)
        self.point_sources.append(
            "manual" if self.detection_mode == "manual" else "automatic"
        )
        self.active_adjustment_position = len(self.points_2d) - 1

        self.court_diagram.mark_point(self.current_point_index)
        self.update_marked_points_display()
        self.btn_remove_point.setEnabled(True)
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()

        self.current_point_index = None
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )
        self.click_status_label.setText(
            "Point recorded. Select another landmark on the court."
        )
        self.click_status_label.setStyleSheet(
            "background: #eafaf1; color: #27ae60; padding: 6px; "
            "border: 1px solid #27ae60; font-weight: bold;"
        )

        self._update_undo_button()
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
        position = (
            self.active_adjustment_position
            if self.active_adjustment_position is not None
            and self.active_adjustment_position < len(self.points_2d)
            else len(self.points_2d) - 1
        )
        last_pt = self.points_2d[position]
        previous_pixel = list(last_pt)
        last_pt[0] = int(np.clip(last_pt[0] + dx * step, 0, frame_w - 1))
        last_pt[1] = int(np.clip(last_pt[1] + dy * step, 0, frame_h - 1))
        if last_pt != previous_pixel:
            self.position_undo_stack.append({
                "point_index": int(self.point_indices[position]),
                "previous_pixel": previous_pixel,
            })
            self._update_undo_button()
        self.update_marked_points_display()
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            f"Adjusted Point #{self.point_indices[position]} to ({last_pt[0]}, {last_pt[1]})"
        )
        return True

    def keyPressEvent(self, event):
        if (
            hasattr(self, "guided_stack")
            and self.guided_stack.currentIndex() in (0, 2)
            and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
        ):
            if not event.isAutoRepeat() and not self.keyboard_pan_active:
                self.keyboard_pan_active = True
                if event.key() == Qt.Key.Key_Left:
                    self.pan_left()
                else:
                    self.pan_right()
            event.accept()
            return
        if self._handle_undo_shortcut(event):
            return
        if self._handle_fine_adjust_key(event):
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if (
            hasattr(self, "guided_stack")
            and self.guided_stack.currentIndex() in (0, 2)
            and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
        ):
            if not event.isAutoRepeat() and self.keyboard_pan_active:
                self.keyboard_pan_active = False
                self.stop_pan()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _handle_undo_shortcut(self, event):
        if event.matches(QKeySequence.StandardKey.Undo):
            if self.detection_mode == "manual":
                self._undo_last_manual_point()
            else:
                self.undo_position_change()
            return True
        return False

    def on_image_click(self, x, y):
        self._handle_image_label_click(self.video_label, x, y)

    def update_marked_points_display(self):
        has_points = bool(self.points_2d)
        if hasattr(self, "btn_undo_manual_point"):
            self.btn_undo_manual_point.setEnabled(
                "manual" in self.point_sources and self.detection_mode == "manual"
            )
            self.btn_clear_manual_points.setEnabled(
                "manual" in self.point_sources and self.detection_mode == "manual"
            )
            self.btn_preview_manual_overlay.setEnabled(
                len(self.points_2d) >= 4
                and self.detection_mode == "manual"
                and self.is_marking_mode
            )
        if not self.points_2d:
            self.marked_points_display.setText("0 / 14 points marked")
            return
        automatic_count = self.point_sources.count("automatic")
        manual_count = self.point_sources.count("manual")
        saved_count = self.point_sources.count("saved")
        source_counts = []
        if automatic_count:
            source_counts.append(f"{automatic_count} automatic")
        if manual_count:
            source_counts.append(f"{manual_count} manual")
        if saved_count:
            source_counts.append(f"{saved_count} saved")
        count_details = f" ({', '.join(source_counts)})" if source_counts else ""
        lines = [
            f"{len(self.points_2d)} / 14 points marked{count_details}", ""
        ]
        marked_points = sorted(
            zip(self.point_indices, self.points_2d, self.point_sources),
            key=lambda item: item[0],
        )
        for point_index, pixel, source in marked_points:
            name = self._POINT_DISPLAY_NAMES[point_index]
            source_label = {
                "automatic": "Auto",
                "manual": "Manual",
                "saved": "Saved",
            }.get(source, source.title())
            lines.append(
                f"#{point_index} [{source_label}] {name} -> "
                f"({pixel[0]:.0f}, {pixel[1]:.0f})"
            )
        self.marked_points_display.setText("\n".join(lines))

    def _update_undo_button(self):
        self.btn_clear_last.setEnabled(bool(self.position_undo_stack))

    def remove_selected_point(self):
        position = self.active_adjustment_position
        if position is None or position >= len(self.points_2d):
            return

        point_index = self.point_indices[position]
        self.points_2d.pop(position)
        self.points_3d.pop(position)
        self.point_indices.pop(position)
        self.point_sources.pop(position)
        self.position_undo_stack = [
            change
            for change in self.position_undo_stack
            if change["point_index"] != point_index
        ]
        self.dragged_point_position = None
        self.drag_start_point = None
        self.active_adjustment_position = None
        self.court_diagram.restore_point(point_index)
        self.update_marked_points_display()
        self._update_undo_button()
        self.btn_remove_point.setEnabled(False)
        self.btn_calibrate.setEnabled(
            len(self.points_2d) >= 4 and self.test_image_path is None
        )
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()
        self.click_status_label.setText(
            f"Removed Point #{point_index}. Select it on the court diagram to mark it again."
        )

    def undo_position_change(self):
        if not self.position_undo_stack:
            return

        change = self.position_undo_stack.pop()
        point_index = change["point_index"]
        if point_index not in self.point_indices:
            self._update_undo_button()
            return

        position = self.point_indices.index(point_index)
        self.points_2d[position] = list(change["previous_pixel"])
        self.active_adjustment_position = position
        self.update_marked_points_display()
        self._refresh_adjusted_court_overlay()
        self._redraw_frozen_frame()
        self._update_undo_button()
        point = self.points_2d[position]
        self.click_status_label.setText(
            f"Restored Point #{point_index} to ({point[0]}, {point[1]})."
        )

    # ------------------------------------------------------------------
    # CALIBRATION
    # ------------------------------------------------------------------

    def _confirm_outlier_errors(self, errors):
        errors = np.asarray(errors, dtype=float).reshape(-1)
        outlier_positions = np.flatnonzero(
            errors > self.OUTLIER_ERROR_THRESHOLD_PX
        )
        if not len(outlier_positions):
            return True

        ordered = sorted(
            outlier_positions,
            key=lambda position: errors[position],
            reverse=True,
        )
        lines = []
        for position in ordered[:8]:
            point_index = self.point_indices[position]
            point_name = self._POINT_DISPLAY_NAMES[point_index]
            lines.append(
                f"Point #{point_index}: {point_name} - "
                f"{errors[position]:.2f} px"
            )
        if len(ordered) > 8:
            lines.append(f"...and {len(ordered) - 8} more")

        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Landmark Outliers Detected")
        dialog.setText(
            f"{len(ordered)} landmark(s) exceed "
            f"{self.OUTLIER_ERROR_THRESHOLD_PX:.0f} px reprojection error."
        )
        dialog.setInformativeText(
            "\n".join(lines)
            + "\n\nReview inaccurate clicks before saving when possible. "
            "No points will be removed automatically."
        )
        continue_button = dialog.addButton(
            "Continue and Save", QMessageBox.ButtonRole.AcceptRole
        )
        return_button = dialog.addButton(
            "Return to Adjust", QMessageBox.ButtonRole.RejectRole
        )
        dialog.setDefaultButton(return_button)
        dialog.exec()
        if dialog.clickedButton() is continue_button:
            return True

        worst_position = ordered[0]
        worst_index = self.point_indices[worst_position]
        self.active_adjustment_position = worst_position
        self.dragged_point_position = worst_position
        self.btn_remove_point.setEnabled(True)
        self.click_status_label.setText(
            f"Review Point #{worst_index}: "
            f"{self._POINT_DISPLAY_NAMES[worst_index]} "
            f"({errors[worst_position]:.2f} px error)."
        )
        self._redraw_frozen_frame()
        return False

    def load_intrinsic_params(self):
        os.makedirs("calibration_data", exist_ok=True)
        try:
            matrix_path = "calibration_data/camera_matrix.npy"
            dist_path = "calibration_data/dist_coeffs.npy"
            size_path = "calibration_data/image_size.npy"
            source = "legacy global calibration"
            active_profile = None

            if self.config:
                active_profile = self.config.get_active_camera_profile()
                intrinsic = self.config.get_profile_intrinsic(active_profile)
                if intrinsic:
                    matrix_path = intrinsic.get("camera_matrix_file")
                    dist_path = intrinsic.get("dist_coeffs_file")
                    size_path = intrinsic.get("image_size_file")
                    if not matrix_path or not dist_path:
                        raise ValueError(
                            f'Profile "{active_profile}" has incomplete intrinsic file paths'
                        )
                    source = f'camera profile "{active_profile}"'
                    self.intrinsic_profile_name = active_profile

            self.K = np.load(matrix_path)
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
            self.dist = np.load(dist_path)
            # self.dist = np.array([
            #     [
            #     -0.15805191440342534,
            #     0.1501661011780896,
            #     0.001764076417059859,
            #     0.00034694855883550394,
            #     -0.053992393242866955
            #     ]
            # ], dtype=np.float32)
            self.intrinsic_image_size = None
            if size_path and os.path.exists(size_path):
                loaded_size = np.asarray(np.load(size_path)).reshape(-1)
                if loaded_size.size >= 2:
                    self.intrinsic_image_size = (
                        int(loaded_size[0]), int(loaded_size[1])
                    )

            live_size = self.usb.get_resolution()
            if (
                live_size is not None
                and self.intrinsic_image_size is not None
                and tuple(live_size) != self.intrinsic_image_size
            ):
                raise ValueError(
                    f"Intrinsic calibration is {self.intrinsic_image_size[0]}x"
                    f"{self.intrinsic_image_size[1]}, but the live camera is "
                    f"{live_size[0]}x{live_size[1]}"
                )

            self.intrinsic_source = source
            size_text = (
                f" | {self.intrinsic_image_size[0]}x{self.intrinsic_image_size[1]}"
                if self.intrinsic_image_size else ""
            )
            print(f"✓ Intrinsic parameters loaded from {source}")
            self.intrinsic_status_label.setText(
                f"✅ Intrinsics loaded from {source}{size_text}"
            )
            self.intrinsic_status_label.setStyleSheet(
                "color: #27ae60; font-weight: bold; padding: 4px;"
            )
        except Exception as e:
            self.K    = None
            self.dist = None
            self.intrinsic_image_size = None
            self.intrinsic_source = None
            self.intrinsic_profile_name = None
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
                f"Could not load compatible intrinsic parameters.\n\n"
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

            if not self._confirm_outlier_errors(errors):
                return

            saved_path = self.save_calibration()
            if not saved_path:
                return
            self.projection_calibration = {
                "K": np.asarray(self.K, dtype=float).reshape(3, 3),
                "dist": np.asarray(self.dist, dtype=float),
                "rvec": np.asarray(self.rvec, dtype=float).reshape(3, 1),
                "tvec": np.asarray(self.tvec, dtype=float).reshape(3, 1),
                "init_angle": float(self.camera_angle),
                "image_size": (
                    list(self.intrinsic_image_size)
                    if self.intrinsic_image_size is not None
                    else None
                ),
            }
            self.projection_calibration_path = str(saved_path)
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

        target_profile_name = None
        if self.config:
            profiles = self.config.get_camera_profiles()
            if profiles:
                profile_names = sorted(profiles, key=str.lower)
                active_name = self.config.get_active_camera_profile()
                current_index = (
                    profile_names.index(active_name)
                    if active_name in profile_names
                    else 0
                )
                target_profile_name, accepted = QInputDialog.getItem(
                    self,
                    "Save Extrinsic Calibration",
                    "Save calibration results to profile:",
                    profile_names,
                    current_index,
                    False,
                )
                if not accepted:
                    return
                if (
                    self.intrinsic_profile_name
                    and target_profile_name != self.intrinsic_profile_name
                ):
                    QMessageBox.warning(
                        self,
                        "Camera Profile Mismatch",
                        f'This calibration used intrinsic parameters from profile '
                        f'"{self.intrinsic_profile_name}". Save it to that same profile, '
                        "or reopen Extrinsic Calibration after selecting the other profile.",
                    )
                    return

        calibration_time = datetime.now()
        safe_calibration_name = calibration_time.strftime("%Y-%m-%d_%H-%M-%S")
        if target_profile_name:
            safe_profile_name = re.sub(
                r"[^A-Za-z0-9._-]+", "_", target_profile_name
            ).strip("._") or "profile"
            output_dir = (
                Path("calibration_data")
                / "profiles"
                / safe_profile_name
                / "extrinsic"
            )
        else:
            output_dir = Path("calibration_data")
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"{safe_calibration_name}.json"
        source_frame_path = output_dir / f"{safe_calibration_name}_frame.jpg"
        preview_path = output_dir / f"{safe_calibration_name}_preview.jpg"

        suffix = 2
        while filename.exists():
            unique_name = f"{safe_calibration_name}_{suffix}"
            filename = output_dir / f"{unique_name}.json"
            source_frame_path = output_dir / f"{unique_name}_frame.jpg"
            preview_path = output_dir / f"{unique_name}_preview.jpg"
            suffix += 1
        safe_calibration_name = filename.stem

        pts3d = np.asarray(self.points_3d, dtype=np.float32)
        pts2d = np.asarray(self.points_2d, dtype=np.float32)
        projected, _ = cv2.projectPoints(
            pts3d, self.rvec, self.tvec, self.K, self.dist
        )
        projected = projected.reshape(-1, 2)
        errors = np.linalg.norm(pts2d - projected, axis=1)

        correspondences = []
        for point_index, source, world_point, clicked_pixel, projected_pixel, error in zip(
            self.point_indices, self.point_sources, pts3d, pts2d, projected, errors
        ):
            correspondences.append({
                "point_index": int(point_index),
                "source": str(source),
                "world_point_3d": [float(value) for value in world_point],
                "clicked_pixel_2d": [float(value) for value in clicked_pixel],
                "projected_pixel_2d": [float(value) for value in projected_pixel],
                "reprojection_error_px": float(error),
                "is_outlier": bool(error > self.OUTLIER_ERROR_THRESHOLD_PX),
            })

        info = {
            "K":             self.K.tolist(),
            "dist":          self.dist.tolist(),
            "rvec":          self.rvec.tolist(),
            "tvec":          self.tvec.tolist(),
            "init_angle":    self.camera_angle,
            "num_points":    len(self.points_2d),
            "point_indices": self.point_indices,
            "point_sources": self.point_sources,
            "points_3d": pts3d.tolist(),
            "points_2d": pts2d.tolist(),
            "projected_points_2d": projected.tolist(),
            "reprojection_errors": errors.tolist(),
            "mean_reprojection_error": float(np.mean(errors)),
            "outlier_error_threshold_px": self.OUTLIER_ERROR_THRESHOLD_PX,
            "outlier_point_indices": [
                int(point_index)
                for point_index, error in zip(self.point_indices, errors)
                if error > self.OUTLIER_ERROR_THRESHOLD_PX
            ],
            "point_correspondences": correspondences,
        }
        if self.intrinsic_image_size is not None:
            info["image_size"] = list(self.intrinsic_image_size)
        if self.intrinsic_source:
            info["intrinsic_source"] = self.intrinsic_source
        if self.adjusted_detection_homography is not None:
            info["auto_detection_adjusted_homography"] = (
                self.adjusted_detection_homography.tolist()
            )
        if target_profile_name:
            info["camera_profile"] = target_profile_name
            info["calibration_name"] = safe_calibration_name
            info["created_at"] = calibration_time.isoformat()
        if self.readjusted_from_path:
            info["modified"] = True
            info["modified_from"] = self.readjusted_from_path
            info["modification_note"] = (
                "Landmark points readjusted from a saved extrinsic calibration."
            )

        preview_frame = self._create_verification_frame()
        if self.frozen_frame is not None:
            if not cv2.imwrite(str(source_frame_path), self.frozen_frame):
                raise RuntimeError("Could not save the calibration source frame")
            info["source_frame"] = source_frame_path.as_posix()
        if preview_frame is not None:
            if not cv2.imwrite(str(preview_path), preview_frame):
                raise RuntimeError("Could not save the calibration preview image")
            info["preview_image"] = preview_path.as_posix()

        with open(filename, "w") as f:
            json.dump(info, f, indent=2)

        if target_profile_name and self.config:
            metadata = {
                "created_at": calibration_time.isoformat(),
                "mean_reprojection_error": float(np.mean(errors)),
                "num_points": len(self.points_2d),
                "init_angle": float(self.camera_angle),
                "image_size": (
                    list(self.intrinsic_image_size)
                    if self.intrinsic_image_size is not None
                    else None
                ),
                "intrinsic_source": self.intrinsic_source,
                "source_frame": info.get("source_frame"),
                "preview_image": info.get("preview_image"),
                "outlier_error_threshold_px": self.OUTLIER_ERROR_THRESHOLD_PX,
                "outlier_point_indices": info["outlier_point_indices"],
            }
            if self.readjusted_from_path:
                metadata.update({
                    "modified": True,
                    "modified_from": self.readjusted_from_path,
                    "modification_note": info["modification_note"],
                })
            if not self.config.register_profile_extrinsic(
                target_profile_name,
                safe_calibration_name,
                filename.as_posix(),
                metadata,
            ):
                raise RuntimeError("Could not update the camera profile")

            QMessageBox.information(
                self,
                "Extrinsic Calibration Saved",
                f'Calibration "{safe_calibration_name}" was saved to profile '
                f'"{target_profile_name}" and set as its active calibration.',
            )

        print(f"✓ Calibration saved to {filename}")
        return str(filename)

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

    def _create_verification_frame(self):
        if self.frozen_frame is None:
            return None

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

        return vis_frame

    def visualize_results(self):
        """Show the saved calibration reprojection on its frozen frame."""
        vis_frame = self._create_verification_frame()
        if vis_frame is None:
            return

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

    def open_ptz_control(self):
        """Open Controls directly; hideEvent performs worker/timer cleanup."""
        self._unlock_angle_for_exit()
        if self.go_control_callback:
            self.go_control_callback()
        elif self.go_back_callback:
            self.go_back_callback()

    def open_saved_test_page(self):
        """Open the profile's saved-calibration browser from the final step."""
        if self.projection_calibration is not None:
            self.stop_extrinsic_projection_test()
        self._unlock_angle_for_exit()
        self._cleanup_live_ptz()
        if self.go_saved_test_callback:
            self.go_saved_test_callback()

    def go_back(self):
        was_locked = self.frozen_frame is not None or self.is_marking_mode
        if self.projection_calibration is not None:
            self.stop_extrinsic_projection_test()
        self._cleanup_live_ptz()
        if (was_locked or self.calibration_completed) and self.go_control_callback:
            self._unlock_angle_for_exit()
            QMessageBox.information(
                self,
                (
                    "Extrinsic Calibration Complete"
                    if self.calibration_completed
                    else "Calibration Cancelled"
                ),
                (
                    "Camera position is unlocked.\n\nReturning to the Control page."
                    if self.calibration_completed
                    else
                    "The locked camera position has been released and the "
                    "unfinished calibration points have been cleared.\n\n"
                    "Returning to the Control page."
                ),
            )
            self.go_control_callback()
            return
        if self.go_back_callback:
            self.go_back_callback()

    def _unlock_angle_for_exit(self):
        self.is_marking_mode = False
        self.frozen_frame = None
        self.test_image_path = None
        self.current_point_index = None
        self.dragged_point_position = None
        self.active_adjustment_position = None
        self.drag_start_point = None
        self.position_undo_stack.clear()
        self.points_2d.clear()
        self.points_3d.clear()
        self.point_indices.clear()
        self.point_sources.clear()
        self.auto_detection_overlay = None
        self.auto_detection_result = None
        self.loaded_detection_homography = None
        self.adjusted_detection_homography = None
        self.court_diagram.reset_points()
        self.court_diagram.setEnabled(False)
        if self.large_marking_dialog is not None:
            self.large_marking_dialog.close()
            self.large_marking_dialog = None
        self.btn_pan_left.setEnabled(True)
        self.btn_pan_right.setEnabled(True)
        self.btn_center.setEnabled(True)
        self.btn_fast_left_view.setEnabled(True)
        self.btn_fast_right_view.setEnabled(True)
        self.btn_lock_position.setEnabled(True)
        self.btn_lock_position.setText("🔒 Lock Position & Start Calibration")
        apply_button_role(self.btn_lock_position)
        self.btn_unlock.setEnabled(False)
        self.btn_large_view.setEnabled(False)
        self.btn_auto_detection.setEnabled(False)
        self.btn_clear_last.setEnabled(False)
        self.btn_remove_point.setEnabled(False)
        self.btn_calibrate.setEnabled(False)

    def _cleanup_live_ptz(self):
        if self.keyboard_pan_active:
            self.keyboard_pan_active = False
            self.stop_pan()
        if hasattr(self, "timer") and self.timer.isActive():
            self.timer.stop()
        if hasattr(self, "query_timer") and self.query_timer.isActive():
            self.query_timer.stop()
        if (
            self.court_detection_worker is not None
            and self.court_detection_worker.isRunning()
        ):
            self.court_detection_worker.requestInterruption()
            self.court_detection_worker.wait()
        if self.receive_worker is not None:
            self.receive_worker.stop()
            self.receive_worker = None

    def hideEvent(self, event):
        if self.projection_calibration is not None:
            self.stop_extrinsic_projection_test()
        self._cleanup_live_ptz()
        super().hideEvent(event)

    def closeEvent(self, event):
        """Clean up all timers and workers on close."""
        self._cleanup_live_ptz()
        super().closeEvent(event)
