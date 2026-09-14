# pages/intrinsic_calibration_page.py
import os
import glob
import json
import re
import shutil
from datetime import datetime
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QGridLayout, QMessageBox,
    QSpinBox, QFormLayout, QInputDialog, QStackedWidget
)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap, QFont
from pathlib import Path


class IntrinsicCalibrationPage(QWidget):
    """
    Intrinsic Calibration Page

    Supports custom chessboard sizes via UI spinboxes.
    Default is 7x6 (columns x rows).
    """

    def __init__(
        self,
        usb_controller,
        config_manager=None,
        go_back_callback=None,
        go_extrinsic_callback=None,
        go_control_callback=None,
    ):
        super().__init__()
        self.usb = usb_controller
        self.config = config_manager
        self.go_back_callback = go_back_callback
        self.go_extrinsic_callback = go_extrinsic_callback
        self.go_control_callback = go_control_callback
        self.profile_name = (
            self.config.get_active_camera_profile() if self.config else None
        )

        # ================= FILE STORAGE =================
        if self.profile_name:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", self.profile_name).strip("._")
            self.profile_dir = Path("calibration_data") / "profiles" / (safe_name or "profile")
            self.snapshot_dir = self.profile_dir / "snapshots"
        else:
            self.profile_dir = None
            self.snapshot_dir = Path("./snapshot")
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.counter = 0

        # ================= STATE =================
        self.captured_images = []
        self.detection_frame = None
        self.is_calibrating = False

        # ================= TIMER =================
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.build_ui()
        self.load_existing_snapshots()
        self.timer.start(33)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(18, 14, 18, 14)
        main_layout.setSpacing(10)

        page_title = QLabel("Intrinsic Calibration")
        page_title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        main_layout.addWidget(page_title)

        profile_text = (
            f"Active Camera Profile: {self.profile_name}"
            if self.profile_name
            else "Active Camera Profile: None (legacy global calibration)"
        )
        self.profile_status_label = QLabel(profile_text)
        self.profile_status_label.setStyleSheet(
            "background:#1a5276; color:white; padding:7px; font-weight:bold;"
        )
        self.profile_status_label.setWordWrap(True)

        self.video_label = QLabel("Camera Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background:black; color:white;")
        self.video_label.setMinimumSize(480, 270)

        body_layout = QHBoxLayout()
        body_layout.setSpacing(14)

        # ===== STEP NAVIGATION =====
        step_panel = QWidget()
        step_panel.setFixedWidth(260)
        step_layout = QVBoxLayout(step_panel)
        step_layout.setContentsMargins(0, 0, 0, 0)
        step_layout.setSpacing(8)

        self.step_buttons = []
        step_names = (
            "Step 1: Chessboard and Overlay",
            "Step 2: Capture and Calculate",
        )
        for index, text in enumerate(step_names):
            button = QPushButton(text)
            button.setMinimumHeight(64)
            button.clicked.connect(lambda checked=False, i=index: self.set_step(i))
            self.step_buttons.append(button)
            step_layout.addWidget(button)
        step_layout.addStretch()

        # ===== SHARED CAMERA PREVIEW =====
        work_panel = QWidget()
        work_layout = QVBoxLayout(work_panel)
        work_layout.setContentsMargins(0, 0, 0, 0)
        work_layout.setSpacing(8)
        work_layout.addWidget(self.profile_status_label)

        self.step_stack = QStackedWidget()

        # Chessboard size settings
        settings_group = QGroupBox("Chessboard Settings")
        settings_layout = QFormLayout()
        
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(3, 20)
        self.spin_cols.setValue(7)
        self.spin_cols.setToolTip("Number of inner corners (width)")
        
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(3, 20)
        self.spin_rows.setValue(6)
        self.spin_rows.setToolTip("Number of inner corners (height)")
        
        settings_layout.addRow("Columns (width):", self.spin_cols)
        settings_layout.addRow("Rows (height):", self.spin_rows)
        settings_group.setLayout(settings_layout)

        self.btn_detect = QPushButton("Detect Chessboard (SPACE)")
        self.btn_detect.setStyleSheet("padding: 10px; font-weight: bold;")
        self.btn_detect.clicked.connect(self.detect_chessboard)

        self.btn_clear_all = QPushButton("Clear All Snapshots")
        self.btn_clear_all.setStyleSheet("padding: 10px; background-color: #e67e22; color: white; font-weight: bold;")
        self.btn_clear_all.clicked.connect(self.clear_all_snapshots)

        # Step 1: configure the board and verify live detection.
        step_one = QWidget()
        step_one_layout = QVBoxLayout(step_one)
        step_one_help = QLabel(
            "Enter the number of inner chessboard corners and confirm that the "
            "full pattern is detected automatically in the live camera feed."
        )
        step_one_help.setWordWrap(True)
        step_one_help.setStyleSheet("background:#2c3e50; color:white; padding:10px;")
        step_one_layout.addWidget(step_one_help)
        step_one_layout.addWidget(settings_group)
        step_one_layout.addStretch()

        # Step 2: capture, review, and calculate calibration.
        step_two = QWidget()
        step_two_layout = QVBoxLayout(step_two)
        step_two_help = QLabel(
            "Move the chessboard through different positions and angles. Press SPACE "
            "or use the button to detect and save each clear view."
        )
        step_two_help.setWordWrap(True)
        step_two_help.setStyleSheet("background:#2c3e50; color:white; padding:10px;")
        step_two_layout.addWidget(step_two_help)

        capture_actions = QHBoxLayout()
        capture_actions.addWidget(self.btn_detect, 2)
        capture_actions.addWidget(self.btn_clear_all, 1)
        step_two_layout.addLayout(capture_actions)

        self.counter_label = QLabel("Images captured: 0")
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setStyleSheet("padding: 5px; font-size: 14px; font-weight: bold;")
        step_two_layout.addWidget(self.counter_label)

        scroll = QScrollArea()
        scroll_content = QWidget()
        self.thumbnail_layout = QGridLayout(scroll_content)
        self.thumbnail_layout.setSpacing(10)
        scroll.setWidget(scroll_content)
        scroll.setWidgetResizable(True)
        step_two_layout.addWidget(scroll, 1)

        self.calibration_summary_label = QLabel()
        self.calibration_summary_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.calibration_summary_label.setStyleSheet(
            "padding:8px; font-size:13px; font-weight:bold; border:1px solid #3498db;"
        )

        self.btn_calibrate = QPushButton("Calculate Calibration")
        self.btn_calibrate.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 12px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.btn_calibrate.clicked.connect(self.calculate_calibration)
        self.btn_calibrate.setEnabled(False)

        step_two_layout.addWidget(self.calibration_summary_label)
        step_two_layout.addWidget(self.btn_calibrate)

        completion_actions = QHBoxLayout()
        self.btn_go_extrinsic = QPushButton("Continue to Extrinsic Calibration")
        self.btn_go_control = QPushButton("Open PTZ Control")
        self.btn_go_extrinsic.clicked.connect(self.go_to_extrinsic)
        self.btn_go_control.clicked.connect(self.go_to_control)
        self.btn_go_extrinsic.setEnabled(False)
        self.btn_go_control.setEnabled(False)
        completion_actions.addWidget(self.btn_go_extrinsic)
        completion_actions.addWidget(self.btn_go_control)
        step_two_layout.addLayout(completion_actions)

        self.step_stack.addWidget(step_one)
        self.step_stack.addWidget(step_two)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)
        content_layout.addWidget(self.video_label, 3)
        content_layout.addWidget(self.step_stack, 2)
        work_layout.addLayout(content_layout, 1)

        body_layout.addWidget(step_panel)
        body_layout.addWidget(work_panel, 1)
        main_layout.addLayout(body_layout, 1)

        navigation = QHBoxLayout()
        self.btn_previous = QPushButton("Previous")
        self.btn_previous.clicked.connect(self.previous_step)
        self.btn_next = QPushButton("Next")
        self.btn_next.setStyleSheet(
            "background:#3498db; color:white; padding:10px; font-weight:bold;"
        )
        self.btn_next.clicked.connect(self.next_step)

        navigation.addStretch()
        navigation.addWidget(self.btn_previous)
        navigation.addWidget(self.btn_next)
        main_layout.addLayout(navigation)

        self.installEventFilter(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.spin_cols.valueChanged.connect(self.refresh_step_state)
        self.spin_rows.valueChanged.connect(self.refresh_step_state)
        self.set_step(0)

    def set_step(self, index):
        index = max(0, min(index, self.step_stack.count() - 1))
        self.step_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.step_buttons):
            if button_index == index:
                button.setStyleSheet(
                    "background:#3498db; color:white; padding:10px; font-weight:bold; text-align:left;"
                )
            else:
                button.setStyleSheet(
                    "background:#7f8c8d; color:white; padding:10px; text-align:left;"
                )
        self.btn_previous.setEnabled(index > 0)
        self.btn_next.setVisible(index < self.step_stack.count() - 1)
        self.refresh_step_state()

    def next_step(self):
        self.set_step(self.step_stack.currentIndex() + 1)

    def previous_step(self):
        self.set_step(self.step_stack.currentIndex() - 1)

    def refresh_step_state(self):
        count = len(self.captured_images)
        self.counter_label.setText(f"Images captured: {count}")
        self.calibration_summary_label.setText(
            f"Chessboard: {self.spin_cols.value()} x {self.spin_rows.value()} inner corners\n"
            f"Snapshots ready: {count}"
        )
        self.btn_calibrate.setEnabled(count > 0)

    # ------------------------------------------------------------------
    # EVENTS
    # ------------------------------------------------------------------

    def eventFilter(self, obj, event):
        if event.type() == event.Type.KeyPress:
            if (
                event.key() == Qt.Key.Key_Space
                and self.step_stack.currentIndex() == 1
            ):
                self.detect_chessboard()
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------
    # CAMERA
    # ------------------------------------------------------------------

    def update_frame(self):
        if self.is_calibrating:
            return
        frame = self.usb.read()
        if frame is not None:
            cols = self.spin_cols.value()
            rows = self.spin_rows.value()
            chessboard_size = (cols, rows)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

            if ret:
                frame_with_corners = frame.copy()
                cv2.drawChessboardCorners(
                    frame_with_corners, chessboard_size, corners, ret
                )
                cv2.rectangle(
                    frame_with_corners,
                    (0, 0),
                    (frame_with_corners.shape[1] - 1, frame_with_corners.shape[0] - 1),
                    (0, 255, 0),
                    5,
                )
                cv2.putText(
                    frame_with_corners,
                    "CHESSBOARD DETECTED",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                self.display_frame(frame_with_corners)
            else:
                self.display_frame(frame)

    def display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio
        )
        self.video_label.setPixmap(pixmap)

    # ------------------------------------------------------------------
    # CAPTURE
    # ------------------------------------------------------------------

    def detect_chessboard(self):
        frame = self.usb.read()
        if frame is None:
            return

        # Get current chessboard size from spinboxes
        cols = self.spin_cols.value()
        rows = self.spin_rows.value()
        chessboard_size = (cols, rows)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

        if ret:
            drawn = frame.copy()
            cv2.drawChessboardCorners(drawn, chessboard_size, corners, ret)
            self.display_frame(drawn)

            reply = QMessageBox.question(
                self,
                "Chessboard Detected",
                f"Save this image?\n({cols}x{rows} chessboard)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.Yes:
                self.save_snapshot(frame)
        else:
            QMessageBox.warning(
                self, 
                "Detection Failed", 
                f"Chessboard not found.\nLooking for {cols}x{rows} pattern."
            )

    def save_snapshot(self, frame):
        filename = self.snapshot_dir / f"snapshot_{self.counter:03d}.jpg"
        cv2.imwrite(str(filename), frame)

        self.captured_images.append(filename)
        self.counter += 1

        self.add_thumbnail(filename)
        self.refresh_step_state()

    def add_thumbnail(self, filepath):
        img = cv2.imread(str(filepath))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (120, 90))

        h, w, _ = img.shape
        qimg = QImage(img.data, w, h, w * 3, QImage.Format.Format_RGB888)
        
        # Create container widget for thumbnail + buttons
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(2, 2, 2, 2)
        container_layout.setSpacing(2)
        
        # Image label (clickable)
        img_label = QLabel()
        img_label.setPixmap(QPixmap.fromImage(qimg))
        img_label.setStyleSheet("border: 2px solid #3498db;")
        img_label.mousePressEvent = lambda event: self.preview_image(filepath)
        img_label.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # Button container
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(2)
        
        # Preview button
        preview_btn = QPushButton("👁 View")
        preview_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 3px;
                font-size: 9px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        preview_btn.clicked.connect(lambda: self.preview_image(filepath))
        
        # Delete button
        delete_btn = QPushButton("🗑")
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                padding: 3px;
                font-size: 9px;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        delete_btn.clicked.connect(lambda: self.delete_snapshot(filepath, container))
        
        btn_layout.addWidget(preview_btn)
        btn_layout.addWidget(delete_btn)
        
        container_layout.addWidget(img_label)
        container_layout.addWidget(btn_container)

        idx = len(self.captured_images) - 1
        self.thumbnail_layout.addWidget(container, idx // 3, idx % 3)

    def load_existing_snapshots(self):
        files = sorted(glob.glob(str(self.snapshot_dir / "*.jpg")))
        for f in files:
            filepath = Path(f)
            self.captured_images.append(filepath)
            self.add_thumbnail_rebuild(filepath)  # Use rebuild method to avoid issues

        self.counter = len(self.captured_images)
        self.refresh_step_state()

    def preview_image(self, filepath):
        """Show full-size preview of image with detected corners"""
        from PyQt6.QtWidgets import QDialog
        
        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Preview: {filepath.name}")
        dialog.setModal(True)
        dialog.resize(800, 600)
        
        layout = QVBoxLayout(dialog)
        
        # Load image
        img = cv2.imread(str(filepath))
        
        # Try to detect chessboard
        cols = self.spin_cols.value()
        rows = self.spin_rows.value()
        chessboard_size = (cols, rows)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
        
        # Info label
        if ret:
            info_text = f"✓ Chessboard detected ({cols}x{rows})\n{len(corners)} corners found"
            info_color = "#27ae60"
            
            # Draw corners
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(img, chessboard_size, corners2, ret)
        else:
            info_text = f"✗ Chessboard not detected\nLooking for {cols}x{rows} pattern"
            info_color = "#e74c3c"
        
        info_label = QLabel(info_text)
        info_label.setStyleSheet(f"background:{info_color}; color:white; padding:10px; font-weight:bold;")
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Display image
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape
        qimg = QImage(img_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        
        img_label = QLabel()
        pixmap = QPixmap.fromImage(qimg)
        scaled_pixmap = pixmap.scaled(780, 500, Qt.AspectRatioMode.KeepAspectRatio, 
                                       Qt.TransformationMode.SmoothTransformation)
        img_label.setPixmap(scaled_pixmap)
        img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Scroll area for large images
        scroll = QScrollArea()
        scroll.setWidget(img_label)
        scroll.setWidgetResizable(True)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.close)
        
        layout.addWidget(info_label)
        layout.addWidget(scroll)
        layout.addWidget(close_btn)
        
        dialog.exec()

    def delete_snapshot(self, filepath, container_widget):
        """Delete a specific snapshot image"""
        reply = QMessageBox.question(
            self,
            "Delete Image",
            f"Delete {filepath.name}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # Remove from filesystem
            filepath.unlink(missing_ok=True)
            
            # Remove from list
            if filepath in self.captured_images:
                self.captured_images.remove(filepath)
            
            # Remove widget from UI
            container_widget.deleteLater()
            
            self.refresh_step_state()
            
            # Rebuild thumbnail grid to fix layout
            self.rebuild_thumbnail_grid()

    def rebuild_thumbnail_grid(self):
        """Rebuild the thumbnail grid after deletion"""
        # Clear all widgets
        while self.thumbnail_layout.count():
            item = self.thumbnail_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        # Re-add all remaining thumbnails
        temp_images = self.captured_images.copy()
        self.captured_images.clear()
        
        for filepath in temp_images:
            self.captured_images.append(filepath)
            self.add_thumbnail_rebuild(filepath)

    def add_thumbnail_rebuild(self, filepath):
        """Add thumbnail during rebuild (prevents infinite loop)"""
        img = cv2.imread(str(filepath))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (120, 90))

        h, w, _ = img.shape
        qimg = QImage(img.data, w, h, w * 3, QImage.Format.Format_RGB888)
        
        # Create container widget for thumbnail + buttons
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(2, 2, 2, 2)
        container_layout.setSpacing(2)
        
        # Image label (clickable)
        img_label = QLabel()
        img_label.setPixmap(QPixmap.fromImage(qimg))
        img_label.setStyleSheet("border: 2px solid #3498db;")
        img_label.mousePressEvent = lambda event: self.preview_image(filepath)
        img_label.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # Button container
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(2)
        
        # Preview button
        preview_btn = QPushButton("👁 View")
        preview_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 3px;
                font-size: 9px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        preview_btn.clicked.connect(lambda: self.preview_image(filepath))
        
        # Delete button
        delete_btn = QPushButton("🗑")
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                padding: 3px;
                font-size: 9px;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        delete_btn.clicked.connect(lambda: self.delete_snapshot(filepath, container))
        
        btn_layout.addWidget(preview_btn)
        btn_layout.addWidget(delete_btn)
        
        container_layout.addWidget(img_label)
        container_layout.addWidget(btn_container)

        idx = len(self.captured_images) - 1
        self.thumbnail_layout.addWidget(container, idx // 3, idx % 3)

    def clear_all_snapshots(self):
        for f in self.captured_images:
            f.unlink(missing_ok=True)

        self.captured_images.clear()
        self.counter = 0
        self.refresh_step_state()

        while self.thumbnail_layout.count():
            self.thumbnail_layout.takeAt(0).widget().deleteLater()

    def import_profile_snapshots(self):
        """Replace this profile's snapshots with copies from another profile."""
        if not self.config or not self.profile_name:
            QMessageBox.warning(
                self,
                "Camera Profile Required",
                "Select an active camera profile before importing snapshots.",
            )
            return

        available_sources = []
        for name in sorted(self.config.get_camera_profiles(), key=str.lower):
            if name == self.profile_name:
                continue
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
            source_dir = Path("calibration_data") / "profiles" / (safe_name or "profile")
            snapshots = sorted((source_dir / "snapshots").glob("*.jpg"))
            if snapshots:
                available_sources.append((name, source_dir, snapshots))

        if not available_sources:
            QMessageBox.information(
                self,
                "No Snapshots Available",
                "No other camera profile has saved chessboard snapshots to import.",
            )
            return

        source_names = [entry[0] for entry in available_sources]
        source_name, accepted = QInputDialog.getItem(
            self,
            "Import Intrinsic Snapshots",
            f"Copy snapshots into {self.profile_name} from:",
            source_names,
            0,
            False,
        )
        if not accepted:
            return

        source_entry = next(
            entry for entry in available_sources if entry[0] == source_name
        )
        _, source_profile_dir, source_snapshots = source_entry
        existing_count = len(self.captured_images)
        message = (
            f'Import {len(source_snapshots)} snapshots from "{source_name}" into '
            f'"{self.profile_name}"?\n\n'
        )
        if existing_count:
            message += (
                f"This will replace the target profile's {existing_count} existing "
                "snapshots. The source profile will not be changed."
            )
        else:
            message += "The source profile will not be changed."

        answer = QMessageBox.question(
            self,
            "Confirm Snapshot Import",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            for path in self.snapshot_dir.glob("*.jpg"):
                path.unlink()

            self.captured_images.clear()
            while self.thumbnail_layout.count():
                item = self.thumbnail_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

            for index, source_path in enumerate(source_snapshots):
                target_path = self.snapshot_dir / f"snapshot_{index:03d}.jpg"
                shutil.copy2(source_path, target_path)
                self.captured_images.append(target_path)
                self.add_thumbnail_rebuild(target_path)

            self.counter = len(self.captured_images)

            metadata_path = source_profile_dir / "intrinsic" / "metadata.json"
            if metadata_path.is_file():
                with metadata_path.open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                chessboard_size = metadata.get("chessboard_size")
                if isinstance(chessboard_size, list) and len(chessboard_size) >= 2:
                    self.spin_cols.setValue(int(chessboard_size[0]))
                    self.spin_rows.setValue(int(chessboard_size[1]))

            self.refresh_step_state()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.critical(
                self,
                "Snapshot Import Failed",
                f"The snapshots could not be imported:\n\n{exc}",
            )
            return

        QMessageBox.information(
            self,
            "Snapshots Imported",
            f'Imported {len(source_snapshots)} snapshots from "{source_name}".\n\n'
            "Press Calculate Calibration to create new intrinsic values for "
            f'"{self.profile_name}" from the imported images.',
        )

    # ------------------------------------------------------------------
    # CALIBRATION (IDENTICAL TO SIMPLE SCRIPT)
    # ------------------------------------------------------------------

    def calculate_calibration(self):
        self.timer.stop()
        self.is_calibrating = True

        try:
            # Get current chessboard size
            cols = self.spin_cols.value()
            rows = self.spin_rows.value()
            chessboard_size = (cols, rows)

            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )

            objp = np.zeros((rows * cols, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

            objpoints = []
            imgpoints = []
            image_sizes = set()

            for fname in self.captured_images:
                img = cv2.imread(str(fname))
                if img is None:
                    continue
                image_sizes.add((img.shape[1], img.shape[0]))
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
                if ret:
                    objpoints.append(objp)
                    corners2 = cv2.cornerSubPix(
                        gray, corners, (11, 11), (-1, -1), criteria
                    )
                    imgpoints.append(corners2)

            if len(image_sizes) != 1:
                sizes_text = ", ".join(
                    f"{width}x{height}" for width, height in sorted(image_sizes)
                ) or "none"
                QMessageBox.warning(
                    self,
                    "Calibration Resolution Mismatch",
                    "Intrinsic calibration requires every snapshot to have the same resolution.\n\n"
                    f"Snapshot sizes found: {sizes_text}\n\n"
                    "Clear snapshots from the other resolution and capture a new set."
                )
                return

            image_size = next(iter(image_sizes))
            live_size = self.usb.get_resolution()
            if live_size is not None and image_size != live_size:
                QMessageBox.warning(
                    self,
                    "Camera And Snapshot Resolution Differ",
                    f"Snapshots are {image_size[0]}x{image_size[1]}, but the connected "
                    f"camera is {live_size[0]}x{live_size[1]}.\n\n"
                    "Clear the old snapshots and capture a new set with this camera."
                )
                return

            if len(objpoints) == 0:
                QMessageBox.warning(
                    self,
                    "Calibration Failed",
                    f"No valid chessboard patterns found.\nMake sure images contain {cols}x{rows} pattern."
                )
                return

            target_profile_name = self.profile_name
            target_profile_dir = self.profile_dir
            profile = None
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
                        "Save Intrinsic Calibration",
                        "Save calibration results to profile:",
                        profile_names,
                        current_index,
                        False,
                    )
                    if not accepted:
                        return

                    safe_name = re.sub(
                        r"[^A-Za-z0-9._-]+", "_", target_profile_name
                    ).strip("._")
                    target_profile_dir = (
                        Path("calibration_data")
                        / "profiles"
                        / (safe_name or "profile")
                    )
                    profile = profiles.get(target_profile_name, {})

            if target_profile_name and self.config:
                profile = profile or self.config.get_camera_profiles().get(
                    target_profile_name, {}
                )
                expected_width = profile.get("resolution_width")
                expected_height = profile.get("resolution_height")
                if expected_width and expected_height:
                    expected_size = (int(expected_width), int(expected_height))
                    if image_size != expected_size:
                        QMessageBox.warning(
                            self,
                            "Profile Resolution Mismatch",
                            f'Profile "{target_profile_name}" expects '
                            f"{expected_size[0]}x{expected_size[1]}, but the snapshots are "
                            f"{image_size[0]}x{image_size[1]}.\n\n"
                            "Connect the profile at its saved resolution and capture a new set.",
                        )
                        return

            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None
            )

            legacy_dir = Path("calibration_data")
            legacy_dir.mkdir(parents=True, exist_ok=True)
            np.save(legacy_dir / "camera_matrix.npy", mtx)
            np.save(legacy_dir / "dist_coeffs.npy", dist)
            np.save(legacy_dir / "image_size.npy", np.array(image_size))

            profile_files = None
            if target_profile_name and self.config and target_profile_dir is not None:
                intrinsic_dir = target_profile_dir / "intrinsic"
                intrinsic_dir.mkdir(parents=True, exist_ok=True)
                matrix_path = intrinsic_dir / "camera_matrix.npy"
                dist_path = intrinsic_dir / "dist_coeffs.npy"
                size_path = intrinsic_dir / "image_size.npy"
                metadata_path = intrinsic_dir / "metadata.json"

                np.save(matrix_path, mtx)
                np.save(dist_path, dist)
                np.save(size_path, np.array(image_size))

                created_at = datetime.now().isoformat()
                metadata = {
                    "profile": target_profile_name,
                    "camera_index": profile.get("camera_index") if profile else None,
                    "image_width": int(image_size[0]),
                    "image_height": int(image_size[1]),
                    "reprojection_error": float(ret),
                    "chessboard_size": [int(cols), int(rows)],
                    "images_used": int(len(objpoints)),
                    "images_available": int(len(self.captured_images)),
                    "created_at": created_at,
                }
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)

                profile_files = {
                    "camera_matrix_file": matrix_path.as_posix(),
                    "dist_coeffs_file": dist_path.as_posix(),
                    "image_size_file": size_path.as_posix(),
                    "metadata_file": metadata_path.as_posix(),
                    "width": int(image_size[0]),
                    "height": int(image_size[1]),
                    "reprojection_error": float(ret),
                    "chessboard_size": [int(cols), int(rows)],
                    "images_used": int(len(objpoints)),
                    "created_at": created_at,
                }
                if not self.config.set_profile_intrinsic(
                    target_profile_name, profile_files
                ):
                    raise RuntimeError("Could not update the camera profile")
            elif self.config:
                self.config.update_calibration_date("intrinsic")

            # Format the calibration results
            results_text = "Calibration Complete!\n\n"
            results_text += f"Chessboard Size: {cols}x{rows}\n"
            results_text += f"Image Resolution: {image_size[0]}x{image_size[1]}\n"
            results_text += f"Images Used: {len(objpoints)}/{len(self.captured_images)}\n"
            results_text += f"Re-projection Error: {ret:.4f}\n\n"
            results_text += "Camera Matrix:\n"
            results_text += f"  fx = {mtx[0, 0]:.2f}  (focal length x)\n"
            results_text += f"  fy = {mtx[1, 1]:.2f}  (focal length y)\n"
            results_text += f"  cx = {mtx[0, 2]:.2f}  (optical center x)\n"
            results_text += f"  cy = {mtx[1, 2]:.2f}  (optical center y)\n\n"
            results_text += "Distortion Coefficients:\n"
            results_text += f"  k1 = {dist[0, 0]:.6f}\n"
            results_text += f"  k2 = {dist[0, 1]:.6f}\n"
            results_text += f"  p1 = {dist[0, 2]:.6f}\n"
            results_text += f"  p2 = {dist[0, 3]:.6f}\n"
            results_text += f"  k3 = {dist[0, 4]:.6f}\n\n"
            results_text += "Files saved:\n"
            if profile_files:
                results_text += f"  Profile: {target_profile_name}\n"
                results_text += f"  • {profile_files['camera_matrix_file']}\n"
                results_text += f"  • {profile_files['dist_coeffs_file']}\n"
                results_text += f"  • {profile_files['image_size_file']}\n"
                results_text += f"  • {profile_files['metadata_file']}\n\n"
                results_text += "Legacy compatibility copies:\n"
            results_text += "  • calibration_data/camera_matrix.npy\n"
            results_text += "  • calibration_data/dist_coeffs.npy\n"
            results_text += "  • calibration_data/image_size.npy"

            QMessageBox.information(
                self,
                "Calibration Results",
                results_text
            )
            self.btn_go_extrinsic.setEnabled(True)
            self.btn_go_control.setEnabled(True)

        except Exception as e:
            QMessageBox.critical(self, "Calibration Error", str(e))

        finally:
            self.is_calibrating = False
            self.timer.start(33)

    # ------------------------------------------------------------------

    def go_back(self):
        self.timer.stop()
        if self.go_back_callback:
            self.go_back_callback()

    def go_to_extrinsic(self):
        self.timer.stop()
        if self.go_extrinsic_callback:
            self.go_extrinsic_callback()

    def go_to_control(self):
        self.timer.stop()
        if self.go_control_callback:
            self.go_control_callback()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)
