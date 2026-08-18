# pages/intrinsic_calibration_page.py
import os
import glob
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QGridLayout, QMessageBox,
    QSpinBox, QFormLayout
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

    def __init__(self, usb_controller, go_back_callback=None):
        super().__init__()
        self.usb = usb_controller
        self.go_back_callback = go_back_callback

        # ================= FILE STORAGE =================
        self.snapshot_dir = Path("./snapshot")
        self.snapshot_dir.mkdir(exist_ok=True)
        self.counter = 0

        # ================= STATE =================
        self.captured_images = []
        self.detection_frame = None
        self.is_calibrating = False
        self.show_corners = False  # Toggle for corner overlay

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
        main_layout = QHBoxLayout(self)

        # ===== LEFT PANEL =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(5)
        left_layout.setContentsMargins(5, 5, 5, 5)

        self.video_label = QLabel("Camera Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background:black; color:white;")
        self.video_label.setFixedSize(640, 480)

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

        instructions = QLabel(
            "1. Set chessboard size above\n"
            "2. Show chessboard to camera\n"
            "   (corners will be highlighted when overlay is ON)\n"
            "3. Press SPACE to detect\n"
            "4. Capture multiple angles\n"
            "5. Preview images to verify corners\n"
            "6. Delete bad images if needed\n"
            "7. Click Calculate Calibration"
        )
        instructions.setStyleSheet("background:#2c3e50; color:white; padding:10px;")
        instructions.setWordWrap(True)

        self.btn_toggle_corners = QPushButton("Toggle Corner Overlay (OFF)")
        self.btn_toggle_corners.setCheckable(True)
        self.btn_toggle_corners.clicked.connect(self.toggle_corner_overlay)
        self.btn_toggle_corners.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:checked {
                background-color: #27ae60;
            }
        """)

        self.btn_detect = QPushButton("Detect Chessboard (SPACE)")
        self.btn_detect.setStyleSheet("padding: 10px; font-weight: bold;")
        self.btn_detect.clicked.connect(self.detect_chessboard)

        self.btn_clear_all = QPushButton("Clear All Snapshots")
        self.btn_clear_all.setStyleSheet("padding: 10px; background-color: #e67e22; color: white; font-weight: bold;")
        self.btn_clear_all.clicked.connect(self.clear_all_snapshots)

        # Add all widgets to left layout
        left_layout.addWidget(settings_group)
        left_layout.addWidget(instructions)
        left_layout.addWidget(self.video_label)
        left_layout.addWidget(self.btn_toggle_corners)
        left_layout.addWidget(self.btn_detect)
        left_layout.addWidget(self.btn_clear_all)
        left_layout.addStretch()  # Push everything up

        # Make left panel scrollable
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_panel)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # ===== RIGHT PANEL =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(5, 5, 5, 5)

        title = QLabel("Captured Images")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("padding: 10px; background: #34495e; color: white;")

        self.counter_label = QLabel("Images captured: 0")
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setStyleSheet("padding: 5px; font-size: 14px; font-weight: bold;")

        scroll = QScrollArea()
        scroll_content = QWidget()
        self.thumbnail_layout = QGridLayout(scroll_content)
        self.thumbnail_layout.setSpacing(10)
        scroll.setWidget(scroll_content)
        scroll.setWidgetResizable(True)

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

        self.btn_back = QPushButton("← Back")
        self.btn_back.setStyleSheet("padding: 10px; font-size: 14px;")
        self.btn_back.clicked.connect(self.go_back)

        right_layout.addWidget(title)
        right_layout.addWidget(self.counter_label)
        right_layout.addWidget(scroll, 1)  # Give scroll area stretch factor
        right_layout.addWidget(self.btn_calibrate)
        right_layout.addWidget(self.btn_back)

        main_layout.addWidget(left_scroll, 3)
        main_layout.addWidget(right_panel, 2)

        self.installEventFilter(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # EVENTS
    # ------------------------------------------------------------------

    def eventFilter(self, obj, event):
        if event.type() == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Space:
                self.detect_chessboard()
                return True
        return super().eventFilter(obj, event)

    def toggle_corner_overlay(self):
        """Toggle the real-time corner detection overlay"""
        self.show_corners = not self.show_corners
        if self.show_corners:
            self.btn_toggle_corners.setText("Toggle Corner Overlay (ON)")
        else:
            self.btn_toggle_corners.setText("Toggle Corner Overlay (OFF)")

    # ------------------------------------------------------------------
    # CAMERA
    # ------------------------------------------------------------------

    def update_frame(self):
        if self.is_calibrating:
            return
        frame = self.usb.read()
        if frame is not None:
            # Only show corner overlay if enabled
            if self.show_corners:
                cols = self.spin_cols.value()
                rows = self.spin_rows.value()
                chessboard_size = (cols, rows)
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
                
                if ret:
                    # Draw the corners on the frame
                    frame_with_corners = frame.copy()
                    cv2.drawChessboardCorners(frame_with_corners, chessboard_size, corners, ret)
                    # Add green border to indicate detection
                    cv2.rectangle(frame_with_corners, (0, 0), 
                                (frame_with_corners.shape[1]-1, frame_with_corners.shape[0]-1), 
                                (0, 255, 0), 5)
                    # Add text overlay
                    cv2.putText(frame_with_corners, "CHESSBOARD DETECTED", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    self.display_frame(frame_with_corners)
                else:
                    self.display_frame(frame)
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
        self.counter_label.setText(f"Images captured: {len(self.captured_images)}")
        self.btn_calibrate.setEnabled(True)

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
        self.counter_label.setText(f"Images captured: {self.counter}")
        if self.counter > 0:
            self.btn_calibrate.setEnabled(True)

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
            
            # Update counter
            self.counter_label.setText(f"Images captured: {len(self.captured_images)}")
            
            # Disable calibrate button if no images left
            if len(self.captured_images) == 0:
                self.btn_calibrate.setEnabled(False)
            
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
        self.counter_label.setText("Images captured: 0")
        self.btn_calibrate.setEnabled(False)

        while self.thumbnail_layout.count():
            self.thumbnail_layout.takeAt(0).widget().deleteLater()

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

            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None
            )

            np.save("calibration_data/camera_matrix.npy", mtx)
            np.save("calibration_data/dist_coeffs.npy", dist)
            np.save("calibration_data/image_size.npy", np.array(image_size))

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
            results_text += "  • calibration_data/camera_matrix.npy\n"
            results_text += "  • calibration_data/dist_coeffs.npy\n"
            results_text += "  • calibration_data/image_size.npy"

            QMessageBox.information(
                self,
                "Calibration Results",
                results_text
            )

        except Exception as e:
            QMessageBox.critical(self, "Calibration Error", str(e))

        finally:
            self.is_calibrating = False
            self.timer.start(33)

    # ------------------------------------------------------------------

    def go_back(self):
        if self.go_back_callback:
            self.go_back_callback()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)
