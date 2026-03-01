# pages/extrinsic_calibration_page.py
import os
import json
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QGridLayout, QMessageBox,
    QListWidget, QListWidgetItem, QSpinBox, QDialog
)
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor
from pathlib import Path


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
    def __init__(self, vis_frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration Verification")
        self.setModal(True)
        self.resize(1000, 800)
        
        layout = QVBoxLayout(self)
        
        # Instructions
        instructions = QLabel(
            "<h3>Verification Results</h3>"
            "<p><b>🟢 Green dots:</b> All 14 court points projected using calibration</p>"
            "<p><b>🔵 Blue circles:</b> Your manually marked points</p>"
            "<p><b>🟡 Yellow boundary:</b> Court outline</p>"
            "<hr>"
            "<p><b>Check:</b> Do the green dots align well with your blue marks?</p>"
            "<p>If yes → Calibration is accurate!</p>"
            "<p>If no → Consider recalibrating with more/better points</p>"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("background: #ecf0f1; padding: 15px; border-radius: 5px;")
        
        # Image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background: black; border: 2px solid #3498db;")
        
        # Convert frame to QPixmap
        rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale to fit dialog
        scaled_pixmap = pixmap.scaled(950, 600, Qt.AspectRatioMode.KeepAspectRatio, 
                                      Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        # Buttons
        btn_layout = QHBoxLayout()
        
        self.btn_save = QPushButton("💾 Save Image")
        self.btn_save.setStyleSheet("padding: 10px; font-size: 14px;")
        self.btn_save.clicked.connect(lambda: self.save_image(vis_frame))
        
        self.btn_close = QPushButton("✓ Close")
        self.btn_close.setStyleSheet("padding: 10px; font-size: 14px; background: #27ae60; color: white;")
        self.btn_close.clicked.connect(self.accept)
        
        btn_layout.addWidget(self.btn_save)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_close)
        
        layout.addWidget(instructions)
        layout.addWidget(self.image_label, 1)
        layout.addLayout(btn_layout)
    
    def save_image(self, frame):
        """Save verification image to file"""
        filename = "calibration_data/extrinsic_verification.jpg"
        cv2.imwrite(filename, frame)
        QMessageBox.information(
            self,
            "Image Saved",
            f"Verification image saved as:\n{filename}"
        )


class ExtrinsicCalibrationPage(QWidget):
    """
    Extrinsic Calibration Page
    
    Allows users to:
    1. Adjust PTZ camera position
    2. Mark 2D-3D point correspondences by clicking on the image
    3. Calculate extrinsic parameters (rvec, tvec)
    4. Save calibration to camera.json
    5. Visualize verification results in popup window
    """

    def __init__(self, usb_controller, visca_controller, go_back_callback=None):
        super().__init__()
        self.usb = usb_controller
        self.visca = visca_controller
        self.go_back_callback = go_back_callback

        # ================= CALIBRATION DATA =================
        # 14 predefined 3D points on basketball court (in meters)
        self.points_3d_all = np.array([
            [14, 0, 7.5],    # 0: Right-top corner
            [14, 0, 2.4],    # 1: Right key-top
            [14, 0, -2.4],   # 2: Right key-bottom
            [14, 0, -7.5],   # 3: Right-bottom corner
            [8.21, 0, 2.4],  # 4: Center key-top right
            [8.21, 0, -2.4], # 5: Center key-bottom right
            [0, 0, 7.5],     # 6: Center-top
            [0, 0, -7.5],    # 7: Center-bottom
            [-8.21, 0, 2.4], # 8: Center key-top left
            [-8.21, 0, -2.4],# 9: Center key-bottom left
            [-14, 0, 7.5],   # 10: Left-top corner
            [-14, 0, 2.4],   # 11: Left key-top
            [-14, 0, -2.4],  # 12: Left key-bottom
            [-14, 0, -7.5],  # 13: Left-bottom corner
        ])

        self.points_2d = []  # User-clicked 2D points
        self.points_3d = []  # Corresponding 3D points
        self.point_indices = []  # Indices of marked points

        # ================= STATE =================
        self.current_frame = None
        self.display_frame = None
        self.is_marking_mode = False
        self.current_point_index = None
        self.camera_angle = 0.0  # Current PTZ angle
        
        # Calibration results
        self.rvec = None
        self.tvec = None
        self.K = None
        self.dist = None

        # ================= TIMER =================
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.build_ui()
        self.load_intrinsic_params()
        self.timer.start(33)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def build_ui(self):
        main_layout = QHBoxLayout(self)

        # ===== LEFT PANEL - Camera & PTZ Control =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(5)
        left_layout.setContentsMargins(5, 5, 5, 5)

        # Camera display
        self.video_label = ClickableImageLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background:black; color:white; border: 2px solid #3498db;")
        self.video_label.setFixedSize(640, 480)
        self.video_label.clicked.connect(self.on_image_click)

        # PTZ Control Group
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
            QPushButton:hover {
                background-color: #229954;
            }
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

        # Make left panel scrollable
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_panel)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # ===== RIGHT PANEL - Point Marking =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(5, 5, 5, 5)

        title = QLabel("Point Correspondence Marking")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("padding: 10px; background: #34495e; color: white;")

        # Instructions
        instructions = QLabel(
            "1. Lock camera position first\n"
            "2. Select a point from the list\n"
            "3. Click on its location in the image\n"
            "4. Mark at least 4 points (6-10 recommended)\n"
            "5. Calculate calibration\n"
            "6. Review popup verification window"
        )
        instructions.setStyleSheet("background:#2c3e50; color:white; padding:10px;")
        instructions.setWordWrap(True)

        # Point selection list
        list_label = QLabel("Available 3D Points:")
        list_label.setStyleSheet("font-weight: bold;")
        
        self.point_list = QListWidget()
        self.point_list.setEnabled(False)
        self.populate_point_list()
        self.point_list.itemClicked.connect(self.on_point_selected)

        # Marked points display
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

        # Calibration button
        self.btn_calibrate = QPushButton("Calculate Extrinsic Calibration")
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

        # Back button
        self.btn_back = QPushButton("← Back")
        self.btn_back.setStyleSheet("padding: 10px; font-size: 14px;")
        self.btn_back.clicked.connect(self.go_back)

        right_layout.addWidget(title)
        right_layout.addWidget(instructions)
        right_layout.addWidget(list_label)
        right_layout.addWidget(self.point_list, 1)
        right_layout.addWidget(marked_label)
        right_layout.addWidget(self.marked_points_display)
        right_layout.addWidget(self.btn_clear_last)
        right_layout.addWidget(self.btn_clear_all)
        right_layout.addWidget(self.btn_calibrate)
        right_layout.addWidget(self.btn_back)

        main_layout.addWidget(left_scroll, 3)
        main_layout.addWidget(right_panel, 2)

    # ------------------------------------------------------------------
    # PTZ CONTROL
    # ------------------------------------------------------------------

    def pan_left(self):
        if self.visca.sock:
            self.visca.send(self.visca.pan_left())

    def pan_right(self):
        if self.visca.sock:
            self.visca.send(self.visca.pan_right())

    def stop_pan(self):
        if self.visca.sock:
            self.visca.send(self.visca.stop())

    def move_center(self):
        if self.visca.sock:
            self.visca.send(self.visca.abs_center())

    def lock_position(self):
        """Lock PTZ position and enable point marking"""
        self.stop_pan()
        
        # Disable PTZ controls
        self.btn_pan_left.setEnabled(False)
        self.btn_pan_right.setEnabled(False)
        self.btn_center.setEnabled(False)
        self.btn_lock_position.setEnabled(False)
        
        # Enable point marking
        self.point_list.setEnabled(True)
        self.is_marking_mode = True
        
        QMessageBox.information(
            self,
            "Position Locked",
            "Camera position is locked.\n\n"
            "You can now select points from the list and click on the image to mark them."
        )

    # ------------------------------------------------------------------
    # CAMERA FEED
    # ------------------------------------------------------------------

    def update_frame(self):
        frame = self.usb.read()
        if frame is not None:
            self.current_frame = frame.copy()
            self.display_frame = frame.copy()
            
            # Draw marked points
            self.draw_marked_points()
            
            # Convert to QImage and display
            self.show_frame(self.display_frame)

    def show_frame(self, frame):
        """Convert OpenCV frame to QPixmap and display"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # Scale to fit label
        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled)

    def draw_marked_points(self):
        """Draw all marked points on the display frame"""
        for i, (pt_2d, pt_idx) in enumerate(zip(self.points_2d, self.point_indices)):
            x, y = int(pt_2d[0]), int(pt_2d[1])
            
            # Draw circle
            cv2.circle(self.display_frame, (x, y), 5, (0, 0, 255), -1)
            
            # Draw index label
            cv2.putText(
                self.display_frame,
                f"#{pt_idx}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

    # ------------------------------------------------------------------
    # POINT MARKING
    # ------------------------------------------------------------------

    def populate_point_list(self):
        """Populate the list widget with 3D point descriptions"""
        point_descriptions = [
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
        
        for desc in point_descriptions:
            self.point_list.addItem(desc)

    def on_point_selected(self, item):
        """Called when user selects a point from the list"""
        if not self.is_marking_mode:
            return
        
        # Extract point index from item text (format: "0: Description...")
        text = item.text()
        self.current_point_index = int(text.split(":")[0])
        
        # Highlight the item
        self.point_list.setCurrentItem(item)
        
        # Change cursor to indicate waiting for click
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 3px solid #e74c3c;"
        )

    def on_image_click(self, x, y):
        """Called when user clicks on the image"""
        if not self.is_marking_mode or self.current_point_index is None:
            return
        
        # Convert click coordinates to original frame coordinates
        # (accounting for scaling)
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        frame_h, frame_w = self.current_frame.shape[:2]
        
        # Calculate scaling factor
        scale = min(label_w / frame_w, label_h / frame_h)
        
        # Calculate offset (centering)
        scaled_w = int(frame_w * scale)
        scaled_h = int(frame_h * scale)
        offset_x = (label_w - scaled_w) // 2
        offset_y = (label_h - scaled_h) // 2
        
        # Convert to frame coordinates
        frame_x = int((x - offset_x) / scale)
        frame_y = int((y - offset_y) / scale)
        
        # Validate coordinates
        if frame_x < 0 or frame_x >= frame_w or frame_y < 0 or frame_y >= frame_h:
            return
        
        # Store the point
        self.points_2d.append([frame_x, frame_y])
        self.points_3d.append(self.points_3d_all[self.current_point_index])
        self.point_indices.append(self.current_point_index)
        
        # Remove the selected item from list
        current_row = self.point_list.currentRow()
        self.point_list.takeItem(current_row)
        
        # Update display
        self.update_marked_points_display()
        
        # Reset selection state
        self.current_point_index = None
        self.video_label.setStyleSheet(
            "background:black; color:white; border: 2px solid #3498db;"
        )
        
        # Enable buttons
        self.btn_clear_last.setEnabled(True)
        self.btn_clear_all.setEnabled(True)
        
        # Enable calibration if we have enough points
        if len(self.points_2d) >= 4:
            self.btn_calibrate.setEnabled(True)

    def update_marked_points_display(self):
        """Update the display of marked points"""
        if len(self.points_2d) == 0:
            self.marked_points_display.setText("None yet")
            return
        
        text = f"Total: {len(self.points_2d)} points\n\n"
        for i, idx in enumerate(self.point_indices):
            pt_3d = self.points_3d[i]
            pt_2d = self.points_2d[i]
            text += f"Point {idx}: 3D{tuple(pt_3d)} → 2D({pt_2d[0]:.0f}, {pt_2d[1]:.0f})\n"
        
        self.marked_points_display.setText(text)

    def clear_last_point(self):
        """Remove the last marked point"""
        if len(self.points_2d) == 0:
            return
        
        # Get the last point's index
        last_idx = self.point_indices[-1]
        
        # Remove from lists
        self.points_2d.pop()
        self.points_3d.pop()
        self.point_indices.pop()
        
        # Re-add to point list
        point_descriptions = [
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
        self.point_list.addItem(point_descriptions[last_idx])
        
        # Update display
        self.update_marked_points_display()
        
        # Disable buttons if no points left
        if len(self.points_2d) == 0:
            self.btn_clear_last.setEnabled(False)
            self.btn_clear_all.setEnabled(False)
        
        # Disable calibration if less than 4 points
        if len(self.points_2d) < 4:
            self.btn_calibrate.setEnabled(False)

    def clear_all_points(self):
        """Clear all marked points"""
        reply = QMessageBox.question(
            self,
            "Clear All Points",
            "Are you sure you want to clear all marked points?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # Clear all data
            self.points_2d.clear()
            self.points_3d.clear()
            self.point_indices.clear()
            
            # Repopulate list
            self.point_list.clear()
            self.populate_point_list()
            
            # Update display
            self.update_marked_points_display()
            
            # Disable buttons
            self.btn_clear_last.setEnabled(False)
            self.btn_clear_all.setEnabled(False)
            self.btn_calibrate.setEnabled(False)

    # ------------------------------------------------------------------
    # CALIBRATION
    # ------------------------------------------------------------------

    def load_intrinsic_params(self):
        try:
            self.K = np.load('calibration_data/camera_matrix.npy')
            self.dist = np.load('calibration_data/dist_coeffs.npy')
        except Exception as e:
            QMessageBox.warning(
                self,
                "Intrinsic Parameters Not Found",
                f"Could not load camera_matrix.npy and dist_coeffs.npy.\n\n"
                f"Please run intrinsic calibration first.\n\n"
                f"Error: {str(e)}"
            )
            self.K = None
            self.dist = None

    def calculate_calibration(self):
        """Calculate extrinsic parameters using solvePnP"""
        if self.K is None or self.dist is None:
            QMessageBox.critical(
                self,
                "Missing Intrinsic Parameters",
                "Camera intrinsic parameters are not loaded.\n"
                "Please run intrinsic calibration first."
            )
            return
        
        if len(self.points_2d) < 4:
            QMessageBox.warning(
                self,
                "Insufficient Points",
                "At least 4 point correspondences are required.\n"
                f"Current: {len(self.points_2d)} points"
            )
            return
        
        try:
            # Convert to numpy arrays
            points_3d = np.array(self.points_3d, dtype=np.float32)
            points_2d = np.array(self.points_2d, dtype=np.float32)
            
            # Solve PnP
            success, rvec, tvec = cv2.solvePnP(
                points_3d, points_2d, self.K, self.dist
            )
            
            if not success:
                QMessageBox.critical(
                    self,
                    "Calibration Failed",
                    "solvePnP failed to find a solution.\n"
                    "Please check your point correspondences."
                )
                return
            
            self.rvec = rvec
            self.tvec = tvec
            
            # Save to JSON
            self.save_calibration()
            
            # Show results
            self.show_results()
            
            # Visualize in popup window
            self.visualize_results()
            
        except Exception as e:
            QMessageBox.critical(
                self,
                "Calibration Error",
                f"An error occurred during calibration:\n\n{str(e)}"
            )

    def save_calibration(self):
        """Save calibration results to camera.json"""
        info = {
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
            "init_angle": self.camera_angle,
            "num_points": len(self.points_2d),
            "point_indices": self.point_indices
        }
        
        with open("camera.json", "w") as f:
            json.dump(info, f, indent=2)

    def show_results(self):
        """Display calibration results"""
        R, _ = cv2.Rodrigues(self.rvec)
        
        # Calculate camera height and position
        camera_height = abs(self.tvec[1, 0])
        camera_x = self.tvec[0, 0]
        camera_z = self.tvec[2, 0]
        
        results_text = "Extrinsic Calibration Complete!\n\n"
        results_text += f"Points Used: {len(self.points_2d)}\n"
        results_text += f"Camera Angle: {self.camera_angle:.2f}°\n\n"
        results_text += "Camera Position:\n"
        results_text += f"  Height: {camera_height:.2f}m above court\n"
        results_text += f"  X-offset: {camera_x:.2f}m along court\n"
        results_text += f"  Z-offset: {camera_z:.2f}m across court\n\n"
        results_text += "Rotation Vector (rvec):\n"
        results_text += f"  [{self.rvec[0,0]:.4f}, {self.rvec[1,0]:.4f}, {self.rvec[2,0]:.4f}]\n\n"
        results_text += "Translation Vector (tvec):\n"
        results_text += f"  [{self.tvec[0,0]:.4f}, {self.tvec[1,0]:.4f}, {self.tvec[2,0]:.4f}]\n\n"
        results_text += "Files saved:\n"
        results_text += "  • camera.json (complete calibration data)\n\n"
        results_text += "Next: Review the verification window to check accuracy."
        
        QMessageBox.information(
            self,
            "Calibration Results",
            results_text
        )

    def visualize_results(self):
        """Visualize calibration by projecting points back in popup window"""
        if self.current_frame is None:
            return
        
        # Create visualization frame
        vis_frame = self.current_frame.copy()
        
        # Project all 14 points
        try:
            projected_points, _ = cv2.projectPoints(
                self.points_3d_all, self.rvec, self.tvec, self.K, self.dist
            )
            projected_points = projected_points.reshape(-1, 2)
            
            # Draw projected points (green)
            for i, pt_proj in enumerate(projected_points):
                pt = tuple(map(int, pt_proj))
                # Check if point is within frame bounds
                if 0 <= pt[0] < vis_frame.shape[1] and 0 <= pt[1] < vis_frame.shape[0]:
                    cv2.circle(vis_frame, pt, 6, (0, 255, 0), -1)
                    cv2.putText(
                        vis_frame,
                        str(i),
                        (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
        except:
            pass  # If projection fails, just show marked points
        
        # Draw marked points (blue circles)
        for i, pt_2d in enumerate(self.points_2d):
            pt = tuple(map(int, pt_2d))
            cv2.circle(vis_frame, pt, 8, (255, 0, 0), 2)
            cv2.circle(vis_frame, pt, 3, (255, 255, 255), -1)
        
        # Draw court boundary
        try:
            boundary_pts = self.get_boundary_points()
            if len(boundary_pts) > 0:
                boundary_pts = np.array(boundary_pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis_frame, [boundary_pts], True, (0, 255, 255), 3)
        except:
            pass  # If boundary drawing fails, continue
        
        # Add text overlay
        cv2.putText(
            vis_frame,
            f"Points: {len(self.points_2d)} | Green=Projected | Blue=Marked | Yellow=Boundary",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        
        # Show in custom dialog window
        dialog = VerificationDialog(vis_frame, self)
        dialog.exec()

    def get_boundary_points(self, samples_per_edge=50):
        """Get court boundary points for visualization"""
        edge_lines = [
            (np.array([14, 0, 7.5]), np.array([-14, 0, 7.5])),   # top sideline
            (np.array([-14, 0, 7.5]), np.array([-14, 0, -7.5])), # left baseline
            (np.array([-14, 0, -7.5]), np.array([14, 0, -7.5])), # bottom sideline
            (np.array([14, 0, -7.5]), np.array([14, 0, 7.5])),   # right baseline
        ]
        
        R, _ = cv2.Rodrigues(self.rvec)
        boundary_pts_2d = []
        
        for start, end in edge_lines:
            for i in range(samples_per_edge + 1):
                alpha = i / samples_per_edge
                point_3d = (1 - alpha) * start + alpha * end
                point_cam = R @ point_3d + self.tvec.ravel()
                
                if point_cam[2] <= 0:
                    continue  # Skip points behind camera
                
                try:
                    point_2d, _ = cv2.projectPoints(
                        point_3d.reshape(1, 3), self.rvec, self.tvec, self.K, None
                    )
                    pt = point_2d[0][0]
                    # Only add if within reasonable bounds (with margin)
                    if -1000 < pt[0] < 5000 and -1000 < pt[1] < 5000:
                        boundary_pts_2d.append(pt)
                except:
                    continue
        
        return boundary_pts_2d

    # ------------------------------------------------------------------
    # NAVIGATION
    # ------------------------------------------------------------------

    def go_back(self):
        if self.go_back_callback:
            self.go_back_callback()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)