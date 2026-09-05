# widgets/usb_camera_widget.py
from PyQt6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QMessageBox, QSizePolicy,
    QButtonGroup, QGridLayout, QScrollArea, QStackedWidget, QToolButton
)
from PyQt6.QtCore import QSize, QTimer, Qt
from PyQt6.QtGui import QIcon, QImage, QPixmap
import cv2

class USBCameraWidget(QWidget):
    def __init__(
        self, camera_controller, show_resolution_overlay=False,
        show_controls=True,
    ):
        super().__init__()
        self.camera = camera_controller
        self.show_resolution_overlay = bool(show_resolution_overlay)
        self.show_controls = bool(show_controls)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.camera_preview_pixmaps = {}
        self.build_ui()
        if self.show_controls:
            self.refresh()
        elif self.camera.cap is not None and self.camera.cap.isOpened():
            self.sync_from_camera()
            self.timer.start(33)

    def build_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.hide()
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItem("Auto resolution", None)
        self.resolution_combo.addItem("640 x 480", (640, 480))
        self.resolution_combo.addItem("1280 x 720", (1280, 720))
        self.resolution_combo.addItem("1920 x 1080", (1920, 1080))
        self.resolution_combo.addItem("3840 x 2160", (3840, 2160))
        refresh_btn = QPushButton("Refresh")
        connect_btn = QPushButton("Connect")

        refresh_btn.clicked.connect(self.refresh)
        connect_btn.clicked.connect(self.connect)

        top.addWidget(self.resolution_combo)
        top.addWidget(refresh_btn)
        top.addWidget(connect_btn)

        self.preview_container = QWidget()
        self.preview_grid = QGridLayout(self.preview_container)
        self.preview_grid.setContentsMargins(4, 4, 4, 4)
        self.preview_grid.setSpacing(8)
        self.preview_group = QButtonGroup(self)
        self.preview_group.setExclusive(True)
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.preview_scroll.setWidget(self.preview_container)
        self.preview_scroll.setMinimumHeight(215)

        self.video = QLabel("No Camera Connected")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setStyleSheet("background:black; color:white;")
        self.video.setMinimumSize(640, 360)
        self.video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        if self.show_controls:
            detail_page = QWidget()
            detail_layout = QVBoxLayout(detail_page)
            detail_header = QHBoxLayout()
            self.back_to_cameras_btn = QPushButton("← Back to Cameras")
            self.back_to_cameras_btn.clicked.connect(self.show_camera_list)
            self.detail_title = QLabel("Camera output")
            self.detail_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.detail_title.setStyleSheet("font-weight:bold; padding:6px;")
            detail_header.addWidget(self.back_to_cameras_btn)
            detail_header.addWidget(self.detail_title, 1)
            detail_header.addSpacing(self.back_to_cameras_btn.sizeHint().width())
            detail_layout.addLayout(detail_header)
            detail_layout.addWidget(self.video, 1)

            self.camera_browser = QStackedWidget()
            self.camera_browser.addWidget(self.preview_scroll)
            self.camera_browser.addWidget(detail_page)
            layout.addLayout(top)
            layout.addWidget(self.camera_browser, 1)
        else:
            layout.addWidget(self.video)

    def refresh(self):
        if hasattr(self, "camera_browser"):
            self.camera_browser.setCurrentIndex(0)
        selected_index = self.camera.connected_index
        if selected_index is None:
            selected_index = self.combo.currentData()
        previews = self.camera.capture_camera_previews()
        self.camera_preview_pixmaps.clear()
        self.combo.clear()
        self._clear_preview_grid()
        for position, (idx, frame) in enumerate(previews):
            self.combo.addItem(f"Camera {idx}", idx)
            self._add_camera_preview(idx, frame, position)
        if not previews:
            empty_label = QLabel("No camera output detected")
            empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_label.setStyleSheet("padding:20px; color:#bdc3c7;")
            self.preview_grid.addWidget(empty_label, 0, 0)
        if selected_index is not None:
            combo_index = self.combo.findData(selected_index)
            if combo_index >= 0:
                self.combo.setCurrentIndex(combo_index)
                self._select_preview_button(selected_index)
        elif previews:
            self.combo.setCurrentIndex(0)
            self._select_preview_button(previews[0][0])
        if self.camera.cap is not None and self.camera.cap.isOpened():
            self.sync_from_camera()

    def _clear_preview_grid(self):
        while self.preview_grid.count():
            item = self.preview_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                self.preview_group.removeButton(widget)
                widget.deleteLater()

    def _add_camera_preview(self, camera_index, frame, position):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(
            rgb.data, width, height, width * 3, QImage.Format.Format_RGB888
        ).copy()
        full_pixmap = QPixmap.fromImage(image)
        self.camera_preview_pixmaps[camera_index] = full_pixmap
        pixmap = full_pixmap.scaled(
            240,
            135,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        button = QToolButton()
        button.setText(f"Camera index {camera_index}  |  {width} x {height}")
        button.setCheckable(True)
        button.setIcon(QIcon(pixmap))
        button.setIconSize(QSize(240, 135))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        button.setMinimumSize(270, 175)
        button.setStyleSheet("""
            QToolButton { padding:8px; text-align:center; }
            QToolButton:checked {
                border:3px solid #3498db;
                background:#213547;
                color:white;
            }
        """)
        button.clicked.connect(
            lambda _checked=False, index=camera_index: self.open_camera_output(index)
        )
        self.preview_group.addButton(button)
        self.preview_grid.addWidget(button, position // 2, position % 2)

    def _select_camera(self, camera_index):
        combo_index = self.combo.findData(camera_index)
        if combo_index >= 0:
            self.combo.setCurrentIndex(combo_index)
        self._select_preview_button(camera_index)

    def open_camera_output(self, camera_index):
        self._select_camera(camera_index)
        pixmap = self.camera_preview_pixmaps.get(camera_index)
        if pixmap is not None:
            self.video.setPixmap(
                pixmap.scaled(
                    self.video.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self.video.clear()
            self.video.setText(f"Opening camera index {camera_index}...")
        self.detail_title.setText(f"Camera index {camera_index}")
        self.camera_browser.setCurrentIndex(1)

    def show_camera_list(self):
        self.camera_browser.setCurrentIndex(0)

    def _select_preview_button(self, camera_index):
        for button in self.preview_group.buttons():
            button.setChecked(
                button.text().startswith(f"Camera index {camera_index} ")
            )

    def sync_from_camera(self):
        camera_index = self.camera.connected_index
        if camera_index is not None:
            combo_index = self.combo.findData(camera_index)
            if combo_index < 0:
                self.combo.addItem(f"Camera {camera_index}", camera_index)
                combo_index = self.combo.findData(camera_index)
            self.combo.setCurrentIndex(combo_index)
            self._select_preview_button(camera_index)

        requested = self.camera.requested_resolution
        resolution_index = self.resolution_combo.findData(requested)
        if resolution_index >= 0:
            self.resolution_combo.setCurrentIndex(resolution_index)

        resolution = self.camera.get_resolution()
        if resolution is not None:
            self.video.setText(f"Connected at {resolution[0]}x{resolution[1]}")

    def get_profile_settings(self):
        resolution = self.resolution_combo.currentData()
        return {
            "camera_index": self.combo.currentData(),
            "resolution_width": resolution[0] if resolution else None,
            "resolution_height": resolution[1] if resolution else None,
        }

    def set_profile_settings(self, settings):
        camera_index = settings.get("camera_index")
        if camera_index is not None:
            index = self.combo.findData(camera_index)
            if index < 0:
                self.combo.addItem(f"Camera {camera_index}", camera_index)
                index = self.combo.findData(camera_index)
            self.combo.setCurrentIndex(index)
            self._select_preview_button(camera_index)
            if hasattr(self, "camera_browser"):
                self.open_camera_output(camera_index)

        width = settings.get("resolution_width")
        height = settings.get("resolution_height")
        resolution = (int(width), int(height)) if width and height else None
        index = self.resolution_combo.findData(resolution)
        if index >= 0:
            self.resolution_combo.setCurrentIndex(index)

    def clear_profile_settings(self):
        self.combo.setCurrentIndex(-1)
        self.resolution_combo.setCurrentIndex(0)

    def connect(self):
        self.connect_with_current_settings()

    def current_settings_are_connected(self):
        """Return True when the open capture matches the selected USB settings."""
        if self.camera.cap is None or not self.camera.cap.isOpened():
            return False
        if self.camera.connected_index != self.combo.currentData():
            return False
        requested = self.resolution_combo.currentData()
        if self.camera.requested_resolution != requested:
            return False
        return requested is None or self.camera.get_resolution() == requested

    def connect_with_current_settings(
        self, require_exact=False, fps=None, profile_settings=None
    ):
        if profile_settings is not None:
            self.set_profile_settings(profile_settings)
            index = profile_settings.get("camera_index")
            width = profile_settings.get("resolution_width")
            height = profile_settings.get("resolution_height")
            requested = (
                (int(width), int(height)) if width and height else None
            )
        else:
            index = self.combo.currentData()
            requested = self.resolution_combo.currentData()
        if index is None:
            QMessageBox.warning(self, "Error", "Select a camera first.")
            return False
        connected = (
            self.camera.connect(index, *requested, fps=fps, settle_frames=20)
            if requested is not None
            else self.camera.connect(index, fps=fps)
        )
        if not connected:
            QMessageBox.warning(self, "Error", "Cannot open camera")
            return False

        resolution = self.camera.get_resolution()
        width, height = resolution or (0, 0)
        if requested is not None and resolution != requested:
            if require_exact:
                if not self.ensure_profile_resolution(fps=fps):
                    return False
                resolution = self.camera.get_resolution()
                width, height = resolution or (0, 0)
            else:
                requested_width, requested_height = requested
                QMessageBox.warning(
                    self,
                    "Camera Resolution Mismatch",
                    f"Requested {requested_width}x{requested_height}, but the "
                    f"camera returned {width}x{height}.\n\n"
                    "Choose another resolution or use Auto resolution.",
                )
        self.video.setText(f"Connected at {width}x{height}")
        if hasattr(self, "camera_browser"):
            self.detail_title.setText(
                f"Camera index {index}  |  {width} x {height}"
            )
            self.camera_browser.setCurrentIndex(1)
        if self.isVisible():
            self.timer.start(33)
        return True

    def ensure_profile_resolution(self, fps=None):
        """Confirm and correct a saved-profile resolution mismatch."""
        requested = self.resolution_combo.currentData()
        resolution = self.camera.get_resolution()
        if requested is None or resolution == requested:
            return True

        requested_width, requested_height = requested
        width, height = resolution or (0, 0)
        answer = QMessageBox.question(
            self,
            "Camera Resolution Mismatch",
            f"The selected profile requires "
            f"{requested_width} x {requested_height}, but the camera "
            f"connected at {width} x {height}.\n\n"
            f"Change the connected camera to "
            f"{requested_width} x {requested_height} now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self.disconnect()
            return False

        index = self.combo.currentData()
        connected = self.camera.connect(
            index,
            requested_width,
            requested_height,
            fps=fps,
            settle_frames=20,
        )
        resolution = self.camera.get_resolution() if connected else None
        width, height = resolution or (0, 0)
        if not connected or resolution != requested:
            QMessageBox.warning(
                self,
                "Resolution Change Failed",
                f"The camera still returned {width} x {height} instead "
                f"of {requested_width} x {requested_height}.\n\n"
                "The camera driver may not support this resolution with "
                "the current codec or frame rate. The camera has been "
                "disconnected to protect calibration consistency.",
            )
            self.disconnect()
            return False

        self.video.setText(f"Connected at {width}x{height}")
        if self.isVisible():
            self.timer.start(33)
        return True

    def disconnect(self):
        self.timer.stop()
        self.camera.release()
        self.video.clear()
        self.video.setText("No Camera Connected")

    def showEvent(self, event):
        super().showEvent(event)
        if self.camera.cap is not None and self.camera.cap.isOpened():
            self.sync_from_camera()
            self.timer.start(33)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def update_frame(self):
        frame = self.camera.read()
        if frame is None:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        if self.show_resolution_overlay:
            text = f"{w} x {h}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )
            cv2.rectangle(
                frame,
                (8, 8),
                (18 + text_w, 18 + text_h + baseline),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                frame,
                text,
                (13, 13 + text_h),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
        img = QImage(frame.data, w, h, w * 3, QImage.Format.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(img).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio
        ))
