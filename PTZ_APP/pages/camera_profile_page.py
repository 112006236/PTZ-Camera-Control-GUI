from PyQt6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from widgets.usb_camera_widget import USBCameraWidget


class CameraProfilePage(QWidget):
    """Placeholder for the camera profile layout rework."""

    def __init__(self, usb_controller, profile_panel):
        super().__init__()
        layout = QVBoxLayout(self)
        title = QLabel("Camera Profile")
        title.setStyleSheet("font-size:22px; font-weight:bold; padding:6px;")
        layout.addWidget(title)

        content = QHBoxLayout()
        camera_group = QGroupBox("Camera Feed")
        camera_layout = QVBoxLayout(camera_group)
        self.camera_feed = USBCameraWidget(
            usb_controller,
            show_resolution_overlay=True,
            show_controls=False,
        )
        camera_layout.addWidget(self.camera_feed)

        profile_panel.setMinimumWidth(400)
        profile_panel.setMaximumWidth(520)
        content.addWidget(camera_group, 3)
        content.addWidget(profile_panel, 2)
        layout.addLayout(content, 1)

    def showEvent(self, event):
        super().showEvent(event)
        self.camera_feed.sync_from_camera()
        self.camera_feed.timer.start(33)

    def hideEvent(self, event):
        self.camera_feed.timer.stop()
        super().hideEvent(event)
