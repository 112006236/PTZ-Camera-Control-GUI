# pages/config_page.py
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QGroupBox, QVBoxLayout
from widgets.usb_camera_widget import USBCameraWidget
from widgets.visca_widget import ViscaWidget

class ConfigPage(QWidget):
    def __init__(self, usb_controller, visca_controller):
        super().__init__()

        layout = QHBoxLayout(self)

        usb_group = QGroupBox("USB Camera")
        usb_layout = QVBoxLayout(usb_group)
        usb_layout.addWidget(USBCameraWidget(usb_controller))

        visca_group = QGroupBox("VISCA Network Test")
        visca_layout = QVBoxLayout(visca_group)
        visca_layout.addWidget(ViscaWidget(visca_controller))

        layout.addWidget(usb_group, 3)
        layout.addWidget(visca_group, 2)
