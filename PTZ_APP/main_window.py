import sys

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QStackedWidget,
    QPushButton,
    QHBoxLayout,
)

# local imports
from controllers.visca_controller import ViscaController
from controllers.usb_camera_controller import USBCameraController
from pages.config_page import ConfigPage
# from pages.controls_page import ControlsPage
from pages.calibration_page import CalibrationPage


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PTZ Camera Control")
        self.resize(1100, 750)

        # controllers
        self.visca = ViscaController()
        self.usb = USBCameraController()

        self.build_ui()

    def build_ui(self):
        layout = QVBoxLayout(self)

        # ---- navbar ----
        nav = QHBoxLayout()
        btn_config = QPushButton("Configuration")
        btn_controls = QPushButton("Controls")
        btn_calib = QPushButton("Calibration")

        nav.addWidget(btn_config)
        nav.addWidget(btn_controls)
        nav.addWidget(btn_calib)
        nav.addStretch()

        # ---- pages ---- (MUST match button order!)
        self.stack = QStackedWidget()
        self.stack.addWidget(ConfigPage(self.usb, self.visca))      # Index 0: Configuration
        self.stack.addWidget(QWidget())                             # Index 1: Controls (placeholder)
        self.stack.addWidget(CalibrationPage(self.usb, self.visca)) # Index 2: Calibration

        # ---- connections ----
        btn_config.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        btn_controls.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        btn_calib.clicked.connect(lambda: self.stack.setCurrentIndex(2))

        layout.addLayout(nav)
        layout.addWidget(self.stack)


# =========================
# ENTRY POINT (IMPORTANT)
# =========================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())