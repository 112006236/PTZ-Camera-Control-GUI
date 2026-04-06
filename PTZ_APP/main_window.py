import sys

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QStackedWidget,
    QPushButton,
    QHBoxLayout,
)

from controllers.visca_controller import ViscaController
from controllers.usb_camera_controller import USBCameraController
from controllers.config_manager import ConfigManager
from pages.config_page import ConfigPage
from pages.control_page import ControlPage
from pages.calibration_page import CalibrationPage

class MainWindow(QWidget):
    """
    Main application window for PTZ Camera Control.

    Fix applied:
    - [FIX-4] The USB camera is no longer opened at startup.
      QStackedWidget instantiates all pages at build_ui() time, but only
      one page is visible at a time. ControlPage (and CalibrationPage) must
      open the camera in showEvent and release it in hideEvent so pages do
      not compete for the single USB device.
      MainWindow itself does nothing with the camera — that responsibility
      belongs entirely to each page.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PTZ Camera Control")
        self.resize(1100, 750)

        self.config = ConfigManager()
        print("=" * 50)
        print("PTZ Camera Control Application Started")
        print("=" * 50)

        self.visca = ViscaController()

        # [FIX-4] USBCameraController is created here so the controller object
        # is shared across pages, but the actual cv2.VideoCapture must NOT be
        # opened inside USBCameraController.__init__. If it currently is, move
        # that call to a separate open() method that each page calls in showEvent.
        self.usb = USBCameraController()

        self.build_ui()

    def build_ui(self):
        layout = QVBoxLayout(self)

        # ---- Navigation Bar ----
        nav = QHBoxLayout()

        btn_config   = QPushButton("⚙ Configuration")
        btn_controls = QPushButton("🎮 Controls")
        btn_calib    = QPushButton("📐 Calibration")

        button_style = """
            QPushButton {
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border: none;
                background-color: #34495e;
                color: white;
            }
            QPushButton:hover   { background-color: #2c3e50; }
            QPushButton:pressed { background-color: #1a252f; }
        """
        for btn in [btn_config, btn_controls, btn_calib]:
            btn.setStyleSheet(button_style)

        nav.addWidget(btn_config)
        nav.addWidget(btn_controls)
        nav.addWidget(btn_calib)
        nav.addStretch()

        # ---- Page Stack ----
        self.stack = QStackedWidget()

        # Index 0 — Configuration (does not use the USB camera)
        self.stack.addWidget(ConfigPage(self.usb, self.visca, self.config))

        # Index 1 — Controls
        # ControlPage.showEvent  → starts preview timer  (acquires camera)
        # ControlPage.hideEvent  → stops  preview timer  (releases camera)
        self.stack.addWidget(
            ControlPage(
                self.usb, self.visca, self.config,
                go_back_callback=lambda: self.switch_page(0, "Configuration")
            )
        )

        # Index 2 — Calibration
        # CalibrationPage should mirror the same showEvent/hideEvent pattern.
        self.stack.addWidget(CalibrationPage(self.usb, self.visca, self.config))

        # ---- Navigation ----
        btn_config.clicked.connect(lambda: self.switch_page(0, "Configuration"))
        btn_controls.clicked.connect(lambda: self.switch_page(1, "Controls"))
        btn_calib.clicked.connect(lambda: self.switch_page(2, "Calibration"))

        layout.addLayout(nav)
        layout.addWidget(self.stack)

    def switch_page(self, index, page_name):
        self.stack.setCurrentIndex(index)
        print(f"→ Switched to {page_name} page")

    def closeEvent(self, event):
        print("\n" + "=" * 50)
        print("Application Closing")
        print("=" * 50)

        if self.visca.sock:
            try:
                self.visca.sock.close()
                print("✓ VISCA connection closed")
            except Exception:
                pass

        if hasattr(self.usb, 'cap') and self.usb.cap is not None:
            try:
                self.usb.cap.release()
                print("✓ USB camera released")
            except Exception:
                pass

        print("✓ Application closed successfully")
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())