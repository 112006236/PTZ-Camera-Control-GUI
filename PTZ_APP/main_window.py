import sys

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QStackedWidget,
    QPushButton,
    QHBoxLayout,
    QLabel,
    QFrame,
)
from PyQt6.QtCore import Qt

from controllers.visca_controller import ViscaController
from controllers.usb_camera_controller import USBCameraController
from controllers.config_manager import ConfigManager
from pages.config_page import ConfigPage
from pages.control_page import ControlPage
from pages.calibration_page import CalibrationPage
from pages.camera_profile_page import CameraProfilePage
from ui_theme import apply_button_role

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
        self.setObjectName("mainWindow")
        self.setMinimumSize(1180, 680)
        self.resize(1550, 865)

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
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        shell = QFrame()
        shell.setObjectName("contentShell")
        shell_layout = QHBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        layout.addWidget(shell, 1)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(22, 28, 22, 28)
        sidebar_layout.setSpacing(12)

        btn_controls = QPushButton("📷 PTZ Control")
        btn_profiles = QPushButton("📁 Camera Profile")
        btn_config = QPushButton("⚙️ Configuration")
        btn_calib = QPushButton("📐 Calibration")
        self.nav_buttons = [btn_controls, btn_profiles, btn_config, btn_calib]
        for button in self.nav_buttons:
            button.setObjectName("sidebarButton")
            button.setMinimumHeight(44)

        sidebar_layout.addWidget(btn_controls)
        sidebar_layout.addStretch(1)
        sidebar_layout.addWidget(btn_profiles)
        sidebar_layout.addWidget(btn_config)
        sidebar_layout.addWidget(btn_calib)

        self.active_profile_label = QLabel()
        self.active_profile_label.setMinimumWidth(0)
        self.active_profile_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_profile_label.setObjectName("activeProfileBadge")
        self.active_profile_label.setWordWrap(True)
        self.config.active_profile_changed.connect(
            self.update_active_profile_indicator
        )
        self.update_active_profile_indicator(
            self.config.get_active_camera_profile() or ""
        )

        sidebar_layout.addSpacing(10)
        sidebar_layout.addWidget(self.active_profile_label)
        shell_layout.addWidget(sidebar)

        # ---- Page Stack ----
        self.stack = QStackedWidget()
        self.stack.setObjectName("mainStack")

        # Index 0 — Configuration
        config_page = ConfigPage(self.usb, self.visca, self.config)
        self.stack.addWidget(config_page)

        # Index 1 — Controls
        # ControlPage.showEvent  → starts preview timer  (acquires camera)
        # ControlPage.hideEvent  → stops  preview timer  (releases camera)
        self.stack.addWidget(
            ControlPage(
                self.usb, self.visca, self.config,
                go_back_callback=lambda: self.switch_page(
                    0, "Configuration", btn_config
                )
            )
        )

        # Index 2 — Calibration
        # CalibrationPage should mirror the same showEvent/hideEvent pattern.
        self.stack.addWidget(CalibrationPage(self.usb, self.visca, self.config))

        # Index 3 — Camera Profile
        self.stack.addWidget(
            CameraProfilePage(self.usb, config_page.profile_group, self.config)
        )
        self.stack.currentChanged.connect(self._apply_standard_button_theme)

        # ---- Navigation ----
        btn_config.clicked.connect(
            lambda: self.switch_page(0, "Configuration", btn_config)
        )
        btn_controls.clicked.connect(
            lambda: self.switch_page(1, "PTZ Control", btn_controls)
        )
        btn_calib.clicked.connect(
            lambda: self.switch_page(2, "Calibration", btn_calib)
        )
        btn_profiles.clicked.connect(
            lambda: self.switch_page(3, "Camera Profile", btn_profiles)
        )

        shell_layout.addWidget(self.stack, 1)
        # Apply the theme to QApplication so separate top-level dialogs such
        # as QMessageBox and QInputDialog inherit the same readable colors.
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(self._application_style())
        else:
            self.setStyleSheet(self._application_style())
        self.switch_page(1, "PTZ CONTROL", btn_controls)

    def switch_page(self, index, page_name, active_button=None):
        self.stack.setCurrentIndex(index)
        self._apply_standard_button_theme(index)
        for button in self.nav_buttons:
            button.setProperty("active", button is active_button)
            button.style().unpolish(button)
            button.style().polish(button)
        self.update_active_profile_indicator(
            self.config.get_active_camera_profile() or ""
        )
        print(f"→ Switched to {page_name} page")

    def _apply_standard_button_theme(self, index):
        """Remove legacy page-local button colors so the shared theme applies."""
        page = self.stack.widget(index) if 0 <= index < self.stack.count() else None
        if page is None:
            return
        for button in page.findChildren(QPushButton):
            apply_button_role(button)

    def update_active_profile_indicator(self, profile_name):
        if profile_name:
            self.active_profile_label.setText(f"Active Camera: {profile_name}")
            self.active_profile_label.setProperty("connected", True)
        else:
            self.active_profile_label.setText("No Active Camera Profile")
            self.active_profile_label.setProperty("connected", False)
        self.active_profile_label.style().unpolish(self.active_profile_label)
        self.active_profile_label.style().polish(self.active_profile_label)

    @staticmethod
    def _application_style():
        return """
            QWidget#mainWindow {
                background: #171819;
                color: #ececec;
                font-family: Arial, Helvetica, sans-serif;
                font-size: 14px;
            }
            QFrame#contentShell {
                background: #f7f8fa;
                border: 1px solid #303338;
                border-radius: 14px;
            }
            QFrame#sidebar {
                background: #27292d;
                border: none;
                border-top-left-radius: 14px;
                border-bottom-left-radius: 14px;
                min-width: 210px;
                max-width: 210px;
            }
            QStackedWidget#mainStack {
                background: #f7f8fa;
                border: none;
                border-top-right-radius: 14px;
                border-bottom-right-radius: 14px;
            }
            QStackedWidget#mainStack QLabel,
            QStackedWidget#mainStack QCheckBox,
            QStackedWidget#mainStack QRadioButton,
            QStackedWidget#mainStack QGroupBox {
                color: #1f2328;
            }
            QStackedWidget#mainStack QLineEdit,
            QStackedWidget#mainStack QComboBox,
            QStackedWidget#mainStack QSpinBox,
            QStackedWidget#mainStack QDoubleSpinBox,
            QStackedWidget#mainStack QListWidget {
                background: #a6afb4;
                color: #ffffff;
                border: 1px solid #929ba1;
                border-radius: 7px;
                padding: 5px 9px;
                selection-background-color: #ff9f3d;
                selection-color: #ffffff;
            }
            QStackedWidget#mainStack QComboBox QAbstractItemView {
                background: #a6afb4;
                color: #ffffff;
                border: 1px solid #929ba1;
                border-radius: 7px;
                selection-background-color: #ff9f3d;
                selection-color: #ffffff;
            }
            QPushButton {
                background-color: #7f898f;
                color: #ffffff;
                border: none;
                border-radius: 7px;
                padding: 8px 14px;
                font-weight: 700;
            }
            QPushButton:hover {
                background-color: #ff9f3d;
            }
            QPushButton:pressed {
                background-color: #e98522;
            }
            QPushButton:checked {
                background-color: #ff9f3d;
            }
            QPushButton:disabled {
                background-color: #a7afb3;
                color: #f7f8fa;
            }
            QPushButton[actionRole="primary"] { background-color: #ff9f3d; }
            QPushButton[actionRole="primary"]:hover { background-color: #ffb15f; }
            QPushButton[actionRole="primary"]:pressed { background-color: #e98522; }
            QPushButton[actionRole="connect"] { background-color: #27ae60; }
            QPushButton[actionRole="connect"]:hover { background-color: #35bf70; }
            QPushButton[actionRole="connect"]:pressed { background-color: #208e4d; }
            QPushButton[actionRole="view"] { background-color: #3498db; }
            QPushButton[actionRole="view"]:hover { background-color: #4aa7e0; }
            QPushButton[actionRole="view"]:pressed { background-color: #287fb8; }
            QPushButton[actionRole="edit"] { background-color: #16a085; }
            QPushButton[actionRole="edit"]:hover { background-color: #21b89a; }
            QPushButton[actionRole="edit"]:pressed { background-color: #117d68; }
            QPushButton[actionRole="warning"] { background-color: #f39c12; }
            QPushButton[actionRole="warning"]:hover { background-color: #f5ad35; }
            QPushButton[actionRole="warning"]:pressed { background-color: #cc810d; }
            QPushButton[actionRole="danger"] { background-color: #e74c3c; }
            QPushButton[actionRole="danger"]:hover { background-color: #ed6658; }
            QPushButton[actionRole="danger"]:pressed { background-color: #c43d30; }
            QPushButton[actionRole="neutral"]:checked,
            QPushButton[actionRole="primary"]:checked,
            QPushButton[actionRole="connect"]:checked,
            QPushButton[actionRole="view"]:checked,
            QPushButton[actionRole="edit"]:checked,
            QPushButton[actionRole="warning"]:checked,
            QPushButton[actionRole="danger"]:checked {
                background-color: #ff9f3d;
            }
            QPushButton[actionRole="primary"]:disabled,
            QPushButton[actionRole="connect"]:disabled,
            QPushButton[actionRole="view"]:disabled,
            QPushButton[actionRole="edit"]:disabled,
            QPushButton[actionRole="warning"]:disabled,
            QPushButton[actionRole="danger"]:disabled {
                background-color: #aeb6bf;
                color: #f7f8fa;
            }
            QPushButton#sidebarButton {
                background: #34373c;
                color: #ffffff;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 0 14px;
                font-weight: 700;
                text-align: left;
            }
            QPushButton#sidebarButton:hover {
                background: #41454b;
                border-color: #5a5f66;
            }
            QPushButton#sidebarButton[active="true"] {
                background: #ff9f3d;
                border-color: #ffb86b;
            }
            QLabel#activeProfileBadge {
                background: #3b3e43;
                color: #d8dadd;
                border: 1px solid #51555b;
                border-radius: 8px;
                padding: 10px;
                font-size: 12px;
                font-weight: 700;
            }
            QLabel#activeProfileBadge[connected="true"] {
                background: #244b36;
                color: #d9f5e5;
                border-color: #3b8059;
            }
            QStackedWidget#mainStack QGroupBox {
                background: #ffffff;
                color: #1f2328;
                border: 1px solid #d4d8dd;
                border-radius: 10px;
                margin-top: 14px;
                padding-top: 8px;
                font-size: 14px;
                font-weight: 700;
            }
            QStackedWidget#mainStack QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 0 14px;
                background: #f7f8fa;
                color: #1f2328;
            }
            QPushButton, QLineEdit, QComboBox, QPlainTextEdit,
            QTextEdit, QListWidget, QScrollArea {
                border-radius: 7px;
            }
            QToolTip {
                background: #27292d;
                color: #ffffff;
                border: 1px solid #ff9f3d;
                border-radius: 6px;
                padding: 6px;
            }
            QMessageBox, QInputDialog {
                background: #202124;
                color: #ffffff;
            }
            QMessageBox QLabel,
            QMessageBox QLabel#qt_msgbox_label,
            QMessageBox QLabel#qt_msgbox_informativelabel,
            QInputDialog QLabel {
                background: transparent;
                color: #ffffff;
            }
            QMessageBox QLabel#qt_msgbox_label,
            QMessageBox QLabel#qt_msgbox_informativelabel {
                min-width: 320px;
            }
            QMessageBox QPushButton, QInputDialog QPushButton {
                background: #59636b;
                color: #ffffff;
                border: none;
                border-radius: 7px;
                min-width: 84px;
                min-height: 32px;
                padding: 4px 14px;
                font-weight: 700;
            }
            QMessageBox QPushButton:hover, QInputDialog QPushButton:hover {
                background: #ff9f3d;
            }
        """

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
