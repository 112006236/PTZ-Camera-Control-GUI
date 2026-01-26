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
from controllers.config_manager import ConfigManager
from pages.config_page import ConfigPage
# from pages.controls_page import ControlsPage
from pages.calibration_page import CalibrationPage


class MainWindow(QWidget):
    """
    Main application window for PTZ Camera Control.
    Now includes ConfigManager for persistent settings across sessions.
    """
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PTZ Camera Control")
        self.resize(1100, 750)

        # Initialize configuration manager (loads config.json automatically)
        self.config = ConfigManager()
        print("="*50)
        print("PTZ Camera Control Application Started")
        print("="*50)

        # Initialize controllers
        self.visca = ViscaController()
        self.usb = USBCameraController()

        self.build_ui()

    def build_ui(self):
        """Build the user interface"""
        layout = QVBoxLayout(self)

        # ---- Navigation Bar ----
        nav = QHBoxLayout()
        
        # Create navigation buttons with styling
        btn_config = QPushButton("⚙ Configuration")
        btn_controls = QPushButton("🎮 Controls")
        btn_calib = QPushButton("📐 Calibration")
        
        # Style the navigation buttons
        button_style = """
            QPushButton {
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border: none;
                background-color: #34495e;
                color: white;
            }
            QPushButton:hover {
                background-color: #2c3e50;
            }
            QPushButton:pressed {
                background-color: #1a252f;
            }
        """
        
        for btn in [btn_config, btn_controls, btn_calib]:
            btn.setStyleSheet(button_style)

        nav.addWidget(btn_config)
        nav.addWidget(btn_controls)
        nav.addWidget(btn_calib)
        nav.addStretch()

        # ---- Page Stack ----
        # IMPORTANT: Pages MUST match button order!
        self.stack = QStackedWidget()
        
        # Index 0: Configuration page (now with ConfigManager)
        self.stack.addWidget(ConfigPage(self.usb, self.visca, self.config))
        
        # Index 1: Controls page (placeholder)
        placeholder = QWidget()
        placeholder_layout = QVBoxLayout(placeholder)
        from PyQt6.QtWidgets import QLabel
        from PyQt6.QtCore import Qt
        label = QLabel("Controls Page - Coming Soon")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("font-size: 24px; color: #95a5a6;")
        placeholder_layout.addWidget(label)
        self.stack.addWidget(placeholder)
        
        # Index 2: Calibration page
        self.stack.addWidget(CalibrationPage(self.usb, self.visca))

        # ---- Navigation Connections ----
        btn_config.clicked.connect(lambda: self.switch_page(0, "Configuration"))
        btn_controls.clicked.connect(lambda: self.switch_page(1, "Controls"))
        btn_calib.clicked.connect(lambda: self.switch_page(2, "Calibration"))

        # Add layouts to main window
        layout.addLayout(nav)
        layout.addWidget(self.stack)
    
    def switch_page(self, index, page_name):
        """
        Switch to a different page and log the action
        
        Args:
            index: Page index to switch to
            page_name: Name of the page for logging
        """
        self.stack.setCurrentIndex(index)
        print(f"→ Switched to {page_name} page")
    
    def closeEvent(self, event):
        """
        Handle application close event.
        Clean up resources before closing.
        """
        print("\n" + "="*50)
        print("Application Closing")
        print("="*50)
        
        # Close VISCA connection if open
        if self.visca.sock:
            try:
                self.visca.sock.close()
                print("✓ VISCA connection closed")
            except:
                pass
        
        # Release USB camera if open
        if hasattr(self.usb, 'cap') and self.usb.cap is not None:
            try:
                self.usb.cap.release()
                print("✓ USB camera released")
            except:
                pass
        
        print("✓ Application closed successfully")
        event.accept()


# =========================
# ENTRY POINT (IMPORTANT)
# =========================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application-wide style
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())