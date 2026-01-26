# pages/config_page.py
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QGroupBox, QVBoxLayout
from widgets.usb_camera_widget import USBCameraWidget
from widgets.visca_widget import ViscaWidget

class ConfigPage(QWidget):
    """
    Configuration page for USB Camera and VISCA Camera settings.
    Now includes ConfigManager for persistent settings storage.
    """
    
    def __init__(self, usb_controller, visca_controller, config_manager):
        """
        Initialize ConfigPage
        
        Args:
            usb_controller: USBCameraController instance
            visca_controller: ViscaController instance
            config_manager: ConfigManager instance for persistent storage
        """
        super().__init__()
        
        self.usb_controller = usb_controller
        self.visca_controller = visca_controller
        self.config_manager = config_manager
        
        self.build_ui()

    def build_ui(self):
        """Build the user interface"""
        layout = QHBoxLayout(self)

        # USB Camera Group
        usb_group = QGroupBox("USB Camera Configuration")
        usb_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #3498db;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        usb_layout = QVBoxLayout(usb_group)
        usb_layout.addWidget(USBCameraWidget(self.usb_controller))

        # VISCA Network Group
        visca_group = QGroupBox("VISCA Network Camera Configuration")
        visca_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #e74c3c;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        visca_layout = QVBoxLayout(visca_group)
        
        # Pass config_manager to ViscaWidget for persistent settings
        visca_layout.addWidget(ViscaWidget(self.visca_controller, self.config_manager))

        # Add groups to main layout
        # USB camera takes up 3/5 of the space, VISCA takes 2/5
        layout.addWidget(usb_group, 3)
        layout.addWidget(visca_group, 2)