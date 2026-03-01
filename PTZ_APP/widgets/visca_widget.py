# widgets/visca_widget.py
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFormLayout, QMessageBox, QCheckBox
)
from PyQt6.QtCore import Qt

class ViscaWidget(QWidget):
    """
    VISCA Camera Configuration Widget with persistent settings.
    Allows users to configure, test, and save VISCA connection parameters.
    """
    
    def __init__(self, visca_controller, config_manager):
        """
        Initialize ViscaWidget
        
        Args:
            visca_controller: ViscaController instance
            config_manager: ConfigManager instance for persistent storage
        """
        super().__init__()
        self.visca = visca_controller
        self.config = config_manager
        self.build_ui()
        self.load_settings()
        
        # Auto-connect if enabled in settings
        if self.auto_connect_checkbox.isChecked():
            self.connect()

    def build_ui(self):
        """Build the user interface"""
        layout = QVBoxLayout(self)

        # Connection settings form
        form = QFormLayout()
        
        # IP Address input
        self.ip_input = QLineEdit()
        self.ip_input.setPlaceholderText("e.g., 192.168.1.100")
        
        # Port input
        self.port_input = QLineEdit()
        self.port_input.setPlaceholderText("e.g., 1259")
        
        # Auto-connect checkbox
        self.auto_connect_checkbox = QCheckBox("Auto-connect on startup")
        self.auto_connect_checkbox.setToolTip(
            "Automatically connect to VISCA camera when application starts"
        )
        
        # Connection status label
        self.status_label = QLabel("● Not Connected")
        self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        
        # Connect button
        connect_btn = QPushButton("🔌 Connect VISCA")
        connect_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        connect_btn.clicked.connect(self.connect)
        
        # Save settings button
        save_btn = QPushButton("💾 Save Settings")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
        """)
        save_btn.clicked.connect(self.save_settings)
        
        # Disconnect button
        disconnect_btn = QPushButton("⏏ Disconnect")
        disconnect_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        disconnect_btn.clicked.connect(self.disconnect)

        # Add widgets to form
        form.addRow("Camera IP:", self.ip_input)
        form.addRow("Port:", self.port_input)
        form.addRow("", self.auto_connect_checkbox)
        form.addRow("Status:", self.status_label)
        form.addRow(connect_btn)
        
        # Button row for save and disconnect
        button_row = QHBoxLayout()
        button_row.addWidget(save_btn)
        button_row.addWidget(disconnect_btn)
        form.addRow(button_row)

        # Test controls section
        test_label = QLabel("Camera Test Controls")
        test_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        form.addRow(test_label)

        # PTZ test buttons
        btns = QHBoxLayout()
        test_actions = [
            ("⌂ Center", "Center"),
            ("← Left", "Left"),
            ("Right →", "Right"),
            ("⏹ Stop", "Stop"),
            ("❓ Query", "Query")
        ]
        
        for label, action in test_actions:
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked, a=action: self.send(a))
            btn.setMinimumWidth(80)
            btns.addWidget(btn)

        # Output display
        self.output = QLabel("Ready - Configure and connect to camera")
        self.output.setStyleSheet(
            "background:#111; color:#00ff00; padding:8px; "
            "font-family: 'Courier New', monospace; border-radius: 3px;"
        )
        self.output.setWordWrap(True)
        self.output.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.output.setMinimumHeight(80)

        # Add all layouts to main layout
        layout.addLayout(form)
        layout.addWidget(QLabel(""))  # Spacer
        layout.addLayout(btns)
        layout.addWidget(self.output)

    def load_settings(self):
        """Load VISCA settings from configuration file"""
        try:
            visca_config = self.config.get_visca_config()
            
            # Populate UI fields with saved values
            self.ip_input.setText(visca_config.get("ip", "192.168.1.10"))
            self.port_input.setText(str(visca_config.get("port", 1259)))
            self.auto_connect_checkbox.setChecked(visca_config.get("auto_connect", False))
            
            # Update output display
            last_connected = visca_config.get("last_connected")
            if last_connected:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}\n"
                    f"Last connected: {last_connected[:16]}"
                )
            else:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}"
                )
            
            print(f"✓ VISCA settings loaded from config")
            
        except Exception as e:
            print(f"⚠ Error loading VISCA settings: {e}")
            self.output.setText(f"Error loading settings: {str(e)}")
    
    def save_settings(self):
        """Save VISCA settings to configuration file"""
        try:
            # Validate inputs
            ip = self.ip_input.text().strip()
            port_text = self.port_input.text().strip()
            
            if not ip:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    "Please enter a valid IP address."
                )
                return
            
            if not port_text:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    "Please enter a valid port number."
                )
                return
            
            try:
                port = int(port_text)
                if port < 1 or port > 65535:
                    raise ValueError("Port must be between 1 and 65535")
            except ValueError as e:
                QMessageBox.warning(
                    self,
                    "Invalid Port",
                    f"Please enter a valid port number (1-65535).\n{str(e)}"
                )
                return
            
            # Save to config
            success = self.config.set_visca_config(
                ip,
                port,
                self.auto_connect_checkbox.isChecked()
            )
            
            if success:
                QMessageBox.information(
                    self, 
                    "Settings Saved", 
                    f"VISCA configuration saved successfully!\n\n"
                    f"IP: {ip}\n"
                    f"Port: {port}\n"
                    f"Auto-connect: {'Enabled' if self.auto_connect_checkbox.isChecked() else 'Disabled'}"
                )
                self.output.setText(
                    f"✓ Settings saved\n"
                    f"IP: {ip}\n"
                    f"Port: {port}"
                )
            else:
                QMessageBox.warning(
                    self,
                    "Save Failed",
                    "Failed to save VISCA configuration.\n"
                    "Please check file permissions."
                )
                
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Error saving settings: {str(e)}"
            )

    def connect(self):
        """Connect to VISCA camera"""
        try:
            ip = self.ip_input.text().strip()
            port = self.port_input.text().strip()
            
            if not ip or not port:
                self.output.setText("⚠ Please enter IP address and port")
                return
            
            # Attempt connection
            self.visca.connect(ip, port)
            
            # Update status
            self.status_label.setText("● Connected")
            self.status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            
            # Auto-save IP/port to config so it's globally available
            self.config.set_visca_config(
                ip, port, self.auto_connect_checkbox.isChecked()
            )
            self.config.update_visca_last_connected()
            
            # Update output
            self.output.setText(
                f"✓ Connected successfully\n"
                f"IP: {ip}\n"
                f"Port: {port}\n"
                f"Ready for commands"
            )
            
            print(f"✓ VISCA connected to {ip}:{port}")
            
        except Exception as e:
            self.status_label.setText("● Connection Failed")
            self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
            
            self.output.setText(f"✗ Connection failed: {str(e)}")
            
            QMessageBox.critical(
                self, 
                "VISCA Connection Error", 
                f"Failed to connect to VISCA camera.\n\n"
                f"Error: {str(e)}\n\n"
                f"Please check:\n"
                f"• Camera is powered on\n"
                f"• Network connection is working\n"
                f"• IP address and port are correct\n"
                f"• Firewall is not blocking the connection"
            )

    def disconnect(self):
        """Disconnect from VISCA camera"""
        try:
            if self.visca.sock:
                self.visca.sock.close()
                self.visca.sock = None
                
            self.status_label.setText("● Disconnected")
            self.status_label.setStyleSheet("color: #95a5a6; font-weight: bold;")
            
            self.output.setText("Disconnected from camera")
            
            print("✓ VISCA disconnected")
            
        except Exception as e:
            self.output.setText(f"Error during disconnect: {str(e)}")

    def send(self, action):
        """
        Send a command to VISCA camera
        
        Args:
            action: Command action name (Center, Left, Right, Stop, Query)
        """
        if not self.visca.sock:
            self.output.setText("⚠ Not connected - Please connect first")
            QMessageBox.warning(
                self,
                "Not Connected",
                "Please connect to the VISCA camera first."
            )
            return
        
        try:
            # Map actions to commands
            cmd_map = {
                "Center": self.visca.abs_center(),
                "Left": self.visca.pan_left(),
                "Right": self.visca.pan_right(),
                "Stop": self.visca.stop(),
                "Query": self.visca.query_pos(),
            }
            
            if action not in cmd_map:
                self.output.setText(f"✗ Unknown action: {action}")
                return
            
            # Send command
            reply = self.visca.send(cmd_map[action])
            
            # Display result
            if reply == "No response":
                self.output.setText(
                    f"⚠ {action} command sent\n"
                    f"Response: No response from camera"
                )
            elif reply == "Not connected":
                self.output.setText("⚠ Not connected")
            else:
                self.output.setText(
                    f"✓ {action} command sent\n"
                    f"Response: {reply}"
                )
            
            print(f"VISCA command '{action}' → {reply}")
            
        except Exception as e:
            self.output.setText(f"✗ Error sending {action}: {str(e)}")
            print(f"Error sending VISCA command: {e}")