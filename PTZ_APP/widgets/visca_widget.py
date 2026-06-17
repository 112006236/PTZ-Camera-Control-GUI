# widgets/visca_widget.py
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFormLayout, QMessageBox, QCheckBox, QComboBox
)
from PyQt6.QtCore import Qt

class ViscaWidget(QWidget):
    def __init__(self, visca_controller, config_manager):
        super().__init__()
        self.visca = visca_controller
        self.config = config_manager
        self.build_ui()
        self.load_settings()
        
        if self.auto_connect_checkbox.isChecked():
            self.connect()

    def build_ui(self):
        layout = QVBoxLayout(self)
        form = QFormLayout()
        
        self.ip_input = QLineEdit()
        self.ip_input.setPlaceholderText("e.g., 192.168.1.100")
        
        self.port_input = QLineEdit()
        self.port_input.setPlaceholderText("e.g., 1259")
        
        self.auto_connect_checkbox = QCheckBox("Auto-connect on startup")
        self.auto_connect_checkbox.setToolTip(
            "Automatically connect to VISCA camera when application starts"
        )

        # --- NEW: Raw VISCA mode toggle ---
        self.raw_visca_checkbox = QCheckBox("Raw VISCA mode (no IP header)")
        self.raw_visca_checkbox.setToolTip(
            "Enable for cameras that expect plain VISCA commands\n"
            "without the 8-byte VISCA-over-IP framing header.\n"
            "Example: PTZOptics cameras in serial-bridged mode."
        )

        self.profile_input = QComboBox()
        self.profile_input.addItem("Default PTZ", "default")
        self.profile_input.addItem("IPEVO Continuous", "ipevo_continuous")
        self.profile_input.setToolTip(
            "Select how LEFT/RIGHT pan packets are built.\n"
            "Default PTZ keeps the existing GUI and automatic-tracking commands.\n"
            "IPEVO Continuous uses the 81 01 06 01 continuous pan commands."
        )
        
        self.status_label = QLabel("● Not Connected")
        self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        
        connect_btn = QPushButton("🔌 Connect VISCA")
        connect_btn.setStyleSheet("""
            QPushButton { background-color: #3498db; color: white; padding: 8px; font-weight: bold; }
            QPushButton:hover { background-color: #2980b9; }
        """)
        connect_btn.clicked.connect(self.connect)
        
        save_btn = QPushButton("💾 Save Settings")
        save_btn.setStyleSheet("""
            QPushButton { background-color: #27ae60; color: white; padding: 8px; font-weight: bold; }
            QPushButton:hover { background-color: #229954; }
        """)
        save_btn.clicked.connect(self.save_settings)
        
        disconnect_btn = QPushButton("⏏ Disconnect")
        disconnect_btn.setStyleSheet("""
            QPushButton { background-color: #95a5a6; color: white; padding: 8px; }
            QPushButton:hover { background-color: #7f8c8d; }
        """)
        disconnect_btn.clicked.connect(self.disconnect)

        form.addRow("Camera IP:", self.ip_input)
        form.addRow("Port:", self.port_input)
        form.addRow("Command Profile:", self.profile_input)
        form.addRow("", self.auto_connect_checkbox)
        form.addRow("", self.raw_visca_checkbox)   # sits below auto-connect
        form.addRow("Status:", self.status_label)
        form.addRow(connect_btn)
        
        button_row = QHBoxLayout()
        button_row.addWidget(save_btn)
        button_row.addWidget(disconnect_btn)
        form.addRow(button_row)

        test_label = QLabel("Camera Test Controls")
        test_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        form.addRow(test_label)

        btns = QHBoxLayout()
        test_actions = [
            ("⌂ Center", "Center"),
            ("← Left",   "Left"),
            ("Right →",  "Right"),
            ("⏹ Stop",   "Stop"),
            ("❓ Query",  "Query"),
        ]
        for label, action in test_actions:
            btn = QPushButton(label)
            if action in ("Left", "Right"):
                btn.pressed.connect(lambda a=action: self.send(a))
                btn.released.connect(lambda: self.send("Stop"))
                btn.setToolTip("Hold to move. Release to stop.")
            else:
                btn.clicked.connect(lambda checked, a=action: self.send(a))
            btn.setMinimumWidth(80)
            btns.addWidget(btn)

        self.output = QLabel("Ready - Configure and connect to camera")
        self.output.setStyleSheet(
            "background:#111; color:#00ff00; padding:8px; "
            "font-family: 'Courier New', monospace; border-radius: 3px;"
        )
        self.output.setWordWrap(True)
        self.output.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.output.setMinimumHeight(80)

        layout.addLayout(form)
        layout.addWidget(QLabel(""))
        layout.addLayout(btns)
        layout.addWidget(self.output)

    def load_settings(self):
        try:
            visca_config = self.config.get_visca_config()
            
            self.ip_input.setText(visca_config.get("ip", "192.168.1.10"))
            self.port_input.setText(str(visca_config.get("port", 1259)))
            self.auto_connect_checkbox.setChecked(visca_config.get("auto_connect", False))
            # --- NEW: restore raw mode flag ---
            self.raw_visca_checkbox.setChecked(visca_config.get("raw_visca", False))
            profile = visca_config.get("command_profile", "default")
            idx = self.profile_input.findData(profile)
            self.profile_input.setCurrentIndex(idx if idx >= 0 else 0)
            
            last_connected = visca_config.get("last_connected")
            raw_tag = " [Raw VISCA]" if visca_config.get("raw_visca") else ""
            profile_tag = self.profile_input.currentText()
            if last_connected:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}{raw_tag}\n"
                    f"Profile: {profile_tag}\n"
                    f"Last connected: {last_connected[:16]}"
                )
            else:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}{raw_tag}\n"
                    f"Profile: {profile_tag}"
                )
            print("✓ VISCA settings loaded from config")
        except Exception as e:
            print(f"⚠ Error loading VISCA settings: {e}")
            self.output.setText(f"Error loading settings: {str(e)}")

    def save_settings(self):
        try:
            ip = self.ip_input.text().strip()
            port_text = self.port_input.text().strip()
            
            if not ip:
                QMessageBox.warning(self, "Invalid Input", "Please enter a valid IP address.")
                return
            if not port_text:
                QMessageBox.warning(self, "Invalid Input", "Please enter a valid port number.")
                return
            
            try:
                port = int(port_text)
                if port < 1 or port > 65535:
                    raise ValueError("Port must be between 1 and 65535")
            except ValueError as e:
                QMessageBox.warning(self, "Invalid Port",
                    f"Please enter a valid port number (1-65535).\n{str(e)}")
                return
            
            raw = self.raw_visca_checkbox.isChecked()
            profile = self.profile_input.currentData() or "default"
            profile_label = self.profile_input.currentText()

            # --- NEW: pass raw_visca into config ---
            success = self.config.set_visca_config(
                ip, port,
                self.auto_connect_checkbox.isChecked(),
                raw_visca=raw,
                command_profile=profile,
            )
            
            if success:
                raw_tag = " | Raw VISCA" if raw else ""
                QMessageBox.information(self, "Settings Saved",
                    f"VISCA configuration saved successfully!\n\n"
                    f"IP: {ip}\nPort: {port}\n"
                    f"Auto-connect: {'Enabled' if self.auto_connect_checkbox.isChecked() else 'Disabled'}\n"
                    f"Mode: {'Raw VISCA' if raw else 'VISCA over IP'}\n"
                    f"Command Profile: {profile_label}"
                )
                self.output.setText(
                    f"✓ Settings saved\nIP: {ip}\nPort: {port}{raw_tag}\n"
                    f"Profile: {profile_label}"
                )
            else:
                QMessageBox.warning(self, "Save Failed",
                    "Failed to save VISCA configuration.\nPlease check file permissions.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error saving settings: {str(e)}")

    def connect(self):
        try:
            ip   = self.ip_input.text().strip()
            port = self.port_input.text().strip()
            raw  = self.raw_visca_checkbox.isChecked()   # --- NEW ---
            profile = self.profile_input.currentData() or "default"
            profile_label = self.profile_input.currentText()
            
            if not ip or not port:
                self.output.setText("⚠ Please enter IP address and port")
                return
            
            # --- NEW: pass raw_visca flag ---
            self.visca.connect(ip, port, raw_visca=raw, command_profile=profile)
            
            self.status_label.setText("● Connected")
            self.status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            
            self.config.set_visca_config(ip, port,
                self.auto_connect_checkbox.isChecked(),
                raw_visca=raw,
                command_profile=profile)
            self.config.update_visca_last_connected()
            
            mode = "Raw VISCA" if raw else "VISCA over IP"
            self.output.setText(
                f"✓ Connected successfully\n"
                f"IP: {ip}\nPort: {port}\n"
                f"Mode: {mode}\n"
                f"Profile: {profile_label}\n"
                f"Ready for commands"
            )
            print(f"✓ VISCA connected to {ip}:{port} [{mode}, {profile_label}]")
            
        except Exception as e:
            self.status_label.setText("● Connection Failed")
            self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
            self.output.setText(f"✗ Connection failed: {str(e)}")
            QMessageBox.critical(self, "VISCA Connection Error",
                f"Failed to connect to VISCA camera.\n\nError: {str(e)}\n\n"
                f"Please check:\n• Camera is powered on\n• Network connection is working\n"
                f"• IP address and port are correct\n• Firewall is not blocking the connection"
            )

    def disconnect(self):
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
        if not self.visca.sock:
            self.output.setText("⚠ Not connected - Please connect first")
            QMessageBox.warning(self, "Not Connected", "Please connect to the VISCA camera first.")
            return
        try:
            cmd_map = {
                "Center": self.visca.abs_center(),
                "Left":   self.visca.pan_left(),
                "Right":  self.visca.pan_right(),
                "Stop":   self.visca.stop(),
                "Query":  self.visca.query_pos(),
            }
            if action not in cmd_map:
                self.output.setText(f"✗ Unknown action: {action}")
                return
            
            reply = self.visca.send(cmd_map[action])
            
            if reply == "No response":
                self.output.setText(f"⚠ {action} sent\nResponse: No response from camera")
            elif reply == "Not connected":
                self.output.setText("⚠ Not connected")
            else:
                self.output.setText(f"✓ {action} sent\nResponse: {reply}")
            print(f"VISCA '{action}' → {reply}")
        except Exception as e:
            self.output.setText(f"✗ Error sending {action}: {str(e)}")
            print(f"Error sending VISCA command: {e}")
