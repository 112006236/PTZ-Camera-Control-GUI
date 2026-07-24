# widgets/visca_widget.py
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFormLayout, QMessageBox, QCheckBox, QComboBox,
    QApplication
)
from PyQt6.QtCore import Qt, QTimer, QEvent
import socket
from workers.receive_worker import ReceiveWorker

class ViscaWidget(QWidget):
    def __init__(self, visca_controller, config_manager):
        super().__init__()
        self.visca = visca_controller
        self.config = config_manager
        self.receive_worker = None
        self.current_angle = None
        self.manual_left_limit_angle = None
        self.manual_right_limit_angle = None
        self._manual_pan_key = None
        self._manual_commands_enabled = False
        self._disconnected_by_user = False
        self._manual_output_lines = []
        self._event_filter_installed = False
        self.query_timer = QTimer()
        self.query_timer.timeout.connect(self._send_query_pos)
        self.build_ui()
        self.load_settings()
        
        if self.auto_connect_checkbox.isChecked():
            self.connect()

    def build_ui(self):
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        
        self.ip_input = QLineEdit()
        self.ip_input.setPlaceholderText("e.g., 192.168.1.100")
        
        self.port_input = QLineEdit()
        self.port_input.setPlaceholderText("e.g., 1259")

        self.listen_ip_input = QLineEdit()
        self.listen_ip_input.setPlaceholderText("e.g., 192.168.1.163 or 0.0.0.0")
        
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

        self.status_label = QLabel("● Not Connected")
        self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")

        self.angle_label = QLabel("Current Angle: --")
        self.angle_label.setStyleSheet(
            "background: #17202a; color: #f4d03f; padding: 6px; "
            "font-weight: bold;"
        )
        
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
        form.addRow("Laptop Listen IP:", self.listen_ip_input)
        form.addRow("", self.auto_connect_checkbox)
        form.addRow("", self.raw_visca_checkbox)   # sits below auto-connect
        form.addRow("Status:", self.status_label)
        form.addRow("Angle:", self.angle_label)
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
                btn.pressed.connect(lambda a=action: self._start_manual_pan(a))
                btn.released.connect(self._stop_manual_pan)
                btn.setToolTip("Hold to move. Release to stop.")
            else:
                btn.clicked.connect(lambda checked, a=action: self.send(a))
            btn.setMinimumWidth(80)
            btns.addWidget(btn)

        limit_title = QLabel("Manual Pan Angle Limits")
        limit_title.setStyleSheet("font-weight: bold; margin-top: 8px;")
        self.limit_summary_label = QLabel()
        self.limit_summary_label.setStyleSheet(
            "background:#1c2833; color:#ecf0f1; padding:6px;"
        )
        self.limit_summary_label.setWordWrap(True)

        limit_btns = QHBoxLayout()
        btn_set_left = QPushButton("Set Left Limit")
        btn_set_left.clicked.connect(lambda: self._set_manual_limit("left"))
        btn_set_right = QPushButton("Set Right Limit")
        btn_set_right.clicked.connect(lambda: self._set_manual_limit("right"))
        btn_clear_limits = QPushButton("Clear Limits")
        btn_clear_limits.clicked.connect(self._clear_manual_limits)
        limit_btns.addWidget(btn_set_left)
        limit_btns.addWidget(btn_set_right)
        limit_btns.addWidget(btn_clear_limits)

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
        layout.addWidget(limit_title)
        layout.addWidget(self.limit_summary_label)
        layout.addLayout(limit_btns)
        layout.addWidget(self.output)

    def load_settings(self):
        try:
            visca_config = self.config.get_visca_config()
            
            self.ip_input.setText(visca_config.get("ip", "192.168.1.10"))
            self.port_input.setText(str(visca_config.get("port", 1259)))
            self.listen_ip_input.setText(visca_config.get("listen_ip", "0.0.0.0"))
            self.auto_connect_checkbox.setChecked(visca_config.get("auto_connect", False))
            # --- NEW: restore raw mode flag ---
            self.raw_visca_checkbox.setChecked(visca_config.get("raw_visca", False))
            self.manual_left_limit_angle = visca_config.get("manual_left_limit_angle")
            self.manual_right_limit_angle = visca_config.get("manual_right_limit_angle")
            self._refresh_limit_labels()
            
            last_connected = visca_config.get("last_connected")
            raw_tag = " [Raw VISCA]" if visca_config.get("raw_visca") else ""
            if last_connected:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}{raw_tag}\n"
                    f"Listen IP: {visca_config.get('listen_ip', '0.0.0.0')}\n"
                    f"Last connected: {last_connected[:16]}"
                )
            else:
                self.output.setText(
                    f"Settings loaded\n"
                    f"IP: {visca_config['ip']}\n"
                    f"Port: {visca_config['port']}{raw_tag}\n"
                    f"Listen IP: {visca_config.get('listen_ip', '0.0.0.0')}"
                )
            print("✓ VISCA settings loaded from config")
        except Exception as e:
            print(f"⚠ Error loading VISCA settings: {e}")
            self.output.setText(f"Error loading settings: {str(e)}")

    def _ensure_visca_config_loaded(self):
        if not self.visca or not self.config:
            return
        visca_config = self.config.get_visca_config()
        if not self.visca.camera_ip and visca_config.get("ip"):
            self.visca.camera_ip = visca_config.get("ip")
        if not self.visca.port and visca_config.get("port"):
            self.visca.port = int(visca_config.get("port"))
        self.visca.raw_visca = bool(visca_config.get("raw_visca", False))

    def _listen_ip(self):
        return self.listen_ip_input.text().strip() or "0.0.0.0"

    def save_settings(self):
        try:
            ip = self.ip_input.text().strip()
            port_text = self.port_input.text().strip()
            listen_ip = self._listen_ip()
            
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

            # --- NEW: pass raw_visca into config ---
            success = self.config.set_visca_config(
                ip, port,
                self.auto_connect_checkbox.isChecked(),
                raw_visca=raw,
                listen_ip=listen_ip,
                command_profile="default",
            )
            
            if success:
                raw_tag = " | Raw VISCA" if raw else ""
                QMessageBox.information(self, "Settings Saved",
                    f"VISCA configuration saved successfully!\n\n"
                    f"IP: {ip}\nPort: {port}\n"
                    f"Listen IP: {listen_ip}\n"
                    f"Auto-connect: {'Enabled' if self.auto_connect_checkbox.isChecked() else 'Disabled'}\n"
                    f"Mode: {'Raw VISCA' if raw else 'VISCA over IP'}"
                )
                self.output.setText(
                    f"✓ Settings saved\nIP: {ip}\nPort: {port}{raw_tag}\n"
                    f"Listen IP: {listen_ip}"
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
            listen_ip = self._listen_ip()
            raw  = self.raw_visca_checkbox.isChecked()   # --- NEW ---
            
            if not ip or not port:
                self.output.setText("⚠ Please enter IP address and port")
                return
            
            # --- NEW: pass raw_visca flag ---
            self.visca.connect(ip, port, raw_visca=raw, command_profile="default")
            
            self.status_label.setText("● Connected")
            self.status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
            
            self.config.set_visca_config(ip, port,
                self.auto_connect_checkbox.isChecked(),
                raw_visca=raw,
                listen_ip=listen_ip,
                command_profile="default")
            self.config.update_visca_last_connected()
            self._manual_commands_enabled = True
            self._disconnected_by_user = False
            self._start_angle_updates(int(port), raw, listen_ip)
            
            mode = "Raw VISCA" if raw else "VISCA over IP"
            self.output.setText(
                f"✓ Connected successfully\n"
                f"IP: {ip}\nPort: {port}\n"
                f"Listen IP: {listen_ip}\n"
                f"Mode: {mode}\n"
                f"Ready for commands"
            )
            print(f"✓ VISCA connected to {ip}:{port} [{mode}]")
            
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
            self._manual_commands_enabled = False
            self._disconnected_by_user = True
            self._stop_angle_updates()
            self.status_label.setText("● Disconnected")
            self.status_label.setStyleSheet("color: #95a5a6; font-weight: bold;")
            self.angle_label.setText("Current Angle: --")
            self.output.setText("Disconnected from camera")
            print("✓ VISCA disconnected")
        except Exception as e:
            self.output.setText(f"Error during disconnect: {str(e)}")

    def send(self, action):
        if not self._manual_commands_enabled:
            self.output.setText("⚠ Not connected - Please connect first")
            QMessageBox.warning(self, "Not Connected", "Please connect to the VISCA camera first.")
            return
        try:
            if action == "Stop":
                self._stop_manual_pan()
                return
            cmd_map = {
                "Center": self.visca.abs_center(),
                "Left":   self.visca.pan_left(speed="06"),
                "Right":  self.visca.pan_right(speed="06"),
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

    def _send_manual_packet(self, cmd: bytes):
        if not self._manual_commands_enabled:
            self.output.setText("⚠ Not connected - Please connect first")
            return False
        if not self.visca.camera_ip or not self.visca.port:
            self.output.setText("⚠ Not connected - Please connect first")
            return False
        try:
            payload = self.visca._prepare(cmd)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(payload, (self.visca.camera_ip, self.visca.port))
            self._append_manual_output(payload)
            return True
        except Exception as e:
            self.output.setText(f"✗ Error sending manual command: {str(e)}")
            print(f"Error sending manual VISCA command: {e}")
            return False

    def _append_manual_output(self, payload: bytes):
        self._manual_output_lines.append(payload.hex(" ").upper())
        self._manual_output_lines = self._manual_output_lines[-6:]
        self.output.setText("Manual VISCA packets:\n" + "\n".join(self._manual_output_lines))

    def _start_manual_pan(self, action: str):
        if action == "Left":
            cmd = self.visca.pan_left(speed="06")
        elif action == "Right":
            cmd = self.visca.pan_right(speed="06")
        else:
            return
        if self._send_manual_packet(cmd):
            print(f"VISCA manual '{action}' moving")

    def _stop_manual_pan(self):
        nudge_left = bytes.fromhex(
            "01 00 00 09 00 00 00 00 81 01 06 01 01 01 01 03 FF"
        )
        sent_nudge = self._send_manual_packet(nudge_left)
        sent_stop = self._send_manual_packet(self.visca.stop())
        if sent_nudge and sent_stop:
            print("VISCA manual stop")

    def _is_text_editing_focus(self):
        focus = QApplication.focusWidget()
        return isinstance(focus, (QLineEdit, QComboBox))

    def eventFilter(self, obj, event):
        if (
            self.isVisible()
            and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
            and not self._is_text_editing_focus()
        ):
            if event.isAutoRepeat():
                return True
            action = "Left" if event.key() == Qt.Key.Key_Left else "Right"
            if event.type() == QEvent.Type.KeyPress:
                if self._manual_pan_key != action:
                    self._manual_pan_key = action
                    self._start_manual_pan(action)
                return True
            if self._manual_pan_key == action:
                self._manual_pan_key = None
                self._stop_manual_pan()
                return True
        return super().eventFilter(obj, event)

    def _start_angle_updates(self, port: int, raw_visca: bool, listen_ip=None):
        self._stop_angle_updates()
        self.receive_worker = ReceiveWorker(port, listen_ip or self._listen_ip())
        self.receive_worker.angle_updated.connect(self._on_angle_updated)
        self.receive_worker.telemetry.connect(self._on_position_telemetry)
        self.receive_worker.start()
        self.query_timer.start(100)

    def _stop_angle_updates(self):
        self.query_timer.stop()
        if self.receive_worker is not None:
            self.receive_worker.stop()
            self.receive_worker = None

    def _send_query_pos(self):
        if not self.visca.camera_ip or not self.visca.port:
            return
        payload = self.visca.query_pos()
        if self.visca.raw_visca and len(payload) > 8:
            payload = payload[8:]
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(payload, (self.visca.camera_ip, self.visca.port))
        except Exception:
            pass

    def _on_angle_updated(self, angle: float):
        self.current_angle = float(angle)
        self.angle_label.setText(f"Current Angle: {angle:.2f}°")

    def _on_position_telemetry(self, event: dict):
        angle = event.get("angle")
        pan_raw = event.get("pan_raw")
        if angle is None:
            return
        self.current_angle = float(angle)
        if pan_raw is None:
            self.angle_label.setText(f"Current Angle: {float(angle):.2f}°")
        else:
            self.angle_label.setText(
                f"Current Angle: {float(angle):.2f}°  |  Raw: {pan_raw}"
            )

    def _format_limit(self, angle):
        return "--" if angle is None else f"{float(angle):.2f}°"

    def _refresh_limit_labels(self):
        self.limit_summary_label.setText(
            "Left Limit: "
            f"{self._format_limit(self.manual_left_limit_angle)}  |  "
            "Right Limit: "
            f"{self._format_limit(self.manual_right_limit_angle)}"
        )

    def _set_manual_limit(self, side: str):
        if self.current_angle is None:
            QMessageBox.warning(
                self,
                "No Angle Yet",
                "No live angle has been received yet. Connect VISCA and wait for the angle to update."
            )
            return
        if side == "left":
            self.manual_left_limit_angle = self.current_angle
        else:
            self.manual_right_limit_angle = self.current_angle
        if self.config:
            self.config.set_manual_pan_limit(side, self.current_angle)
        self._refresh_limit_labels()
        self.output.setText(
            f"✓ Saved {side} pan limit: {self.current_angle:.2f}°"
        )

    def _clear_manual_limits(self):
        self.manual_left_limit_angle = None
        self.manual_right_limit_angle = None
        if self.config:
            self.config.set_manual_pan_limit("left", None)
            self.config.set_manual_pan_limit("right", None)
        self._refresh_limit_labels()
        self.output.setText("✓ Manual pan limits cleared")

    def closeEvent(self, event):
        if self._manual_pan_key is not None:
            self._stop_manual_pan()
            self._manual_pan_key = None
        self._stop_angle_updates()
        app = QApplication.instance()
        if app is not None and self._event_filter_installed:
            app.removeEventFilter(self)
            self._event_filter_installed = False
        super().closeEvent(event)

    def hideEvent(self, event):
        if self._manual_pan_key is not None:
            self._stop_manual_pan()
            self._manual_pan_key = None
        self._stop_angle_updates()
        app = QApplication.instance()
        if app is not None and self._event_filter_installed:
            app.removeEventFilter(self)
            self._event_filter_installed = False
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        app = QApplication.instance()
        if app is not None and not self._event_filter_installed:
            app.installEventFilter(self)
            self._event_filter_installed = True
        self._ensure_visca_config_loaded()
        if (
            not self._disconnected_by_user
            and self.visca.camera_ip
            and self.visca.port
        ):
            self._start_angle_updates(
                int(self.visca.port),
                self.visca.raw_visca,
                self._listen_ip(),
            )
