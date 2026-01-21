# widgets/visca_widget.py
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFormLayout, QMessageBox
)

class ViscaWidget(QWidget):
    def __init__(self, visca_controller):
        super().__init__()
        self.visca = visca_controller
        self.build_ui()

    def build_ui(self):
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.ip_input = QLineEdit("192.168.1.xx")
        self.port_input = QLineEdit("1259")

        connect_btn = QPushButton("Connect VISCA")
        connect_btn.clicked.connect(self.connect)

        form.addRow("Camera IP:", self.ip_input)
        form.addRow("Port:", self.port_input)
        form.addRow(connect_btn)

        btns = QHBoxLayout()
        for name in ["Center", "Left", "Right", "Stop", "Query"]:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, n=name: self.send(n))
            btns.addWidget(btn)

        self.output = QLabel("VISCA output")
        self.output.setStyleSheet("background:#111; color:#00ff00; padding:6px;")

        layout.addLayout(form)
        layout.addLayout(btns)
        layout.addWidget(self.output)

    def connect(self):
        try:
            self.visca.connect(self.ip_input.text(), self.port_input.text())
            self.output.setText("Connected")
        except Exception as e:
            QMessageBox.critical(self, "VISCA Error", str(e))

    def send(self, action):
        cmd_map = {
            "Center": self.visca.abs_center(),
            "Left": self.visca.pan_left(),
            "Right": self.visca.pan_right(),
            "Stop": self.visca.stop(),
            "Query": self.visca.query_pos(),
        }
        reply = self.visca.send(cmd_map[action])
        self.output.setText(f"{action} → {reply}")
