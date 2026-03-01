from PyQt6.QtCore import QThread, pyqtSignal
import socket, time
from utils import (pan_mapping_func1, pan_mapping_func2,
                   pan_to_angle_linear_1, pan_to_angle_linear_2,
                   decode_visca_ptz_position)

class ReceiveWorker(QThread):
    angle_updated = pyqtSignal(float)

    def __init__(self, recv_ip, port):
        super().__init__()
        self.recv_ip = recv_ip
        self.port = port
        self._running = True

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.recv_ip, self.port))
        sock.settimeout(1.0)
        while self._running:
            try:
                data, _ = sock.recvfrom(19)
                hex_str = data.hex()
                if hex_str[16:20] == "9050" and len(data) >= 16:
                    pan_raw, _ = decode_visca_ptz_position(hex_str)
                    if 135000000 <= pan_raw <= 252644104:
                        angle = pan_to_angle_linear_1(
                            float(pan_mapping_func1(pan_raw)))
                    elif 0 <= pan_raw <= 117640200:
                        angle = pan_to_angle_linear_2(
                            float(pan_mapping_func2(pan_raw)))
                    else:
                        continue
                    self.angle_updated.emit(angle)
            except Exception:
                pass
            time.sleep(0.001)

    def stop(self):
        self._running = False
        self.wait()