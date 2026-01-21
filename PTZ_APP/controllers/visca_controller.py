# controllers/visca_controller.py
import socket

class ViscaController:
    def __init__(self):
        self.sock = None
        self.camera_ip = None
        self.port = None

    def connect(self, camera_ip, port):
        self.camera_ip = camera_ip
        self.port = int(port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.settimeout(1.0)

    def send(self, cmd):
        if not self.sock:
            return "Not connected"
        self.sock.sendto(cmd, (self.camera_ip, self.port))
        try:
            data, _ = self.sock.recvfrom(1024)
            return data.hex()
        except socket.timeout:
            return "No response"

    @staticmethod
    def abs_center():
        return bytes.fromhex(
            "01 00 00 09 00 00 00 00 "
            "81 01 06 02 12 12 00 00 00 00 00 00 00 00 FF"
        )

    @staticmethod
    def pan_left(speed="18"):
        return bytes.fromhex(
            f"01 00 00 09 00 00 00 00 "
            f"81 01 06 02 {speed} 00 01 0A 07 09 00 00 00 00 FF"
        )

    @staticmethod
    def pan_right(speed="18"):
        return bytes.fromhex(
            f"01 00 00 09 00 00 00 00 "
            f"81 01 06 02 {speed} 00 0E 07 01 08 00 00 00 00 FF"
        )

    @staticmethod
    def stop():
        return bytes.fromhex(
            "01 00 00 09 00 00 00 00 "
            "81 01 06 01 08 08 03 03 FF"
        )

    @staticmethod
    def query_pos():
        return bytes.fromhex(
            "01 00 00 05 00 00 00 00 "
            "81 09 06 12 FF"
        )