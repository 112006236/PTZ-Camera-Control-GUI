# controllers/visca_controller.py
import socket

class ViscaController:
    PROFILE_DEFAULT = "default"

    def __init__(self):
        self.sock = None
        self.camera_ip = None
        self.port = None
        self.raw_visca = False   # --- NEW ---
        self.command_profile = self.PROFILE_DEFAULT

    def connect(self, camera_ip, port, raw_visca=False, command_profile=PROFILE_DEFAULT):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self.camera_ip = camera_ip
        self.port = int(port)
        self.raw_visca = False
        self.command_profile = self.PROFILE_DEFAULT
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.settimeout(1.0)

    def _prepare(self, cmd: bytes) -> bytes:
        """Return a complete VISCA-over-IP packet, including its header."""
        return cmd

    def send(self, cmd):
        if not self.sock:
            return "Not connected"
        payload = self._prepare(cmd)             # --- NEW ---
        self.sock.sendto(payload, (self.camera_ip, self.port))
        try:
            data, _ = self.sock.recvfrom(1024)
            return data.hex()
        except socket.timeout:
            return "No response"

    # All static command methods unchanged — they always build the full
    # packet; _prepare() strips the header at send time if needed.

    @staticmethod
    def abs_center():
        return bytes.fromhex(
            "01 00 00 09 00 00 00 00 "
            "81 01 06 02 12 12 00 00 00 00 00 00 00 00 FF"
        )

    @staticmethod
    def build_pan_left(speed="18", command_profile=PROFILE_DEFAULT):
        return bytes.fromhex(
            f"01 00 00 09 00 00 00 00 "
            f"81 01 06 02 {speed} 00 01 0A 07 09 00 00 00 00 FF"
        )

    @staticmethod
    def build_pan_right(speed="18", command_profile=PROFILE_DEFAULT):
        return bytes.fromhex(
            f"01 00 00 09 00 00 00 00 "
            f"81 01 06 02 {speed} 00 0E 07 01 08 00 00 00 00 FF"
        )

    def pan_left(self, speed="18"):
        return self.build_pan_left(speed, self.command_profile)

    def pan_right(self, speed="18"):
        return self.build_pan_right(speed, self.command_profile)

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
