from PyQt6.QtCore import QThread, QMutex
import socket, time
from utils import visca_speed_mapping

VISCA_QUERY_POS = bytes.fromhex("01 00 00 05 00 00 00 00 81 09 06 12 FF")

class CommandWorker(QThread):
    def __init__(self, send_ip, port):
        super().__init__()
        self.send_ip = send_ip
        self.port = port
        self._speed = 0.0
        self._mutex = QMutex()
        self._running = True

    def set_speed(self, speed: float):
        self._mutex.lock()
        self._speed = speed
        self._mutex.unlock()

    def run(self):
        last_state = None
        last_speed_str = None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            while self._running:
                # [FIX-2] Poll camera for position every tick so ReceiveWorker
                # gets a stream of packets to decode into pan angles.
                # The original command_loop() does this at the top of every
                # 30 ms iteration — without it ReceiveWorker receives nothing
                # and angle stays 0.0, so the court overlay never moves.
                sock.sendto(VISCA_QUERY_POS, (self.send_ip, self.port))

                self._mutex.lock()
                speed = self._speed
                self._mutex.unlock()

                speed_str = visca_speed_mapping(abs(speed) * 30)

                if speed < 0:
                    if last_state != "left" or speed_str != last_speed_str:
                        cmd = bytes.fromhex(
                            f"01 00 00 09 00 00 00 00 "
                            f"81 01 06 02 {speed_str} 00 01 0A 07 09 00 00 00 00 FF")
                        sock.sendto(cmd, (self.send_ip, self.port))
                        last_state = "left"
                        last_speed_str = speed_str
                elif speed > 0:
                    if last_state != "right" or speed_str != last_speed_str:
                        cmd = bytes.fromhex(
                            f"01 00 00 09 00 00 00 00 "
                            f"81 01 06 02 {speed_str} 00 0E 07 01 08 00 00 00 00 FF")
                        sock.sendto(cmd, (self.send_ip, self.port))
                        last_state = "right"
                        last_speed_str = speed_str
                else:
                    if last_state is not None:
                        sock.sendto(bytes.fromhex(
                            "01 00 00 09 00 00 00 00 "
                            "81 01 06 01 01 01 01 03 FF"),
                            (self.send_ip, self.port))
                        sock.sendto(bytes.fromhex(
                            "01 00 00 09 00 00 00 00 "
                            "81 01 06 01 08 08 03 03 FF"),
                            (self.send_ip, self.port))
                        last_state = None
                        last_speed_str = None

                time.sleep(0.03)

    def stop(self):
        self._running = False
        self.wait()