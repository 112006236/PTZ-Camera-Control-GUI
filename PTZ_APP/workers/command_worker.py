from PyQt6.QtCore import QThread, QMutex, pyqtSignal
import socket, time
from controllers.visca_controller import ViscaController
from utils import visca_speed_mapping

VISCA_QUERY_POS = bytes.fromhex("01 00 00 05 00 00 00 00 81 09 06 12 FF")

class CommandWorker(QThread):
    telemetry = pyqtSignal(dict)

    def __init__(
        self, send_ip, port, command_profile="default", raw_visca=False,
        pan_left_limit_angle=None, pan_right_limit_angle=None
    ):
        super().__init__()
        self.send_ip = send_ip
        self.port = port
        self.command_profile = command_profile or ViscaController.PROFILE_DEFAULT
        self.raw_visca = False
        self._speed = 0.0
        self._angle = None
        self._manual_override = False
        self.pan_left_limit_angle = pan_left_limit_angle
        self.pan_right_limit_angle = pan_right_limit_angle
        self._mutex = QMutex()
        self._running = True

    def _prepare(self, cmd: bytes) -> bytes:
        return cmd

    def set_speed(self, speed: float):
        self._mutex.lock()
        self._speed = speed
        self._mutex.unlock()

    def set_angle(self, angle: float):
        self._mutex.lock()
        self._angle = float(angle)
        self._mutex.unlock()

    def set_manual_override(self, enabled: bool):
        self._mutex.lock()
        self._manual_override = bool(enabled)
        self._mutex.unlock()

    def _limits_enabled(self):
        return (
            self.pan_left_limit_angle is not None
            and self.pan_right_limit_angle is not None
        )

    def _apply_pan_limits(self, speed: float, angle):
        if not self._limits_enabled():
            return speed, None
        if angle is None:
            return 0.0, "waiting_for_angle"

        low = min(float(self.pan_left_limit_angle), float(self.pan_right_limit_angle))
        high = max(float(self.pan_left_limit_angle), float(self.pan_right_limit_angle))
        eps = 0.05

        if speed < 0 and angle <= low + eps:
            return 0.0, "left_limit"
        if speed > 0 and angle >= high - eps:
            return 0.0, "right_limit"
        return speed, None

    def run(self):
        last_state = None
        last_speed_str = None

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            while self._running:
                query_cmd = self._prepare(VISCA_QUERY_POS)
                sock.sendto(query_cmd, (self.send_ip, self.port))
                print(f"[VISCA] QUERY_POS → {query_cmd.hex(' ').upper()}")

                self._mutex.lock()
                speed = self._speed
                angle = self._angle
                manual_override = self._manual_override
                self._mutex.unlock()

                if manual_override:
                    # The GUI sends the manual VISCA packet directly. Do not
                    # let the automatic state machine immediately overwrite it.
                    last_state = None
                    last_speed_str = None
                    time.sleep(0.03)
                    continue

                speed, limit_reason = self._apply_pan_limits(speed, angle)

                speed_str = visca_speed_mapping(abs(speed) * 30)

                if speed < 0:
                    if last_state != "left" or speed_str != last_speed_str:
                        cmd = ViscaController.build_pan_left(
                            speed_str, self.command_profile
                        )
                        payload = self._prepare(cmd)
                        sock.sendto(payload, (self.send_ip, self.port))
                        self.telemetry.emit({
                            "source": "visca",
                            "event": "pan",
                            "direction": "left",
                            "speed": float(speed),
                            "speed_hex": speed_str,
                            "command_profile": self.command_profile,
                            "angle": None if angle is None else float(angle),
                            "limit_reason": limit_reason,
                            "packet": payload.hex(" ").upper(),
                        })
                        print(f"[VISCA] PAN LEFT  speed={speed:.3f} speed_str={speed_str} → {payload.hex(' ').upper()}")
                        last_state = "left"
                        last_speed_str = speed_str

                elif speed > 0:
                    if last_state != "right" or speed_str != last_speed_str:
                        cmd = ViscaController.build_pan_right(
                            speed_str, self.command_profile
                        )
                        payload = self._prepare(cmd)
                        sock.sendto(payload, (self.send_ip, self.port))
                        self.telemetry.emit({
                            "source": "visca",
                            "event": "pan",
                            "direction": "right",
                            "speed": float(speed),
                            "speed_hex": speed_str,
                            "command_profile": self.command_profile,
                            "angle": None if angle is None else float(angle),
                            "limit_reason": limit_reason,
                            "packet": payload.hex(" ").upper(),
                        })
                        print(f"[VISCA] PAN RIGHT speed={speed:.3f} speed_str={speed_str} → {payload.hex(' ').upper()}")
                        last_state = "right"
                        last_speed_str = speed_str

                else:
                    if last_state is not None:
                        cmd1 = bytes.fromhex("01 00 00 09 00 00 00 00 81 01 06 01 01 01 01 03 FF")
                        cmd2 = bytes.fromhex("01 00 00 09 00 00 00 00 81 01 06 01 08 08 03 03 FF")
                        payload1 = self._prepare(cmd1)
                        payload2 = self._prepare(cmd2)
                        sock.sendto(payload1, (self.send_ip, self.port))
                        print(f"[VISCA] STOP (1/2) → {payload1.hex(' ').upper()}")
                        sock.sendto(payload2, (self.send_ip, self.port))
                        self.telemetry.emit({
                            "source": "visca",
                            "event": "stop",
                            "direction": "stop",
                            "speed": 0.0,
                            "command_profile": self.command_profile,
                            "angle": None if angle is None else float(angle),
                            "limit_reason": limit_reason,
                            "packet": f"{payload1.hex(' ').upper()} | {payload2.hex(' ').upper()}",
                        })
                        print(f"[VISCA] STOP (2/2) → {payload2.hex(' ').upper()}")
                        last_state = None
                        last_speed_str = None

                time.sleep(0.03)

    def stop(self):
        self._running = False
        self.wait()
