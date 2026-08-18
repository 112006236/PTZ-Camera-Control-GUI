# workers/detection_worker.py
import json, queue, threading
import numpy as np
import torch
import cv2
from collections import deque
from PyQt6.QtCore import QThread, pyqtSignal, QMutexLocker, QMutex
from ultralytics import YOLO
from policy import CRPolicy
from utils import pan, get_court_region, isOnCourt


class DetectionWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)  # annotated frame → ControlPage.display_frame()
    speed_updated = pyqtSignal(float)     # pan speed → CommandWorker.set_speed()
    telemetry = pyqtSignal(dict)

    def __init__(self, usb_controller, camera_json_path="camera.json"):
        super().__init__()

        # ── Device selection ──────────────────────────────────────────
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'

        # CRPolicy uses CPU on Mac because max_pool3d is not supported on MPS.
        # YOLO runs fine on MPS so it keeps self.device.
        self.policy_device = 'cpu' if self.device == 'mps' else self.device

        print(f"✓ YOLO device:   {self.device}")
        print(f"✓ Policy device: {self.policy_device}")

        # ── Models ────────────────────────────────────────────────────
        self.yolo = YOLO("models/yolov8s.pt")
        self.yolo.to(self.device)

        self.model = CRPolicy().to(self.policy_device)
        self.model.load_state_dict(
            torch.load('models/model.pth', map_location=self.policy_device)
        )
        self.model.eval()

        # ── Camera controller ─────────────────────────────────────────
        self.usb = usb_controller

        # ── Camera extrinsics from camera.json ────────────────────────
        # camera_json_path may be None when running in no-calibration / test mode.
        if camera_json_path is not None:
            with open(camera_json_path) as f:
                data = json.load(f)
            self.K          = np.array(data["K"])
            self.dist       = np.array(data.get("dist", [0, 0, 0, 0, 0]))  # backwards-compat
            self.rvec       = np.array(data["rvec"])
            self.tvec       = np.array(data["tvec"])
            self.init_angle = np.array(data["init_angle"])
            self.has_calib  = True
        else:
            # No calibration — court overlay and filtering are unavailable.
            # YOLO detection and pan tracking still run normally.
            self.K          = np.eye(3)
            self.dist       = np.zeros(5)
            self.rvec       = np.zeros((3, 1))
            self.tvec       = np.zeros((3, 1))
            self.init_angle = 0.0
            self.has_calib  = False
            print("⚠ DetectionWorker: no calibration file — court overlay disabled")

        # ── 3D court landmark points (for debug overlay) ──────────────
        self.points_3d_all = np.array([
            [ 14,    0,  7.5], [ 14,    0,  2.4], [ 14,    0, -2.4], [ 14,    0, -7.5],
            [  8.21, 0,  2.4], [  8.21, 0, -2.4],
            [  0,    0,  7.5], [  0,    0, -7.5],
            [ -8.21, 0,  2.4], [ -8.21, 0, -2.4],
            [-14,    0,  7.5], [-14,    0,  2.4], [-14,    0, -2.4], [-14,    0, -7.5],
        ])

        # ── Internal state ────────────────────────────────────────────
        self.obs_list = deque(maxlen=500)
        self._angle = 0.0
        self._debug = True
        self._filter_court = True
        self._running = True
        self._mutex = QMutex()

        # ── Camera producer thread (fixes race condition / crash) ─────
        self._frame_queue = queue.Queue(maxsize=2)
        self._cam_thread = None

    # ── Thread-safe setters (called from other threads) ───────────────

    def set_angle(self, angle: float):
        with QMutexLocker(self._mutex):
            self._angle = angle

    def set_debug(self, enabled: bool):
        with QMutexLocker(self._mutex):
            self._debug = enabled

    def set_filter_court(self, enabled: bool):
        with QMutexLocker(self._mutex):
            self._filter_court = enabled

    # ── Single-producer camera thread ─────────────────────────────────

    def _camera_producer(self):
        """The ONLY thread allowed to call usb.read().
        Runs independently and feeds frames into _frame_queue."""
        while self._running:
            frame = self.usb.read()
            if frame is None:
                continue
            # Drop the oldest frame if the consumer (run loop) is falling behind
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put(frame)

    # ── Main detection + inference loop ──────────────────────────────

    def run(self):
        speed = 0.0

        # Start dedicated camera thread — nothing else should ever call usb.read()
        self._cam_thread = threading.Thread(
            target=self._camera_producer, daemon=True
        )
        self._cam_thread.start()

        while self._running:
            # Block until a frame arrives (or timeout and re-check _running)
            try:
                # .copy() immediately so the producer thread can't
                # overwrite this buffer while we are drawing on it
                frame = self._frame_queue.get(timeout=1.0).copy()
            except queue.Empty:
                continue

            # Read shared state once per frame under mutex
            with QMutexLocker(self._mutex):
                angle = self._angle
                debug = self._debug
                filter_court = self._filter_court

            # ── YOLO detection ────────────────────────────────────────
            results = self.yolo.predict(frame, classes=[0], verbose=False)

            # ── Court projection ──────────────────────────────────────
            # Heatmap lives on self.device (MPS or CPU)
            heatmap = torch.zeros((18, 32), device=self.device)
            frame_h, frame_w = frame.shape[:2]
            court = None

            if self.has_calib:
                nrvec, ntvec = pan(angle - self.init_angle, self.rvec, self.tvec)
                # Pass actual frame size so court polygon clips correctly
                court, court_points = get_court_region(nrvec, ntvec, self.K, frame_w, frame_h, self.dist)
            else:
                nrvec, ntvec = self.rvec, self.tvec

            # ── Debug overlay ─────────────────────────────────────────
            if debug and self.has_calib and court is not None:
                # Draw court boundary)
                for pts in court_points:
                    print(f"Projected court point: {pts}")
                    if pts[0] < 0 or pts[0] >= frame_w or pts[1] < 0 or pts[1] >= frame_h:
                        continue
                    cv2.circle(frame, (int(pts[0]), int(pts[1])), 4, (0, 255, 0), -1)
                coords = np.array(
                    court.exterior.coords, dtype=np.int32
                ).reshape((-1, 1, 2))
                cv2.polylines(frame, [coords], True, (0, 255, 255), 2)

                # Pass self.dist so projection accounts for lens distortion
                projected, _ = cv2.projectPoints(
                    self.points_3d_all, nrvec, ntvec, self.K, self.dist
                )
                for i, pt in enumerate(projected.reshape(-1, 2)):
                    x = int(float(pt[0]))   # float() unwraps numpy scalar first, then int()
                    y = int(float(pt[1]))
                    if x < 0 or x >= frame_w or y < 0 or y >= frame_h:
                        continue            # skip points outside the frame entirely
                    cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
                    cv2.putText(
                        frame, str(i),
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                    )

            # ── Per-detection processing ──────────────────────────────
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy.int().tolist()[0]
                foot_point = ((x1 + x2) / 2, y2)

                # When no calibration, court is None — treat everything as on-court
                if court is None:
                    on_court = ((x2 - x1) * (y2 - y1)) > 10000  # only filter out zero-area boxes
                else:
                    # on_court = foot_point[1] > 500 and ((x2 - x1) * (y2 - y1)) > 10000
                    on_court = (
                        not filter_court
                        or court is None
                        or isOnCourt(court, foot_point)
                    )

                if on_court:
                    if debug:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame, f'{box.conf.item():.2f}',
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                        )

                    # Map detection to heatmap cell
                    col = (x1 + x2) // 160
                    row = y2 // 80
                    if 0 < row < 18 and 0 < col < 32:
                        heatmap[row, col] = 1
                else:
                    if debug:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        

            # ── Observation buffer ────────────────────────────────────
            if len(self.obs_list) == 0:
                # Pre-fill buffer on first frame so model always gets 64 frames
                for _ in range(64):
                    self.obs_list.append(heatmap.unsqueeze(0))
            else:
                self.obs_list.append(heatmap.unsqueeze(0))

            # ── AI inference ──────────────────────────────────────────
            # Move observation stack to policy_device (CPU on Mac MPS)
            observations = (
                torch.stack(list(self.obs_list)[-64:])
                .unsqueeze(0)
                .to(self.policy_device)
            )
            norm_yaw = 2 * (angle + 80) / 160 - 1
            states = torch.tensor([[norm_yaw, 1.0]]).float().to(self.policy_device)

            with torch.no_grad():
                output = self.model.act({
                    'observations': observations,
                    'states': states,
                })

            action = output['actions'][0][0].cpu().item()

            # Exponential moving average smoothing (matches original script)
            speed = speed * 0.9 + action * 0.1

            # ── Emit results to main thread ───────────────────────────
            self.telemetry.emit({
                "source": "model",
                "angle": float(angle),
                "norm_yaw": float(norm_yaw),
                "action": float(action),
                "speed": float(speed),
                "detections": int(heatmap.sum().item()),
            })
            self.speed_updated.emit(speed)
            # .copy() so the Qt main thread gets its own buffer —
            # prevents SIGABRT race condition in cv2.cvtColor on macOS
            self.frame_ready.emit(frame.copy())

    # ── Graceful shutdown ─────────────────────────────────────────────

    def stop(self):
        self._running = False
        if self._cam_thread is not None:
            self._cam_thread.join(timeout=2.0)
        self.wait()
