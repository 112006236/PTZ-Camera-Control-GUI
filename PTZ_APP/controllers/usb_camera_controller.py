# controllers/usb_camera_controller.py
import platform

import cv2


class USBCameraController:
    def __init__(self):
        self.cap = None
        self.actual_resolution = None
        self.connected_index = None
        self.requested_resolution = None
        self.requested_fps = None

    @staticmethod
    def _open_capture(index):
        """Use DirectShow on Windows for predictable USB mode negotiation."""
        if platform.system() == "Windows":
            return cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
        return cv2.VideoCapture(int(index))

    @staticmethod
    def _fourcc_text(value):
        value = int(round(value))
        text = "".join(chr((value >> (8 * offset)) & 0xFF) for offset in range(4))
        return text if all(32 <= ord(char) <= 126 for char in text) else "unknown"

    def list_cameras(self, max_devices=10):
        cameras = []
        for i in range(max_devices):
            cap = self._open_capture(i)
            if cap.isOpened():
                cameras.append(i)
                cap.release()
        return cameras

    def capture_camera_previews(self, max_devices=10, settle_frames=3):
        """Capture one identifying frame per camera without keeping ports open."""
        active_index = self.connected_index
        active_resolution = self.requested_resolution
        active_fps = self.requested_fps
        was_connected = self.cap is not None and self.cap.isOpened()
        if was_connected:
            self.release()

        previews = []
        for index in range(max_devices):
            cap = self._open_capture(index)
            if not cap.isOpened():
                cap.release()
                continue
            frame = None
            for _ in range(max(1, int(settle_frames))):
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    frame = candidate
            cap.release()
            if frame is not None:
                previews.append((index, frame))

        if was_connected and active_index is not None:
            if active_resolution is None:
                self.connect(active_index, fps=active_fps)
            else:
                self.connect(
                    active_index,
                    active_resolution[0],
                    active_resolution[1],
                    fps=active_fps,
                )
        return previews

    def connect(self, index, width=None, height=None, fps=None, settle_frames=6):
        self.release()
        requested_resolution = (
            (int(width), int(height))
            if width is not None and height is not None
            else None
        )
        fps_candidates = [float(fps)] if fps is not None else [None, 25.0, 30.0]
        last_capture = None
        last_resolution = None
        last_fps = None

        for attempt_index, candidate_fps in enumerate(fps_candidates):
            cap = self._open_capture(index)
            if not cap.isOpened():
                cap.release()
                continue

            if requested_resolution is not None:
                # AVer requires MJPEG for its high-resolution USB modes.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_resolution[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_resolution[1])
            if candidate_fps is not None:
                cap.set(cv2.CAP_PROP_FPS, candidate_fps)

            actual_resolution = None
            # Some Windows drivers return one or more frames from the previous
            # mode before the new format becomes active.
            for _ in range(max(1, int(settle_frames))):
                ret, frame = cap.read()
                if ret and frame is not None:
                    actual_resolution = (frame.shape[1], frame.shape[0])

            last_capture = cap
            last_resolution = actual_resolution
            last_fps = candidate_fps

            if requested_resolution is None or actual_resolution == requested_resolution:
                break

            # DirectShow cannot reliably renegotiate the same device while the
            # previous FPS attempt still owns its capture handle.
            if attempt_index < len(fps_candidates) - 1:
                cap.release()
                last_capture = None

        if last_capture is None or not last_capture.isOpened():
            self.cap = None
            return False

        self.cap = last_capture
        self.connected_index = int(index)
        self.requested_resolution = requested_resolution
        self.requested_fps = last_fps
        self.actual_resolution = last_resolution
        try:
            backend_name = self.cap.getBackendName()
        except cv2.error:
            backend_name = "unknown"
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        actual_codec = self._fourcc_text(self.cap.get(cv2.CAP_PROP_FOURCC))
        print(
            f"USB camera {index}: requested={requested_resolution or 'Auto'} "
            f"actual={last_resolution or 'Unavailable'} backend={backend_name} "
            f"codec={actual_codec} fps={actual_fps:.2f}"
        )
        return True

    def get_resolution(self):
        if self.cap is None or not self.cap.isOpened():
            return None
        if self.actual_resolution is not None:
            return self.actual_resolution
        return (int(round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))),
                int(round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

    def read(self):
        if not self.cap:
            return None
        ret, frame = self.cap.read()
        if ret and frame is not None:
            self.actual_resolution = (frame.shape[1], frame.shape[0])
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self.actual_resolution = None
            self.connected_index = None
            self.requested_resolution = None
            self.requested_fps = None
