# controllers/usb_camera_controller.py
import cv2

class USBCameraController:
    def __init__(self):
        self.cap = None
        self.actual_resolution = None
        self.connected_index = None
        self.requested_resolution = None

    def list_cameras(self, max_devices=10):
        cameras = []
        for i in range(max_devices):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cameras.append(i)
                cap.release()
        return cameras

    def connect(self, index, width=None, height=None):
        self.release()
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap = None
            return False

        if width is not None and height is not None:
            # MJPEG is commonly needed for higher USB camera resolutions.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        self.connected_index = int(index)
        self.requested_resolution = (
            (int(width), int(height))
            if width is not None and height is not None
            else None
        )

        ret, frame = self.cap.read()
        if ret and frame is not None:
            self.actual_resolution = (frame.shape[1], frame.shape[0])
        else:
            self.actual_resolution = None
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
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self.actual_resolution = None
            self.connected_index = None
            self.requested_resolution = None
