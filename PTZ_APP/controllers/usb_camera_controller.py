# controllers/usb_camera_controller.py
import cv2

class USBCameraController:
    def __init__(self):
        self.cap = None

    def list_cameras(self, max_devices=10):
        cameras = []
        for i in range(max_devices):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cameras.append(i)
                cap.release()
        return cameras

    def connect(self, index):
        self.cap = cv2.VideoCapture(index)
        return self.cap.isOpened()

    def read(self):
        if not self.cap:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None