import argparse

from controllers.usb_camera_controller import USBCameraController


def main():
    parser = argparse.ArgumentParser(description="Print the GUI camera resolution.")
    parser.add_argument("--index", type=int, default=0, help="Camera index (default: 0)")
    args = parser.parse_args()

    camera = USBCameraController()
    try:
        if not camera.connect(args.index):
            print(f"Cannot open camera index {args.index}")
            return 1

        frame = camera.read()
        if frame is None:
            print(f"Camera index {args.index} opened, but no frame was returned")
            return 1

        height, width = frame.shape[:2]
        print(f"Frame shape: {frame.shape}")
        print(f"Resolution: {width}x{height}")
        return 0
    finally:
        camera.release()


if __name__ == "__main__":
    raise SystemExit(main())
