import argparse

import cv2


MODES = (
    ("Auto/default", None, None, None, None),
    ("720p MJPG 25", 1280, 720, "MJPG", 25),
    ("720p MJPG 30", 1280, 720, "MJPG", 30),
    ("1080p MJPG 25", 1920, 1080, "MJPG", 25),
    ("1080p MJPG 30", 1920, 1080, "MJPG", 30),
    ("1080p YUY2 25", 1920, 1080, "YUY2", 25),
    ("1080p YUY2 30", 1920, 1080, "YUY2", 30),
)


def fourcc_text(value):
    value = int(round(value))
    text = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))
    return text if all(32 <= ord(char) <= 126 for char in text) else repr(text)


def open_camera(index, backend):
    if backend == "dshow":
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if backend == "msmf":
        return cv2.VideoCapture(index, cv2.CAP_MSMF)
    return cv2.VideoCapture(index)


def test_mode(index, backend, mode, settle_frames):
    label, width, height, codec, fps = mode
    capture = open_camera(index, backend)
    if not capture.isOpened():
        print(f"{label:<18} FAILED: camera could not be opened")
        capture.release()
        return

    if codec:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
    if width and height:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        capture.set(cv2.CAP_PROP_FPS, fps)

    frame = None
    for _ in range(settle_frames):
        ok, candidate = capture.read()
        if ok and candidate is not None:
            frame = candidate

    try:
        backend_name = capture.getBackendName()
    except cv2.error:
        backend_name = "unknown"

    reported_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    reported_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    reported_fps = capture.get(cv2.CAP_PROP_FPS)
    reported_codec = fourcc_text(capture.get(cv2.CAP_PROP_FOURCC))
    returned_size = (
        f"{frame.shape[1]}x{frame.shape[0]}" if frame is not None else "NO FRAME"
    )
    requested = (
        "driver default"
        if width is None
        else f"{width}x{height} {codec} {fps} FPS"
    )

    print(f"\n{label}")
    print(f"  Requested:      {requested}")
    print(f"  Backend:        {backend_name}")
    print(f"  Reported codec: {reported_codec}")
    print(f"  Reported FPS:   {reported_fps:.2f}")
    print(f"  Reported size:  {reported_width}x{reported_height}")
    print(f"  Returned frame: {returned_size}")
    capture.release()


def main():
    parser = argparse.ArgumentParser(
        description="Compare Windows camera capture modes and returned frame sizes."
    )
    parser.add_argument("--index", type=int, default=0, help="Camera index")
    parser.add_argument(
        "--backend",
        choices=("auto", "dshow", "msmf"),
        default="auto",
        help="OpenCV video backend (default: auto, matching the GUI)",
    )
    parser.add_argument(
        "--settle-frames",
        type=int,
        default=10,
        help="Frames read before reporting each mode (default: 10)",
    )
    args = parser.parse_args()

    print(f"OpenCV: {cv2.__version__}")
    print(f"Camera index: {args.index}")
    print(f"Requested backend: {args.backend}")
    print("Close the GUI, OBS, browser previews, and other camera applications first.")

    for mode in MODES:
        test_mode(args.index, args.backend, mode, max(1, args.settle_frames))


if __name__ == "__main__":
    main()
