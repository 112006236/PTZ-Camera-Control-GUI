import cv2
import numpy as np


def _court_primitives():
    cx, cy = 1400, 750
    lane_x, lane_half = 580, 245
    basket_x = 157.5
    three_radius = 675
    arc_half = np.arcsin((three_radius - 15) / three_radius)
    primitives = [
        ("line", (0, 0), (2800, 0)),
        ("line", (2800, 0), (2800, 1500)),
        ("line", (2800, 1500), (0, 1500)),
        ("line", (0, 1500), (0, 0)),
        ("line", (cx, 0), (cx, 1500)),
        ("arc", cx, cy, 180, 0, 2 * np.pi),
        ("arc", lane_x, cy, 180, -np.pi / 2, np.pi / 2),
        ("arc", 2800 - lane_x, cy, 180, np.pi / 2, 3 * np.pi / 2),
        ("arc", basket_x, cy, three_radius, -arc_half, arc_half),
        ("arc", 2800 - basket_x, cy, three_radius, np.pi - arc_half, np.pi + arc_half),
        ("line", (0, cy - lane_half), (lane_x, cy - lane_half)),
        ("line", (lane_x, cy - lane_half), (lane_x, cy + lane_half)),
        ("line", (lane_x, cy + lane_half), (0, cy + lane_half)),
        ("line", (2800, cy - lane_half), (2800 - lane_x, cy - lane_half)),
        ("line", (2800 - lane_x, cy - lane_half), (2800 - lane_x, cy + lane_half)),
        ("line", (2800 - lane_x, cy + lane_half), (2800, cy + lane_half)),
        ("arc", basket_x, cy, 125, -np.pi / 2, np.pi / 2),
        ("arc", 2800 - basket_x, cy, 125, np.pi / 2, 3 * np.pi / 2),
    ]
    return primitives


def _sample_primitive(primitive, samples=80):
    if primitive[0] == "line":
        start = np.asarray(primitive[1], dtype=float)
        end = np.asarray(primitive[2], dtype=float)
        amount = np.linspace(0.0, 1.0, samples)
        return start[None] + amount[:, None] * (end - start)[None]
    _, cx, cy, radius, angle_start, angle_end = primitive
    angles = np.linspace(angle_start, angle_end, samples)
    return np.column_stack([
        cx + radius * np.cos(angles),
        cy + radius * np.sin(angles),
    ])


def draw_full_court(frame, homography, coord_size=(1280, 720), color=(0, 220, 60)):
    """Draw a saved DINOCalib homography on a current BGR camera frame."""
    output = frame.copy()
    frame_h, frame_w = output.shape[:2]
    coord_w, coord_h = coord_size
    template_w, template_h = 919, 492

    for primitive in _court_primitives():
        points_mm = _sample_primitive(primitive)
        template_points = np.column_stack([
            points_mm[:, 0] * template_w / 2800.0,
            points_mm[:, 1] * template_h / 1500.0,
            np.ones(len(points_mm)),
        ])
        projected = (homography @ template_points.T).T
        valid = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 1e-6)
        image_points = np.full((len(projected), 2), np.nan)
        image_points[valid, 0] = projected[valid, 0] / projected[valid, 2] * frame_w / coord_w
        image_points[valid, 1] = projected[valid, 1] / projected[valid, 2] * frame_h / coord_h

        previous = None
        for point in image_points:
            if not np.isfinite(point).all():
                previous = None
                continue
            current = (int(round(point[0])), int(round(point[1])))
            if previous is not None:
                cv2.line(output, previous, current, color, 3, cv2.LINE_AA)
            previous = current
    return output


def draw_extrinsic_court(
    frame, camera_matrix, dist_coeffs, rvec, tvec,
    color=(0, 220, 60), thickness=3,
):
    """Project the full FIBA court using an OpenCV camera pose."""
    output = frame.copy()
    frame_h, frame_w = output.shape[:2]
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    translation = np.asarray(tvec, dtype=float).reshape(3)

    for primitive in _court_primitives():
        points_cm = _sample_primitive(primitive)
        points_3d = np.column_stack([
            (points_cm[:, 0] - 1400.0) / 100.0,
            np.zeros(len(points_cm)),
            (750.0 - points_cm[:, 1]) / 100.0,
        ]).astype(np.float64)
        camera_points = (rotation @ points_3d.T).T + translation
        projected, _ = cv2.projectPoints(
            points_3d,
            np.asarray(rvec, dtype=float).reshape(3, 1),
            np.asarray(tvec, dtype=float).reshape(3, 1),
            np.asarray(camera_matrix, dtype=float).reshape(3, 3),
            np.asarray(dist_coeffs, dtype=float),
        )
        projected = projected.reshape(-1, 2)

        previous = None
        for point, camera_point in zip(projected, camera_points):
            if (
                camera_point[2] <= 1e-6
                or not np.isfinite(point).all()
                or np.max(np.abs(point)) > 1_000_000
            ):
                previous = None
                continue
            current = tuple(int(round(value)) for value in point)
            if previous is not None:
                visible, clipped_start, clipped_end = cv2.clipLine(
                    (0, 0, frame_w, frame_h), previous, current
                )
                if visible:
                    cv2.line(
                        output, clipped_start, clipped_end, color, thickness,
                        lineType=cv2.LINE_AA,
                    )
            previous = current
    return output
