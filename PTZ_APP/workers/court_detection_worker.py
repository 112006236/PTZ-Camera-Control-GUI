import os
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class CourtDetectionWorker(QThread):
    """Run one DINOCalib inference without blocking the Qt event loop."""

    detection_finished = pyqtSignal(object)
    detection_failed = pyqtSignal(str)
    status_updated = pyqtSignal(str)

    @staticmethod
    def _dinocalib_to_world_m(court_point):
        """Convert DINOCalib centimetres to the PTZ court world convention."""
        dino_x, dino_y, dino_z = (float(value) for value in court_point)
        return [
            (dino_x - 1400.0) / 100.0,
            -dino_z / 100.0,
            (750.0 - dino_y) / 100.0,
        ]

    def __init__(self, frame, project_dir=None, weights_path=None, parent=None):
        super().__init__(parent)
        self.frame = frame.copy()
        app_dir = Path(__file__).resolve().parents[1]
        self.project_dir = Path(
            project_dir
            or os.environ.get(
                "DINOCALIB_DIR",
                str(app_dir / "third_party" / "dinocalib"),
            )
        )
        configured_weights = weights_path or os.environ.get("DINOCALIB_WEIGHTS")
        if configured_weights:
            self.weights_path = Path(configured_weights)
        else:
            model_dir = app_dir / "models" / "dinocalib"
            best_path = model_dir / "best.pth"
            compatibility_path = model_dir / "model.pth"
            self.weights_path = (
                best_path if best_path.is_file() else compatibility_path
            )

    def run(self):
        try:
            self._run_detection()
        except Exception as exc:
            traceback.print_exc()
            self.detection_failed.emit(f"{type(exc).__name__}: {exc}")

    def _run_detection(self):
        if self.frame is None or self.frame.size == 0:
            raise ValueError("The frozen camera frame is empty.")
        if not self.project_dir.is_dir():
            raise FileNotFoundError(f"DINOCalib folder not found: {self.project_dir}")
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                "DINOCalib model not found. Place the court checkpoint at "
                f"{self.weights_path.parent / 'best.pth'} or set DINOCALIB_WEIGHTS."
            )

        project_text = str(self.project_dir)
        if project_text not in sys.path:
            sys.path.insert(0, project_text)

        self.status_updated.emit("Loading DINOCalib model...")
        import torch
        from calibrate_video import build_transform, draw_full_court, infer_frame
        from dataset import getFIBACourtPoints
        from homography import getFIBAPoints2d
        from model import makeAdvancedModel

        input_w, input_h = 960, 540
        coord_w, coord_h = 1280, 720
        template_size = (919, 492)
        requested_device = os.environ.get("DINOCALIB_DEVICE", "auto").lower()
        use_cuda = requested_device != "cpu" and torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")

        try:
            homography, keypoints, inlier_count, confidence_threshold = self._infer_on_device(
                torch, makeAdvancedModel, build_transform, infer_frame,
                getFIBAPoints2d, device, input_w, input_h, coord_w, coord_h,
                template_size,
            )
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            is_cuda_oom = device.type == "cuda" and "out of memory" in str(exc).lower()
            if not is_cuda_oom:
                raise
            self.status_updated.emit(
                "GPU memory is full. Releasing CUDA memory and retrying on CPU..."
            )
            torch.cuda.empty_cache()
            device = torch.device("cpu")
            homography, keypoints, inlier_count, confidence_threshold = self._infer_on_device(
                torch, makeAdvancedModel, build_transform, infer_frame,
                getFIBAPoints2d, device, input_w, input_h, coord_w, coord_h,
                template_size,
            )
        if homography is None:
            detected_count = sum(point is not None for point in keypoints)
            raise RuntimeError(
                "Court homography could not be estimated "
                f"({detected_count} keypoints detected; at least 4 valid correspondences are required)."
            )

        overlay = self.frame.copy()
        draw_full_court(
            overlay,
            homography,
            template_size=template_size,
            coord_w=coord_w,
            coord_h=coord_h,
            color=(0, 220, 60),
            thickness=3,
        )

        frame_h, frame_w = self.frame.shape[:2]
        scale_x = frame_w / input_w
        scale_y = frame_h / input_h
        detected_points = []
        for point in keypoints:
            if point is None:
                detected_points.append(None)
                continue
            pixel = (float(point[0] * scale_x), float(point[1] * scale_y))
            detected_points.append(pixel)

        court_points = np.asarray(getFIBACourtPoints(), dtype=float)
        template_scale = np.array(
            [template_size[0] / 2800.0, template_size[1] / 1500.0],
            dtype=float,
        )
        frame_scale = np.array([frame_w / coord_w, frame_h / coord_h], dtype=float)
        ransac_threshold_coord_px = 35.0
        point_records = []
        for index, image_point in enumerate(detected_points):
            if index >= len(court_points):
                break
            court_point = court_points[index]
            projected_pixel = None
            error_px = None
            is_inlier = False
            if image_point is not None:
                template_point = np.array([
                    court_point[0] * template_scale[0],
                    court_point[1] * template_scale[1],
                    1.0,
                ])
                projected = np.asarray(homography, dtype=float) @ template_point
                if abs(projected[2]) > 1e-12 and np.isfinite(projected).all():
                    projected_coord = projected[:2] / projected[2]
                    projected_frame = projected_coord * frame_scale
                    projected_pixel = projected_frame.tolist()
                    error_px = float(np.linalg.norm(
                        np.asarray(image_point, dtype=float) - projected_frame
                    ))
                    detected_coord = np.asarray(image_point, dtype=float) / frame_scale
                    error_coord = float(np.linalg.norm(detected_coord - projected_coord))
                    is_inlier = error_coord <= ransac_threshold_coord_px

                detected_xy = tuple(int(round(value)) for value in image_point)
                color = (40, 210, 40) if is_inlier else (30, 30, 230)
                cv2.circle(overlay, detected_xy, 5, color, -1, lineType=cv2.LINE_AA)
                cv2.putText(
                    overlay, str(index), (detected_xy[0] + 6, detected_xy[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
                )
                if projected_pixel is not None:
                    projected_xy = tuple(int(round(value)) for value in projected_pixel)
                    cv2.drawMarker(
                        overlay, projected_xy, (0, 220, 255),
                        cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA,
                    )

            point_records.append({
                "point_index": int(index),
                "court_point": court_point.tolist(),
                "court_point_dinocalib_cm": court_point.tolist(),
                "court_point_world_m": self._dinocalib_to_world_m(court_point),
                "detected": image_point is not None,
                "image_pixel": (
                    None
                    if image_point is None
                    else [float(image_point[0]), float(image_point[1])]
                ),
                "projected_pixel": projected_pixel,
                "reprojection_error_px": error_px,
                "ransac_inlier": bool(is_inlier),
            })

        detected_records = [record for record in point_records if record["detected"]]
        errors = [
            record["reprojection_error_px"] for record in detected_records
            if record["reprojection_error_px"] is not None
        ]
        detected_count = len(detected_records)
        calculated_inliers = sum(record["ransac_inlier"] for record in detected_records)
        inlier_ratio = calculated_inliers / detected_count if detected_count else 0.0

        detected_xy = np.asarray(
            [record["image_pixel"] for record in detected_records], dtype=np.float32
        )
        coverage_ratio = 0.0
        if len(detected_xy) >= 3:
            hull = cv2.convexHull(detected_xy)
            coverage_ratio = float(cv2.contourArea(hull) / (frame_w * frame_h))

        median_error = float(np.median(errors)) if errors else None
        mean_error = float(np.mean(errors)) if errors else None
        max_error = float(np.max(errors)) if errors else None
        warnings = []
        if detected_count < 8:
            warnings.append("Few landmarks were detected.")
        if inlier_ratio < 0.60:
            warnings.append("The RANSAC inlier ratio is below 60%.")
        if coverage_ratio < 0.08:
            warnings.append("Detected landmarks cover less than 8% of the frame.")
        if median_error is not None and median_error > 25.0:
            warnings.append("The median homography error is above 25 pixels.")
        quality = "good" if not warnings else ("usable_with_warning" if calculated_inliers >= 4 else "poor")
        quality_metrics = {
            "status": quality,
            "total_model_landmarks": int(len(court_points)),
            "detected_landmarks": int(detected_count),
            "ransac_inliers": int(calculated_inliers),
            "inlier_ratio": float(inlier_ratio),
            "coverage_ratio": float(coverage_ratio),
            "mean_reprojection_error_px": mean_error,
            "median_reprojection_error_px": median_error,
            "maximum_reprojection_error_px": max_error,
            "warnings": warnings,
        }

        self.detection_finished.emit({
            "overlay": overlay,
            "homography": np.asarray(homography, dtype=float),
            "keypoints": detected_points,
            "point_records": point_records,
            "detected_count": int(detected_count),
            "inlier_count": int(calculated_inliers),
            "model_inlier_count": int(inlier_count),
            "quality_metrics": quality_metrics,
            "coordinate_mapping": {
                "source": "DINOCalib FIBA centimetres [x, y, z]",
                "target": "PTZ court metres [x, y_up, z]",
                "formula": [
                    "x = (dino_x - 1400) / 100",
                    "y = -dino_z / 100",
                    "z = (750 - dino_y) / 100",
                ],
            },
            "confidence_threshold": float(confidence_threshold),
            "device": device.type,
            "backbone": os.environ.get("DINOCALIB_BACKBONE", "vits16plus"),
            "weights_path": str(self.weights_path),
        })

    def _infer_on_device(
        self, torch, make_model, build_transform, infer_frame,
        get_field_points, device, input_w, input_h, coord_w, coord_h,
        template_size,
    ):
        backbone = os.environ.get("DINOCALIB_BACKBONE", "vits16plus")
        self.status_updated.emit(
            f"Loading DINOCalib {backbone} model on {device.type.upper()}..."
        )
        # Memory-map the checkpoint and assign its tensors directly. Loading a
        # second full copy beside the initialized model can exhaust the Windows
        # commit limit and terminate Python inside torch.load().
        raw = torch.load(
            str(self.weights_path),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model = make_model(
            dinov3_model=backbone,
            pretrained=False,
            repo_dir=str(self.project_dir / "dinov3"),
            source="local",
            use_uncertainty=False,
            use_kp_shared=True,
        )
        try:
            model.load_state_dict(state_dict, strict=False, assign=True)
            del state_dict
            del raw
            model = model.to(device)
            model.eval()

            transform = build_transform(input_w, input_h)
            field_points = get_field_points()
            last_result = (None, [], 0, 0.01)
            for confidence_threshold in (0.05, 0.02, 0.01):
                self.status_updated.emit(
                    f"Detecting court on {device.type.upper()} "
                    f"(confidence {confidence_threshold:.2f})..."
                )
                homography, keypoints, inlier_count = infer_frame(
                    self.frame,
                    model,
                    transform,
                    field_points,
                    device,
                    input_w,
                    input_h,
                    coord_w,
                    coord_h,
                    template_size,
                    conf_thresh=confidence_threshold,
                )
                last_result = (
                    homography, keypoints, inlier_count, confidence_threshold
                )
                if homography is not None:
                    return last_result
            return last_result
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
