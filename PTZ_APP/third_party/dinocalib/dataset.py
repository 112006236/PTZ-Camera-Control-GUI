"""
Dataset for the advanced DINOv3 model.

Provides:
  - getFIBACourtPoints / getFIBACourtPrimitives / getFieldPoints (court geometry)
  - default_fiba_court_kp_heatmap_channels
  - CourtInOutMaskDataset
  - FIBAGeometryDataset  (training dataset used by train.py)

FIBAGeometryDataset returns (image_tensor, target_dict) where target_dict has:
  heatmaps                : (N+1, H/4, W/4)  court KP heatmaps
  primitive_line_heatmaps : (18,  H/4, W/4)  primitive line rasters
  primitive_kp_hm         : (18, K, H/4, W/4) per-primitive KP disks
  mask                    : (H, W)             binary in/out court mask
  image_name              : str
  img                     : np.ndarray (H,W,3) resized RGB before transforms
  H_img_to_template       : (3,3) float32 tensor
"""

import os
import numpy as np
import cv2
from typing import Optional, Callable, Tuple
from PIL import Image
import torch
from torchvision import transforms as T

# ── court geometry ─────────────────────────────────────────────────────────────

def getFieldPoints():
    FIELD_LENGTH = 2800
    FIELD_WIDTH = 1500
    points = []
    u0 = 175
    r = 30
    u = u0
    s = 0
    for j in range(0, 7):
        for i in range(0, 13):
            points.append([i * FIELD_LENGTH / 12, FIELD_WIDTH - s, 0])
        s += u
        u += r
    basket_x_shift = 120 + 15 + 45 / 2
    basket_z_pos = -305
    points.append([basket_x_shift, FIELD_WIDTH / 2, basket_z_pos])
    points.append([FIELD_LENGTH - basket_x_shift, FIELD_WIDTH / 2, basket_z_pos])
    return np.array(points, dtype=float)


def getFIBACourtPoints(n_arc=12, n_line=4):
    """FIBA basketball court keypoints (N,3) in mm. Default params match training."""
    CX = 2800 / 2
    CY = 1500 / 2
    LANE_X = 580
    LANE_TOP = 490 / 2
    FT_RADIUS = 180
    THREE_R = 675
    THREE_FLAT = 15
    THREE_CURVE_START = 282.5
    CENTER_R = 180
    BASKET_X_OFF = 120 + 15 + 22.5
    BASKET_Z = -305

    points = []

    def arc(cx, cy, r, a1, a2, n, z=0):
        for a in np.linspace(a1, a2, n + 1):
            points.append([cx + r * np.cos(a), cy + r * np.sin(a), z])

    def line(x1, y1, x2, y2, n, z=0):
        for t in np.linspace(0, 1, n + 1):
            points.append([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, z])

    line(0, 0, 2800, 0, n_line * 2)
    line(2800, 0, 2800, 1500, n_line * 2)
    line(2800, 1500, 0, 1500, n_line * 2)
    line(0, 1500, 0, 0, n_line * 2)
    line(CX, 0, CX, 1500, n_line)
    arc(CX, CY, CENTER_R, 0, 2 * np.pi, n_arc) # remove the center circle

    for bx in [0, 2800]:
        sign = 1 if bx == 0 else -1
        lx = bx + sign * LANE_X
        top = CY + LANE_TOP
        bot = CY - LANE_TOP
        line(bx, bot, lx, bot, n_line)
        line(lx, bot, lx, top, n_line)
        line(lx, top, bx, top, n_line)

    arc(LANE_X, CY, FT_RADIUS, -np.pi / 2, np.pi / 2, int(n_arc / 2))
    arc(2800 - LANE_X, CY, FT_RADIUS, np.pi / 2, 3 * np.pi / 2, int(n_arc / 2))

    sin_a = (THREE_R - THREE_FLAT) / THREE_R
    arc_half_angle = np.arcsin(sin_a)
    arc(BASKET_X_OFF, CY, THREE_R, -arc_half_angle, arc_half_angle, n_arc)
    line(0, CY - THREE_R + THREE_FLAT, THREE_CURVE_START - 50, CY - THREE_R + THREE_FLAT, 2)
    line(0, CY + THREE_R - THREE_FLAT, THREE_CURVE_START - 50, CY + THREE_R - THREE_FLAT, 2)
    arc(2800 - BASKET_X_OFF, CY, THREE_R, np.pi - arc_half_angle, np.pi + arc_half_angle, n_arc)
    line(2800, CY - THREE_R + THREE_FLAT, 2800 - THREE_CURVE_START + 50, CY - THREE_R + THREE_FLAT, 2)
    line(2800, CY + THREE_R - THREE_FLAT, 2800 - THREE_CURVE_START + 50, CY + THREE_R - THREE_FLAT, 2)

    points.append([BASKET_X_OFF, CY, BASKET_Z])
    points.append([2800 - BASKET_X_OFF, CY, BASKET_Z])
    return np.array(points, dtype=float)


def getFIBACourtPrimitives():
    """18-class FIBA primitives in the format used by line heatmap generation (p1/p2 or cx/cy/r/a1/a2)."""
    CX, CY = 1400, 750
    LANE_TOP = 490 / 2
    FT_RADIUS = 180
    THREE_R = 675
    THREE_FLAT = 15
    CENTER_R = 180
    BASKET_X_OFF = 120 + 15 + 22.5
    LANE_X = 580
    RESTR_R = 125

    primitives = []

    primitives.append({"type": "line", "p1": (0,    0),    "p2": (2800, 0),    "cls": 0})
    primitives.append({"type": "line", "p1": (2800, 0),    "p2": (2800, 1500), "cls": 1})
    primitives.append({"type": "line", "p1": (2800, 1500), "p2": (0,    1500), "cls": 2})
    primitives.append({"type": "line", "p1": (0,    1500), "p2": (0,    0),    "cls": 3})
    primitives.append({"type": "line", "p1": (CX, 0), "p2": (CX, 1500), "cls": 4})
    primitives.append({"type": "arc", "cx": CX, "cy": CY,
                        "r": CENTER_R, "a1": 0, "a2": 2 * np.pi, "cls": 5})
    primitives.append({"type": "arc", "cx": LANE_X, "cy": CY, "r": FT_RADIUS,
                        "a1": -np.pi / 2, "a2": np.pi / 2, "cls": 6})
    primitives.append({"type": "arc", "cx": 2800 - LANE_X, "cy": CY, "r": FT_RADIUS,
                        "a1": np.pi / 2, "a2": 3 * np.pi / 2, "cls": 7})
    sin_a = (THREE_R - THREE_FLAT) / THREE_R
    arc_half = np.arcsin(sin_a)
    primitives.append({"type": "arc", "cx": BASKET_X_OFF, "cy": CY, "r": THREE_R,
                        "a1": -arc_half, "a2": arc_half, "cls": 8})
    primitives.append({"type": "arc", "cx": 2800 - BASKET_X_OFF, "cy": CY, "r": THREE_R,
                        "a1": np.pi - arc_half, "a2": np.pi + arc_half, "cls": 9})
    lx_left = LANE_X
    top = CY + LANE_TOP
    bot = CY - LANE_TOP
    primitives.append({"type": "line", "p1": (0,       bot), "p2": (lx_left, bot), "cls": 10})
    primitives.append({"type": "line", "p1": (lx_left, bot), "p2": (lx_left, top), "cls": 11})
    primitives.append({"type": "line", "p1": (lx_left, top), "p2": (0,       top), "cls": 12})
    lx_right = 2800 - LANE_X
    primitives.append({"type": "line", "p1": (2800,    bot), "p2": (lx_right, bot), "cls": 13})
    primitives.append({"type": "line", "p1": (lx_right, bot), "p2": (lx_right, top), "cls": 14})
    primitives.append({"type": "line", "p1": (lx_right, top), "p2": (2800,    top), "cls": 15})
    primitives.append({"type": "arc", "cx": BASKET_X_OFF, "cy": CY, "r": RESTR_R,
                        "a1": -np.pi / 2, "a2": np.pi / 2, "cls": 16})
    primitives.append({"type": "arc", "cx": 2800 - BASKET_X_OFF, "cy": CY, "r": RESTR_R,
                        "a1": np.pi / 2, "a2": 3 * np.pi / 2, "cls": 17})
    return primitives


def default_fiba_court_kp_heatmap_channels() -> int:
    """Channel count C for court heatmaps: N keypoints + 1 background."""
    return int(getFIBACourtPoints().shape[0]) + 1


def default_field_points_kp_heatmap_channels() -> int:
    """Channel count C for grid-point heatmaps: N grid points + 1 background."""
    return int(getFieldPoints().shape[0]) + 1


def get_primitive_channel_indices(primitive_classes):
    """
    Return the getFIBACourtPoints() channel indices whose nearest primitive
    belongs to one of the given class IDs (0-17).

    Example — 3pt arc + lane lines:
        get_primitive_channel_indices([8, 9, 10, 11, 12, 13, 14, 15])
    """
    import math
    pts       = getFIBACourtPoints()
    prims     = getFIBACourtPrimitives()
    target    = set(int(c) for c in primitive_classes)

    def _dist_line(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 < 1e-10:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _dist_arc(px, py, cx, cy, r):
        return abs(math.hypot(px - cx, py - cy) - r)

    indices = []
    for j in range(len(pts)):
        px, py = float(pts[j, 0]), float(pts[j, 1])
        best_cls, best_d = -1, float("inf")
        for prim in prims:
            if prim["type"] == "line":
                d = _dist_line(px, py, *prim["p1"], *prim["p2"])
            else:
                d = _dist_arc(px, py, prim["cx"], prim["cy"], prim["r"])
            if d < best_d:
                best_d, best_cls = d, int(prim["cls"])
        if best_cls in target:
            indices.append(j)
    return indices


def build_primitive_ordered_groups():
    """
    Returns a list of 18 lists.  Each sub-list contains the channel indices
    (into getFIBACourtPoints()) that belong to that primitive, in the geometric
    order they were sampled — i.e. ready for ordering-loss use.
    Basket channels (last 2) and the background channel are excluded.
    """
    import math

    pts        = getFIBACourtPoints()
    primitives = getFIBACourtPrimitives()
    N          = len(pts)

    def _dist_line(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 < 1e-10:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _dist_arc(px, py, cx, cy, r):
        return abs(math.hypot(px - cx, py - cy) - r)

    groups = [[] for _ in range(18)]
    for j in range(N - 2):          # skip last-2 basket points
        px, py   = float(pts[j, 0]), float(pts[j, 1])
        best_cls, best_d = -1, float("inf")
        for prim in primitives:
            if prim["type"] == "line":
                d = _dist_line(px, py, *prim["p1"], *prim["p2"])
            else:
                d = _dist_arc(px, py, prim["cx"], prim["cy"], prim["r"])
            if d < best_d:
                best_d, best_cls = d, int(prim["cls"])
        if best_cls >= 0:
            groups[best_cls].append(j)
    return groups

# Jacobian Weight of the homography
def _homography_local_scale(H, pts_template_xy):
    """
    Local image scale (pixels per template unit) at each template point via the
    Jacobian of the homography.  Returns (N,) float64 array; NaN for degenerate points.
    """
    pts = np.asarray(pts_template_xy, dtype=np.float64)
    N = pts.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    ph = (H @ np.concatenate([pts, ones], axis=1).T).T  # (N, 3)
    w, pu, pv = ph[:, 2], ph[:, 0], ph[:, 1]
    ok = np.isfinite(w) & (np.abs(w) > 1e-12)
    scales = np.full(N, np.nan, dtype=np.float64)
    if np.any(ok):
        wo, puo, pvo = w[ok], pu[ok], pv[ok]
        # Jacobian J = [[h00*w-h20*pu, h01*w-h21*pu], [h10*w-h20*pv, h11*w-h21*pv]] / w^2
        j00 = H[0, 0] * wo - H[2, 0] * puo
        j01 = H[0, 1] * wo - H[2, 1] * puo
        j10 = H[1, 0] * wo - H[2, 0] * pvo
        j11 = H[1, 1] * wo - H[2, 1] * pvo
        det = j00 * j11 - j01 * j10  # equals w^4 * det(J)
        scales[ok] = np.sqrt(np.abs(det)) / (wo ** 2)
    return scales


# ── Image-space-uniform heatmap helpers ───────────────────────────────────────

def _dense_primitive_pts_mm(primitive: dict, n: int = 400) -> np.ndarray:
    """Sample n points along a court primitive in template mm coordinates. (N,2)"""
    if primitive["type"] == "line":
        p1 = np.array(primitive["p1"], dtype=np.float64)
        p2 = np.array(primitive["p2"], dtype=np.float64)
        t  = np.linspace(0.0, 1.0, n)
        return p1[None] + t[:, None] * (p2 - p1)[None]
    if primitive["type"] == "arc":
        a = np.linspace(float(primitive["a1"]), float(primitive["a2"]), n)
        return np.stack([
            float(primitive["cx"]) + float(primitive["r"]) * np.cos(a),
            float(primitive["cy"]) + float(primitive["r"]) * np.sin(a),
        ], axis=1)
    raise ValueError(f"Unknown primitive type: {primitive.get('type')}")



def _load_homographies_from_dir(images_dir: str, homographies_dir: str) -> list:
    """Load all homographies from a directory; return list of (3,3) float64 arrays."""
    image_files = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
    )
    result = []
    for img_file in image_files:
        base = os.path.splitext(img_file)[0]
        candidates = [f"{base}_homography.npy", f"{base}.npy"]
        if base.endswith("_ori"):
            b2 = base[:-4]
            candidates += [f"{b2}_homography.npy", f"{b2}.npy"]
        path = next(
            (os.path.join(homographies_dir, n) for n in candidates
             if os.path.exists(os.path.join(homographies_dir, n))),
            None,
        )
        if path is None:
            continue
        try:
            H = np.load(path).astype(np.float64)
            if H.shape == (3, 3):
                H /= H[2, 2]
                result.append(H)
        except Exception:
            continue
    return result


def compute_redistributed_keypoints(
    images_dir: str,
    homographies_dir: str,
    template_size: tuple = (919, 492),
    save_path: str = None,
) -> np.ndarray:
    """
    Precompute perspective-corrected keypoint positions.

    For each of the 18 court primitives, redistributes its keypoints along
    the primitive so they are equally spaced in image space under the mean
    training homography.  Points stay geometrically on their primitive
    (x and y both move together along the curve, never off it).

    Returns float32 (N, 2) array of redistributed mm coordinates.
    Basket channels are left at their original positions.
    """
    H_list = _load_homographies_from_dir(images_dir, homographies_dir)
    if not H_list:
        raise ValueError(f"No valid homographies found in {homographies_dir}")
    H_mean = np.mean(np.stack(H_list, axis=0), axis=0)
    H_mean /= H_mean[2, 2]
    H_tpl2img = np.linalg.inv(H_mean)

    fpts   = getFIBACourtPoints()   # (N, 3) mm
    N      = fpts.shape[0]
    new_mm = fpts[:, :2].copy()     # (N, 2), updated in-place

    sx = template_size[0] / 2800.0
    sy = template_size[1] / 1500.0

    primitives = getFIBACourtPrimitives()
    groups     = build_primitive_ordered_groups()

    for prim, kp_indices in zip(primitives, groups):
        M = len(kp_indices)
        if M < 2:
            continue

        # Dense-sample the full primitive in mm space (including OOB — full geometry)
        pts_mm = _dense_primitive_pts_mm(prim, n=1000)   # (K, 2)
        K = pts_mm.shape[0]
        ph  = np.column_stack([pts_mm[:, 0] * sx, pts_mm[:, 1] * sy, np.ones(K)])
        prj = (H_tpl2img @ ph.T).T                        # (K, 3) image_coord px
        w   = prj[:, 2]
        ok  = np.isfinite(w) & (w > 1e-8)                 # forward projection only
        if ok.sum() < 2:
            continue
        pts_ic_v = (prj[ok, :2] / w[ok, None])            # (V, 2) image_coord px
        pts_mm_v = pts_mm[ok]                              # (V, 2) mm — same rows

        # Compute cumulative arc-length in image_coord space, then find M
        # equally-spaced positions and interpolate the same (idx, t) in mm space.
        diffs_ic    = np.diff(pts_ic_v, axis=0)
        seg_lens_ic = np.sqrt((diffs_ic ** 2).sum(axis=1))
        cum_ic      = np.concatenate([[0.0], np.cumsum(seg_lens_ic)])
        total_ic    = cum_ic[-1]
        if total_ic < 1e-6:
            continue
        diffs_mm = np.diff(pts_mm_v, axis=0)

        for ki, d in zip(kp_indices, np.linspace(0.0, total_ic, M)):
            idx = min(int(np.searchsorted(cum_ic, d, side="right")) - 1,
                      len(pts_mm_v) - 2)
            idx = max(0, idx)
            t   = (d - cum_ic[idx]) / (seg_lens_ic[idx] + 1e-9)
            new_mm[ki] = pts_mm_v[idx] + t * diffs_mm[idx]

    result = new_mm.astype(np.float32)
    if save_path:
        np.save(save_path, result)
        print(f"[compute_redistributed_keypoints] Saved {N} keypoints → {save_path}")
        print(f"  Used mean of {len(H_list)} homographies.")
    return result

# ── FIBAGeometryDataset ────────────────────────────────────────────────────────

class FIBAGeometryDataset(torch.utils.data.Dataset):
    """
    Main training dataset for the advanced model.
    Returns (image_tensor, target_dict) per sample.
    """

    def __init__(
        self,
        images_dir: str,
        homographies_path: str,
        transform: Optional[Callable] = None,
        image_size: Tuple[int, int] = (960, 540),
        image_coord_size: Tuple[int, int] = (1280, 720),
        template_size: Tuple[int, int] = (919, 492),
        is_train: bool = True,
        enable_augmentations: bool = False,
        augmentation_prob: float = 0.7,
        hflip_prob: float = 0.5,
        brightness_jitter: float = 0.2,
        contrast_jitter: float = 0.2,
        blur_prob: float = 0.1,
        noise_std: float = 3.0,
        redistributed_kp_path: str = "",
        use_field_points_grid: bool = False,
    ):
        self.images_dir = images_dir
        self.homographies_path = homographies_path
        self.transform = transform
        self.image_size = image_size
        self.image_coord_size = image_coord_size
        self.template_size = template_size
        self.is_train            = bool(is_train)
        self.enable_augmentations = bool(enable_augmentations)
        self.augmentation_prob   = float(augmentation_prob)
        self.hflip_prob          = float(hflip_prob)
        self.brightness_jitter   = float(brightness_jitter)
        self.contrast_jitter     = float(contrast_jitter)
        self.blur_prob           = float(blur_prob)
        self.noise_std           = float(noise_std)
        if redistributed_kp_path and os.path.exists(redistributed_kp_path):
            self._redistributed_kp_mm = np.load(redistributed_kp_path)  # (N, 2) float32
            print(f"[FIBAGeometryDataset] Loaded redistributed keypoints from {redistributed_kp_path}")
        else:
            self._redistributed_kp_mm = None

        if use_field_points_grid:
            self._active_kp_mm = getFieldPoints().astype(np.float32)   # (93, 3)
            print(f"[FIBAGeometryDataset] Using field-points grid ({self._active_kp_mm.shape[0]} pts)")
        elif self._redistributed_kp_mm is not None:
            self._active_kp_mm = self._redistributed_kp_mm             # (N, 2)
        else:
            self._active_kp_mm = None                                   # use default getFIBACourtPoints()

        self.image_files = sorted(
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
        )
        self.filename_to_idx = {name: i for i, name in enumerate(self.image_files)}
        if not self.image_files:
            raise ValueError(f"No images found in {images_dir}")

        if self.is_train:
            self.homographies = self._load_homographies()
            valid = [f for f in self.image_files if f in self.homographies]
            dropped = len(self.image_files) - len(valid)
            if dropped:
                print(f"[FIBAGeometryDataset] Skipped {dropped} images without homography.")
            self.image_files = valid
        print(f"[FIBAGeometryDataset] Loaded {len(self.image_files)} samples from {images_dir}")

    def _load_homographies(self):
        homographies = {}
        for img_file in self.image_files:
            base = os.path.splitext(img_file)[0]
            candidates = [f"{base}_homography.npy", f"{base}.npy"]
            if base.endswith("_ori"):
                b2 = base[:-4]
                candidates += [f"{b2}_homography.npy", f"{b2}.npy"]
            path = next(
                (os.path.join(self.homographies_path, n) for n in candidates
                 if os.path.exists(os.path.join(self.homographies_path, n))),
                None,
            )
            if path is None:
                print(f"[FIBAGeometryDataset] Homography not found for {img_file}, skipping.")
                continue
            try:
                H = np.load(path).astype(np.float32)
            except Exception as e:
                print(f"[FIBAGeometryDataset] Error loading {img_file}: {e}")
                continue
            if H.shape in ((3, 3), (3, 4)):
                homographies[img_file] = H
        return homographies

    def __len__(self):
        return len(self.image_files)

    def get_by_filename(self, filename: str):
        if filename not in self.filename_to_idx:
            raise KeyError(f"Filename {filename} not found in dataset.")
        return self.__getitem__(self.filename_to_idx[filename])

    def project_point_if_visible(self, H, pt, ori_w, ori_h, eps=1e-8):
        sx = self.template_size[0] / 2800
        sy = self.template_size[1] / 1500
        p = np.array([pt[0] * sx, pt[1] * sy, 1.0], dtype=np.float64)
        p_img = H @ p
        w = p_img[2]
        if not np.isfinite(w) or abs(w) <= eps:
            return None
        p_img = p_img[:2] / w
        if not np.all(np.isfinite(p_img)):
            return None
        p_img[0] *= ori_w / self.image_coord_size[0]
        p_img[1] *= ori_h / self.image_coord_size[1]
        if p_img[0] < 0 or p_img[0] >= ori_w or p_img[1] < 0 or p_img[1] >= ori_h:
            return None
        return p_img.astype(np.float32)

    def _sample_primitive_keypoints_mm(self, primitive, K=8):
        if primitive["type"] == "line":
            p1 = np.array(primitive["p1"], dtype=np.float32)
            p2 = np.array(primitive["p2"], dtype=np.float32)
            t = np.linspace(0.0, 1.0, K, dtype=np.float32)[:, None]
            return ((1.0 - t) * p1 + t * p2).astype(np.float32)
        if primitive["type"] == "arc":
            a = np.linspace(float(primitive["a1"]), float(primitive["a2"]), K, dtype=np.float32)
            x = float(primitive["cx"]) + float(primitive["r"]) * np.cos(a)
            y = float(primitive["cy"]) + float(primitive["r"]) * np.sin(a)
            return np.stack([x, y], axis=1).astype(np.float32)
        raise ValueError(f"Unknown primitive type: {primitive.get('type')}")

    def _generate_heatmaps_from_homography(self, img, H_img_to_template,
                                            sigma_template=20.0,
                                            sigma_min=1.5, sigma_max=12.0,
                                            kp_mm=None):
        oriHeight, oriWidth = img.shape[0:2]
        H_template_to_img = np.linalg.inv(H_img_to_template.astype(np.float64)).astype(np.float32)
        fieldPoints3d = kp_mm if kp_mm is not None else getFIBACourtPoints()
        nbPoints = fieldPoints3d.shape[0]
        hm_h, hm_w = oriHeight // 4, oriWidth // 4
        heatmaps = np.zeros((nbPoints + 1, hm_h, hm_w), dtype=np.float32)

        # Batch-compute Jacobian scales (image_coord px / template px) for all non-basket points.
        sx = self.template_size[0] / 2800.0
        sy = self.template_size[1] / 1500.0
        pts_kp = fieldPoints3d[:-2]
        pts_template_xy = np.stack([pts_kp[:, 0] * sx, pts_kp[:, 1] * sy], axis=1)
        jac_scales = _homography_local_scale(H_template_to_img.astype(np.float64), pts_template_xy)
        # Factor converting image_coord-space Jacobian scale → heatmap pixels / template pixel.
        hm_factor = (oriWidth / self.image_coord_size[0]) / 4.0

        for i, pt_mm in enumerate(pts_kp):
            p_img = self.project_point_if_visible(H_template_to_img, pt_mm[:2], oriWidth, oriHeight)
            if p_img is None:
                continue
            x_i = int(round(float(p_img[0]) / 4.0))
            y_i = int(round(float(p_img[1]) / 4.0))
            if not (0 <= x_i < hm_w and 0 <= y_i < hm_h):
                continue
            # jac = float(jac_scales[i]) if np.isfinite(jac_scales[i]) else 1.0
            # sigma = float(np.clip(sigma_template * jac * hm_factor, sigma_min, sigma_max))
            # Use sigma as a binary disk radius: focal loss requires GT==1 for positives,
            # so continuous Gaussian values are incompatible (only the peak pixel
            # counts as positive, destroying the positive gradient signal).
            # radius = max(1, int(round(sigma)))
            radius = 5
            # area = radius**2 * np.pi
            # if area >= 50:
            cv2.circle(heatmaps[i],    (x_i, y_i), radius, (1.0,), -1)
            cv2.circle(heatmaps[-1],   (x_i, y_i), radius, (1.0,), -1)

        heatmaps[-1] = 1.0 - heatmaps[-1]
        return torch.tensor(heatmaps)

    def generate_primitive_keypoint_heatmaps(self, img, H_img_to_template, keypoints_per_primitive=8, circle_radius=5):
        if H_img_to_template.shape != (3, 3):
            raise ValueError("Requires 3×3 homography.")
        H_template_to_img = np.linalg.inv(H_img_to_template.astype(np.float64)).astype(np.float32)
        primitives = getFIBACourtPrimitives()
        assert len(primitives) == 18, f"Expected 18 primitives, got {len(primitives)}"
        H_img, W_img = img.shape[:2]
        hm_h, hm_w = H_img // 4, W_img // 4
        hm = np.zeros((18, keypoints_per_primitive, hm_h, hm_w), dtype=np.float32)
        vis = np.zeros((18, keypoints_per_primitive), dtype=np.float32)
        for prim_idx, prim in enumerate(primitives):
            pts_mm = self._sample_primitive_keypoints_mm(prim, K=keypoints_per_primitive)
            for k in range(keypoints_per_primitive):
                p_img = self.project_point_if_visible(H_template_to_img, pts_mm[k], W_img, H_img)
                if p_img is None:
                    continue
                x_hm = float(p_img[0]) / 4.0
                y_hm = float(p_img[1]) / 4.0
                if x_hm < 0 or x_hm >= hm_w or y_hm < 0 or y_hm >= hm_h:
                    continue
                vis[prim_idx, k] = 1.0
                x_i, y_i = int(round(x_hm)), int(round(y_hm))
                if circle_radius == 0:
                    if 0 <= x_i < hm_w and 0 <= y_i < hm_h:
                        hm[prim_idx, k, y_i, x_i] = 1.0
                else:
                    cv2.circle(hm[prim_idx, k], (x_i, y_i), circle_radius, (1.0,), -1)
        return torch.tensor(hm, dtype=torch.float32), torch.tensor(vis, dtype=torch.float32)

    def _draw_visible_polyline(self, canvas, cls, pts_mm, H, H_img, W_img):
        pts_proj = [self.project_point_if_visible(H, pt, W_img, H_img) for pt in pts_mm]
        for i in range(len(pts_proj) - 1):
            p1, p2 = pts_proj[i], pts_proj[i + 1]
            if p1 is None or p2 is None:
                continue
            cv2.line(canvas[cls], tuple(np.int32(np.rint(p1))), tuple(np.int32(np.rint(p2))), 1.0, 2)

    def rasterize_primitives(self, primitives, H, H_img, W_img, num_classes=18):
        canvas = np.zeros((num_classes, H_img, W_img), dtype=np.float32)
        for prim in primitives:
            cls = prim["cls"]
            if prim["type"] == "line":
                p1 = np.array(prim["p1"], dtype=np.float64)
                p2 = np.array(prim["p2"], dtype=np.float64)
                t = np.linspace(0.0, 1.0, 80, dtype=np.float64)[:, None]
                pts_mm = (1.0 - t) * p1 + t * p2
                self._draw_visible_polyline(canvas, cls, pts_mm, H, H_img, W_img)
            elif prim["type"] == "arc":
                pts_mm = [
                    (prim["cx"] + prim["r"] * np.cos(a), prim["cy"] + prim["r"] * np.sin(a))
                    for a in np.linspace(prim["a1"], prim["a2"], 40)
                ]
                self._draw_visible_polyline(canvas, cls, pts_mm, H, H_img, W_img)
        for c in range(canvas.shape[0]):
            canvas[c] = cv2.GaussianBlur(canvas[c], (5, 5), 0)
        return canvas

    def generate_line_heatmaps(self, img, H_img_to_template):
        H_template_to_img = np.linalg.inv(H_img_to_template)
        primitives = getFIBACourtPrimitives()
        H_img, W_img = img.shape[:2]
        heatmaps = self.rasterize_primitives(primitives, H_template_to_img, H_img, W_img, num_classes=18)
        heatmaps = heatmaps[:, ::4, ::4]
        return torch.tensor(heatmaps, dtype=torch.float32)

    def _apply_augmentations(self, img: np.ndarray, heatmaps: torch.Tensor):
        """Apply joint spatial + photometric augmentations to image and main heatmaps."""
        if not (self.is_train and self.enable_augmentations):
            return img, heatmaps
        if np.random.rand() > self.augmentation_prob:
            return img, heatmaps
        if np.random.rand() < self.hflip_prob:
            img      = np.ascontiguousarray(np.flip(img, axis=1))
            heatmaps = torch.flip(heatmaps, dims=[-1])   # flip W dimension
        if self.brightness_jitter > 0:
            alpha = 1.0 + np.random.uniform(-self.brightness_jitter, self.brightness_jitter)
            img = np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        if self.contrast_jitter > 0:
            alpha = 1.0 + np.random.uniform(-self.contrast_jitter, self.contrast_jitter)
            mean  = np.mean(img, axis=(0, 1), keepdims=True)
            img   = np.clip((img.astype(np.float32) - mean) * alpha + mean, 0, 255).astype(np.uint8)
        if self.blur_prob > 0 and np.random.rand() < self.blur_prob:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        if self.noise_std > 0:
            noise = np.random.normal(0.0, self.noise_std, img.shape).astype(np.float32)
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img, heatmaps

    def __getitem__(self, index):
        # Try the requested index, then scan forward for a readable sample.
        n = len(self.image_files)
        for attempt in range(n):
            idx = (index + attempt) % n
            img_file = self.image_files[idx]
            img_bgr = cv2.imread(os.path.join(self.images_dir, img_file))
            if img_bgr is None:
                print(f"[FIBAGeometryDataset] WARNING: skipping unreadable image '{img_file}'")
                continue
            break
        else:
            raise RuntimeError(f"No readable image found starting from index {index}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out_w, out_h = self.image_size
        img_resized = cv2.resize(img_rgb, (out_w, out_h))
        if self.is_train:
            H_img_to_template = self.homographies[img_file]
            if H_img_to_template.shape != (3, 3):
                raise ValueError(f"FIBAGeometryDataset requires 3×3 homographies, got {H_img_to_template.shape}")
            heatmaps = self._generate_heatmaps_from_homography(
                img_resized, H_img_to_template,
                kp_mm=self._active_kp_mm,
            )
            img_resized, heatmaps = self._apply_augmentations(img_resized, heatmaps)
            n_pts = int(getFIBACourtPoints().shape[0])
            primitive_line_heatmaps = self.generate_line_heatmaps(img_resized, H_img_to_template)
            primitive_kp_hm, _ = self.generate_primitive_keypoint_heatmaps(
                img_resized, H_img_to_template, keypoints_per_primitive=8, circle_radius=5,
            )
        img_pil = Image.fromarray(img_resized)
        if self.transform is not None:
            img_pil = self.transform(img_pil)
        coord_wh = tuple(int(x) for x in self.image_coord_size)
        if self.is_train:
            target = {
                "heatmaps": heatmaps,
                "primitive_line_heatmaps": primitive_line_heatmaps,
                "primitive_kp_hm": primitive_kp_hm,
                "image_name": img_file,
                "img": img_resized,
                "original_image_size": coord_wh,
                "image_coord_size": coord_wh,
                "H_img_to_template": torch.from_numpy(H_img_to_template.astype(np.float32)),
            }
            return img_pil, target
        else:
            return img_pil, {
                "img": img_resized,
            }


# ── data loader factory ────────────────────────────────────────────────────────

def build_transforms(cfg, is_train=True):
    normalize = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    if not cfg.INPUT.TRANSFORMS:
        return T.Compose([T.ToTensor(), normalize])
    if is_train:
        return T.Compose([
            T.ColorJitter(brightness=0.7, contrast=0.5, saturation=0.5, hue=0.5),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.3),
            T.ToTensor(),
            normalize,
        ])
    return T.Compose([T.ToTensor(), normalize])


def make_data_loader(cfg, is_train=True):
    """Build FIBAGeometryDataset DataLoader from cfg."""
    import torch.utils.data as data_utils
    width  = cfg.INPUT.MULTIPLICATIVE_FACTOR * cfg.INPUT.GENERATED_VIEW_SIZE[0]
    height = cfg.INPUT.MULTIPLICATIVE_FACTOR * cfg.INPUT.GENERATED_VIEW_SIZE[1]
    image_coord_size = tuple(cfg.DATASETS.IMAGE_COORD_SIZE)
    template_size    = tuple(cfg.DATASETS.TEMPLATE_SIZE)
    transform = build_transforms(cfg, is_train)
    if is_train:
        images_dir = cfg.DATASETS.IMAGES_DIR
        homo_path  = cfg.DATASETS.HOMOGRAPHIES_PATH
    else:
        images_dir = cfg.DATASETS.VAL_IMAGES_DIR
        homo_path  = cfg.DATASETS.VAL_HOMOGRAPHIES_PATH
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"DATASETS.IMAGES_DIR not found: {images_dir}")
    if not os.path.exists(homo_path):
        raise FileNotFoundError(f"DATASETS.HOMOGRAPHIES_PATH not found: {homo_path}")
    ds_cfg = cfg.DATASETS
    dataset = FIBAGeometryDataset(
        images_dir=images_dir,
        homographies_path=homo_path,
        transform=transform,
        image_size=(width, height),
        image_coord_size=image_coord_size,
        template_size=template_size,
        is_train=is_train,
        enable_augmentations=bool(getattr(ds_cfg, "ENABLE_AUGMENTATIONS", False)),
        augmentation_prob=float(getattr(ds_cfg, "AUGMENTATION_PROB", 0.7)),
        hflip_prob=float(getattr(ds_cfg, "HFLIP_PROB", 0.5)),
        brightness_jitter=float(getattr(ds_cfg, "BRIGHTNESS_JITTER", 0.2)),
        contrast_jitter=float(getattr(ds_cfg, "CONTRAST_JITTER", 0.2)),
        blur_prob=float(getattr(ds_cfg, "BLUR_PROB", 0.1)),
        noise_std=float(getattr(ds_cfg, "NOISE_STD", 3.0)),
        redistributed_kp_path=str(getattr(ds_cfg, "REDISTRIBUTED_KEYPOINTS_PATH", "")),
        use_field_points_grid=bool(getattr(ds_cfg, "USE_FIELD_POINTS_GRID", False)),
    )
    batch_size  = cfg.SOLVER.IMS_PER_BATCH if is_train else cfg.TEST.IMS_PER_BATCH
    num_workers = cfg.DATALOADER.NUM_WORKERS
    return data_utils.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
    )
