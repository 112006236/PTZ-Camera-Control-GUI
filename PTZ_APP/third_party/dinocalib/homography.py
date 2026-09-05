"""
Homography estimation for the model prediction.

Provides a pure numpy/cv2 DLT-based solver — no deepsport_utilities dependency.
"""

import os
import sys

import cv2
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from dataset import getFIBACourtPoints, getFieldPoints


FIELD_LENGTH = 2800
FIELD_WIDTH  = 1500


def getFieldPoints2d():
    """(1, N, 2) array of FIBA court points in mm (x, y)."""
    return np.expand_dims(getFieldPoints()[:, 0:2], axis=0)


def getFIBAPoints2d():
    """(1, N, 2) array of FIBA court points in mm (x, y)."""
    return np.expand_dims(getFIBACourtPoints()[:, 0:2], axis=0)


def estimateHomography(
    pred_keypoints,
    field_points_2d,
    resized_width: int,
    resized_height: int,
    image_coord_width: int,
    image_coord_height: int,
    template_size: tuple = (919, 492),
):
    """
    Estimate a 3×3 homography from template → image given predicted keypoints.

    Parameters
    ----------
    pred_keypoints : list of (x, y) or None — length N, in resized-image pixels.
    field_points_2d : (1, N, 2) template coords in mm (x, y).
    resized_width, resized_height : model input resolution.
    image_coord_width, image_coord_height : coordinate system the homography should be expressed in.
    template_size : (w, h) of court template in pixels (maps mm→template px).
    log_var : optional (N,) array of log-variance per keypoint.
    uncertainty_thresh : drop keypoints where log_var > thresh.

    Returns
    -------
    H_template_to_image : (3,3) float64, or None if fewer than 4 correspondences.
    n_inliers : int
    """
    scale_x = image_coord_width  / resized_width
    scale_y = image_coord_height / resized_height
    tpl_sx  = template_size[0] / FIELD_LENGTH
    tpl_sy  = template_size[1] / FIELD_WIDTH

    src_pts = []  # template (pixel coords)
    dst_pts = []  # image_coord coords

    for j, pt in enumerate(pred_keypoints):
        if pt is None:
            continue
        if j >= field_points_2d.shape[1]:
            break
        mm_x, mm_y = float(field_points_2d[0, j, 0]), float(field_points_2d[0, j, 1])
        src_pts.append([mm_x * tpl_sx, mm_y * tpl_sy])
        dst_pts.append([float(pt[0]) * scale_x, float(pt[1]) * scale_y])

    if len(src_pts) < 4:
        return None, 0

    src_np = np.array(src_pts, dtype=np.float64)
    dst_np = np.array(dst_pts, dtype=np.float64)

    H, mask = cv2.findHomography(src_np, dst_np, cv2.RANSAC, ransacReprojThreshold=35, maxIters=2000)
    if H is None:
        return None, 0

    n_inliers = int(mask.sum()) if mask is not None else len(src_pts)
    return H, n_inliers


def drawCalibCourt(H_template_to_image, img, template_size=(919, 492), color=(0, 255, 0), thickness=2):
    """
    Draw FIBA court outline on img using the given homography.

    H_template_to_image : (3,3) mapping from template pixel coords → image coords.
    img : HxWx3 BGR image (modified in-place).
    """
    if H_template_to_image is None:
        return img

    tw, th = template_size
    corners = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], dtype=np.float64)
    corners_h = np.ones((4, 3))
    corners_h[:, :2] = corners
    proj = (H_template_to_image @ corners_h.T).T
    proj_xy = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)

    for i in range(4):
        cv2.line(img, tuple(proj_xy[i]), tuple(proj_xy[(i + 1) % 4]), color, thickness)

    # Mid-court line
    mid_left  = np.array([tw / 2, 0,  1.0])
    mid_right = np.array([tw / 2, th, 1.0])
    for pt_h in [mid_left, mid_right]:
        p = H_template_to_image @ pt_h
        p = (p / p[2]).astype(np.int32)
    ml = H_template_to_image @ mid_left;   ml = (ml / ml[2]).astype(np.int32)
    mr = H_template_to_image @ mid_right;  mr = (mr / mr[2]).astype(np.int32)
    cv2.line(img, tuple(ml[:2]), tuple(mr[:2]), color, thickness)

    return img
