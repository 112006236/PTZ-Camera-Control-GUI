#!/usr/bin/env python3
"""
DINOCalib — Basketball Video Calibration Example

Loads a basketball video, runs DINOCalib per frame, and writes an output
video with the full FIBA court outline overlaid on each frame.

Usage:
    python calibrate_video.py \
        --video      path/to/basketball.mp4 \
        --weights    output/advanced/train/vits16_check2/<timestamp>/best.pth \
        --output     output_calibrated.mp4 \
        --device     cuda

Optional flags:
    --backbone    vits16 | vits16plus | vitb16    (default: vits16)
    --skip        N     process every N-th frame  (default: 1 = all frames)
    --conf        0.05  min heatmap peak to accept a keypoint (default: 0.05)
    --thickness   2     court line thickness in pixels (default: 2)
    --no_kp            hide individual keypoint dots
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision.transforms as T

# ── make sure the DINOCalib directory is on the path ──────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from model import makeAdvancedModel
from homography import estimateHomography, getFIBAPoints2d
from viz import decode_court_keypoints
from dataset import getFIBACourtPrimitives


# ── court drawing ─────────────────────────────────────────────────────────────

def _project_mm_points(pts_mm, H_t2i, template_size, display_w, display_h, coord_w, coord_h):
    """
    Project an (N, 2) array of mm coordinates into display pixels.

    Pipeline:
        mm → template px  (scale by template_size / court_size)
        template px → image_coord px  (apply H_t2i)
        image_coord px → display px  (scale by display / coord)

    Returns (N, 2) int32 array. Points that project behind the camera
    (w ≤ 0) or outside a 4× margin are filtered to None-rows (nan).
    """
    sx_tpl = template_size[0] / 2800.0
    sy_tpl = template_size[1] / 1500.0
    sx_disp = display_w / coord_w
    sy_disp = display_h / coord_h

    N = pts_mm.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    tpl_px = np.column_stack([pts_mm[:, 0] * sx_tpl, pts_mm[:, 1] * sy_tpl, ones])
    proj = (H_t2i @ tpl_px.T).T          # (N, 3)
    w = proj[:, 2]
    valid = np.isfinite(w) & (w > 1e-6)

    out = np.full((N, 2), np.nan, dtype=np.float64)
    if valid.any():
        out[valid, 0] = proj[valid, 0] / w[valid] * sx_disp
        out[valid, 1] = proj[valid, 1] / w[valid] * sy_disp

    margin = max(display_w, display_h) * 4
    in_frame = (out[:, 0] > -margin) & (out[:, 0] < display_w + margin) & \
               (out[:, 1] > -margin) & (out[:, 1] < display_h + margin)
    out[~in_frame] = np.nan
    return out


def _sample_primitive_mm(prim, n=64):
    """Dense-sample a primitive dict into (n, 2) mm coordinates."""
    if prim["type"] == "line":
        p1 = np.array(prim["p1"], dtype=np.float64)
        p2 = np.array(prim["p2"], dtype=np.float64)
        t = np.linspace(0.0, 1.0, n)
        return p1[None] + t[:, None] * (p2 - p1)[None]
    if prim["type"] == "arc":
        a = np.linspace(float(prim["a1"]), float(prim["a2"]), n)
        return np.column_stack([
            prim["cx"] + prim["r"] * np.cos(a),
            prim["cy"] + prim["r"] * np.sin(a),
        ])
    raise ValueError(f"Unknown primitive type: {prim['type']}")


def draw_full_court(
    img_bgr,
    H_t2i,
    template_size=(919, 492),
    coord_w=1280,
    coord_h=720,
    color=(0, 255, 0),
    thickness=2,
    n_samples=80,
):
    """
    Project all 18 FIBA primitives through H_t2i and draw them on img_bgr.

    H_t2i : (3,3) float64 — template pixels → image_coord pixels
    img_bgr is modified in-place and also returned.
    """
    if H_t2i is None:
        return img_bgr

    disp_h, disp_w = img_bgr.shape[:2]
    primitives = getFIBACourtPrimitives()

    for prim in primitives:
        pts_mm = _sample_primitive_mm(prim, n=n_samples)
        pts_px = _project_mm_points(
            pts_mm, H_t2i, template_size, disp_w, disp_h, coord_w, coord_h
        )

        # Draw connected segments, breaking at NaN (points behind camera)
        prev = None
        for pt in pts_px:
            if np.isnan(pt[0]):
                prev = None
                continue
            cur = (int(round(pt[0])), int(round(pt[1])))
            if prev is not None:
                cv2.line(img_bgr, prev, cur, color, thickness, lineType=cv2.LINE_AA)
            prev = cur

    return img_bgr


# ── image preprocessing ───────────────────────────────────────────────────────

def build_transform(input_w, input_h):
    return T.Compose([
        T.ToPILImage(),
        T.Resize((input_h, input_w)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ── inference for one frame ───────────────────────────────────────────────────

def infer_frame(
    frame_bgr,
    model,
    transform,
    field_pts_2d,
    device,
    input_w, input_h,
    coord_w, coord_h,
    template_size,
    conf_thresh=0.05,
):
    """
    Run the model on one BGR frame and return (H_t2i, pred_kps, n_inliers).
    H_t2i is None when RANSAC fails.
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = transform(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img_tensor)

    kp_probs = out["kp_probs"]                      # (1, C, H/4, W/4)

    # Filter low-confidence peaks so RANSAC gets clean correspondences
    peak_conf = kp_probs[0].amax(dim=(-2, -1))      # (C,)
    mask = peak_conf < conf_thresh
    kp_probs_filt = kp_probs.clone()
    kp_probs_filt[0, mask] = 0.0

    pred_kps = decode_court_keypoints(kp_probs_filt[0], input_h, input_w)

    H_t2i, n_inliers = estimateHomography(
        pred_kps, field_pts_2d,
        input_w, input_h,
        coord_w, coord_h,
        template_size=template_size,
    )
    return H_t2i, pred_kps, n_inliers


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser("DINOCalib — basketball video calibration")
    parser.add_argument("--video",     required=True, help="Input video path")
    parser.add_argument("--weights",   required=True, help="Path to best.pth checkpoint")
    parser.add_argument("--output",    default="output_calibrated.mp4", help="Output video path")
    parser.add_argument("--backbone",  default="vits16",
                        choices=["vits16", "vits16plus", "vitb16", "vitl16"])
    parser.add_argument("--device",    default="cuda")
    parser.add_argument("--input_w",   type=int, default=960,  help="Model input width")
    parser.add_argument("--input_h",   type=int, default=540,  help="Model input height")
    parser.add_argument("--coord_w",   type=int, default=1280, help="Homography coordinate width")
    parser.add_argument("--coord_h",   type=int, default=720,  help="Homography coordinate height")
    parser.add_argument("--skip",      type=int, default=1,    help="Process every N-th frame")
    parser.add_argument("--conf",      type=float, default=0.05, help="Min keypoint confidence")
    parser.add_argument("--thickness", type=int, default=2,    help="Court line thickness (px)")
    parser.add_argument("--no_kp",     action="store_true",    help="Don't draw keypoint dots")
    args = parser.parse_args()

    # ── device ────────────────────────────────────────────────────────────────
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        device = torch.device("cpu")

    # ── model ─────────────────────────────────────────────────────────────────
    print(f"[model] loading {args.backbone} from {args.weights}")
    model = makeAdvancedModel(
        dinov3_model   = args.backbone,
        pretrained     = False,
        repo_dir       = os.path.join(_DIR, "dinov3"),
        source         = "local",
        use_uncertainty = False,    # not needed at inference
        use_kp_shared  = True,
    ).to(device)
    model.eval()

    raw = torch.load(args.weights, map_location=device)
    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    miss = model.load_state_dict(state_dict, strict=False)
    if miss.missing_keys:
        print(f"[warn] missing keys: {miss.missing_keys[:6]}")

    n_ch = model.court_heatmap_channels
    print(f"[model] loaded — C={n_ch} | device={device}")

    # ── GPU warm-up ───────────────────────────────────────────────────────────
    print("[warmup] 20 iterations ...")
    dummy = torch.randn(1, 3, args.input_h, args.input_w, device=device)
    with torch.no_grad():
        for _ in range(20):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    del dummy

    # ── template reference ────────────────────────────────────────────────────
    field_pts_2d = getFIBAPoints2d()          # (1, N, 2) mm
    template_size = (919, 492)
    transform = build_transform(args.input_w, args.input_h)

    # ── video I/O ─────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps      = cap.get(cv2.CAP_PROP_FPS)
    src_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps      = src_fps / max(1, args.skip)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (src_w, src_h))

    print(f"[video] {src_w}×{src_h} @ {src_fps:.1f} fps  |  {total_frames} frames")
    print(f"[video] skipping {args.skip-1} frame(s) between predictions")
    print(f"[video] writing → {args.output}")
    print()

    # ── per-frame loop ────────────────────────────────────────────────────────
    frame_idx   = 0
    n_written   = 0
    n_success   = 0
    last_H      = None          # reuse last good homography on skipped frames
    t_start     = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % args.skip == 0:
            H_t2i, pred_kps, n_inliers = infer_frame(
                frame, model, transform,
                field_pts_2d, device,
                args.input_w, args.input_h,
                args.coord_w, args.coord_h,
                template_size,
                conf_thresh=args.conf,
            )
            if H_t2i is not None:
                last_H    = H_t2i
                n_success += 1
        else:
            # Use most recent valid homography for display on skipped frames
            H_t2i     = last_H
            n_inliers = -1      # mark as "reused"
            pred_kps  = []

        # ── overlay ───────────────────────────────────────────────────────────
        vis = frame.copy()

        if H_t2i is not None:
            draw_full_court(
                vis, H_t2i,
                template_size = template_size,
                coord_w       = args.coord_w,
                coord_h       = args.coord_h,
                color         = (0, 220, 60),
                thickness     = args.thickness,
            )

        if not args.no_kp and pred_kps:
            # Scale keypoints from model-input space to source-frame space
            kx = src_w / args.input_w
            ky = src_h / args.input_h
            for p in pred_kps:
                if p is None:
                    continue
                px, py = int(round(p[0] * kx)), int(round(p[1] * ky))
                cv2.circle(vis, (px, py), 4, (255, 80, 0),  -1, lineType=cv2.LINE_AA)
                cv2.circle(vis, (px, py), 6, (255, 220, 0),  1, lineType=cv2.LINE_AA)

        # ── status text ───────────────────────────────────────────────────────
        elapsed = time.perf_counter() - t_start
        fps_so_far = max(1, n_written) / max(elapsed, 1e-6)
        label = f"frame {frame_idx}  inliers={n_inliers}  {fps_so_far:.1f} fps"
        cv2.putText(vis, label, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0),   2, cv2.LINE_AA)
        cv2.putText(vis, label, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

        writer.write(vis)
        n_written += 1
        frame_idx += 1

        if frame_idx % 50 == 0:
            pct = 100.0 * frame_idx / max(total_frames, 1)
            print(f"  [{frame_idx}/{total_frames}]  {pct:.0f}%  "
                  f"success={n_success}/{n_written}  {fps_so_far:.1f} fps")

    cap.release()
    writer.release()

    total_time = time.perf_counter() - t_start
    print()
    print(f"[done] {n_written} frames written in {total_time:.1f}s "
          f"({n_written/max(total_time,1e-6):.1f} fps)")
    print(f"       calibration success rate: {n_success}/{n_written} "
          f"({100*n_success/max(n_written,1):.0f}%)")
    print(f"       output: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()