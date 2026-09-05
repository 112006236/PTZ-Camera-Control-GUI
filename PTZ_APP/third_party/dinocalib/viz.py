"""
Training-time keypoint visualization for the advanced model.

Copied from kalicalib/viz_training_keypoints.py with imports re-routed to
the local advanced/ modules (dataset.py instead of data.datasets.viewds).
"""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2


def decode_court_keypoints(
    heatmaps,
    image_height: int,
    image_width: int,
) -> list:
    """
    WTA + cv2.moments localization.

    Args:
        heatmaps: (C, H_hm, W_hm) or (1, C, H_hm, W_hm)
        image_height, image_width: raster size (model input H×W)

    Returns:
        List of length (C-1): (x, y) in pixel coords, or None if no peak.
    """
    if torch.is_tensor(heatmaps):
        out = heatmaps.detach().float().cpu().numpy()
    else:
        out = np.asarray(heatmaps, dtype=np.float32)
    if out.ndim == 4:
        out = out[0]
    if out.ndim != 3:
        raise ValueError(f"Expected heatmaps ndim 3 or 4, got shape {out.shape}")

    hm_h = max(1, int(image_height) // 4)
    hm_w = max(1, int(image_width)  // 4)
    if out.shape[1] != hm_h or out.shape[2] != hm_w:
        ot = torch.from_numpy(out.astype(np.float32)).unsqueeze(0)
        ot = F.interpolate(ot, size=(hm_h, hm_w), mode="bilinear", align_corners=False)
        out = ot.squeeze(0).numpy()

    nb_points = out.shape[0] - 1
    pixel_scores = np.swapaxes(out, 0, 2)
    pixel_max_scores = np.max(pixel_scores, axis=2, keepdims=True)
    pixel_max = pixel_scores == pixel_max_scores
    pixel_map = np.swapaxes(pixel_max, 0, 2).astype(np.uint8)
    pixel_map = (out > 0) * pixel_map

    pred_keypoints: list = []
    for i in range(nb_points):
        M = cv2.moments(pixel_map[i])
        if M["m00"] == 0:
            pred_keypoints.append(None)
            continue
        cy_hm = M["m01"] / M["m00"]
        cx_hm = M["m10"] / M["m00"]
        pred_keypoints.append((float(cx_hm * 4.0), float(cy_hm * 4.0)))
    return pred_keypoints


def _make_heatmap_composite_overlay(img_bgr, hm_np, label: str) -> np.ndarray:
    """
    Overlay the max-over-channels heatmap (excluding background) on img_bgr.
    hm_np: (C, H_hm, W_hm) float32 in [0, 1].
    """
    H, W = img_bgr.shape[:2]
    composite = np.max(hm_np[:-1], axis=0)          # (H_hm, W_hm), ignore background
    composite = (composite * 255).clip(0, 255).astype(np.uint8)
    composite = cv2.resize(composite, (W, H), interpolation=cv2.INTER_LINEAR)
    colored   = cv2.applyColorMap(composite, cv2.COLORMAP_INFERNO)
    overlay   = cv2.addWeighted(img_bgr, 0.5, colored, 0.5, 0)
    cv2.putText(overlay, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,   0,   0  ), 1, cv2.LINE_AA)
    return overlay


def visualize_training_keypoints(cfg, model, dataLoader, device, epoch, outputDir, num_samples=5):
    """Visualize predicted and GT keypoints on training images."""
    from dataset import getFIBACourtPoints

    model.eval()
    vis_dir = os.path.join(outputDir, "training_visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    dataset = dataLoader.dataset
    total_samples = len(dataset)
    sample_indices = (
        np.arange(total_samples) if total_samples < num_samples
        else np.random.randint(0, total_samples, size=num_samples)
    )

    print(f"  Generating visualizations for {len(sample_indices)} samples...")

    with torch.no_grad():
        for idx in sample_indices:
            try:
                img_pil, data_dict = dataset[idx]

                if torch.is_tensor(img_pil):
                    img_tensor = img_pil.unsqueeze(0).to(device)
                else:
                    from torchvision import transforms as T
                    transform = T.Compose([
                        T.ToTensor(),
                        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
                    ])
                    img_tensor = transform(img_pil).unsqueeze(0).to(device)

                pred_raw = model(img_tensor)

                if isinstance(pred_raw, tuple):
                    pred_heatmaps = pred_raw[0]
                elif isinstance(pred_raw, dict):
                    if "kp_probs" in pred_raw:
                        pred_heatmaps = pred_raw["kp_probs"]
                    elif "kp_heatmaps" in pred_raw:
                        pred_heatmaps = torch.sigmoid(pred_raw["kp_heatmaps"])
                    else:
                        raise KeyError("Model output must contain 'kp_probs' or 'kp_heatmaps'.")
                else:
                    pred_heatmaps = pred_raw

                out = pred_heatmaps[0].detach().cpu().float().numpy()

                if "img" in data_dict:
                    orig_img = data_dict["img"]
                    if torch.is_tensor(orig_img):
                        orig_img = orig_img.permute(1, 2, 0).cpu().numpy() if orig_img.ndim == 3 else orig_img.cpu().numpy()
                    if not isinstance(orig_img, np.ndarray):
                        orig_img = np.array(orig_img)
                    if orig_img.dtype != np.uint8:
                        orig_img = (orig_img * 255).astype(np.uint8) if orig_img.max() <= 1.0 else orig_img.astype(np.uint8)
                else:
                    orig_img = np.array(img_pil.convert("RGB")) if hasattr(img_pil, "convert") else img_pil

                vis_img = cv2.cvtColor(orig_img, cv2.COLOR_RGB2BGR) if orig_img.ndim == 3 and orig_img.shape[2] == 3 else orig_img.copy()
                height, width = vis_img.shape[:2]
                pred_keypoints = decode_court_keypoints(out, height, width)

                valid_pred = 0
                for p in pred_keypoints:
                    if p is None:
                        continue
                    valid_pred += 1
                    x, y = int(round(p[0])), int(round(p[1]))
                    cv2.circle(vis_img, (x, y), 5, (255, 0, 0), -1)
                    cv2.circle(vis_img, (x, y), 7, (255, 255, 0), 2)

                if hasattr(dataset, "image_files") and hasattr(dataset, "homographies"):
                    try:
                        img_file = dataset.image_files[idx]
                        H_img_to_template = dataset.homographies[img_file]
                        if H_img_to_template.shape == (3, 3):
                            H_t2i = np.linalg.inv(H_img_to_template.astype(np.float64)).astype(np.float32)
                            field_points_3d = getFIBACourtPoints()
                            template_size = getattr(dataset, "template_size", (919, 492))
                            sx = template_size[0] / 2800
                            sy = template_size[1] / 1500
                            fp2d = field_points_3d[:, :2] * np.array([sx, sy])
                            fp_hom = np.ones((fp2d.shape[0], 3))
                            fp_hom[:, :2] = fp2d
                            img_hom = (H_t2i @ fp_hom.T).T
                            gt_court = img_hom[:, :2] / img_hom[:, 2:3]
                            coord_wh = data_dict.get("original_image_size", data_dict.get("image_coord_size", (1280, 720)))
                            if torch.is_tensor(coord_wh):
                                coord_wh = tuple(int(x) for x in coord_wh.view(-1).tolist())
                            coord_wh = tuple(coord_wh)
                            rx = width / float(coord_wh[0])
                            ry = height / float(coord_wh[1])
                            valid_gt = 0
                            for p in gt_court:
                                gx, gy = int(p[0] * rx), int(p[1] * ry)
                                if 0 <= gx < width and 0 <= gy < height:
                                    valid_gt += 1
                                    cv2.circle(vis_img, (gx, gy), 4, (0, 255, 0), -1)
                                    cv2.circle(vis_img, (gx, gy), 6, (0, 0, 255), 2)
                            print(f"      Sample {idx}: GT={valid_gt}, Pred={valid_pred}")
                    except Exception as e:
                        print(f"      GT Projection error: {e}")

                base_name = Path(str(data_dict.get("image_name", f"sample_{idx:04d}"))).stem
                output_path = os.path.join(vis_dir, f"epoch_{epoch:04d}_{base_name}_gt_pred.png")
                cv2.imwrite(output_path, vis_img)
                print(f"    Saved: {output_path}")

                # Heatmap composite: GT (Jacobian-scaled disks) vs predicted.
                if "heatmaps" in data_dict:
                    gt_hm_np = data_dict["heatmaps"]
                    if torch.is_tensor(gt_hm_np):
                        gt_hm_np = gt_hm_np.float().cpu().numpy()
                    base_bgr = cv2.cvtColor(orig_img, cv2.COLOR_RGB2BGR) if orig_img.ndim == 3 else orig_img.copy()
                    gt_panel   = _make_heatmap_composite_overlay(base_bgr, gt_hm_np, "GT heatmap")
                    pred_panel = _make_heatmap_composite_overlay(base_bgr, out,       "Pred heatmap")
                    hm_path = os.path.join(vis_dir, f"epoch_{epoch:04d}_{base_name}_heatmaps.png")
                    cv2.imwrite(hm_path, np.concatenate([gt_panel, pred_panel], axis=1))
                    print(f"    Saved: {hm_path}")

            except Exception as e:
                import traceback
                print(f"    Error processing sample {idx}: {e}")
                traceback.print_exc()

    model.train()
