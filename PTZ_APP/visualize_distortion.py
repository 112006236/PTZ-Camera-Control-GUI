import cv2
import numpy as np

IMAGE_PATH = "snapshot/snapshot_000.jpg"

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(IMAGE_PATH)

K = np.load("calibration_data/camera_matrix.npy")
dist = np.load("calibration_data/dist_coeffs.npy")

height, width = image.shape[:2]

print("Image size:", width, height)
print("K:\n", K)
print("dist:", dist)

# alpha=1 preserves the full image; black borders may appear.
new_K, roi = cv2.getOptimalNewCameraMatrix(
    K,
    dist,
    (width, height),
    alpha=1,
    newImgSize=(width, height),
)

map_x, map_y = cv2.initUndistortRectifyMap(
    K,
    dist,
    None,
    new_K,
    (width, height),
    cv2.CV_32FC1,
)

undistorted = cv2.remap(
    image,
    map_x,
    map_y,
    interpolation=cv2.INTER_LINEAR,
)

# Pixel displacement produced by undistortion.
grid_x, grid_y = np.meshgrid(
    np.arange(width, dtype=np.float32),
    np.arange(height, dtype=np.float32),
)

displacement = np.sqrt(
    (map_x - grid_x) ** 2 +
    (map_y - grid_y) ** 2
)

heatmap_gray = cv2.normalize(
    displacement,
    None,
    0,
    255,
    cv2.NORM_MINMAX,
).astype(np.uint8)

heatmap = cv2.applyColorMap(
    heatmap_gray,
    cv2.COLORMAP_TURBO,
)

comparison = np.hstack((image, undistorted, heatmap))

cv2.imwrite("distortion_original.png", image)
cv2.imwrite("distortion_undistorted.png", undistorted)
cv2.imwrite("distortion_heatmap.png", heatmap)
cv2.imwrite("distortion_comparison.png", comparison)

print("Maximum displacement:", float(displacement.max()), "pixels")
print("Mean displacement:", float(displacement.mean()), "pixels")
print("Saved distortion_comparison.png")