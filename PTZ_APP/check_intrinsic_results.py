import numpy as np
import cv2

img = cv2.imread("snapshot/snapshot_000.jpg") #name of the snapshot image
print(img.shape)


camera_matrix_path = "calibration_data/camera_matrix.npy"
dist_coeffs_path = "calibration_data/dist_coeffs.npy"

K = np.load(camera_matrix_path)
dist = np.load(dist_coeffs_path)

print("Camera Matrix (K):")
print(K)

print("\nDistortion Coefficients:")
print(dist)

print("\nSummary:")
print(f"fx = {K[0, 0]}")
print(f"fy = {K[1, 1]}")
print(f"cx = {K[0, 2]}")
print(f"cy = {K[1, 2]}")

print("\nShapes:")
print(f"K shape: {K.shape}")
print(f"dist shape: {dist.shape}")