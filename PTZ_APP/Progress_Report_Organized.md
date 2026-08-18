# PTZ Camera Calibration Progress Report

Date: 2026-08-11 onward

## 1. Main Goal

Develop a reliable intrinsic-calibration workflow in the PTZ Camera Control GUI that:

- Produces repeatable camera matrix (`K`) and lens-distortion coefficients.
- Supports different cameras and selectable output resolutions.
- Ensures intrinsic calibration uses the actual resolution delivered by the camera.
- Passes the correct intrinsic values into extrinsic court calibration and automatic tracking.
- Prevents court-overlay distortion caused by mismatched calibration and live-video settings.

## 2. Current Problems

### 2.1 Intrinsic values did not match the camera output

Two substantially different intrinsic groups were found:

- Latest GUI calibration: approximately `fx = 904`, associated with a 1280x720 frame.
- Old GUI calibration: approximately `fx = 1354`, associated with a 1920x1080 frame.

The camera configuration reported 1080p/25, but OpenCV's automatic USB mode returned 1280x720. The GUI did not originally request a capture resolution, so Windows and the camera driver selected the default mode.

### 2.2 Resolution settings in `config.json` were not applied

The configuration contained width and height values, but the camera was opened only with:

```python
self.cap = cv2.VideoCapture(index)
```

No width or height was sent to OpenCV, so the configured values did not control the actual camera stream.

### 2.3 Intrinsic-to-extrinsic calibration mismatch

In one GUI version, extrinsic calibration still used hardcoded `K` and distortion values instead of loading the latest intrinsic result. This could combine new intrinsic calibration with an old camera pose and produce an inaccurate or tilted court overlay.

### 2.4 Difficult calibration-result comparison

Calibration values were distributed across many JSON and NPY files. It was difficult to identify which values belonged to which resolution or calibration session.

### 2.5 Calibration repeatability

Repeated 1920x1080 calibration sessions produced reasonably stable focal lengths but more variable distortion coefficients, especially `k2` and `k3`. Reprojection error also varied according to chessboard pose, sharpness, lighting, and frame coverage.

## 3. Solutions And Approaches

### 3.1 Trace the source of intrinsic values

The intrinsic-calibration calculation was confirmed as:

```python
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)
```

The image size passed to OpenCV comes from the saved chessboard snapshots. Therefore, the snapshots must match the resolution used during court calibration and automatic filming.

### 3.2 Add a camera-resolution probe

A standalone script was used to open the camera through the same `USBCameraController` as the GUI and print the actual returned frame size:

```python
frame = camera.read()
height, width = frame.shape[:2]
print(f"Frame shape: {frame.shape}")
print(f"Resolution: {width}x{height}")
```

Initial result:

```text
Frame shape: (720, 1280, 3)
Resolution: 1280x720
```

This confirmed that the camera driver's automatic mode was returning 720p.

### 3.3 Add a script to inspect saved NPY calibration files

A separate script, `check_intrinsic_results.py`, was created to load and display the intrinsic-calibration files saved by the GUI:

```python
import numpy as np

K = np.load("calibration_data/camera_matrix.npy")
dist = np.load("calibration_data/dist_coeffs.npy")
image_size = np.load("calibration_data/image_size.npy")

print("Image size:", image_size)
print("Camera Matrix (K):")
print(K)
print("Distortion Coefficients:")
print(dist)
print("K shape:", K.shape)
print("dist shape:", dist.shape)
```

This script provides a quick way to:

- Confirm which intrinsic values were saved by the latest calibration run.
- Check that `K` has shape `(3, 3)` and distortion has the expected coefficient shape.
- Compare `fx`, `fy`, `cx`, and `cy` across calibration sessions.
- Verify that the saved image size matches the live camera and calibration snapshots.
- Detect when an old NPY file was accidentally reused or overwritten.
- Copy the verified intrinsic values into the corresponding extrinsic-calibration JSON when testing the full projection pipeline.

Example command:

```bash
conda run -n ptz_env python check_intrinsic_results.py
```

### 3.4 Add selectable camera resolutions

The GUI now offers:

- Auto resolution
- 640x480
- 1280x720
- 1920x1080
- 3840x2160

When a resolution is selected, the GUI requests MJPEG and applies the width and height through OpenCV. It then reads a real frame to verify the actual result.

### 3.5 Validate intrinsic snapshot resolution

Intrinsic calibration now:

- Checks that all snapshots have one consistent resolution.
- Compares snapshot resolution with the connected live camera.
- Stops calibration when the values do not match.
- Saves the calibration resolution as `calibration_data/image_size.npy`.

### 3.6 Reuse camera settings across pages

The shared camera controller now remembers:

- Camera index
- Requested resolution
- Actual returned resolution

The Calibration page reuses the camera selected on the Configuration page, avoiding a second camera search and reconnection.

### 3.7 Compare historical calibration files

Comparison scripts were used to print `K`, distortion coefficients, file ownership, and numerical differences across JSON files. This separated genuine resolution-dependent groups from small floating-point differences.

### 3.8 Standardize chessboard capture

The working capture procedure uses a 10x7 inner-corner chessboard and approximately 30 images per session, with:

- Fixed camera resolution and zoom.
- A flat, rigid chessboard.
- Moderate board angles.
- Coverage of the center, edges, and corners.
- Reduced motion blur and repeated poses.

## 4. Results And Observations

### 4.1 Resolution mismatch confirmed

The original difference between approximately `fx = 904` and `fx = 1354` was strongly associated with 1280x720 versus 1920x1080 processing. The camera's advertised output mode alone was not sufficient; the actual OpenCV frame had to be checked.

### 4.2 Successful 1920x1080 calibration

After explicitly selecting 1920x1080, the GUI produced full-resolution snapshots and saved the matching image size.

### 4.3 Repeated intrinsic-calibration results

All trials below used a 10x7 inner-corner chessboard, 30 images, and 1920x1080 frames.

| Attempt | Error (px) | fx | fy | cx | cy | k1 | k2 | k3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6165 | 1637.95 | 1639.52 | 967.00 | 569.75 | -0.0901 | 0.2560 | -0.2667 |
| 2 | 0.6559 | 1641.50 | 1643.34 | 962.08 | 571.40 | -0.1188 | 0.6206 | -1.3623 |
| 3 | 0.5107 | 1643.56 | 1645.07 | 960.64 | 569.28 | -0.1313 | 0.9990 | -3.3648 |
| 4 | 0.7468 | 1637.05 | 1638.59 | 970.45 | 569.07 | -0.0713 | 0.0991 | 0.0332 |
| 5 | 0.5821 | 1646.42 | 1647.47 | 962.55 | 561.80 | -0.1113 | 0.5253 | -1.3522 |
| 6 | 0.6723 | 1637.32 | 1638.67 | 963.38 | 568.56 | -0.0717 | 0.1128 | -0.0736 |
| 7 | 0.9631 | 1602.12 | 1605.81 | 957.76 | 565.35 | -0.1348 | 0.4911 | -0.6544 |
| 8 | 0.5775 | 1619.25 | 1622.33 | 978.92 | 593.35 | -0.1066 | 0.2547 | 1.1330 |

### 4.4 Main observations from the trials

- The observed reprojection-error range was **0.5107 to 0.9631 px**.
- The average reprojection error was approximately **0.666 px**.
- Attempts 1-6 produced a tight focal-length group near `fx = 1637-1646`.
- Attempts 7-8 shifted lower, indicating a possible change in zoom, focus, capture conditions, or chessboard image distribution.
- `fx` and `fy` remained close within each attempt, which is a positive consistency indicator.
- The higher-order distortion terms varied much more than the focal lengths. In particular, `k3` ranged from approximately `-3.36` to `+1.13`.
- A low mean reprojection error did not always produce the most moderate distortion values. Therefore, calibration should not be selected using reprojection error alone.
- The statement that results were consistently between 0.4 and 0.6 px was not supported by all recorded trials; the complete observed range was approximately 0.51-0.96 px.

### 4.5 Current interpretation

The camera matrix is becoming repeatable when camera state and capture procedure are controlled. Distortion estimation is still sensitive to chessboard coverage and image quality. Final approval should include a real undistortion test and court-overlay verification, not only the calibration error.

## 5. Next Todo

### Immediate priorities

1. Archive every intrinsic-calibration session separately, including snapshots, `camera_matrix.npy`, `dist_coeffs.npy`, `image_size.npy`, and notes about camera settings.
2. Select one known-good 1920x1080 intrinsic session as the baseline.
3. Make extrinsic calibration load the approved `K`, distortion coefficients, and image-size metadata rather than hardcoded values.
4. Recalculate `rvec` and `tvec` whenever `K` or distortion values change.
5. Verify that intrinsic, extrinsic, tracking, and recording frames all use the same actual resolution.

### Validation work

6. Calculate per-image reprojection error and reject blurred or high-error chessboard views.
7. Undistort the same court image with each candidate calibration and compare straight lines near all four edges.
8. Test projected court landmarks at the center, left, and right PTZ views.
9. Confirm that camera zoom, focus, stabilization, auto-framing, and crop remain fixed.
10. Replace remaining hardcoded 1920x1080 court-boundary limits with the actual runtime frame dimensions.

### Portability tests

11. Test intrinsic calibration with a second camera.
12. Repeat tests at 1280x720 and 1920x1080 using separate calibration profiles.
13. Store the camera model, camera index, resolution, frame rate, zoom, focus, and OpenCV version with every approved profile.
14. Add a clear warning when the active calibration resolution does not match the live camera frame.

## Suggested PPT Structure

1. Project Goal
2. Initial Calibration and Resolution Problem
3. Root-Cause Investigation
4. Resolution Selection and Validation Fix
5. Intrinsic Calibration Workflow
6. Eight-Trial Results Table
7. Key Findings and Remaining Risks
8. Court-Projection Validation
9. Next Development Tasks
