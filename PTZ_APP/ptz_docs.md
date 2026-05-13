# PTZ Control System — Developer Documentation

> A PyQt6 GUI application for AI-powered Pan-Tilt-Zoom camera tracking with VISCA-over-IP control, camera calibration, and real-time court detection.

**Stack:** PyQt6 · Python · YOLOv8 · CRPolicy · VISCA-over-IP · OpenCV · Shapely · scipy  
**Modules:** 11 total across pages, widgets, workers, and utilities

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [System Architecture](#2-system-architecture)
3. [Pages](#3-pages)
   - [config_page.py](#31-config_pagepy)
   - [calibration_page.py](#32-calibration_pagepy)
   - [intrinsic_calibration_page.py](#33-intrinsic_calibration_pagepy)
   - [extrinsic_calibration_page.py](#34-extrinsic_calibration_pagepy)
   - [control_page.py](#35-control_pagepy)
4. [Widgets](#4-widgets)
   - [usb_camera_widget.py](#41-usb_camera_widgetpy)
   - [visca_widget.py](#42-visca_widgetpy)
5. [Workers](#5-workers)
   - [detection_worker.py](#51-detection_workerpy)
   - [command_worker.py](#52-command_workerpy)
   - [receive_worker.py](#53-receive_workerpy)
6. [Utilities](#6-utilities)
   - [utils.py](#61-utilspy)

---

## 1. System Overview

This application controls a PTZ (Pan-Tilt-Zoom) camera over VISCA-over-IP, tracks players on a basketball court using YOLOv8 + a learned policy (CRPolicy), and provides a full calibration workflow to align the PTZ coordinate system with the physical court.

### Module Summary

| Module | Type | Role |
|---|---|---|
| `config_page.py` | Page | Hardware connection configuration (USB + VISCA) |
| `calibration_page.py` | Page | Navigation hub for calibration sub-pages |
| `intrinsic_calibration_page.py` | Page | Chessboard-based lens calibration (K, dist) |
| `extrinsic_calibration_page.py` | Page | solvePnP court pose estimation (rvec, tvec, init_angle) |
| `control_page.py` | Page | Main runtime UI — AI tracking, recording, display |
| `usb_camera_widget.py` | Widget | Reusable USB camera selector + live preview |
| `visca_widget.py` | Widget | VISCA-over-IP connection, settings, test controls |
| `detection_worker.py` | Worker | YOLO + CRPolicy inference loop (background QThread) |
| `command_worker.py` | Worker | Converts pan speed → VISCA UDP commands |
| `receive_worker.py` | Worker | Decodes VISCA position replies → pan angle |
| `utils.py` | Utility | Shared math: court projection, pan transforms, speed mapping |

---

## 2. System Architecture

### Runtime Data Flow

```
USB Camera (cv2 device)
        │
        │  frame bytes (via internal _camera_producer thread)
        ▼
DetectionWorker QThread
  ├─ YOLO person detection
  ├─ Court boundary projection
  ├─ 18×32 heatmap generation
  └─ CRPolicy inference
        │                         │
        │ frame_ready             │ speed_updated
        │ (annotated np.ndarray)  │ (float)
        ▼                         ▼
  ControlPage               CommandWorker QThread
  display_frame()             VISCA UDP sender
                                    │
                              UDP (port 1259)
                                    │
                            PTZ Camera (VISCA-over-IP)
                                    │
                              position reply
                                    │
                            ReceiveWorker QThread
                                    │
                              angle_updated (float)
                                    │
                            DetectionWorker.set_angle()
                            (court overlay update)
```

### Thread Summary

| Thread | Owns | Period |
|---|---|---|
| `_camera_producer` | `usb.read()` — sole camera reader during AI mode | As fast as possible |
| `DetectionWorker` | YOLO inference, heatmap, CRPolicy, frame annotation | ~33 ms (30 fps cap) |
| `CommandWorker` | VISCA UDP pan commands + position query | 30 ms |
| `ReceiveWorker` | VISCA UDP receive socket, angle decoding | 1 ms poll + 1 s timeout |
| Qt main thread | All UI rendering, QTimer for preview mode | 33 ms (QTimer) |

> **⚠️ Camera Ownership:** Only `_camera_producer` (inside DetectionWorker) should ever call `usb.read()` when AI tracking is active. The Qt preview timer is explicitly stopped before starting workers to prevent race conditions.

---

## 3. Pages

### 3.1 `config_page.py`

**Path:** `pages/config_page.py`  
**Class:** `ConfigPage(QWidget)`

The application's initial configuration panel. Hosts two side-by-side group boxes: USB Camera configuration (3/5 width) on the left and VISCA Network Camera configuration (2/5 width) on the right.

It is a composed container — it instantiates `USBCameraWidget` and `ViscaWidget`, wiring each to their respective controllers and the shared `ConfigManager`.

**Constructor Arguments**

| Parameter | Description |
|---|---|
| `usb_controller` | USBCameraController instance, passed to USBCameraWidget |
| `visca_controller` | ViscaController instance, passed to ViscaWidget |
| `config_manager` | ConfigManager for persistent storage of VISCA settings |

**Layout Structure**

```
QHBoxLayout
 ├─ QGroupBox "USB Camera Configuration"         (stretch 3)
 │   └─ USBCameraWidget(usb_controller)
 └─ QGroupBox "VISCA Network Camera Configuration" (stretch 2)
     └─ ViscaWidget(visca_controller, config_manager)
```

---

### 3.2 `calibration_page.py`

**Path:** `pages/calibration_page.py`  
**Class:** `CalibrationPage(QWidget)`

A navigation hub page showing a live USB feed (4/6 width) alongside a scrollable panel (2/6) with launch buttons for the two calibration workflows. A VISCA status banner refreshes every time the page becomes visible via `showEvent`.

**Key Methods**

| Method | Description |
|---|---|
| `_update_visca_info()` | Reads live VISCA socket status and saved config; renders a coloured banner: 🟢 connected, 🔴 saved but offline, ⚫ unconfigured |
| `open_intrinsic_page()` | Instantiates `IntrinsicCalibrationPage` and pushes it onto the parent `QStackedWidget` with a back-callback |
| `open_extrinsic_page()` | Same for `ExtrinsicCalibrationPage`, additionally passes `visca_controller` |
| `showEvent(event)` | Calls `_update_visca_info()` every time the page is switched to |

---

### 3.3 `intrinsic_calibration_page.py`

**Path:** `pages/intrinsic_calibration_page.py`  
**Class:** `IntrinsicCalibrationPage(QWidget)`

Interactive chessboard capture workflow that computes the camera matrix **K** and distortion coefficients **dist**. Supports custom board sizes via spinboxes (default 7×6 inner corners). Snapshots are persisted to `./snapshot/` and survive page reopening.

**User Workflow**

1. **Set chessboard size** — configure Columns and Rows spinboxes (inner corners, not squares)
2. **Enable corner overlay** *(optional)* — real-time corner detection highlighted on the feed
3. **Detect & capture** — press `Space` or click "Detect Chessboard" when board is clearly visible
4. **Collect multiple angles** — aim for 15–30 images from varied positions and tilts
5. **Review thumbnails** — click 👁 View to inspect or 🗑 delete bad captures
6. **Calculate Calibration** — runs `cv2.calibrateCamera`, shows results dialog with error and coefficients

**Output Files**

| File | Content |
|---|---|
| `calibration_data/camera_matrix.npy` | 3×3 intrinsic matrix K (focal lengths + principal point) |
| `calibration_data/dist_coeffs.npy` | 5-element distortion vector [k1, k2, p1, p2, k3] |

> **✅ Quality Guidance:** Reprojection error below **1.0 px** is excellent. Above 3.0 px suggests too few images or a poorly printed board — recapture recommended.

---

### 3.4 `extrinsic_calibration_page.py`

**Path:** `pages/extrinsic_calibration_page.py`  
**Class:** `ExtrinsicCalibrationPage(QWidget)`

solvePnP-based pose estimation. The user pans the PTZ to a reference position, freezes that frame, clicks known 3D court landmarks on the frozen image, then solves for **rvec**, **tvec**, and **init_angle**. Uses `cv2.SOLVEPNP_IPPE` — the correct solver for coplanar Y=0 floor points.

**User Workflow**

1. **Pan to reference position** — use Left/Right buttons (hold to move, release to stop); current angle shown live from ReceiveWorker
2. **Lock Position** — freezes the PTZ, snapshots the frame, stops the live feed; all marking occurs on this frozen frame
3. **Select a court point** — click a landmark from the list (e.g. `#0: Right-top corner`)
4. **Click on image** — click the exact pixel location of that landmark on the frozen frame
5. **Mark ≥ 4 points** — spread across the court for best conditioning; more points = lower reprojection error
6. **Calculate** — runs solvePnP; reprojection error shown immediately
7. **Verify & Save** — verification dialog overlays 🟢 projected dots vs 🔵 marked dots; save as a named `.json` file

**Court Landmark Reference (14 points, Y = 0 for all)**

| Index | World Position (X, Y, Z) m | Description |
|---|---|---|
| #0 | [14, 0, 7.5] | Right-top corner |
| #1 | [14, 0, 2.4] | Right key-top |
| #2 | [14, 0, −2.4] | Right key-bottom |
| #3 | [14, 0, −7.5] | Right-bottom corner |
| #4 | [8.21, 0, 2.4] | Center key-top right |
| #5 | [8.21, 0, −2.4] | Center key-bottom right |
| #6 | [0, 0, 7.5] | Center-top (half-court) |
| #7 | [0, 0, −7.5] | Center-bottom (half-court) |
| #8 | [−8.21, 0, 2.4] | Center key-top left |
| #9 | [−8.21, 0, −2.4] | Center key-bottom left |
| #10 | [−14, 0, 7.5] | Left-top corner |
| #11 | [−14, 0, 2.4] | Left key-top |
| #12 | [−14, 0, −2.4] | Left key-bottom |
| #13 | [−14, 0, −7.5] | Left-bottom corner |

**Output File Schema (`calibration_data/<name>.json`)**

```json
{
  "K":             "3×3 intrinsic camera matrix",
  "dist":          "[k1, k2, p1, p2, k3] distortion coefficients",
  "rvec":          "3×1 rotation vector (Rodrigues form)",
  "tvec":          "3×1 translation vector in camera space",
  "init_angle":    "PTZ pan angle at time of calibration (degrees)",
  "num_points":    "number of 2D–3D correspondences used",
  "point_indices": "which of the 14 landmarks were marked"
}
```

> **⚠️ Prerequisite:** VISCA must be connected before entering this page. The page auto-centers the camera on load and requires ReceiveWorker to stream live angle data for the lock-position mechanism to work.

---

### 3.5 `control_page.py`

**Path:** `pages/control_page.py`  
**Class:** `ControlPage(QWidget)`

The primary runtime screen. Orchestrates all three worker QThreads, displays the annotated live feed, handles MP4 video recording, and exposes two runtime AI toggles.

**AI Tracking Startup Sequence**

When "▶ Start AI Tracking" is clicked:

1. Load the selected `camera.json` extrinsic calibration file
2. Instantiate `DetectionWorker`, `CommandWorker` (with VISCA IP/port), and `ReceiveWorker`
3. Wire signals:
   - `frame_ready` → `_on_frame_ready()` (display)
   - `speed_updated` → `command_worker.set_speed()` (pan)
   - `angle_updated` → `detection_worker.set_angle()` (court overlay)
4. Stop the preview QTimer (hands camera ownership to DetectionWorker)
5. Start threads: CommandWorker → ReceiveWorker → DetectionWorker

**Runtime Controls**

| Control | Effect |
|---|---|
| Debug Overlay checkbox | Shows/hides court boundary polygon, landmark dots, and bounding boxes |
| Court Filter checkbox | When ON, discards detections whose foot-point falls outside the court polygon |
| 📂 Select camera.json | Opens file dialog to choose an extrinsic calibration file; disabled while AI is running |
| 🔴 Start Recording | Creates `recordings/recording_YYYYMMDD_HHMMSS.mp4` at 30 fps |

**Status Overlay (stamped on every frame)**

```
Filter: ON | Overlay: ON | Rec: OFF    ← drawn at (10, 25) in cyan
```

> **ℹ️ Camera Management:** The preview QTimer (33 ms) starts in `showEvent` and stops in `hideEvent`. This prevents the USB camera from being held while the user is on other tabs, avoiding device conflicts during multi-page startup.

---

## 4. Widgets

### 4.1 `usb_camera_widget.py`

**Path:** `widgets/usb_camera_widget.py`  
**Class:** `USBCameraWidget(QWidget)`

A self-contained, reusable camera preview widget placed on both the Config Page and Calibration Page. Enumerates available camera indices, opens the selected device, runs a 33 ms QTimer to pull frames, and displays them BGR→RGB converted and aspect-ratio scaled.

**UI Elements**

| Element | Purpose |
|---|---|
| `QComboBox` | Lists detected camera indices from `camera_controller.list_cameras()` |
| Refresh button | Re-scans available cameras and repopulates the combo |
| Connect button | Calls `camera_controller.connect(index)` and starts the 33 ms frame timer |
| `video QLabel` | Expanding black label that receives scaled `QPixmap` frames |

---

### 4.2 `visca_widget.py`

**Path:** `widgets/visca_widget.py`  
**Class:** `ViscaWidget(QWidget)`

Full VISCA-over-IP configuration, connection, and test interface. Includes IP/port input with validation, auto-connect on startup, a Raw VISCA mode toggle, persistent settings via ConfigManager, a monospace output log, and five quick test buttons.

**Raw VISCA Mode**

| Mode | Description |
|---|---|
| **VISCA-over-IP** *(default)* | Commands prefixed with 8-byte IP framing header. Used by most modern IP cameras. |
| **Raw VISCA** | Plain VISCA bytes with no header. Use for serial-bridged cameras (e.g. PTZOptics in raw serial mode). |

**Test Buttons**

| Button | VISCA Action |
|---|---|
| ⌂ Center | `visca.abs_center()` — moves to pan=0, tilt=0 |
| ← Left | `visca.pan_left()` — pans left at default speed |
| Right → | `visca.pan_right()` — pans right at default speed |
| ⏹ Stop | `visca.stop()` — stops all movement |
| ❓ Query | `visca.query_pos()` — returns current pan/tilt |

**Persisted Settings**

| Key | Type | Description |
|---|---|---|
| `ip` | string | Camera IP address |
| `port` | int (1–65535) | UDP port (typically 1259) |
| `auto_connect` | bool | Connect automatically on application launch |
| `raw_visca` | bool | Use plain VISCA without IP framing header |
| `last_connected` | ISO datetime string | Timestamp of last successful connection |

---

## 5. Workers

### 5.1 `detection_worker.py`

**Path:** `workers/detection_worker.py`  
**Class:** `DetectionWorker(QThread)`

The AI inference engine. Runs YOLOv8s for person detection and CRPolicy (learned pan-control policy) per frame. A dedicated internal thread (`_camera_producer`) has exclusive USB camera access. The main loop builds an 18×32 presence heatmap, feeds the last 64 heatmaps into CRPolicy, and emits an EMA-smoothed pan speed.

**Emitted Signals**

| Signal | Type | Consumer |
|---|---|---|
| `frame_ready` | `np.ndarray` | `ControlPage._on_frame_ready()` → display |
| `speed_updated` | `float` | `CommandWorker.set_speed()` → VISCA pan |

**Thread-safe Setters** *(called from Qt main thread via signals)*

| Method | Description |
|---|---|
| `set_angle(float)` | Updates current PTZ pan angle for court projection |
| `set_debug(bool)` | Shows/hides court boundary, landmark dots, and bounding boxes |
| `set_filter_court(bool)` | When True, discards detections outside the court polygon |

**Device Selection**

```python
# YOLO: prefers GPU (CUDA → MPS → CPU)
if torch.cuda.is_available():        self.device = 'cuda'
elif torch.backends.mps.available(): self.device = 'mps'
else:                                self.device = 'cpu'

# CRPolicy: always CPU on MPS (max_pool3d not supported on MPS)
self.policy_device = 'cpu' if self.device == 'mps' else self.device
```

**Inference Pipeline (per frame)**

1. Pull frame from `_frame_queue` (blocking, 1 s timeout)
2. Read shared state (angle, debug, filter_court) under QMutex
3. Run YOLO predict — class 0 (person) only
4. Compute rotated pose using `pan(angle − init_angle, rvec, tvec)`
5. Build court polygon via `get_court_region()`
6. Draw debug overlays if enabled
7. For each detection: check `isOnCourt()`, fill 18×32 heatmap cell
8. Append heatmap to 500-frame rolling deque
9. Stack last 64 heatmaps → CRPolicy → action scalar
10. EMA smooth: `speed = speed * 0.9 + action * 0.1`
11. Emit `speed_updated` and `frame_ready`

**Required Files**

| Path | Description |
|---|---|
| `models/yolov8s.pt` | YOLOv8 small — COCO-pretrained, class 0 (person) only |
| `models/model.pth` | CRPolicy state dict — trained pan-control policy |
| `camera.json` | Extrinsic calibration (K, dist, rvec, tvec, init_angle) |
| `pan_mapping_function_data.npz` | Interpolation table for VISCA raw → stitched pan (high range) |
| `pan_mapping_function_data2.npz` | Interpolation table for VISCA raw → stitched pan (low range) |

---

### 5.2 `command_worker.py`

**Path:** `workers/command_worker.py`  
**Class:** `CommandWorker(QThread)`

UDP transmitter that converts a floating-point pan speed into VISCA pan commands. Loops every 30 ms. Each iteration: sends `VISCA_QUERY_POS` first (to keep ReceiveWorker fed), then reads speed under mutex and sends a direction command only if direction or speed tier has changed.

**Speed → Direction Logic**

```
speed < 0  →  pan LEFT   (only sent when state changes)
speed > 0  →  pan RIGHT  (only sent when state changes)
speed == 0 →  two stop commands sent for reliability
```

**VISCA Speed Mapping** *(from `utils.visca_speed_mapping`)*

| Input speed range | VISCA hex code |
|---|---|
| 0 – 3.1 | `0x03` (slowest) |
| 3.1 – 6.7 | `0x04` |
| 6.7 – 11.1 | `0x05` |
| … | … |
| > 57.2 | `0x12` (fastest) |

> **ℹ️** The position query is sent every 30 ms regardless of pan activity. This ensures ReceiveWorker always receives VISCA replies, keeping the angle estimate current even when the camera is stationary.

---

### 5.3 `receive_worker.py`

**Path:** `workers/receive_worker.py`  
**Class:** `ReceiveWorker(QThread)`

UDP listener that decodes VISCA position replies into degrees and broadcasts the current pan angle. Binds to `192.168.1.163:<port>`, validates packets by checking for the `9050` VISCA header, extracts the 4-byte raw pan integer, and routes it through one of two piecewise-linear interpolation functions.

**Emitted Signals**

| Signal | Type | Consumer |
|---|---|---|
| `angle_updated` | `float` (degrees) | `DetectionWorker.set_angle()` — moves court overlay |

**Pan Angle Decoding**

```python
# Bytes 10–13 of packet = raw pan integer (big-endian)
pan_raw = int.from_bytes(visca_payload[2:6], byteorder='big')

# Two lookup ranges, each with its own interpolation table:
if 135_000_000 <= pan_raw <= 252_644_104:
    angle = pan_to_angle_linear_1(pan_mapping_func1(pan_raw))
elif 0 <= pan_raw <= 117_640_200:
    angle = pan_to_angle_linear_2(pan_mapping_func2(pan_raw))
```

> **⚠️** The socket is bound to hardcoded host IP `192.168.1.163`. Update this in `receive_worker.py` if your machine's IP on the camera network differs.

---

## 6. Utilities

### 6.1 `utils.py`

**Path:** `utils.py` (project root)

A flat collection of pure functions and module-level data (two scipy interpolation objects loaded at import). No classes. All geometry uses the basketball court coordinate system.

**Court Coordinate System**

```
World origin = court centre (half-court line)
X  →  along court length  (±14 m = baselines)
Z  →  across court width  (±7.5 m = sidelines)
Y  =  0 for all floor points (camera is above court)
```

**Function Reference**

| Function | Description |
|---|---|
| `pan_mapping_func1(raw)` | scipy `interp1d`: maps raw VISCA pan int → stitched pan value (high range 135M–252M) |
| `pan_mapping_func2(raw)` | scipy `interp1d`: same for low range (0–117M) |
| `pan_to_angle_linear_1(val)` | Linear transform: stitched range 1 → degrees (170° → 0°) |
| `pan_to_angle_linear_2(val)` | Linear transform: stitched range 2 → degrees (0° → −170°) |
| `decode_visca_ptz_position(hex)` | Extracts `(pan, tilt)` raw ints from a 19-byte VISCA reply hex string |
| `decode_visca_ptz_zoom(hex)` | Extracts zoom level (nibble-packed) from VISCA reply |
| `visca_speed_mapping(speed)` | Maps float speed → VISCA hex speed code string (`"03"` – `"12"`) |
| `get_boundary_points(rvec, tvec, K)` | Samples 4 court edges at 50 points each, projects to 2D; returns list of `(x, y)` floats |
| `get_court_region(rvec, tvec, K, w, h)` | Builds Shapely `Polygon` of court boundary intersected with the frame rectangle |
| `pan(deg, rvec, tvec)` | Applies Y-axis rotation of `deg` degrees to camera pose; returns new `(rvec, tvec)` |
| `isOnCourt(court, point, min_dist=10)` | Returns `True` if foot-point `(x, y)` is inside court polygon and > 10 px from boundary |

**`pan()` — Core Geometry**

```python
# Rotate world-space camera pose by deg degrees around the Y axis
def pan(deg, rvec, tvec):
    Ry = 4×4 Y-rotation matrix(-deg)
    camera_matrix = [R | t; 0 0 0 1]   # 4×4 homogeneous pose
    new_T = Ry @ camera_matrix          # rotated pose
    new_rvec = Rodrigues(new_T[:3, :3])
    new_tvec = new_T[:3, 3]
    return new_rvec, new_tvec
```

---

*Documentation covers all 11 source files as of the current codebase revision.*
