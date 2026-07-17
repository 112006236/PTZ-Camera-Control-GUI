# PTZ Camera Control GUI

The main workflow is:

```text
1. Connect the cameras
2. Perform calibration
3. Run the AI automatic filming system
4. Record and review the session
```

---

## Installation

From the project folder:

```bash
cd /Users/darrendirgo/Documents/GitHub/PTZ-Camera-Control-GUI/PTZ_APP
pip install -r requirements.txt
```

Run the application:

```bash
python3 main_window.py
```

The main window opens with:

```text
Configuration | Controls | Calibration
```

---

## 1. Connect The Cameras

Open the **Configuration** page.

### USB Camera

In **USB Camera Configuration**:

1. Click `Refresh`.
2. Select the correct camera index.
3. Click `Connect`.
4. Confirm that the live preview appears.

If no camera appears:

- Check that the camera is connected.
- Close other applications that may be using the camera.
- Try another camera index after pressing `Refresh`.

### VISCA PTZ Camera

In **VISCA Network Camera Configuration**:

1. Enter the PTZ camera IP address.
2. Enter the VISCA UDP port.
3. Select the correct `Command Profile`.
4. Leave `Raw VISCA mode` unchecked unless the camera requires raw VISCA.
5. Click `Save Settings`.
6. Click `Connect VISCA`.

Use the test controls to verify the PTZ camera:

```text
Center  -> sends center command
Left    -> hold to move left, release to stop
Right   -> hold to move right, release to stop
Stop    -> sends stop command
Query   -> asks camera for PTZ position
```

---

## 2. Perform Calibration

Open the **Calibration** page.

Calibration has two parts:

```text
Intrinsic calibration -> camera lens parameters
Extrinsic calibration -> camera pose relative to the court
```

### Intrinsic Calibration

Use intrinsic calibration when setting up a new camera or lens.

General workflow:

1. Open the intrinsic calibration page.
2. Show a chessboard pattern from multiple angles.
3. Capture enough valid chessboard samples.
4. Run calibration.
5. Save the generated camera matrix and distortion files.

### Extrinsic Calibration

Use extrinsic calibration when setting up the camera in a new physical position.
This aligns the camera view with the real court.

General workflow:

1. Position the camera so court lines are visible.
2. Center or prepare the PTZ camera.
3. Mark the required court points.
4. Save the resulting camera pose file.
5. Select the saved calibration file from the **Controls** page before running AI tracking.

The extrinsic calibration page provides a list of court reference points. Mark
the matching visible point on the frozen camera image. The available points are:

| Point | Court location                                 |
| ----: | ---------------------------------------------- |
|     0 | Right-top outer court corner                   |
|     1 | Right key / free-throw-lane top point          |
|     2 | Right key / free-throw-lane bottom point       |
|     3 | Right-bottom outer court corner                |
|     4 | Center-side key top point on the right half    |
|     5 | Center-side key bottom point on the right half |
|     6 | Center-line top sideline point                 |
|     7 | Center-line bottom sideline point              |
|     8 | Center-side key top point on the left half     |
|     9 | Center-side key bottom point on the left half  |
|    10 | Left-top outer court corner                    |
|    11 | Left key / free-throw-lane top point           |
|    12 | Left key / free-throw-lane bottom point        |
|    13 | Left-bottom outer court corner                 |

Court landmark diagram:

![Court landmark points for extrinsic calibration](CourtLandmark.png)

At least 4 points are required, but using more well-distributed points is better.
Try to mark points from both the left and right sides of the court when they are
visible. Avoid using only points from one small area, because that can make the
court overlay less stable.

For automatic basketball filming, position the camera so that:

- the left court area is visible
- the right court area is visible
- both baselines/end lines are visible
- the view is as centered and symmetrical as possible
- court lines are not heavily cropped

---

## 3. Run The AI Automatic Filming System

Open the **Controls** page.

Before starting:

1. Confirm the USB camera preview is visible.
2. Confirm the VISCA status is connected or correctly configured.
3. Select the correct calibration file, or enable `No Calibration (test mode)`.
4. Enable or disable `Court Filter`.
5. Enable `Debug Overlay` when testing or debugging.

Start automatic filming:

```text
Click Start AI Tracking
```

The runtime pipeline is:

```text
USB camera frame
-> player detection
-> model pan decision
-> VISCA command
-> PTZ camera movement
-> live display update
```

Stop automatic filming:

```text
Click Stop AI Tracking
```

---

## 4. Record And Review A Session

On the **Controls** page:

1. Click `Start Recording`.
2. Run manual control or AI tracking.
3. Click `Stop Recording` before closing the app.

Each session is saved under:

```text
recordings/session_YYYYMMDD_HHMMSS/
  video.mp4
  command_log.jsonl
  metadata.json
```

Notes:

- Always stop recording before closing the application.
- If the app crashes before recording stops, the MP4 file may not be finalized.
- The JSONL command log can still be used to review model and VISCA behavior.

To check model-to-VISCA consistency, compare:

```text
model_direction = LEFT  -> visca_direction should be LEFT
model_direction = RIGHT -> visca_direction should be RIGHT
```

Useful fields in `command_log.jsonl`:

| Field                      | Meaning                                           |
| -------------------------- | ------------------------------------------------- |
| `recording_t`              | seconds since recording started                   |
| `frame_index`              | recorded video frame number                       |
| `detections`               | number of detected people                         |
| `model_direction`          | model decision: left, right, or hold              |
| `visca_direction`          | VISCA command sent to camera                      |
| `match_status`             | whether model direction and VISCA direction agree |
| `position_angle` / `angle` | decoded PTZ pan angle                             |
| `command_profile`          | VISCA command profile used                        |

---

## Main Pages

| Page          | Purpose                                        |
| ------------- | ---------------------------------------------- |
| Configuration | Connect USB camera and VISCA PTZ camera        |
| Calibration   | Run intrinsic and extrinsic calibration        |
| Controls      | Preview, record, run AI tracking, inspect logs |

---

## Troubleshooting

### VISCA connects but camera does not move

Check:

- IP address and port.
- Command profile.
- Raw VISCA mode.
- Whether the camera expects VISCA-over-IP or raw VISCA (only for IPEVO/Black camera).

### Court filter or overlay does not follow the real court

Check:

- Extrinsic calibration file is correct.
- Camera placement matches the calibration setup.
- VISCA position query returns changing pan values.
- `position` events in `command_log.jsonl` show changing `pan_raw` and `angle`.
- The selected camera supports the same VISCA position query format.
