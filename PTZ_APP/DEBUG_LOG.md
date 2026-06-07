# PTZ Debug Log Guide

Each recording session is saved under:

```text
recordings/session_YYYYMMDD_HHMMSS/
  video.mp4
  command_log.jsonl
  metadata.json
```

`video.mp4` includes a burned-in debug overlay:

```text
t=0003.421s  frame=000104
MODEL wants=LEFT speed=... det=...
VISCA did=LEFT speed=... hex=...
STATUS MATCH: model LEFT = VISCA LEFT
POS angle=... raw=...
```

Use `t` or `frame` to find the matching rows in `command_log.jsonl`. The log contains `source:"frame"` rows with the same `recording_t` and `frame_index`, plus model, VISCA, and camera-position events.

To check model-to-command consistency:

```text
MODEL wants LEFT  should lead to VISCA did LEFT
MODEL wants RIGHT should lead to VISCA did RIGHT
MODEL wants HOLD  should lead to STOP or no new pan command
```

If model speed and VISCA direction agree, but the camera moves the wrong way, investigate VISCA direction/camera mounting. If the video shows the person drifting one way while the model repeatedly commands the opposite direction, the model policy likely needs improvement.

Important fields:

```text
recording_t   Seconds from recording start. Matches video overlay t.
frame_index   Recorded frame number. Matches video overlay frame.
model_direction  Plain-language model decision: left, right, or hold.
visca_direction  Plain-language VISCA command: left, right, or stop.
match_status     Whether model_direction and visca_direction agree.
speed            Smoothed pan command sent toward VISCA logic.
action           Raw model output before smoothing.
detections       Number of detected people in the heatmap.
angle            Decoded PTZ pan angle from camera position replies.
```

For quick review, start with the `source:"frame"` rows. They summarize the latest model decision, latest VISCA action, match status, detections, and camera angle for each recorded video frame.
