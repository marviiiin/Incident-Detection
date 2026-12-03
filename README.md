# Incident Detection · Live time-space trajectories from thermal drone video

Upload or stream a thermal drone video of a freeway. The page detects every vehicle, tracks it,
removes the drone’s own motion, and draws each vehicle’s **time-space trajectory live** while the
video plays. Everything runs in the browser; the video never leaves your computer.

**Live page:** https://marviiiin.github.io/Incident-Detection/

## Pipeline

| Step | What runs |
|---|---|
| Detect | YOLOv9t fine-tuned on thermal drone frames (mAP@50 0.970, 2 M parameters), ONNX Runtime Web (WebGPU, else WebAssembly). Grey + CLAHE (clip 3.0, 8×8) as in training. |
| Track | BoT-SORT with the project’s thermal settings (high 0.1 / low 0.05 / new 0.1, 2 s memory, no ReID), plus a road-aligned centre-distance rescue for low processing rates. |
| Drone motion | Background patches (away from vehicle boxes) block-matched between frames; the median shift is the camera motion. It is removed from positions and used to predict tracks (BoT-SORT GMC). |
| Road coordinates | Road axis = principal direction of vehicle movement; scale = 4.5 m median car length (or set by hand). Boxes cut by the frame edge are not used for positions. |
| Time-space diagram | One line per vehicle, coloured by speed (red slow, blue fast); white = the stretch of road the camera saw at that time. A flat red line that traffic passes is a stopped vehicle, flagged as a possible incident. |

Sources: video file (upload or drag and drop), a video or HLS (`.m3u8`) URL that allows CORS, a camera or
capture card, or a shared screen/window showing a live feed. `?src=<url>` opens a video directly.
Trajectories can be downloaded as CSV (`id, direction, t, x along road, y across road, speed`).

Detector sizes: Accurate 640×512 (same boxes as the PyTorch model at 640), Balanced 480×384 (94 % of those
boxes; default), Fast 320×256 (92 %). Live mode processes the newest frame whenever the last one is done;
“Every frame” mode steps through an uploaded file at 25 frames per second of video for the most accurate tracks.

Part of TITAN, CGN 6933 AI for Mobility, University of South Florida.
