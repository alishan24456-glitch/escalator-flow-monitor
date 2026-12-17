# Escalator Flow Monitor

People-flow direction on an escalator / moving walkway — who is
travelling with the flow, who against it, and who has stopped —
from one camera. YOLOv8n person detection (OpenCV DNN) plus
centroid tracking; no torch/ultralytics at run time.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-ONNX-orange)

## What it does

- **Person detection** — YOLOv8n via OpenCV DNN (`yolov8n.onnx`
  shipped in this package), every 3rd frame (10 rounds/s).
- **Escalator zone** — a configurable polygon
  (`--zone "x,y;x,y;..."` in the 1280×720 working frame; the
  default covers the escalator lane in the demo footage).
  Riders are centroid-tracked inside it.
- **Flow direction** — each track's smoothed velocity is
  projected onto the configured flow axis (`--flow up|down|
  left|right`, default `up`). A track is counted **WITH FLOW**
  or **AGAINST FLOW** once its projected speed stays beyond
  ±12 px/s for 2 s.
- **WRONG-WAY flag** — a track counted AGAINST FLOW raises one
  latched WRONG-WAY event and a red banner.
- **STOPPED flag** — a track inside the zone whose speed stays
  below 7 px/s for 6 s raises one STOPPED event: a possible
  fall, blockage or person in trouble — a flag for a human to
  check, never a safety certification.
- Live board (riders in zone, with/against counts, flags) plus
  a timestamped event log and end-of-run summary written next
  to the output video.

Typical use: a fixed camera on a station/mall escalator that
counts flow per direction and flags wrong-way or stopped riders
for staff, without turnstiles or gate counters.

## Demo (honest note)

The demo video is this code running in **real mode** on fresh
free-licence stock footage (Mixkit 27463, "Boy heading up an
escalator" — the camera follows one boy riding up, first 30 s,
downloaded for this build and never used by any earlier
project). Result: 900 frames, 300 detection rounds, 308 person
detections, 4 track segments, peak 2 riders in zone, **1 WITH
FLOW** (track 1, decided at 25.5 s), 0 against, **0 WRONG-WAY
and 0 STOPPED flags** — correctly quiet. Frames were inspected
at 6 s and 20 s.

Two honest caveats about this clip: the camera **follows** the
rider, so his in-image speed is small and direction stays
UNDECIDED for most of the ride (a fixed camera is what this
monitor is designed for); and the 4 track segments / peak of 2
are one real rider plus brief fragment/false tracks — counts
are track segments, not distinct people.

WRONG-WAY and STOPPED were verified in **simulation mode
only** (rendered walkway, same tracking/direction logic judged
from pixels): 40 s, 9 tracks, 7 WITH FLOW, 1 AGAINST FLOW →
WRONG-WAY flag at 9.4 s, and the rider who stops mid-zone →
STOPPED flag at 16.5 s. The simulation is an internal logic
check, never presented as the demo. Two other escalator clips
were downloaded and rejected first: Mixkit 30986 (Stockholm
station timelapse, people tiny and blurred) and Mixkit 4154
(subway-entrance timelapse, escalators only in the frame
corners).

## Honest limits

- Direction is measured **in the image**. The camera should be
  fixed and looking along/across the escalator so riders
  travel across the frame; a following camera leaves direction
  undecided, as the demo shows.
- Counts are track segments: occlusion or a missed detection
  can split one rider into two tracks.
- A person standing still on a working escalator still moves
  with the steps in a fixed view, so STOPPED means "not moving
  in the image" — the fall/blockage signature on a real
  installation, but it can also be a detector artefact.
- YOLOv8n misses some small, blurred or partly hidden people.
  This is a people-flow flag for staff, not a safety system.

## Run it

```bat
pip install -r requirements.txt
python escalator_flow_monitor.py --source pick
python escalator_flow_monitor.py
python escalator_flow_monitor.py --source 0
python escalator_flow_monitor.py --source escalator.mp4 --loop --out demo.mp4
python escalator_flow_monitor.py --simulate --duration 40 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are written
next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
