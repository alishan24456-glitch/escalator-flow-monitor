#!/usr/bin/env python3
"""
Escalator flow monitor -- people-flow direction on an escalator /
moving walkway, with WRONG-WAY and stopped-person flags.

What it does:
    * Person detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at run time),
      every 3rd frame (10 rounds/s on a 30 fps working copy).
    * Centroid tracking inside a configurable escalator zone
      (a polygon in the 1280x720 working frame; the default
      covers the escalator lane in the demo footage).
    * Flow direction -- each track's smoothed velocity is
      projected onto the configured flow axis (default: UP,
      i.e. towards the top of the frame; use --flow down /
      left / right for other camera angles). A track is counted
      WITH FLOW or AGAINST FLOW once its projected speed stays
      beyond +/-12 px/s for 2 s.
    * WRONG-WAY flag -- a track counted AGAINST FLOW raises one
      WRONG-WAY event (latched per track) and a red banner.
    * STOPPED flag -- a track inside the zone whose speed stays
      below 7 px/s for 6 s raises one STOPPED event (possible
      fall / blockage / person in trouble -- a flag for a human
      to check, never a safety certification).
    * Live board (riders in zone, with/against counts, flags)
      plus a timestamped event log and end-of-run summary next
      to the output video.

Honest limits -- read before trusting a flag:
    * Direction is measured IN THE IMAGE. The camera should be
      FIXED and looking along/across the escalator so riders
      actually travel across the frame. If the camera follows a
      rider (as in the demo clip), in-frame speed is near zero
      and direction stays UNDECIDED -- disclosed, not hidden.
    * Counts are track segments, not distinct people: occlusion
      or a missed detection can split one rider into two tracks.
    * A person standing still on a working escalator still moves
      with the steps in a fixed view, so STOPPED means "not
      moving in the image" -- on a real installation that is the
      fall/blockage signature; it can also be a detector artefact.
    * YOLOv8n misses some small, blurred or partly hidden people.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered walkway: riders travel with
                the flow, one travels against it, one stops --
                fed through the SAME tracking/direction logic via
                a colour-blob person source on the rendered
                pixels; it never reads ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python escalator_flow_monitor.py --source pick
    python escalator_flow_monitor.py
    python escalator_flow_monitor.py --source 0
    python escalator_flow_monitor.py --source escalator.mp4 --loop --out demo.mp4
    python escalator_flow_monitor.py --simulate --duration 40 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
# escalator lane in the demo footage (1280x720 working frame)
DEFAULT_ZONE = "180,720;180,300;760,120;1180,120;1180,720"
FLOW_VECTORS = {"up": (0.0, -1.0), "down": (0.0, 1.0),
                "left": (-1.0, 0.0), "right": (1.0, 0.0)}
DIR_SPEED = 12.0      # px/s along flow axis to call a direction
DIR_HOLD = 2.0        # s the speed must hold
STOP_SPEED = 7.0      # px/s below which a rider counts as still
STOP_HOLD = 6.0       # s still before STOPPED flag


def parse_zone(text):
    pts = []
    for part in text.split(";"):
        x, y = part.split(",")
        pts.append((int(x), int(y)))
    return np.array(pts, np.int32)


class YoloPerson:
    """YOLOv8n person detection through OpenCV DNN."""

    def __init__(self, model=MODEL, conf=0.35):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]          # 84 x 8400
        scores = out[4]                      # class 0 = person
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx, cy = out[0, j] / 640 * WORK_W, out[1, j] / 640 * WORK_H
            w, h = out[2, j] / 640 * WORK_W, out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, confs, self.conf, 0.45)
        return [tuple(boxes[k]) for k in np.array(keep).flatten()]


def blob_people(frame):
    """Simulation person source: saturated-blue figures, judged
    from rendered pixels only (same box format as YOLO)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 120, 80), (110, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) > 1500:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((float(x), float(y), float(w), float(h)))
    return boxes


class Track:
    _next = 1

    def __init__(self, box, t):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.direction = None        # WITH / AGAINST once decided
        self.dir_since = None
        self.dir_candidate = None
        self.still_since = None
        self.wrong_way = False
        self.stopped = False

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre, self.last, self.missed = box, c, t, 0

    @property
    def speed(self):
        return math.hypot(*self.vel)


class FlowMonitor:
    def __init__(self, zone, flow):
        self.zone = zone
        self.flow = FLOW_VECTORS[flow]
        self.tracks = []
        self.events = []
        self.detections = 0
        self.rounds = 0
        self.peak_in_zone = 0
        self.with_flow = 0
        self.against_flow = 0
        self.wrong_way_flags = 0
        self.stopped_flags = 0
        self.total_tracks = 0
        self._last_t = None

    def in_zone(self, centre):
        return cv2.pointPolygonTest(
            self.zone, (float(centre[0]), float(centre[1])),
            False) >= 0

    def update(self, boxes, t):
        self.rounds += 1
        self.detections += len(boxes)
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        # greedy nearest-centre matching
        unmatched = list(boxes)
        for tr in self.tracks:
            best, best_d = None, 220.0
            for b in unmatched:
                c = Track._centre(b)
                d = math.hypot(c[0] - tr.centre[0],
                               c[1] - tr.centre[1])
                if d < best_d:
                    best, best_d = b, d
            if best is not None:
                tr.update(best, t, dt)
                unmatched.remove(best)
            else:
                tr.missed += 1
        for b in unmatched:
            tr = Track(b, t)
            self.tracks.append(tr)
            self.total_tracks += 1
            self.events.append((t, f"track {tr.id} entered view"))
        self.tracks = [tr for tr in self.tracks if tr.missed <= 15]
        in_zone = [tr for tr in self.tracks
                   if tr.missed == 0 and self.in_zone(tr.centre)]
        self.peak_in_zone = max(self.peak_in_zone, len(in_zone))
        for tr in in_zone:
            proj = tr.vel[0] * self.flow[0] + tr.vel[1] * self.flow[1]
            cand = None
            if proj > DIR_SPEED:
                cand = "WITH"
            elif proj < -DIR_SPEED:
                cand = "AGAINST"
            if tr.direction is None:
                if cand is None:
                    tr.dir_candidate = tr.dir_since = None
                elif cand != tr.dir_candidate:
                    tr.dir_candidate, tr.dir_since = cand, t
                elif t - tr.dir_since >= DIR_HOLD:
                    tr.direction = cand
                    if cand == "WITH":
                        self.with_flow += 1
                    else:
                        self.against_flow += 1
                    self.events.append(
                        (t, f"track {tr.id} direction {cand} FLOW "
                            f"(projected {proj:.0f} px/s)"))
                    if cand == "AGAINST" and not tr.wrong_way:
                        tr.wrong_way = True
                        self.wrong_way_flags += 1
                        self.events.append(
                            (t, f"WRONG-WAY FLAG track {tr.id}"))
            if tr.speed < STOP_SPEED and t - tr.first > 2.0:
                if tr.still_since is None:
                    tr.still_since = t
                elif (t - tr.still_since >= STOP_HOLD
                        and not tr.stopped):
                    tr.stopped = True
                    self.stopped_flags += 1
                    self.events.append(
                        (t, f"STOPPED FLAG track {tr.id} "
                            f"(still {t - tr.still_since:.0f} s in "
                            f"zone -- possible fall/blockage)"))
            else:
                tr.still_since = None
        return in_zone


def render_sim(t):
    """Rendered walkway; figures travel up (with flow), one down
    (against), one stops. Judged from pixels only."""
    img = np.full((WORK_H, WORK_W, 3), (70, 72, 78), np.uint8)
    # escalator lane
    cv2.fillPoly(img, [parse_zone(DEFAULT_ZONE)], (95, 98, 105))
    for i in range(14):                      # steps
        y = int((i * 60 + t * 55) % 840) - 60
        cv2.line(img, (200, y), (1160, y - 40), (60, 62, 68), 4)
    cv2.polylines(img, [parse_zone(DEFAULT_ZONE)], True,
                  (200, 200, 200), 3)

    def figure(x, y):
        # saturated blue figure (the blob source finds this)
        cv2.circle(img, (int(x), int(y - 70)), 26, (255, 130, 30), -1)
        cv2.rectangle(img, (int(x - 30), int(y - 45)),
                      (int(x + 30), int(y + 75)), (255, 130, 30), -1)

    # two riders with the flow (moving up), staggered loops
    for x, phase in ((420, 0.0), (620, 7.0)):
        y = 760 - ((t + phase) * 55) % 820
        figure(x, y)
    # one rider against the flow from t=6 (moving down)
    if t >= 6:
        figure(880, 60 + (t - 6) * 50)
    # one rider who stops mid-zone from t=10
    y = 760 - min(t, 10) * 40 if t < 18 else 360
    if t >= 2:
        figure(1020, max(y, 360) if t >= 10 else y)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def draw_canvas(frame, mon, in_zone, t, title, flow_name):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    zone_small = (mon.zone * [sx, sy]).astype(np.int32)
    alert = any(tr.wrong_way or tr.stopped for tr in in_zone)
    cv2.polylines(small, [zone_small], True,
                  (40, 40, 230) if alert else (60, 200, 60), 2)
    cv2.putText(small, f"ESCALATOR ZONE - FLOW {flow_name.upper()}",
                (int(zone_small[:, 0].min()) + 8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (40, 40, 230) if alert else (60, 200, 60), 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = (40, 40, 230) if (tr.wrong_way or tr.stopped) else \
            (60, 200, 60) if tr.direction == "WITH" else \
            (0, 180, 255)
        p1 = (int(x * sx), int(y * sy))
        p2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, p1, p2, col, 2)
        label = f"#{tr.id} {tr.direction or 'RIDING'} {tr.speed:.0f}px/s"
        if tr.wrong_way:
            label += " WRONG-WAY"
        if tr.stopped:
            label += " STOPPED"
        cv2.rectangle(small, (p1[0], max(0, p1[1] - 26)),
                      (p1[0] + 300, max(26, p1[1])), (20, 20, 20), -1)
        cv2.putText(small, label, (p1[0] + 6, max(20, p1[1] - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cx, cy = int(tr.centre[0] * sx), int(tr.centre[1] * sy)
        cv2.arrowedLine(small, (cx, cy),
                        (cx + int(tr.vel[0] * sx), cy + int(tr.vel[1] * sy)),
                        col, 2, tipLength=0.35)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "ESCALATOR FLOW", (px, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    rows = [(f"RIDERS IN ZONE  {len(in_zone)}", (255, 255, 255)),
            (f"WITH FLOW       {mon.with_flow}", (60, 200, 60)),
            (f"AGAINST FLOW    {mon.against_flow}", (0, 180, 255)),
            (f"WRONG-WAY FLAGS {mon.wrong_way_flags}", (40, 40, 230)),
            (f"STOPPED FLAGS   {mon.stopped_flags}", (40, 40, 230)),
            (f"TRACKS TOTAL    {mon.total_tracks}", (220, 220, 220)),
            (f"PEAK IN ZONE    {mon.peak_in_zone}", (220, 220, 220))]
    y = 118
    for text, col in rows:
        cv2.putText(canvas, text, (px, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2)
        y += 40
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Direction = in-image velocity along the "
                        "flow axis. Fixed camera required; a "
                        "following camera leaves direction UNDECIDED.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, f"WITH/AGAINST at +/-{DIR_SPEED:.0f} px/s "
                        f"held {DIR_HOLD:.0f} s | STOPPED below "
                        f"{STOP_SPEED:.0f} px/s held {STOP_HOLD:.0f} s",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    flags = [tr for tr in in_zone if tr.wrong_way or tr.stopped]
    if flags:
        cv2.rectangle(canvas, (0, 0), (VIDEO_W, 44), (30, 30, 200), -1)
        msg = "  ".join(
            f"{'WRONG-WAY' if tr.wrong_way else 'STOPPED'} #{tr.id}"
            for tr in flags)
        cv2.putText(canvas, msg[:60], (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--zone", default=DEFAULT_ZONE,
                    help="'x,y;x,y;...' polygon in 1280x720 frame")
    ap.add_argument("--flow", default="up",
                    choices=list(FLOW_VECTORS),
                    help="expected travel direction in the image")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    zone = parse_zone(args.zone)
    mon = FlowMonitor(zone, args.flow)
    cap = None
    detector = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloPerson()
        title = ("Escalator flow monitor - "
                 f"{os.path.basename(str(src))}")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    in_zone = []
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source restarted; "
                            f"tracks reset)"))
                    mon.tracks = []
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            boxes = blob_people(frame) if args.simulate \
                else detector.detect(frame)
            in_zone = mon.update(boxes, t)
        canvas = draw_canvas(frame, mon, in_zone, t, title, args.flow)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Escalator Flow Monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"person detections: {mon.detections}",
             f"video loops: {loops}",
             f"tracks total: {mon.total_tracks}",
             f"peak riders in zone: {mon.peak_in_zone}",
             f"with flow: {mon.with_flow}",
             f"against flow: {mon.against_flow}",
             f"wrong-way flags: {mon.wrong_way_flags}",
             f"stopped flags: {mon.stopped_flags}"]
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
