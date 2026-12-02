#!/usr/bin/env python3
"""
READ-ONLY: try the D435i colour node in a few standard YUYV modes (OpenCV V4L2) and report which ones deliver frames.
Saves one preview PNG for the first working mode. Commands nothing on the robot.

    python3 cam_color_try.py [/dev/video5]
"""
import sys
import time

import cv2
import numpy as np

dev = sys.argv[1] if len(sys.argv) > 1 else "/dev/video5"
MODES = [(640, 480, 30), (640, 480, 15), (1280, 720, 15), (424, 240, 30)]
saved = False
for w, h, fps in MODES:
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[{dev}] cannot open"); break
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h); cap.set(cv2.CAP_PROP_FPS, fps)
    gw, gh, gf = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    n, img, t0 = 0, None, time.time()
    while time.time() - t0 < 3.0:
        ok, f = cap.read()
        if ok and f is not None:
            n += 1; img = f
    dt = time.time() - t0
    cap.release()
    print(f"[{dev}] asked {w}x{h}@{fps}  got {gw}x{gh}@{gf:.0f}  ->  {n} frames in {dt:.1f} s ({n / dt:.1f} fps)"
          + (f"  mean brightness {img.mean():.0f}/255" if img is not None else "  NO FRAMES"))
    if img is not None and not saved:
        cv2.imwrite("cam_color.png", img); saved = True
print("saved cam_color.png" if saved else "no colour frames in any mode")
