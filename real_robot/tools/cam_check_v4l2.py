#!/usr/bin/env python3
"""
READ-ONLY D435i health check WITHOUT librealsense (plain V4L2 through OpenCV + numpy). Commands nothing on the robot.

For every /dev/video* node: open it, report the stream format, read frames for SECONDS, report frame size and the
measured frame rate. Metadata nodes simply fail to open (expected). For the depth node (Z16 = 16-bit millimetres) it
also reports depth fill and the centre distance; for colour / IR nodes it reports the mean brightness. One preview PNG
per working node is written to the current folder.

    python3 cam_check_v4l2.py [SECONDS=3]
"""
import glob
import sys
import time

import cv2
import numpy as np

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", ""))):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[{dev}] cannot open (metadata node or busy)")
        continue
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)          # keep raw data (needed for 16-bit depth)
    fcc = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, frame, t0 = 0, None, time.time()
    while time.time() - t0 < secs:
        ok, f = cap.read()
        if ok and f is not None:
            n += 1; frame = f
    dt = time.time() - t0
    cap.release()
    if frame is None:
        print(f"[{dev}] opened ({fcc} {w}x{h}) but NO frames in {dt:.1f} s")
        continue
    raw = np.ascontiguousarray(frame).reshape(-1)
    info = f"[{dev}] {fcc!r} {w}x{h}  {n} frames in {dt:.1f} s = {n / dt:.1f} fps  buffer {raw.nbytes} B"
    name = dev.replace("/dev/", "")
    if fcc.startswith("Z16") and raw.nbytes >= w * h * 2:
        z = raw.view(np.uint16)[: w * h].reshape(h, w).astype(np.float32) / 1000.0      # mm -> m
        c = z[h // 2 - 40:h // 2 + 40, w // 2 - 40:w // 2 + 40]; c = c[c > 0]
        info += f"  DEPTH: fill {(z > 0).mean() * 100:.0f}%  centre {np.median(c) if c.size else float('nan'):.2f} m"
        cv2.imwrite(f"cam_{name}_depth.png",
                    cv2.applyColorMap(np.clip(z / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET))
    elif raw.nbytes == w * h * 2:                  # YUYV colour
        img = cv2.cvtColor(raw[: w * h * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
        info += f"  COLOUR: mean brightness {img.mean():.0f}/255"
        cv2.imwrite(f"cam_{name}_colour.png", img)
    elif raw.nbytes == w * h:                      # Y8 infrared
        img = raw[: w * h].reshape(h, w)
        info += f"  IR/GREY: mean {img.mean():.0f}/255"
        cv2.imwrite(f"cam_{name}_ir.png", img)
    else:
        info += "  (unrecognised layout; frames arrive, not decoded)"
    print(info)
print("done. previews: cam_video*_*.png")
