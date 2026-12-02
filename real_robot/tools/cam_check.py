#!/usr/bin/env python3
"""
READ-ONLY D435i check (run on the robot's Jetson, where the camera's USB is plugged in). Commands nothing on the robot.

Opens colour + depth at 640x480 @ 30 fps for SECONDS, then prints: device name / serial / firmware / USB type,
measured frame rate of both streams, dropped frames, depth fill (fraction of valid pixels) and the median depth
in the image centre, and saves one RGB + one depth preview PNG so you can look at what the camera sees.

    python3 cam_check.py [SECONDS=5]
"""
import sys
import time

import numpy as np
import pyrealsense2 as rs

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0

ctx = rs.context()
devs = list(ctx.query_devices())
if not devs:
    print("[cam] NO RealSense device found (USB cable? another process holding it? `lsusb | grep 8086`)")
    sys.exit(1)
for d in devs:
    g = lambda k: d.get_info(k) if d.supports(k) else "?"
    print(f"[cam] {g(rs.camera_info.name)}  serial {g(rs.camera_info.serial_number)}  "
          f"fw {g(rs.camera_info.firmware_version)}  USB {g(rs.camera_info.usb_type_descriptor)}")

pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
prof = pipe.start(cfg)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
for _ in range(15):                       # let auto-exposure settle
    pipe.wait_for_frames()

n, last_c, last_d, drops_c, drops_d = 0, None, None, 0, 0
fill, centre = [], []
t0 = time.time()
while time.time() - t0 < secs:
    fs = align.process(pipe.wait_for_frames(2000))
    c, dp = fs.get_color_frame(), fs.get_depth_frame()
    if not c or not dp:
        continue
    cn, dn = c.get_frame_number(), dp.get_frame_number()
    if last_c is not None:
        drops_c += max(0, cn - last_c - 1); drops_d += max(0, dn - last_d - 1)
    last_c, last_d = cn, dn
    z = np.asanyarray(dp.get_data()).astype(np.float32) * scale
    fill.append(float((z > 0).mean()))
    cz = z[200:280, 280:360]; cz = cz[cz > 0]
    centre.append(float(np.median(cz)) if cz.size else float("nan"))
    rgb = np.asanyarray(c.get_data()).copy(); depth = z
    n += 1
dt = time.time() - t0
pipe.stop()

print(f"[cam] {n} aligned frame pairs in {dt:.1f} s = {n / dt:.1f} fps   dropped colour {drops_c}  depth {drops_d}")
print(f"[cam] depth fill {np.mean(fill) * 100:.0f}% valid pixels   centre median {np.nanmedian(centre):.2f} m   "
      f"rgb mean {rgb.mean():.0f}/255")
try:
    import cv2
    cv2.imwrite("cam_check_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite("cam_check_depth.png", cv2.applyColorMap(
        np.clip(depth / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET))
    print("[cam] saved cam_check_rgb.png, cam_check_depth.png (depth colour scale 0-4 m)")
except ImportError:
    np.savez_compressed("cam_check.npz", rgb=rgb, depth=depth)
    print("[cam] (no cv2) saved cam_check.npz with rgb + depth")
ok = n / dt > 25 and np.mean(fill) > 0.5
print("[cam] RESULT:", "OK" if ok else "CHECK (low fps or sparse depth: see numbers above)")
