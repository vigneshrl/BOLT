#!/usr/bin/env python3
"""
READ-ONLY: list every /dev/video* node's driver card name, bus, node type (video / metadata) and pixel formats,
using plain V4L2 ioctls (QUERYCAP, ENUM_FMT). Does not start any stream. No packages needed (python3 stdlib only).

    python3 v4l2_list.py
"""
import fcntl
import glob
import os
import struct

VIDIOC_QUERYCAP = 0x80685600          # _IOR('V', 0, struct v4l2_capability)  (104 bytes)
VIDIOC_ENUM_FMT = 0xC0405602          # _IOWR('V', 2, struct v4l2_fmtdesc)    (64 bytes)
CAP_VIDEO, CAP_META = 0x00000001, 0x00800000
BUF_VIDEO, BUF_META = 1, 13

for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", ""))):
    try:
        fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as e:
        print(f"{dev}: cannot open ({e.strerror})"); continue
    try:
        cap = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
        card = cap[16:48].split(b"\0")[0].decode(errors="replace")
        bus = cap[48:80].split(b"\0")[0].decode(errors="replace")
        dcaps = struct.unpack_from("<I", cap, 88)[0]
        kind, btype = ("video", BUF_VIDEO) if dcaps & CAP_VIDEO else ("metadata", BUF_META) if dcaps & CAP_META else ("other", BUF_VIDEO)
        fmts = []
        for i in range(32):
            d = bytearray(64); struct.pack_into("<II", d, 0, i, btype)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, d)
            except OSError:
                break
            pf = struct.unpack_from("<I", d, 44)[0]
            fmts.append("".join(chr((pf >> (8 * k)) & 0xFF) for k in range(4)).strip() + "(" +
                        d[12:44].split(b"\0")[0].decode(errors="replace") + ")")
        print(f"{dev}: {card!r} bus {bus}  {kind}  formats: {', '.join(fmts) or '-'}")
    finally:
        os.close(fd)
