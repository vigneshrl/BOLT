#!/usr/bin/env python3
"""
Third-person video + the robot's head camera (colour, depth) and BOLT's decision as an inset in a corner. Offline only
(reads files, writes one mp4); talks to nothing.

Inputs
  --phone  the third-person video (any format ffmpeg reads: iPhone HEVC / .mov, Android .mp4, ...; rotation handled)
  --rec    a recording folder of bolt_record.py: logs/rec/<name> (frames/ + index.jsonl)

Sync (the two clocks differ): wave a hand close in front of the robot's head camera while the phone films it.
  --phone-sync S   the time in the PHONE video (seconds, e.g. 12.4 or 0:12.4) where the hand is in front of the camera
  --rec-sync auto  find the wave in the recording automatically (first frames where most of the depth is < 0.5 m),
                   or give seconds from the start of the recording
  Without --phone-sync: the phone video's creation time (metadata) is used, which is only good to ~1 s.
  --shift S        fine-tune afterwards: + S moves the inset later

    .venv_viz/bin/python tools/pov_overlay.py --phone ~/phone/IMG_1234.MOV --rec logs/rec/table_walk1 --phone-sync 0:12.4
    -> logs/rec/table_walk1/overlay.mp4   (--layout rgb | rgbd, --corner tl | tr | bl | br, --scale, --max-height 1080)
    --preview 20     writes one still at phone time 20 s (preview.jpg) instead of the whole video, to check sync / layout
"""
import argparse
import bisect
import datetime as dt
import json
import os
import subprocess
import sys

import cv2
import numpy as np

COLOR = {"WALK": (90, 210, 90), "CROUCH": (0, 200, 255), "HAND": (0, 150, 255), "ELBOW": (40, 80, 255), "SIDESTEP": (255, 190, 0)}
PLANNER_LABEL = {"slow_walk": "WALK", "idle": "STAND", "kneel_two_legs": "KNEEL", "hand_crawl": "HAND CRAWL",
                 "elbow_crawl": "ELBOW CRAWL", "walk": "WALK"}


def secs(s):
    p = [float(x) for x in str(s).split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(p)))


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                       capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    rot = int(v.get("tags", {}).get("rotate", rot))
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (int(x) for x in v.get("avg_frame_rate", "30/1").split("/"))
    fps = num / den if den else 30.0
    dur = float(v.get("duration") or j["format"].get("duration") or 0)
    ct = v.get("tags", {}).get("creation_time") or j["format"].get("tags", {}).get("creation_time")
    has_audio = any(s["codec_type"] == "audio" for s in j["streams"])
    return w, h, fps, dur, ct, has_audio


def load_rec(rec):
    rows = [json.loads(l) for l in open(os.path.join(rec, "index.jsonl"))]
    assert rows, f"{rec}/index.jsonl is empty"
    return rows


def read_rec_frame(rec, row):
    bgr = cv2.imread(os.path.join(rec, row["rgb"]), cv2.IMREAD_COLOR)
    mm = cv2.imread(os.path.join(rec, row["depth"]), cv2.IMREAD_UNCHANGED)
    return bgr, mm


def find_wave(rec, rows, near_mm=500, frac=0.35):
    """first time (s from the recording start) where >= frac of the valid depth is closer than near_mm for 2 frames"""
    t0 = rows[0]["t"]
    hit = 0
    for r in rows:
        mm = cv2.imread(os.path.join(rec, r["depth"]), cv2.IMREAD_UNCHANGED)
        v = mm[::4, ::4]; v = v[v > 0]
        close = v.size > 0 and (v < near_mm).mean() >= frac
        hit = hit + 1 if close else 0
        if hit >= 2:
            return r["t"] - t0 - 0.1
    return None


def label_of(dec):
    """(model line, robot line, colour) from the decision record in force"""
    if not dec or "label" not in dec:
        return ("BOLT: waiting" if dec and "waiting" in dec else "BOLT: no decision"), "", (170, 170, 170)
    col = next((c for k, c in COLOR.items() if dec["label"].startswith(k)), (255, 255, 255))
    model = f"MODEL: {dec['label']}  p {dec['p']:.2f}"
    robot = ""
    ex = dec.get("exec")
    if ex:
        pl = ex.get("planner") or {}
        m = pl.get("mode", "")
        spd = pl.get("lin_vel_x")
        robot = "ROBOT: " + PLANNER_LABEL.get(m, m.upper()) + (f"  {spd:.1f} m/s" if spd else "") + \
                ("" if ex.get("sent") else "  (dry: not sent)")
    return model, robot, col


def text(img, s, org, scale, col, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def inset(bgr, mm, dec, width, layout, stale):
    """-> the inset image (head camera tiles + a label bar), `width` px wide"""
    tiles = [bgr]
    if layout == "rgbd":
        dv = cv2.applyColorMap(np.clip(mm / 4000.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dv[mm == 0] = 0
        tiles.append(dv)
    cam = np.hstack(tiles)
    h = int(round(cam.shape[0] * width / cam.shape[1]))
    cam = cv2.resize(cam, (width, h), interpolation=cv2.INTER_AREA)
    s = width / 900.0
    bar_h = int(round(78 * s)) + 8
    bar = np.full((bar_h, width, 3), 20, np.uint8)
    model, robot, col = label_of(dec)
    if stale:
        col = (150, 150, 150)
    text(bar, model, (int(10 * s), int(34 * s) + 4), 0.95 * s, col, max(1, int(round(2 * s))))
    if robot:
        text(bar, robot, (int(10 * s), int(68 * s) + 4), 0.7 * s, (235, 235, 235), 1)
    text(cam, "head camera", (int(8 * s), int(24 * s)), 0.6 * s, (255, 255, 255), 1)
    if layout == "rgbd":
        text(cam, "depth", (width // 2 + int(8 * s), int(24 * s)), 0.6 * s, (255, 255, 255), 1)
    out = np.vstack([cam, bar])
    return cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(240, 240, 240))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phone", required=True); ap.add_argument("--rec", required=True)
    ap.add_argument("--phone-sync", default=None); ap.add_argument("--rec-sync", default="auto")
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--layout", choices=("rgb", "rgbd"), default="rgbd")
    ap.add_argument("--corner", choices=("tl", "tr", "bl", "br"), default="tl")
    ap.add_argument("--scale", type=float, default=None, help="inset width / video width (default 0.42 landscape, 0.9 portrait)")
    ap.add_argument("--max-height", type=int, default=1080, help="downscale the phone video to this height (0 = keep)")
    ap.add_argument("--out", default=None); ap.add_argument("--preview", type=float, default=None)
    a = ap.parse_args()

    rows = load_rec(a.rec)
    ts = [r["t"] for r in rows]
    W, H, fps, dur, ct, has_audio = probe(a.phone)
    if a.max_height and H > a.max_height:
        W, H = int(round(W * a.max_height / H / 2)) * 2, a.max_height
    # ---- sync: rec wall-clock time of phone time tp = A + tp
    if a.phone_sync is not None:
        rs = find_wave(a.rec, rows) if a.rec_sync == "auto" else secs(a.rec_sync)
        if rs is None:
            sys.exit("no hand wave found in the recording (depth < 0.5 m); give --rec-sync <seconds> by hand")
        A = rows[0]["t"] + rs - secs(a.phone_sync)
        how = f"wave: phone {secs(a.phone_sync):.2f} s = recording {rs:.2f} s"
    else:
        if not ct:
            sys.exit("the phone video has no creation time; give --phone-sync (and wave at the camera next time)")
        A = dt.datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
        how = f"phone metadata creation_time {ct} (approximate, +-1 s)"
    A += a.shift
    rec_dur = ts[-1] - ts[0]
    print(f"[overlay] phone {W}x{H} {fps:.2f} fps {dur:.1f} s | recording {len(rows)} frames {rec_dur:.1f} s | sync {how}"
          f" | recording covers phone {ts[0] - A:.1f} .. {ts[-1] - A:.1f} s", flush=True)
    if ts[-1] - A < 0 or ts[0] - A > dur:
        print("[overlay] WARNING: the recording and the phone video do not overlap with this sync", flush=True)

    iw = int(round(W * (a.scale or (0.9 if H > W else 0.42)))) // 2 * 2
    m = int(round(0.02 * W))
    cache = {}

    def compose(frame, tp):
        tr = A + tp
        i = bisect.bisect_right(ts, tr) - 1
        if i < 0 or tr - ts[i] > 0.5:
            return frame                                    # no head-camera frame at this time
        if i not in cache:
            cache.clear()
            bgr, mm = read_rec_frame(a.rec, rows[i])
            dec = rows[i].get("decision")
            stale = bool(dec and "t" in dec and ts[i] - dec["t"] > 1.0)
            cache[i] = inset(bgr, mm, dec, iw, a.layout, stale)
        ins = cache[i]
        y = m if a.corner in ("tl", "tr") else H - m - ins.shape[0]
        x = m if a.corner in ("tl", "bl") else W - m - ins.shape[1]
        if y >= 0 and y + ins.shape[0] <= H:
            frame[y:y + ins.shape[0], x:x + ins.shape[1]] = ins
        return frame

    dec_cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(a.preview)] if a.preview is not None else []) + \
              ["-i", a.phone, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24"] + \
              (["-frames:v", "1"] if a.preview is not None else []) + ["pipe:1"]
    rd = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    nbytes = W * H * 3
    if a.preview is not None:
        raw = rd.stdout.read(nbytes); rd.wait()
        assert len(raw) == nbytes, "could not read that time from the phone video"
        f = compose(np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy(), a.preview)
        out = a.out or os.path.join(a.rec, "preview.jpg")
        cv2.imwrite(out, f); print(f"[overlay] preview -> {out}"); return

    out = a.out or os.path.join(a.rec, "overlay.mp4")
    enc_cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}",
               "-i", "pipe:0"] + (["-i", a.phone, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k"] if has_audio else []) + \
              ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-shortest", out]
    wr = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    k = 0
    try:
        while True:
            raw = rd.stdout.read(nbytes)
            if len(raw) < nbytes:
                break
            f = compose(np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy(), k / fps)
            wr.stdin.write(f.tobytes())
            k += 1
            if k % int(10 * fps) == 0:
                print(f"[overlay] {k / fps:6.1f} / {dur:.1f} s", flush=True)
    finally:
        wr.stdin.close(); wr.wait(); rd.wait()
    print(f"[overlay] {k} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()
