#!/usr/bin/env python3
"""
Demo video of a LIVE BOLT run: the third-person video, synchronised with the robot's head camera (RGB + depth) and the
model's real-time decision. Offline only (reads logs, writes one mp4).

    .venv_viz/bin/python tools/pov_demo.py --phone third_povs/night_lighting.mp4 --run logs/live/table_l1_7 \
        --rec logs/rec/table_walk1 --offset 29.8 --title "BOLT live: hand crawl under a desk (lights off)"

  --offset S     run time = phone time + S (seconds since the runner started)
  --head rec     head camera from the recorder (bolt_record.py, 10 fps; needs --rec)
  --head run     head camera from the runner's own frames (logs/<mode>/<run>/frames, ~1 fps)
  --preview T    one still at phone time T instead of the video
Layout 1920x1080: third-person view | head camera RGB / depth; bottom: the model's decision, its top options, and a
timeline of its decisions with the moments it switched the robot's mode.
"""
import argparse
import bisect
import glob
import json
import os
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG = (16, 17, 21)
PANEL = (28, 30, 36)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F = {k: ImageFont.truetype(FONTB if b else FONT, s) for k, (s, b) in dict(
    title=(26, True), h=(19, True), huge=(64, True), mid=(30, True), big2=(46, True), mid2=(24, True), title2=(36, True), txt=(22, False), small=(17, False), tiny=(14, False)).items()}
LAB_COL = {"WALK": (90, 200, 110), "HAND": (255, 150, 40), "ELBOW": (255, 80, 60), "CROUCH": (80, 200, 255),
           "SIDESTEP": (120, 170, 255)}
XF_COL = (255, 215, 0)


def lab_col(label):
    return next((c for k, c in LAB_COL.items() if label.startswith(k)), (200, 200, 200))


def load_run(run):
    L = [json.loads(l) for l in open(os.path.join(run, "decisions.jsonl"))]
    t0 = L[0]["t"]
    dec = [r for r in L if "pick" in r]
    for d in dec:
        d["tr"] = d["t"] - t0
    xf = []
    for r in L:
        m = re.match(r"\[exec\] SWITCH (\S+) -> (\S+) \((model.*?)\)", r.get("event", ""))
        if m:
            to = next((d["label"] for d in dec if d["pick"] == m.group(2)), m.group(2))
            xf.append((r["t"] - t0, f"BOLT switches the robot to {to}"))
    return t0, dec, xf


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def cover(img, w, h):
    """scale to fill w x h completely, centre-crop the overflow"""
    s = max(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (int(np.ceil(img.shape[1] * s)), int(np.ceil(img.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y, x = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
    return im[y:y + h, x:x + w]


def tag(d, xy, s, f=F["small"], fill=(255, 255, 255), bg=(0, 0, 0, 170)):
    b = d.textbbox(xy, s, font=f)
    d.rectangle((b[0] - 6, b[1] - 4, b[2] + 6, b[3] + 4), fill=bg)
    d.text(xy, s, font=f, fill=fill)


def depth_vis(mm):
    dv = cv2.applyColorMap(np.clip(mm / 4000.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dv[mm == 0] = 0
    return dv[..., ::-1]


class Head:
    """head-camera frames by run time: the recorder (10 fps) or the runner's own frames (~1 fps)"""

    def __init__(self, src, t0, rec=None, run=None):
        self.cache = {}
        if src == "rec":
            self.rows = [json.loads(l) for l in open(os.path.join(rec, "index.jsonl"))]
            self.ts = [r["t"] - t0 for r in self.rows]
            self.load = lambda r: (cv2.imread(os.path.join(rec, r["rgb"]))[..., ::-1],
                                   cv2.imread(os.path.join(rec, r["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32))
            self.max_age = 0.6
        else:
            D = {r["k"]: r["t"] for r in map(json.loads, open(os.path.join(run, "decisions.jsonl"))) if "pick" in r}
            fs = sorted(glob.glob(os.path.join(run, "frames", "dec_*.npz")))
            self.rows = [f for f in fs if int(os.path.basename(f)[4:9]) in D]
            self.ts = [D[int(os.path.basename(f)[4:9])] - t0 for f in self.rows]

            def load(f):
                z = np.load(f)
                return z["real_rgb"], np.nan_to_num(z["real_depth"].astype(np.float32)) * 1000.0
            self.load = load
            self.max_age = 1.5

    def at(self, tr):
        i = bisect.bisect_right(self.ts, tr) - 1
        if i < 0 or tr - self.ts[i] > self.max_age:
            return None
        if i not in self.cache:
            rgb, mm = self.load(self.rows[i])
            self.cache = {i: (rgb, depth_vis(mm), float(rgb.mean()))}
        return self.cache[i]


class Demo:
    def __init__(self, a):
        self.a = a
        self.t0, self.dec, self.xf = load_run(a.run)
        self.head = Head(a.head, self.t0, a.rec, a.run)
        self.tl0, self.tl1 = a.offset, a.offset + a.dur
        self.base = self._base()

    # layout: title band + phone video (1280x720) on the left, right column = three equal tiles (head camera RGB, depth,
    # BOLT decision), a thin decision timeline across the bottom
    TY = 1008                                                    # timeline bar top
    VY = 150                                                     # phone video top

    def X(self, t):
        return 8 + (W - 16) * (t - self.tl0) / max(self.tl1 - self.tl0, 1e-6)

    def _base(self):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        self.tiles = [(1284, 4 + k * 332, W - 4, 4 + k * 332 + 324) for k in range(3)]
        for t in self.tiles:
            d.rectangle(t, fill=PANEL)
        y0, y1 = self.TY, self.TY + 26
        d.rectangle((8, y0, W - 8, y1), fill=PANEL)
        for a_, b_ in zip(self.dec, self.dec[1:] + [None]):
            ta, tb = a_["tr"], (b_["tr"] if b_ else a_["tr"] + 0.25)
            ta, tb = max(ta, self.tl0), min(tb, self.tl1)
            if tb > ta:
                d.rectangle((self.X(ta), y0 + 4, self.X(tb) + 1, y1 - 4), fill=lab_col(a_["label"]))
        for t, _ in self.xf:
            if self.tl0 <= t <= self.tl1:
                x = self.X(t); d.polygon([(x - 9, y0 - 13), (x + 9, y0 - 13), (x, y0)], fill=XF_COL)
        lx = 12
        for k, c in (("walk", LAB_COL["WALK"]), ("hand crawl", LAB_COL["HAND"]), ("sidestep", LAB_COL["SIDESTEP"]),
                     ("crouch", LAB_COL["CROUCH"])):
            d.rectangle((lx, 1046, lx + 14, 1060), fill=c); d.text((lx + 20, 1044), k, font=F["tiny"], fill=(190, 190, 200)); lx += 130
        d.polygon([(lx, 1046), (lx + 14, 1046), (lx + 7, 1060)], fill=XF_COL)
        d.text((lx + 20, 1044), "BOLT switches the robot's mode", font=F["tiny"], fill=(190, 190, 200))
        d.text((W - 300, 1044), "timeline: BOLT's decision over the video", font=F["tiny"], fill=(150, 155, 170))
        return np.asarray(img).copy()

    def frame(self, phone_rgb, tp):
        tr = tp + self.a.offset
        img = self.base.copy()
        img[0:1000, 0:1280] = cover(phone_rgb, 1280, 1000)          # the whole left column
        hd = self.head.at(tr)
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1), (cx0, cy0, cx1, cy1) = self.tiles
        if hd:
            img[ay0:ay1, ax0:ax1] = fit(hd[0], ax1 - ax0, ay1 - ay0)
            img[by0:by1, bx0:bx1] = fit(hd[1], bx1 - bx0, by1 - by0)
        pil = Image.fromarray(img); d = ImageDraw.Draw(pil, "RGBA")
        if self.a.title:
            tag(d, (20, 18), self.a.title, F["title"])
        tag(d, (20, 960), "real time, 1x", F["small"])
        if hd is None:
            d.text((ax0 + 170, ay0 + 150), "no head-camera frame", font=F["txt"], fill=(200, 80, 80))
        else:
            tag(d, (ax0 + 12, ay0 + 10), "HEAD CAMERA  RGB", F["small"]); tag(d, (bx0 + 12, by0 + 10), "DEPTH  (0-4 m)", F["small"])
            if hd[2] < 30:
                tag(d, (ax0 + 12, ay1 - 30), "colour very dark here; depth unaffected", F["tiny"], (255, 220, 120))
        # decision tile
        d.text((cx0 + 16, cy0 + 10), "BOLT DECISION", font=F["small"], fill=(170, 175, 190))
        i = bisect.bisect_right([x["tr"] for x in self.dec], tr) - 1
        if i >= 0:
            dd = self.dec[i]
            d.text((cx0 + 16, cy0 + 32), dd["label"], font=F["big2"], fill=lab_col(dd["label"]))
            d.text((cx0 + 16, cy0 + 86), f"P(success) {dd['p']:.2f}", font=F["mid2"], fill=(230, 230, 235))
            d.text((cx0 + 16, cy0 + 122), "predicted success of each way to pass", font=F["tiny"], fill=(150, 155, 170))
            y = cy0 + 146
            for r in sorted(dd["table"], key=lambda r: -r["p"])[:5]:
                d.text((cx0 + 16, y), r["label"][:18], font=F["small"], fill=(210, 210, 220))
                d.rectangle((cx0 + 206, y + 3, cx0 + 206 + 360, y + 19), fill=(50, 52, 60))
                d.rectangle((cx0 + 206, y + 3, cx0 + 206 + int(360 * r["p"]), y + 19), fill=lab_col(r["label"]))
                d.text((cx0 + 576, y + 1), f"{r['p']:.2f}", font=F["tiny"], fill=(230, 230, 235))
                y += 34
        lx = max([x for x in self.xf if x[0] <= tr], default=None)
        if lx and tr - lx[0] < 2.5:
            tag(d, (20, 910), lx[1], F["mid"], XF_COL)
        x = self.X(tr); d.rectangle((x - 1, self.TY - 6, x + 1, self.TY + 32), fill=(255, 255, 255))
        return np.asarray(pil)


def probe(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                                  capture_output=True, text=True, check=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    rot = int(v.get("tags", {}).get("rotate", 0))
    for sd in v.get("side_data_list", []) or []:
        rot = int(float(sd.get("rotation", rot)))
    if abs(rot) % 180 == 90:
        w, h = h, w
    n, dn = (int(x) for x in v["avg_frame_rate"].split("/"))
    return w, h, n / dn, float(j["format"]["duration"]), any(s["codec_type"] == "audio" for s in j["streams"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phone", required=True); ap.add_argument("--run", required=True); ap.add_argument("--rec", default=None)
    ap.add_argument("--head", choices=("rec", "run"), default="rec")
    ap.add_argument("--offset", type=float, required=True); ap.add_argument("--title", default="")
    ap.add_argument("--out", default=None); ap.add_argument("--preview", type=float, default=None)
    ap.add_argument("--start", type=float, default=0.0, help="trim: start the output at this phone time (s)")
    a = ap.parse_args()
    assert a.head == "run" or a.rec, "--head rec needs --rec"
    w, h, fps, dur, has_audio = probe(a.phone)
    a.dur = dur - a.start
    a.offset += a.start                                  # from here on, t = 0 is the trimmed start
    demo = Demo(a)
    rd = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(a.start + (a.preview or 0.0))] +
                          ["-i", a.phone, "-f", "rawvideo", "-pix_fmt", "rgb24"] + (["-frames:v", "1"] if a.preview is not None else []) +
                          ["pipe:1"], stdout=subprocess.PIPE)
    nb = w * h * 3
    if a.preview is not None:
        raw = rd.stdout.read(nb); rd.wait()
        out = a.out or os.path.join(os.path.dirname(a.phone), "preview.jpg")
        cv2.imwrite(out, demo.frame(np.frombuffer(raw, np.uint8).reshape(h, w, 3), a.preview)[..., ::-1])
        print(f"[demo] preview -> {out}"); return
    out = a.out or os.path.splitext(a.phone)[0] + "_xfeas.mp4"
    wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}",
                           "-i", "pipe:0"] + (["-ss", str(a.start), "-i", a.phone, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k"] if has_audio else []) +
                          ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           "-shortest", out], stdin=subprocess.PIPE)
    k = 0
    try:
        while True:
            raw = rd.stdout.read(nb)
            if len(raw) < nb:
                break
            wr.stdin.write(demo.frame(np.frombuffer(raw, np.uint8).reshape(h, w, 3), k / fps).tobytes())
            k += 1
    finally:
        wr.stdin.close(); wr.wait(); rd.wait()
    print(f"[demo] {k} frames -> {out}")


if __name__ == "__main__":
    main()
