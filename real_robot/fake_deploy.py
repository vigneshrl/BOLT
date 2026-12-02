#!/usr/bin/env python3
"""
Stand-in for gear_sonic_deploy (zmq_manager in / zmq out) to test sonic_cmd.py, state_sub.py and mode_check.py on any machine
(laptop, Jetson) BEFORE the robot: subscribes to the "command" / "planner" topics on --cmd-port, decodes and prints them, and
publishes a synthetic "g1_debug" msgpack state at 50 Hz on --state-port (upright, still; tilts 70 deg while a crawl mode is on).

    terminal 1: python3 fake_deploy.py
    terminal 2: python3 sonic_cmd.py --demo --host localhost ... (sonic_cmd binds; fake_deploy connects - same as the deploy)
"""
import argparse
import json
import math
import struct
import time

import msgpack
import zmq

HEADER_SIZE = 1280
CRAWL = {8, 14}


def unpack(raw):
    for topic in (b"command", b"planner"):
        if raw.startswith(topic):
            body = raw[len(topic):]
            hdr = json.loads(body[:HEADER_SIZE].rstrip(b"\x00").decode()); data = body[HEADER_SIZE:]
            out, off = {}, 0
            for f in hdr["fields"]:
                n = int(math.prod(f["shape"])); fmt = {"u8": "B", "i32": "i", "f32": "f"}[f["dtype"]]
                vals = struct.unpack("<" + fmt * n, data[off:off + struct.calcsize(fmt) * n]); off += struct.calcsize(fmt) * n
                out[f["name"]] = vals[0] if n == 1 else list(vals)
            return topic.decode(), out
    return None, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd-host", default="localhost"); ap.add_argument("--cmd-port", type=int, default=5556)
    ap.add_argument("--state-port", type=int, default=5557); ap.add_argument("--seconds", type=float, default=1e9)
    a = ap.parse_args()
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB); sub.connect(f"tcp://{a.cmd_host}:{a.cmd_port}")
    sub.setsockopt(zmq.SUBSCRIBE, b"command"); sub.setsockopt(zmq.SUBSCRIBE, b"planner")
    pub = ctx.socket(zmq.PUB); pub.bind(f"tcp://*:{a.state_port}")
    mode, idx, last, t_end = 0, 0, None, time.time() + a.seconds
    print(f"[fake_deploy] listening tcp://{a.cmd_host}:{a.cmd_port}, publishing g1_debug on :{a.state_port}")
    while time.time() < t_end:
        while True:
            try:
                raw = sub.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            topic, m = unpack(raw)
            if topic == "planner":
                mode = m["mode"]
            if (topic, json.dumps(m)) != last:
                print(f"[fake_deploy] {topic}: {m}"); last = (topic, json.dumps(m))
        tilt = math.radians(70.0) if mode in CRAWL else 0.0
        quat = [math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]
        st = {"control_loop_type": "fake", "index": idx, "ros_timestamp": 0.0, "base_quat": quat, "base_ang_vel": [0.0, 0.0, 0.0],
              "body_torso_quat": quat, "body_q": [0.0] * 29, "body_dq": [0.0] * 29}
        pub.send(b"g1_debug" + msgpack.packb(st)); idx += 1
        time.sleep(0.02)
