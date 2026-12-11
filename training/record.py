#!/usr/bin/env python3
"""
record.py -- record raw vibration from T114_vibe_recorder into a CSV
that step4_build.py can read directly.

  python record.py --port COM5 --label healthy --machine bomba1 --rpm 1480 --seconds 60

writes  data/healthy/bomba1_rpm1480_20261211-153000.csv   (columns x,y,z in g)

If samples are lost (USB hiccup or sensor FIFO overflow) the recording is
split into separate files (_part2, _part3 ...) so no window ever crosses a gap.
Segments shorter than one AI window (1024 samples) are discarded.

Tips: record several minutes per state, at every speed the machine uses,
and on every machine/node (sensor mounting changes the signal).
Labels: healthy, imbalance, misalignment, looseness, bearing_fault (or your own).
"""
import argparse
import datetime as dt
import os
import sys
import time

import numpy as np

LSB_PER_G = 256000.0
FS = 1000
MIN_SEG = 1024


def open_port(port):
    import serial   # pyserial
    s = serial.Serial(port, 921600, timeout=1)
    time.sleep(0.3)
    s.reset_input_buffer()
    return s


def record(ser, seconds, verbose=True):
    """Returns a list of segments, each an (N,3) int array of raw counts."""
    ser.write(b"STOP\n"); time.sleep(0.2); ser.reset_input_buffer()
    ser.write(b"START\n")
    segments, cur = [], []
    target = int(seconds * FS)
    got, since_block, last_total, last_ovr = 0, 0, 0, 0
    started = False
    t0 = time.time()
    try:
        while got < target:
            raw = ser.readline()
            if not raw:
                if time.time() - t0 > 5 and not started:
                    sys.exit("no answer from the board: right port? recorder sketch flashed?")
                continue
            ln = raw.decode(errors="replace").strip()
            if not ln:
                continue
            if ln.startswith("#"):
                if ln.startswith("#ERR"):
                    sys.exit(f"board error: {ln}")
                if ln.startswith("#STARTED"):
                    started = True
                elif ln.startswith("#B,") and started:
                    _, total, ovr = ln.split(",")
                    total, ovr = int(total), int(ovr)
                    lost_usb = (total - last_total) != since_block
                    lost_fifo = ovr != last_ovr
                    if lost_usb or lost_fifo:
                        why = "USB" if lost_usb else "sensor FIFO overflow"
                        print(f"\n  ! samples lost ({why}) -> starting a new segment")
                        # the current segment's last block is unreliable: drop it
                        keep = len(cur) - since_block
                        if keep >= MIN_SEG:
                            segments.append(np.array(cur[:keep]))
                        cur = []
                    last_total, last_ovr, since_block = total, ovr, 0
                    if verbose:
                        blk = np.array(cur[-FS:], dtype=float) / LSB_PER_G if cur else np.zeros((1, 3))
                        rms = blk.std(axis=0) * 1000
                        print(f"\r  {got/FS:6.0f}/{seconds:.0f} s   rms mg  x={rms[0]:7.2f} "
                              f"y={rms[1]:7.2f} z={rms[2]:7.2f}", end="", flush=True)
                continue
            if not started:
                continue
            try:
                x, y, z = (int(v) for v in ln.split(","))
            except ValueError:
                continue                      # corrupted line -> caught by the #B check
            cur.append((x, y, z)); since_block += 1; got += 1
    except KeyboardInterrupt:
        print("\n  stopped by user")
    finally:
        ser.write(b"STOP\n")
    if len(cur) >= MIN_SEG:
        segments.append(np.array(cur))
    wall = time.time() - t0
    print(f"\n  received {got} samples in {wall:.1f} s wall clock")
    return segments


def save(segments, out_dir, label, machine, rpm):
    os.makedirs(os.path.join(out_dir, label), exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rpm_txt = f"{rpm:g}"
    paths = []
    for i, seg in enumerate(segments):
        part = "" if len(segments) == 1 else f"_part{i+1}"
        path = os.path.join(out_dir, label, f"{machine}_rpm{rpm_txt}_{stamp}{part}.csv")
        np.savetxt(path, seg / LSB_PER_G, delimiter=",", header="x,y,z",
                   comments="", fmt="%.7f")
        paths.append(path)
        print(f"  wrote {path}  ({len(seg)/FS:.1f} s)")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="COM5, /dev/ttyACM0 ...")
    ap.add_argument("--label", required=True, help="machine state = class folder")
    ap.add_argument("--machine", required=True, help="machine/node name, e.g. bomba1")
    ap.add_argument("--rpm", type=float, required=True, help="real shaft speed during the recording")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    a = ap.parse_args()
    if "_" in a.machine:
        print("note: '_' in --machine is fine, but avoid 'rpm' in the name")

    ser = open_port(a.port)
    print(f"recording {a.seconds:.0f} s  label={a.label}  machine={a.machine}  rpm={a.rpm:g}  (Ctrl+C to stop)")
    segs = record(ser, a.seconds)
    ser.close()
    if not segs:
        sys.exit("nothing saved (no segment >= 1024 samples)")
    save(segs, a.out, a.label, a.machine, a.rpm)


if __name__ == "__main__":
    main()
