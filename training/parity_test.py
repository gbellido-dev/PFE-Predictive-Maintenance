#!/usr/bin/env python3
"""
parity_test.py -- proves the PC pipeline == the board pipeline.

Compiles ../T114_vibe_bridge/vibe_ai.h (the unmodified firmware file) together
with the generated model_data.h, feeds it fresh simulated windows, and checks:
  1. the 21 features computed in C match vibe_features.py
  2. the class predicted in C matches a Python walk of the same header
Usage: python parity_test.py [--header out/model_data.h] [--n 300]
"""
import argparse, os, re, shutil, subprocess, tempfile
import numpy as np
from vibe_features import extract_features
from vibe_sim import CLASSES, random_window

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_header(path):
    txt = open(path).read()
    arr = lambda name: np.array([float(v.rstrip("f")) for v in
                                 re.search(rf"{name}\[\] = \{{([^}}]*)\}}", txt).group(1).split(",")])
    m = {k: arr(k) for k in ["TREE_OFFSET", "NODE_FEAT", "NODE_THR", "NODE_LEFT", "NODE_RIGHT", "LEAF_PROB"]}
    m["N_CLASSES"] = int(re.search(r"#define N_CLASSES (\d+)", txt).group(1))
    m["NODE_THR"] = m["NODE_THR"].astype(np.float32)
    return m


def py_predict(m, f):
    acc = np.zeros(m["N_CLASSES"])
    for off in m["TREE_OFFSET"].astype(int):
        n = off
        while m["NODE_FEAT"][n] >= 0:
            n = int(m["NODE_LEFT"][n] if f[int(m["NODE_FEAT"][n])] <= m["NODE_THR"][n] else m["NODE_RIGHT"][n])
        l = int(m["NODE_LEFT"][n]); k = m["N_CLASSES"]
        acc += m["LEAF_PROB"][l * k:(l + 1) * k]
    return int(np.argmax(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", default=os.path.join(HERE, "out", "model_data.h"))
    ap.add_argument("--vibe-ai", default=os.path.join(HERE, "..", "T114_vibe_bridge", "vibe_ai.h"))
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()

    tmp = tempfile.mkdtemp()
    shutil.copy(a.header, os.path.join(tmp, "model_data.h"))
    shutil.copy(a.vibe_ai, os.path.join(tmp, "vibe_ai.h"))
    exe = os.path.join(tmp, "parity")
    subprocess.run(["gcc", "-O2", "-I", tmp, os.path.join(HERE, "parity_main.c"), "-o", exe, "-lm"], check=True,
                   capture_output=True)

    rng = np.random.default_rng(1234)
    blob, feats_py, labels = bytearray(), [], []
    for i in range(a.n):
        c = CLASSES[i % len(CLASSES)]
        (x, y, z), rpm = random_window(c, rng)
        x, y, z = (np.asarray(v, np.float32) for v in (x, y, z))
        blob += np.float32(rpm).tobytes() + x.tobytes() + y.tobytes() + z.tobytes()
        feats_py.append(extract_features(x, y, z, rpm)); labels.append(c)
    out = subprocess.run([exe], input=bytes(blob), capture_output=True, check=True).stdout.decode().split("\n")
    rows = [list(map(float, l.split())) for l in out if l.strip()]
    pred_c = np.array([int(r[0]) for r in rows]); feats_c = np.array([r[1:] for r in rows], np.float32)
    feats_py = np.array(feats_py)

    m = parse_header(a.header)
    names = re.search(r"CLASS_NAMES\[N_CLASSES\] = \{([^}]*)\}", open(a.header).read()).group(1)
    names = [s.strip().strip('"') for s in names.split(",")]
    pred_py_c = np.array([py_predict(m, f) for f in feats_c])     # same feats, python walk
    pred_py_py = np.array([py_predict(m, f) for f in feats_py])   # python feats

    abs_err = np.abs(feats_c - feats_py)
    print(f"windows tested           : {a.n}")
    print(f"max |feature C - Python| : {abs_err.max():.2e}")
    print(f"tree walk C == Python    : {np.mean(pred_c == pred_py_c)*100:.1f}%")
    print(f"end-to-end C == Python   : {np.mean(pred_c == pred_py_py)*100:.1f}%")
    print(f"C accuracy vs true label : {np.mean(np.array(names)[pred_c] == np.array(labels))*100:.1f}%")


if __name__ == "__main__":
    main()
