#!/usr/bin/env python3
"""Generate synthetic square maps that vary the map size and obstacle ratio.

Each map is an L x L metre square at 0.15 m/cell (same resolution as the Tsudanuma maps)
with a one-cell outer wall. Square obstacles (side OBS_M) are placed at random cell
positions (fixed seed) until the occupied fraction of the interior reaches the target.
The area within GOAL_CLEAR_M of the centre (the goal) is kept free.

Output: <out>/syn_L<L>_r<ratio%>_s<seed>.{pgm,yaml} (ROS map_server format, 255 = free, 0 = occupied)
and a manifest.csv with the actual obstacle fraction and the goal.

usage: gen_maps.py OUT_DIR [--sizes 30 60 120 240] [--ratios 0 10 20 30] [--seeds 1]
"""
import argparse
import csv
import os

import numpy as np

RES = 0.15
OBS_M = 1.5
GOAL_CLEAR_M = 3.0


def make_map(size_m, ratio, seed):
    n = int(round(size_m / RES))
    occ = np.zeros((n, n), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    k = int(round(OBS_M / RES))
    c = n // 2
    r = int(round(GOAL_CLEAR_M / RES))
    yy, xx = np.ogrid[:n, :n]
    keep_free = (yy - c) ** 2 + (xx - c) ** 2 <= r * r
    rng = np.random.default_rng(seed)
    interior = (n - 2) * (n - 2)
    target = ratio * interior
    placed = 0
    guard = 0
    while placed < target and guard < 50 * n * n:
        guard += 1
        y0 = rng.integers(1, n - 1 - k)
        x0 = rng.integers(1, n - 1 - k)
        block = (slice(y0, y0 + k), slice(x0, x0 + k))
        if keep_free[block].any():
            continue
        new = (~occ[block]).sum()
        if placed + new > target + k * k / 2 and placed > 0:
            continue
        occ[block] = True
        placed += new
    frac = occ[1:-1, 1:-1].mean()
    return occ, frac


def write(out_dir, name, occ):
    n = occ.shape[0]
    img = np.where(occ, 0, 255).astype(np.uint8)
    with open(os.path.join(out_dir, name + ".pgm"), "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (n, n))
        f.write(img.tobytes())
    with open(os.path.join(out_dir, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.pgm\nresolution: {RES}\norigin: [0.0, 0.0, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sizes", type=float, nargs="+", default=[30, 60, 120, 240])
    ap.add_argument("--ratios", type=int, nargs="+", default=[0, 10, 20, 30])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for L in a.sizes:
        for rp in a.ratios:
            for s in a.seeds:
                occ, frac = make_map(L, rp / 100, s)
                name = f"syn_L{int(L)}_r{rp:02d}_s{s}"
                write(a.out, name, occ)
                n = occ.shape[0]
                goal = (n // 2 + 0.5) * RES
                rows.append(dict(name=name, size_m=L, cells=n, target_ratio=rp / 100,
                                 obstacle_fraction=round(float(frac), 4), seed=s,
                                 goal_x=round(goal, 3), goal_y=round(goal, 3)))
                print(name, n, round(float(frac), 4))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
