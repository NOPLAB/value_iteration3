#!/usr/bin/env python3
"""Aggregate the synthetic-map benchmark and draw figures.

usage: analyze.py RESULTS_DIR FONT_TTF
Writes RESULTS_DIR/summary.csv, fig_time_vs_states.pdf, fig_ratio.pdf, fig_speedup.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

res = Path(sys.argv[1])
font = sys.argv[2]
font_manager.fontManager.addfont(font)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams["pdf.fonttype"] = 42

prop = pd.read_csv(res / "synthetic_proposed.csv")
prop = prop[prop.converged == "Y"]
g = prop.groupby(["size_m", "target_ratio", "seed"]).agg(
    free_states=("free_states", "first"), total_states=("total_states", "first"),
    obstacle_fraction=("obstacle_fraction", "first"), iters=("iters", "mean"),
    updates=("updates", "mean"), ms_mean=("total_ms", "mean"), ms_std=("total_ms", "std"),
    n=("total_ms", "size")).reset_index()
# mean over seeds of per-seed means; spread across seeds
s = g.groupby(["size_m", "target_ratio"]).agg(
    free_states=("free_states", "mean"), total_states=("total_states", "first"),
    s_mean=("ms_mean", lambda x: x.mean() / 1000), s_min=("ms_mean", lambda x: x.min() / 1000),
    s_max=("ms_mean", lambda x: x.max() / 1000), iters=("iters", "mean"),
    updates=("updates", "mean"), seeds=("seed", "nunique")).reset_index()

ref_path = res / "synthetic_reference.csv"
ref = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame()
if len(ref):
    ref = ref[["size_m", "target_ratio", "seed", "iters", "total_ms", "converged"]].rename(
        columns={"iters": "ref_sweeps", "total_ms": "ref_ms", "converged": "ref_conv"})
    p1 = g[["size_m", "target_ratio", "seed", "ms_mean"]]
    sp = ref.merge(p1, on=["size_m", "target_ratio", "seed"])
    sp["speedup"] = sp.ref_ms / sp.ms_mean
    sp.to_csv(res / "speedup.csv", index=False)
s.to_csv(res / "summary.csv", index=False)
print(s.to_string(index=False))
if len(ref):
    print(sp.to_string(index=False))

colors = {0.0: "#1f77b4", 0.1: "#2ca02c", 0.2: "#ff7f0e", 0.3: "#d62728"}

# Fig 1: time vs number of free states, one line per obstacle ratio
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for r, d in s.groupby("target_ratio"):
    d = d.sort_values("free_states")
    ax.errorbar(d.free_states / 1e6, d.s_mean, yerr=[d.s_mean - d.s_min, d.s_max - d.s_mean],
                marker="o", capsize=3, color=colors.get(r), label=f"障害物 {int(r*100)}%")
    last = d.iloc[-1]
    ax.annotate(f"{last.s_mean:.1f} s", (last.free_states / 1e6, last.s_mean),
                textcoords="offset points", xytext=(6, -3), fontsize=8, color=colors.get(r))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("自由状態数 [百万]"); ax.set_ylabel("収束までの時間 [s]（8スレッド）")
ax.set_title("計算時間は自由状態数にほぼ比例して増える")
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(res / "fig_time_vs_states.pdf"); plt.close(fig)

# Fig 2: time per million free states vs obstacle ratio, one line per size
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for L, d in s.groupby("size_m"):
    d = d.sort_values("target_ratio")
    ax.plot(d.target_ratio * 100, d.s_mean / (d.free_states / 1e6), marker="o", label=f"{int(L)} m 四方")
ax.set_xlabel("障害物の割合 [%]"); ax.set_ylabel("自由状態100万あたりの時間 [s]")
ax.set_title("障害物の割合を変えたときの、状態あたりの計算時間")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(res / "fig_ratio.pdf"); plt.close(fig)

# Fig 3: speedup vs reference
if len(ref):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for L, d in sp.groupby("size_m"):
        d = d.sort_values("target_ratio")
        ax.plot(d.target_ratio * 100, d.speedup, marker="o", label=f"{int(L)} m 四方")
        for _, row in d.iterrows():
            ax.annotate(f"{row.speedup:.0f}倍", (row.target_ratio * 100, row.speedup),
                        textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("障害物の割合 [%]"); ax.set_ylabel("従来の全状態更新（1スレッド）との時間比")
    ax.set_title("提案ソルバ（8スレッド）は従来版より何倍速いか")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(res / "fig_speedup.pdf"); plt.close(fig)
