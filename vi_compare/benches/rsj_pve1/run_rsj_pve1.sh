#!/usr/bin/env bash
# RSJ paper (NOPLAB/RSJ ch.5) re-measurement on native Linux (pve1ubuntu).
# These map/goal parameters follow RSJ benchmark_results/2026-08-24.
# To compare with those timings, also pin the solver to the original source revision.
#   scaling : bench_map, 10 reps per thread count (solver time only)
#   anytime : anytime_bench, 1 thread, house and Tsudanuma lite (reference budget 900 s)
# usage: run_rsj_pve1.sh OUT_DIR [smoke]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)            # value_iteration3 worktree
T=${T:-${CARGO_TARGET_DIR:-$ROOT/vi_rs/target}/release}
: "${POSTER_MAPS:?set POSTER_MAPS to the directory containing the poster lite/fullext maps}"
: "${HOUSE:?set HOUSE to the Ueda 2023 house YAML (384x384, 0.05 m)}"
OUT=${1:?usage: run_rsj_pve1.sh OUT_DIR [smoke]}; MODE=${2:-measure}
# All relative paths supplied by the caller are relative to the invocation directory.
for var in T POSTER_MAPS HOUSE OUT; do
  [[ ${!var} = /* ]] || printf -v "$var" '%s/%s' "$PWD" "${!var}"
done
for bin in "$T/bench_map" "$T/anytime_bench"; do
  [[ -x $bin ]] || { printf 'missing executable: %s\n' "$bin" >&2; exit 1; }
done
mkdir -p "$OUT"
cd "$ROOT"

{ date -Is; hostname; lscpu; free -h; uname -a; cat /etc/os-release | head -2
  if command -v rustc >/dev/null && command -v cargo >/dev/null; then rustc --version; cargo --version; fi
  echo "runner_commit=$(git rev-parse HEAD) binary_source_ref=${BENCH_SOURCE_REF:-unknown}"
  sha256sum "$T/bench_map" "$T/anytime_bench" "$POSTER_MAPS"/map_tsudanuma_{lite,fullext}.pgm assets/map_tsudanuma.pgm "${HOUSE%.yaml}.pgm"
  grep -E 'Cpus_allowed_list' /proc/self/status; echo "SLURM_JOB_ID=${SLURM_JOB_ID:-} CPUS=${SLURM_CPUS_PER_TASK:-}"
} > "$OUT/environment.txt" 2>&1

COMMON="--goal-radius-m 0.30 --goal-margin-theta-deg 15 --safety-radius-m 0.20 --safety-penalty 100000"
if [[ $MODE == smoke ]]; then REPS=1; ML="1 8"; MLF="8"; else REPS=10; ML="1 2 4 6 8 10 12 16"; MLF="4 8 12 16"; fi

scaling() { # name map scale gx gy gth mlist
  local name=$1 map=$2 scale=$3 gx=$4 gy=$5 gth=$6 mlist=$7 f="$OUT/scaling_$1.csv"
  { echo "# $name map=$map scale=$scale goal=($gx,$gy,$gth deg) frontier2d_sparse n=$REPS host=$(hostname) $(date -Is)"
    echo "m,rep,iters,updates,total_ms,total_s,converged"; } > "$f"
  VI_THREADS=1 "$T/bench_map" --map "$map" --scale "$scale" --solver frontier2d_sparse --goal-x="$gx" --goal-y="$gy" \
      --goal-theta-deg="$gth" $COMMON --unknown obstacle --max-iters 2000000 2>&1 | grep -E "^(map|working|free|goal)" > "$OUT/instance_$name.txt" || true
  for m in $mlist; do
    for r in $(seq 1 "$REPS"); do
      line=$(VI_THREADS=$m "$T/bench_map" --map "$map" --scale "$scale" --solver frontier2d_sparse \
        --goal-x="$gx" --goal-y="$gy" --goal-theta-deg="$gth" $COMMON --unknown obstacle --max-iters 2000000 2>/dev/null \
        | grep "frontier2d_sparse |")
      IFS='|' read -r _ _ it up ms s cv _ <<<"$line"
      echo "$m,$r,${it// /},${up// /},${ms// /},${s// /},${cv// /}" >> "$f"
      echo "$name m=$m rep=$r -> ${s// /} s conv=${cv// /}"
    done
  done
}

scaling house    "$HOUSE"                     1 6.0     -2.0    90 "$ML"
scaling lite     "$POSTER_MAPS/map_tsudanuma_lite.yaml"          1 57.375  66.075  0  "$ML"
scaling fullext  "$POSTER_MAPS/map_tsudanuma_fullext.yaml"       1 164.175 125.625 0  "$ML"
scaling full     assets/map_tsudanuma.yaml                       3 179.9   43.7    0  "$MLF"

if [[ $MODE == smoke ]]; then BUD=20; else BUD=900; fi
"$T/anytime_bench" --map "$HOUSE" --goal-x=6.0 --goal-y=-2.0 --goal-theta-deg=90 \
  $COMMON --threads 1 --time-budget-s $BUD --out "$OUT/anytime_house.csv" 2>&1 | tail -n 20
"$T/anytime_bench" --map "$POSTER_MAPS/map_tsudanuma_lite.yaml" --goal-x=57.375 --goal-y=66.075 --goal-theta-deg=0 \
  $COMMON --threads 1 --time-budget-s $BUD --out "$OUT/anytime_lite.csv" 2>&1 | tail -n 20
echo "=== rsj pve1 re-measurement done: $OUT ==="
