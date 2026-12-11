#!/usr/bin/env bash
# RSJ ch.5 re-measurement on the bare-metal Proxmox host pve1 (no VM).
# Self-contained: everything (binaries, maps, results) stays inside this directory.
# Nothing is installed; cleanup = rm -rf this directory.
# usage: bash run.sh [smoke]
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-measure}
OUT="$B/results-$(date +%Y%m%d-%H%M%S)${MODE/measure/}"
mkdir -p "$OUT"
BM="$B/bin/bench_map"; AT="$B/bin/anytime_bench"; M="$B/maps"

# Wait until the host is quiet (no heavy VM job): 1-min load < $QUIET (default 2.5; idle baseline
# on pve1 is ~1.1-1.6 from ksmd and the k8s VMs) on 3 consecutive checks 60 s apart.
if [[ $MODE != smoke ]]; then
  ok=0
  while (( ok < 3 )); do
    l=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v l="$l" -v q="${QUIET:-2.5}" 'BEGIN{exit !(l<q)}'; then ok=$((ok+1)); else ok=0; fi
    echo "$(date -Is) load=$l quiet_checks=$ok" >> "$OUT/wait.log"
    (( ok < 3 )) && sleep 60
  done
fi

{ date -Is; hostname; systemd-detect-virt || true; lscpu; lscpu -e=CPU,CORE,MAXMHZ,MINMHZ; free -h; uname -a; head -2 /etc/os-release
  pveversion 2>/dev/null || true
  for g in /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; do echo "governor: $(cat $g 2>/dev/null)"; done
  echo "binaries built on pve1ubuntu from value_iteration3 aa4e7c93 (+ anytime_bench.rs from 715cb1a^), rustc 1.96.0, release profile"
  sha256sum "$BM" "$AT" "$M"/*.pgm
  echo "--- VMs/containers running at start"; (qm list 2>/dev/null; pct list 2>/dev/null) || true
} > "$OUT/environment.txt" 2>&1

loadlog() { echo "$(date -Is) $1 $(cat /proc/loadavg)" >> "$OUT/load.log"; }
COMMON="--goal-radius-m 0.30 --goal-margin-theta-deg 15 --safety-radius-m 0.20 --safety-penalty 100000"
if [[ $MODE == smoke ]]; then REPS=1; ML="1 8"; MLF="8"; BUD=20; else REPS=10; ML="1 2 4 6 8 10 12 16"; MLF="4 8 12 16"; BUD=900; fi

scaling() { # name map scale gx gy gth mlist
  local name=$1 map=$2 scale=$3 gx=$4 gy=$5 gth=$6 mlist=$7 f="$OUT/scaling_$1.csv"
  { echo "# $name map=$(basename "$map") scale=$scale goal=($gx,$gy,$gth deg) frontier2d_sparse n=$REPS host=$(hostname) $(date -Is)"
    echo "m,rep,iters,updates,total_ms,total_s,converged"; } > "$f"
  VI_THREADS=1 "$BM" --map "$map" --scale "$scale" --solver frontier2d_sparse --goal-x="$gx" --goal-y="$gy" \
      --goal-theta-deg="$gth" $COMMON --unknown obstacle --max-iters 2000000 2>&1 | grep -E "^(map|working|free|goal)" > "$OUT/instance_$name.txt" || true
  for m in $mlist; do
    loadlog "$name m=$m"
    for r in $(seq 1 "$REPS"); do
      line=$(VI_THREADS=$m "$BM" --map "$map" --scale "$scale" --solver frontier2d_sparse \
        --goal-x="$gx" --goal-y="$gy" --goal-theta-deg="$gth" $COMMON --unknown obstacle --max-iters 2000000 2>/dev/null \
        | grep "frontier2d_sparse |")
      IFS='|' read -r _ _ it up ms s cv _ <<<"$line"
      echo "$m,$r,${it// /},${up// /},${ms// /},${s// /},${cv// /}" >> "$f"
      echo "$name m=$m rep=$r -> ${s// /} s conv=${cv// /}"
    done
  done
}

scaling house    "$M/house.yaml"                    1 6.0     -2.0    90 "$ML"
scaling lite     "$M/map_tsudanuma_lite.yaml"       1 57.375  66.075  0  "$ML"
scaling fullext  "$M/map_tsudanuma_fullext.yaml"    1 164.175 125.625 0  "$ML"
scaling full     "$M/map_tsudanuma.yaml"            3 179.9   43.7    0  "$MLF"

loadlog "anytime house"
"$AT" --map "$M/house.yaml" --goal-x=6.0 --goal-y=-2.0 --goal-theta-deg=90 \
  $COMMON --threads 1 --time-budget-s $BUD --out "$OUT/anytime_house.csv" 2>&1 | tail -n 3
loadlog "anytime lite"
"$AT" --map "$M/map_tsudanuma_lite.yaml" --goal-x=57.375 --goal-y=66.075 --goal-theta-deg=0 \
  $COMMON --threads 1 --time-budget-s $BUD --out "$OUT/anytime_lite.csv" 2>&1 | tail -n 3
loadlog "end"
echo "--- VMs/containers running at end" >> "$OUT/environment.txt"; (qm list 2>/dev/null; pct list 2>/dev/null) >> "$OUT/environment.txt" 2>&1 || true
echo "=== done: $OUT ==="
