#!/usr/bin/env bash
# Synthetic-map benchmark: map size x obstacle ratio x seed.
#   proposed (frontier2d_sparse, VI_THREADS=$THREADS) : REPS runs per map
#   reference (serial full sweep of Ueda 2023 port)  : 1 run per map, only sizes in $REF_SIZES
# Output CSV rows are appended so a partial run keeps its data.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BM=${BM:-${CARGO_TARGET_DIR:-$ROOT/vi_rs/target}/release/bench_map}
[[ $BM = /* ]] || BM="$PWD/$BM"
[[ -x $BM ]] || { printf 'missing executable: %s\n' "$BM" >&2; exit 1; }
cd "$HERE"
OUT=${OUT:-results/synthetic_$(hostname)_$(date +%Y%m%d).csv}
THREADS=${THREADS:-8}
REPS=${REPS:-5}
REF_SIZES=${REF_SIZES:-"30 60"}
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "host,map,size_m,target_ratio,obstacle_fraction,seed,free_states,total_states,solver,threads,rep,iters,updates,total_ms,converged" > "$OUT"
{ echo "# host=$(hostname) cpu=$(lscpu | sed -n 's/^Model name: *//p') bench_map=$BM runner_commit=$(git rev-parse --short HEAD) binary_source_ref=${BENCH_SOURCE_REF:-unknown} date=$(date -Is)"; } >> "${OUT%.csv}.meta"

tail -n +2 maps/manifest.csv | tr -d '\r' | while IFS=, read -r name size cells tr frac seed gx gy; do
  common=(--map "maps/$name.yaml" "--goal-x=$gx" "--goal-y=$gy" --goal-theta-deg=0 --goal-radius-m 0.30
    --goal-margin-theta-deg 15 --safety-radius-m 0.20 --safety-penalty 100000 --unknown obstacle --max-iters 2000000)
  run() { # solver threads rep [extra ...]
    local log free total line
    if ! log=$(VI_THREADS=$2 "$BM" "${common[@]}" --solver "$1" "${@:4}" </dev/null 2>&1); then
      printf '%s (%s) failed:\n%s\n' "$name" "$1" "$log" >&2
      return 1
    fi
    free=$(echo "$log" | sed -n 's/.*free states: \([0-9]*\).*/\1/p' | head -1)
    total=$(echo "$log" | sed -n 's/.*= \([0-9]*\) states .*/\1/p' | head -1)
    line=$(echo "$log" | grep "^| $1 |")
    f() { echo "$line" | awk -F'|' -v i="$1" '{gsub(/ /,"",$i);print $i}'; }
    echo "$(hostname),$name,$size,$tr,$frac,$seed,$free,$total,$1,$2,$3,$(f 3),$(f 4),$(f 5),$(f 7)" >> "$OUT"
    echo "$name $1 m=$2 rep=$3 -> $(f 5) ms conv=$(f 7)"
  }
  if [ "${RUN_PROPOSED:-1}" = 1 ]; then
    for r in $(seq 1 "$REPS"); do run frontier2d_sparse "$THREADS" "$r"; done
  fi
  sz=${size%.*}
  if [ "${RUN_REF:-1}" = 1 ] && [ "$seed" = 1 ]; then
    case " $REF_SIZES " in *" $sz "*) run reference 1 1 --max-sweeps 5000 ;; esac
  fi
done
echo "=== synthetic benchmark done: $OUT ==="
