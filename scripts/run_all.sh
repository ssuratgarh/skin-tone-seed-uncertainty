#!/bin/bash
# run_all.sh PY OUT JOBS config.yaml ...   — run every config, JOBS at a time, one core each.
# Resumable: tsf.run skips a config whose metrics.json exists at the same clean commit and config.
# Exit status is non-zero if any run failed; each run logs to OUT/../logs/<phase>-<stem>.log.
set -uo pipefail
PY=$1; OUT=$2; JOBS=$3; shift 3
LOGS="$(dirname "$OUT")/logs"; mkdir -p "$LOGS" "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TSF_CORES=1
printf '%s\n' "$@" | xargs -P "$JOBS" -I{} bash -c '
  c="{}"; tag="$(basename "$(dirname "$c")")-$(basename "$c" .yaml)"
  "'"$PY"'" -m tsf.run --config "$c" --out "'"$OUT"'" > "'"$LOGS"'/$tag.log" 2>&1 \
    && echo "done $tag" || { echo "FAILED $tag (see '"$LOGS"'/$tag.log)"; exit 255; }'
