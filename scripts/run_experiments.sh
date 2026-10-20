#!/bin/bash
# ------------------------------------------------------------------------------
# Run the PolyNet case studies with logging (e.g. inside tmux), then analyse them.
#   1. builds the datasets if missing
#   2. runs the experiments sequentially with `polynet run` (quick ones first)
#   3. runs the analysis and the figures
#
# Usage (from the repository root, with the environment active):
#   bash scripts/run_experiments.sh                       # everything
#   bash scripts/run_experiments.sh tg_random snr_random  # only these experiments
#
# Ray (used for parallel training) writes to /tmp by default; if that partition
# is small, set RAY_TMPDIR to a folder with space before running.
# ------------------------------------------------------------------------------

if [ -n "$RAY_TMPDIR" ]; then
    mkdir -p "$RAY_TMPDIR"
    export RAY_TMPDIR
fi

echo "[INFO] $(polynet --version)"

# === Experiments to run (quick SNR/TML runs first, long GNN runs last) ===
if [ "$#" -gt 0 ]; then
    EXPERIMENTS=("$@")
else
    EXPERIMENTS=(
        snr_random snr_kmeans snr_ratio_features snr_ratio_none
        snr_gnn_per_monomer_pooling snr_gnn_before_pooling snr_gnn_before_mpp snr_gnn_no_weighting snr_explain
        tg_target_property tg_kmeans tg_random
    )
fi

RUN_LOGDIR="results/logs"
mkdir -p "$RUN_LOGDIR"
RUN_START=$(date +"%Y%m%d_%H%M%S")
SUMMARY="$RUN_LOGDIR/summary_${RUN_START}.txt"
echo "Run started $RUN_START with $(polynet --version)" >"$SUMMARY"

# === Datasets (built once) ===
if [ ! -f datasets/tg_train.csv ] || [ ! -f datasets/snr_train.csv ]; then
    echo "[INFO] Building datasets -> datasets/"
    python scripts/prepare_data.py \
      >"$RUN_LOGDIR/prepare_data_${RUN_START}.out" 2>"$RUN_LOGDIR/prepare_data_${RUN_START}.err"
    if [ $? -ne 0 ]; then
        echo "[ERROR] prepare_data.py failed, see $RUN_LOGDIR/prepare_data_${RUN_START}.err"
        exit 1
    fi
fi

for EXP in "${EXPERIMENTS[@]}"; do
    CONFIG="configs/${EXP}.yaml"
    echo "=========================================="
    echo "[INFO] Starting experiment: $EXP"
    echo "=========================================="

    if [ ! -f "$CONFIG" ]; then
        echo "[ERROR] No config $CONFIG, skipping"
        echo "$EXP: missing config" >>"$SUMMARY"
        continue
    fi

    # === Kill any lingering Ray session so each experiment starts clean ===
    ray stop --force >/dev/null 2>&1 || true

    LOGDIR="results/${EXP}/logs"
    mkdir -p "$LOGDIR"
    NOW=$(date +"%Y%m%d_%H%M%S")
    START_S=$(date +%s)
    OUTFILE="$LOGDIR/training_${NOW}.out"
    ERRFILE="$LOGDIR/training_${NOW}.err"
    echo "[INFO] Stdout -> $OUTFILE"
    echo "[INFO] Stderr -> $ERRFILE"

    polynet run --config "$CONFIG" >"$OUTFILE" 2>"$ERRFILE"

    EXIT_CODE=$?
    MINUTES=$(( ($(date +%s) - START_S) / 60 ))
    # `polynet run` logs stage failures (e.g. explainability, prediction) without exiting.
    STAGE_ERRORS=$(grep -c " ERROR " "$OUTFILE" "$ERRFILE" 2>/dev/null | awk -F: '{s+=$2} END {print s+0}')
    echo "[INFO] $EXP finished with exit code $EXIT_CODE (${MINUTES} min, ${STAGE_ERRORS} logged errors)"
    echo "$EXP: exit $EXIT_CODE, ${MINUTES} min, ${STAGE_ERRORS} logged errors" >>"$SUMMARY"
done

# === Analysis and figures of whatever finished ===
echo "=========================================="
echo "[INFO] Analysis and figures"
echo "=========================================="
python scripts/analyse_results.py \
  >"$RUN_LOGDIR/analysis_${RUN_START}.out" 2>"$RUN_LOGDIR/analysis_${RUN_START}.err"
echo "analysis: exit $?" >>"$SUMMARY"
python scripts/make_figures.py \
  >"$RUN_LOGDIR/figures_${RUN_START}.out" 2>"$RUN_LOGDIR/figures_${RUN_START}.err"
echo "figures: exit $?" >>"$SUMMARY"

echo "=========================================="
echo "[INFO] Run summary -> $SUMMARY"
echo "[INFO] Findings    -> analysis/summary.md"
echo "[INFO] Figures     -> figures/"
echo "=========================================="
cat "$SUMMARY"
