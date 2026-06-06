#!/bin/bash
# Run models_pinn_2 in three modes: known, unknown, partial.
# Produces:
# - prediction figures (pred_vs_true + scatter)
# - Ybus 2x2 (true vs learned)
# - Ybus learning plots (error curve + init/final/delta)
# - appended CSV row with test metrics
#
# Usage:
#   ./run_all_pinn2.sh            # full training
#   ./run_all_pinn2.sh --quick    # quick smoke test (5 epochs)

set -e
cd "$(dirname "$0")/.."
EPOCHS=200
[ "$1" = "--quick" ] && EPOCHS=5 && shift
YBUS_EVERY=50
[ "$EPOCHS" = "5" ] && YBUS_EVERY=1

# Avoid Matplotlib/font cache permission issues (macOS)
export MPLCONFIGDIR="$(pwd)/.cache/matplotlib"
export XDG_CACHE_HOME="$(pwd)/.cache"
export MPLBACKEND="Agg"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

echo "Warming up Matplotlib cache..."
python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; print('Matplotlib warmup OK')"

echo "=== 1) known (epochs=$EPOCHS) ==="
python -m gnn_pinn.models_pinn_2.train \
  --ybus_mode known \
  --save_path gnn_pinn/checkpoints/pf_pinn2_known.pt \
  --epochs $EPOCHS \
  --ybus_history_every $YBUS_EVERY

echo ""
echo "=== 2) unknown (epochs=$EPOCHS) ==="
python -m gnn_pinn.models_pinn_2.train \
  --ybus_mode unknown \
  --save_path gnn_pinn/checkpoints/pf_pinn2_unknown.pt \
  --epochs $EPOCHS \
  --ybus_history_every $YBUS_EVERY \
  --no_bnn_bias

echo ""
echo "=== 3) partial (generate mask first) ==="
mkdir -p gnn_pinn/data/case14_pinn_partial
if [ ! -d gnn_pinn/data/case14_pinn_partial/samples ]; then
  cp -r gnn_pinn/data/case14_pinn/samples gnn_pinn/data/case14_pinn_partial/
fi
python -m gnn_pinn.models_pinn_2.add_ybus_mask \
  --data_dir gnn_pinn/data/case14_pinn \
  --output gnn_pinn/data/case14_pinn_partial/graph_info.pkl \
  --learn_ratio 0.2

python -m gnn_pinn.models_pinn_2.train \
  --data_dir gnn_pinn/data/case14_pinn_partial \
  --ybus_mode partial \
  --save_path gnn_pinn/checkpoints/pf_pinn2_partial.pt \
  --epochs $EPOCHS \
  --ybus_history_every $YBUS_EVERY \
  --no_bnn_bias

echo ""
echo "=== DONE ==="
echo "Results CSV: gnn_pinn/results/test_results.csv"
echo "Figures: gnn_pinn/checkpoints/figures/<model_name>/"
echo "Ybus history: gnn_pinn/checkpoints/ybus_history/<model_name>/"
