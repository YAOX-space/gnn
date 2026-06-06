#!/bin/bash
# IEEE123 end-to-end example:
# - generate PINN dataset (requires a pickled pandapower net)
# - train/test models_pinn_2 in known/unknown/partial modes
#
# Usage:
#   export IEEE123_NET_PKL=/abs/path/to/ieee123_net.pkl
#   ./gnn_pinn/run_ieee123_pinn2.sh
#   ./gnn_pinn/run_ieee123_pinn2.sh --quick
#
# Outputs (similar to run_all_pinn2.sh):
# - checkpoints: gnn_pinn/checkpoints/pf_ieee123_pinn2_*.pt
# - figures:     gnn_pinn/checkpoints/figures/pf_ieee123_pinn2_*/
# - results CSV: gnn_pinn/results/test_results.csv

set -e
cd "$(dirname "$0")/.."

if [ -z "$IEEE123_NET_PKL" ]; then
  echo "ERROR: Please set IEEE123_NET_PKL to your ieee123_net.pkl path."
  echo "Example: export IEEE123_NET_PKL=/abs/path/to/ieee123_net.pkl"
  exit 1
fi

EPOCHS=200
[ "$1" = "--quick" ] && EPOCHS=5 && shift
YBUS_EVERY=50
[ "$EPOCHS" = "5" ] && YBUS_EVERY=1
N_TIMESTEPS=800
[ "$EPOCHS" = "5" ] && N_TIMESTEPS=40

# Avoid Matplotlib/font cache permission issues (macOS)
export MPLCONFIGDIR="$(pwd)/.cache/matplotlib"
export XDG_CACHE_HOME="$(pwd)/.cache"
export MPLBACKEND="Agg"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

echo "Warming up Matplotlib cache..."
python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; print('Matplotlib warmup OK')"

echo "=== 0) Generate IEEE123 PINN dataset (timesteps=$N_TIMESTEPS) ==="
python -m gnn_pinn.data_generation_pinn.generate_pf_dataset_pinn \
  --net ieee123 \
  --net_pickle "$IEEE123_NET_PKL" \
  --n_timesteps "$N_TIMESTEPS" \
  --output_dir gnn_pinn/data/ieee123_pinn

echo ""
echo "=== 1) known (epochs=$EPOCHS) ==="
python -m gnn_pinn.models_pinn_2.train \
  --data_dir gnn_pinn/data/ieee123_pinn \
  --ybus_mode known \
  --save_path gnn_pinn/checkpoints/pf_ieee123_pinn2_known.pt \
  --epochs "$EPOCHS" \
  --ybus_history_every "$YBUS_EVERY"

echo ""
echo "=== 2) unknown (epochs=$EPOCHS) ==="
python -m gnn_pinn.models_pinn_2.train \
  --data_dir gnn_pinn/data/ieee123_pinn \
  --ybus_mode unknown \
  --save_path gnn_pinn/checkpoints/pf_ieee123_pinn2_unknown.pt \
  --epochs "$EPOCHS" \
  --ybus_history_every "$YBUS_EVERY" \
  --no_bnn_bias

echo ""
echo "=== 3) partial (generate mask first) ==="
mkdir -p gnn_pinn/data/ieee123_pinn_partial
if [ ! -d gnn_pinn/data/ieee123_pinn_partial/samples ]; then
  cp -r gnn_pinn/data/ieee123_pinn/samples gnn_pinn/data/ieee123_pinn_partial/
fi
python -m gnn_pinn.models_pinn_2.add_ybus_mask \
  --data_dir gnn_pinn/data/ieee123_pinn \
  --output gnn_pinn/data/ieee123_pinn_partial/graph_info.pkl \
  --learn_ratio 0.2

python -m gnn_pinn.models_pinn_2.train \
  --data_dir gnn_pinn/data/ieee123_pinn_partial \
  --ybus_mode partial \
  --save_path gnn_pinn/checkpoints/pf_ieee123_pinn2_partial.pt \
  --epochs "$EPOCHS" \
  --ybus_history_every "$YBUS_EVERY" \
  --no_bnn_bias

echo ""
echo "=== DONE ==="
echo "Results CSV: gnn_pinn/results/test_results.csv"
echo "Figures: gnn_pinn/checkpoints/figures/pf_ieee123_pinn2_*/"
echo "Ybus history: gnn_pinn/checkpoints/ybus_history/pf_ieee123_pinn2_*/"

