#!/usr/bin/env bash
# End-to-end experiment driver for the SGTNet revision.
#
#   bash experiments/run_all.sh              # full suite (10 seeds)
#   bash experiments/run_all.sh smoke        # 3 seeds, 20 epochs, 1 scale
#   WORKERS=4 bash experiments/run_all.sh    # 4 parallel worker processes
#   STAGES=main,ablation bash experiments/run_all.sh
set -euo pipefail

MODE="${1:-full}"
WORKERS="${WORKERS:-1}"
STAGES="${STAGES:-data,main,ablation,optimizers,noise,sensitivity,efficiency,generalization,trivial,analysis}"

cd "$(dirname "$0")/.."

if [ "$MODE" = "smoke" ]; then
  QUICK="--quick"
  SCALES="1000"
else
  QUICK=""
  SCALES="1000,2000,4000,8000"
fi

has() { case ",$STAGES," in *",$1,"*) return 0;; *) return 1;; esac; }

if has data; then
  echo "== data =="
  python -m src.data_prep --category All_Beauty --scales 1000,2000,4000,8000
  python -m src.data_prep --category Health_and_Personal_Care --scales 4000,8000
  python -m src.data_prep --category Musical_Instruments --scales 4000,8000
fi

if has main; then
  echo "== main comparison =="
  python -m experiments.run_main --scales "$SCALES" --workers "$WORKERS" $QUICK
fi

if has ablation; then
  echo "== ablation =="
  python -m experiments.run_ablation --workers "$WORKERS" $QUICK
fi

if has optimizers; then
  echo "== optimizer comparison =="
  python -m experiments.run_optimizers --workers "$WORKERS" $QUICK
fi

if has noise; then
  echo "== noise robustness =="
  python -m experiments.run_noise --workers "$WORKERS" $QUICK
fi

if has sensitivity; then
  echo "== sensitivity =="
  python -m experiments.run_sensitivity --workers "$WORKERS" $QUICK
fi

if has efficiency; then
  echo "== efficiency =="
  python -m experiments.run_efficiency --workers "$WORKERS"
fi

if has generalization; then
  echo "== generalization =="
  python -m experiments.run_generalization --workers "$WORKERS" $QUICK
fi

if has trivial; then
  echo "== trivial baselines =="
  python -m experiments.run_trivial --scales "$SCALES"
fi

if has analysis; then
  echo "== tables and figures =="
  python -m analysis.make_tables
  python -m analysis.stats_tables
  python -m analysis.make_figures
fi

echo "all done; results in results/"