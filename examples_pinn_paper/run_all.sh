#!/bin/bash
# Every run of the comparison, one after another (timings are only fair when nothing else runs alongside).
#   ./run_all.sh            everything
#   ./run_all.sh burgers    the Burgers inverse runs only
#   ./run_all.sh forward    the Schrödinger and Allen-Cahn runs only
cd "$(dirname "$0")"
set -x
if [ "$1" != "forward" ]; then
  for s in 0 1 2; do
    python burgers_inverse.py --method colloc --noise 0.0  --seed $s --factors 4,8,16
    python burgers_inverse.py --method colloc --noise 0.01 --seed $s --factors 4,8,16
    python burgers_inverse.py --method pinn   --noise 0.0  --seed $s --time-limit 900
    python burgers_inverse.py --method pinn   --noise 0.01 --seed $s --time-limit 900
  done
fi
if [ "$1" != "burgers" ]; then
  for f in 1 2 4; do
    python schrodinger.py --method mol --nx-factor $f
    python allen_cahn.py --method mol --nx-factor $f
  done
  python schrodinger.py --method colloc --windows 8 --gn-iter 25
  python allen_cahn.py --method colloc --nx-factor 2 --gn-iter 80
  python schrodinger.py --method pinn --time-limit 1800
  python allen_cahn.py --method pinn --time-limit 1200
fi
