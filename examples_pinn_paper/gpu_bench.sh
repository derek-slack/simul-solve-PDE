#!/bin/bash
# GPU timing runs. Setup (Linux, NVIDIA):
#   pip install -U "jax[cuda12]"
#   pip install -e "..[forward,fast]" scipy matplotlib
# Usage:  ./gpu_bench.sh            float64 (right on A100/H100-class GPUs)
#         X64=0 ./gpu_bench.sh      float32 (use this on RTX/consumer GPUs: float64 runs at 1/32-1/64 speed there)
# Writes results/gpu_*.log; send back the logs and results/*.json (or the whole results folder).
cd "$(dirname "$0")"
P=${X64:-1}
L=results/gpu_x64-$P
mkdir -p results
python -c "import jax; print(jax.devices(), 'x64' if '$P' == '1' else 'float32')" | tee $L-device.log
nvidia-smi --query-gpu=name,memory.total --format=csv | tee -a $L-device.log
set -x
# 1. Collocation with L-BFGS (all work is loss/gradient evaluations), plain and diagonally rescaled
python burgers_inverse.py --method colloc --solver lbfgs --precond none --factors 4,8,16 --stage-time 600 2>&1 | tee $L-colloc-lbfgs.log
python burgers_inverse.py --method colloc --solver lbfgs --precond diag --factors 4,8,16 --stage-time 600 2>&1 | tee $L-colloc-lbfgs-diag.log
# 2. Collocation with Gauss-Newton (its sparse solve stays on the CPU)
python burgers_inverse.py --method colloc --factors 4,8,16 2>&1 | tee $L-colloc-gn.log
# 3. PINN baselines
python burgers_inverse.py --method pinn --seed 0 --time-limit 900 2>&1 | tee $L-pinn-burgers.log
python schrodinger.py --method pinn --time-limit 1800 2>&1 | tee $L-pinn-schrodinger.log
python allen_cahn.py --method pinn --time-limit 1200 2>&1 | tee $L-pinn-allen-cahn.log
