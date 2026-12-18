#!/bin/bash
# Second GPU round: float64 throughout (float32 broke L-BFGS for both methods in round 1), the Gauss-Newton run
# that failed on float32, and collocation L-BFGS with the physics weight above the spike threshold.
#   ./gpu_bench2.sh        then zip -r gpu_results2.zip results bench2.out
cd "$(dirname "$0")"
mkdir -p results
python -c "import jax; jax.config.update('jax_enable_x64', True); print(jax.devices(), jax.numpy.ones(1).dtype)"
set -x
# collocation, Gauss-Newton (residuals/Jacobian on GPU, sparse solve on CPU)
X64=1 python burgers_inverse.py --method colloc --factors 4,8,16 --out results/r2 2>&1 | tee results/gpu2-colloc-gn-x64.log
# collocation, L-BFGS with physics weight 1e8, float64 then float32
X64=1 python burgers_inverse.py --method colloc --solver lbfgs --factors 4,8,16 --weights 1e8,1e8,1e8 --stage-time 600 --out results/r2 2>&1 | tee results/gpu2-colloc-lbfgs-w1e8-x64.log
X64=0 python burgers_inverse.py --method colloc --solver lbfgs --factors 4,8,16 --weights 1e8,1e8,1e8 --stage-time 600 --out results/r2 2>&1 | tee results/gpu2-colloc-lbfgs-w1e8-x32.log
# PINN, Burgers, float64 (it reached 0.06-0.2 % on the CPU in float64 and 81 % on your GPU in float32)
X64=1 python burgers_inverse.py --method pinn --seed 0 --time-limit 900 --out results/r2 2>&1 | tee results/gpu2-pinn-burgers-x64.log
