## Burgers inverse (per seed 0 / 1 / 2)

| noise | method | lambda1 err % | lambda2 err % | field rel. L2 | wall time s | time to lambda2 < 1 % | time to lambda2 < 0.5 % | lambda2 err %, Richardson |
|---|---|---|---|---|---|---|---|---|
| 0% | colloc | 0.004 / 0.007 / 0.005 | 0.155 / 0.149 / 0.141 | 1.6e-05 / 1.5e-05 / 2.1e-05 | 184 / 178 / 187 | 41 / 43 / 41 | 104 / 102 / 108 | 0.0001 / 0.0000 / 0.0001 |
| 0% | pinn | 0.002 / 0.004 / 0.013 | 0.211 / 0.068 / 0.062 | 6.6e-04 / 3.7e-04 / 3.8e-04 | 672 / 651 / 710 | 54 / 31 / 74 | 54 / 31 / 89 | nan / nan / nan |
| 1% | colloc | 0.129 / 0.045 / 0.020 | 0.607 / 0.356 / 0.493 | 6.3e-03 / 1.0e-02 / 4.3e-03 | 214 / 307 / 216 | 120 / 12 / 41 | nan / 190 / 46 | 0.4632 / 0.2149 / 0.6297 |
| 1% | pinn | 0.072 / 0.019 / 0.033 | 0.457 / 0.022 / 0.603 | 2.0e-03 / 1.0e-03 / 1.2e-03 | 639 / 668 / 651 | 106 / 92 / 45 | 143 / 92 / 72 | nan / nan / nan |

## Forward problems

| problem | method | setting | wall time s | error |
|---|---|---|---|---|
| schrodinger | colloc | grid x1 | 222.4 | 1.78e-03 |
| schrodinger | mol | grid x1 | 1.1 | 1.78e-03 |
| schrodinger | mol | grid x2 | 1.2 | 4.53e-04 |
| schrodinger | mol | grid x4 | 2.5 | 1.29e-04 |
| schrodinger | pinn | budget 1800 s | 1844.0 | 7.24e-02 |
| allen_cahn | colloc | grid x2 | 78.9 | 2.73e-05 |
| allen_cahn | mol | grid x1 | 0.9 | 1.08e-04 |
| allen_cahn | mol | grid x2 | 1.0 | 2.73e-05 |
| allen_cahn | mol | grid x4 | 1.1 | 7.08e-06 |
| allen_cahn | pinn | budget 1200 s | 1207.1 | 1.70e-03 |
