# PulseVision engineering validation

Investigational Research Software — Not an FDA-Cleared Medical Device

Dataset: synthetic; seed: 20261129. Differences = estimate − reference (BPM).

| Algorithm | Paired / total | Coverage % | MAE | RMSE | Bias | 95% LoA | r |
|---|---:|---:|---:|---:|---:|---|---:|
| POS | 36 / 72 | 50.000 | 0.011 | 0.015 | 0.000 | [-0.029, 0.029] | 1.000 |
| CHROM | 36 / 72 | 50.000 | 0.013 | 0.020 | -0.005 | [-0.043, 0.033] | 1.000 |
| GREEN | 36 / 72 | 50.000 | 19.002 | 34.269 | -18.166 | [-75.927, 39.596] | 0.552 |

These are engineering agreement statistics, not clinical validation or evidence of demographic fairness.
Synthetic reflectance scaling is not a validated melanin/skin optics model. Six rates (52–145 BPM), three reflectance scales and four conditions yield 72 windows per algorithm.
Rejected windows remain in the coverage denominator. Error metrics use accepted finite pairs only. JSON includes per-condition results, every window, Pearson p-values and protocol provenance.
A spectral SQI can accept periodic nonphysiological interference. Coverage and error must be interpreted together.
Recorded video uses nominal constant FPS; variable-frame-rate video must be converted with verified timing or supplied as timestamped RGB CSV.
Reference alignment uses nearest sample within the specified tolerance at each window midpoint (exported telemetry: update time). No extrapolation.
Repeated windows/subjects require clustered agreement inference; these descriptive LoA are not confidence intervals or clinical equivalence thresholds.
