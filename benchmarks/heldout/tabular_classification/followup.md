# Extra feature-aware control

Added after seeing the three Ecom point estimates and before seeing any
Homesite test results. Keep all original arms and selection rules. A
score-only calibrator has less information than RMA. Fit a second LightGBM
on the same calibration features and labels using frozen raw margins as
initial scores, then add its raw correction at inference. Fixed 80 rounds,
7 leaves, learning rate .05, minimum 100 rows, L2 5, all features, six CPU
threads. This arm is exploratory on both datasets. Include it in the same
paired analysis and cost accounting. No tuning from test results.
