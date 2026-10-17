# Reading

For each component built: 3 to 5 lines on how it works and 1 to 3 links to read.

## RefDrone scoring (`skyground_vla/metrics/refdrone.py`)

Each expression is scored on its own. Predicted and target boxes are matched greedily: take the pair with the
highest IoU, count a TP if it is at least 0.5, remove both, repeat. Leftover predictions are FPs, leftover targets
FNs; on a no-target expression any answer box is one FP and no box is a TN. Instance metrics pool these counts over
all expressions; image metrics give an expression credit only when every box is right (instance F1 of 1.0).

- RefDrone paper, section 3.5: https://arxiv.org/abs/2502.00392
- The original code: https://github.com/sunzc-sunny/refdrone/blob/main/mmdet/evaluation/metrics/refdrone_metric.py
