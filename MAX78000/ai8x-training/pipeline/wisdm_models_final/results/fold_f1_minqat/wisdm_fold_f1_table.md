# WISDM Held-Out-Group Macro-F1

Values are percentages. Mean and std are computed across the 5 group-shuffle folds.

| Model | Checkpoint | group0 | group1 | group2 | group3 | group4 | Mean macro-F1 | Std | Pooled macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet | Float32 PyTorch | 72.00 | 77.73 | 77.96 | 80.36 | 70.25 | 75.66 | 4.31 | 75.70 |
| ResNet | Post-QAT ai8x | 70.40 | 78.08 | 76.67 | 82.53 | 69.98 | 75.53 | 5.34 | 75.50 |
| ResNet | Int8 q8 ai8x | 70.45 | 77.33 | 76.65 | 82.48 | 70.56 | 75.49 | 5.08 | 75.47 |
| Small | Float32 PyTorch | 70.63 | 79.90 | 78.22 | 74.85 | 72.48 | 75.21 | 3.86 | 75.29 |
| Small | Post-QAT ai8x | 71.35 | 79.00 | 77.31 | 80.86 | 71.45 | 75.99 | 4.38 | 75.96 |
| Small | Int8 q8 ai8x | 71.08 | 78.80 | 77.80 | 81.01 | 71.80 | 76.10 | 4.42 | 76.10 |
| Tiny | Float32 PyTorch | 64.94 | 65.25 | 69.60 | 76.19 | 64.14 | 68.02 | 5.04 | 68.26 |
| Tiny | Post-QAT ai8x | 63.36 | 65.68 | 69.88 | 77.26 | 64.97 | 68.23 | 5.59 | 68.21 |
| Tiny | Int8 q8 ai8x | 64.81 | 66.40 | 68.81 | 77.38 | 64.60 | 68.40 | 5.30 | 68.48 |
