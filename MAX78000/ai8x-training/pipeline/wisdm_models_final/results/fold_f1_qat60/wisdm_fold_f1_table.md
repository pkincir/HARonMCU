# WISDM Held-Out-Group Macro-F1

Values are percentages. Mean and std are computed across the 5 group-shuffle folds.

| Model | Checkpoint | group0 | group1 | group2 | group3 | group4 | Mean macro-F1 | Std | Pooled macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet | Float32 PyTorch | 72.00 | 77.73 | 77.96 | 80.36 | 70.25 | 75.66 | 4.31 | 75.70 |
| ResNet | Post-QAT ai8x | 74.88 | 81.10 | 80.72 | 84.60 | 70.83 | 78.43 | 5.49 | 78.37 |
| ResNet | Int8 q8 ai8x | 74.73 | 80.93 | 80.62 | 85.05 | 70.95 | 78.46 | 5.58 | 78.40 |
| Small | Float32 PyTorch | 70.63 | 79.90 | 78.22 | 74.85 | 72.48 | 75.21 | 3.86 | 75.29 |
| Small | Post-QAT ai8x | 73.10 | 82.08 | 79.59 | 81.80 | 74.43 | 78.20 | 4.19 | 78.17 |
| Small | Int8 q8 ai8x | 74.04 | 82.25 | 79.74 | 81.38 | 74.81 | 78.44 | 3.79 | 78.42 |
| Tiny | Float32 PyTorch | 64.94 | 65.25 | 69.60 | 76.19 | 64.14 | 68.02 | 5.04 | 68.26 |
| Tiny | Post-QAT ai8x | 71.48 | 72.87 | 71.76 | 80.13 | 67.42 | 72.73 | 4.62 | 72.66 |
| Tiny | Int8 q8 ai8x | 71.76 | 73.65 | 73.96 | 80.30 | 67.81 | 73.50 | 4.52 | 73.50 |
