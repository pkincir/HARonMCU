# ADL KD Pretrained Subject-Wise Macro-F1

Evaluated by loading the checkpoint tensors into the plain PyTorch student models.

| Model | f1 | f2 | f3 | m1 | m2 | m3 | m4 | Mean | Std | Pooled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny | 0.413 | 0.492 | 0.414 | 0.746 | 0.645 | 0.804 | 0.627 | 0.592 | 0.156 | 0.612 |
| Small | 0.715 | 0.679 | 0.800 | 0.523 | 0.764 | 0.848 | 0.771 | 0.729 | 0.106 | 0.732 |
| ResNet | 0.754 | 0.777 | 0.669 | 0.605 | 0.708 | 0.739 | 0.650 | 0.700 | 0.062 | 0.732 |
