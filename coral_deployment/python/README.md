# Coral Dev Micro HAR Pipeline

This folder converts the deployment-aligned PyTorch HAR student checkpoints to
TensorFlow Lite for Coral / Edge TPU experiments.

Initial target:

```text
from_scratch_tiny_ai8x_noaug_val-m1-fbf2_seed42_08-05-2026_17-02-13_m1val_ai8x_noaug_fold0_f1.pt
```

The desktop path is:

```text
PyTorch checkpoint -> Keras copied-weight model -> float TFLite -> int8 TFLite
-> edgetpu_compiler -> Edge TPU TFLite
```

Use the host `ssl_env` environment for export/evaluation:

```bash
python export_tflite.py \
  --model tiny \
  --fold 0 \
  --checkpoint ../checkpoints/from_scratch_tiny_ai8x_noaug_val-m1-fbf2_seed42_08-05-2026_17-02-13_m1val_ai8x_noaug_fold0_f1.pt
```

Compile the int8 model with the persistent Docker compiler image:

```bash
docker run --platform linux/amd64 --rm \
  -v "$PWD":/work -w /work \
  coral-edgetpu-compiler \
  edgetpu_compiler models/tiny_scratch_fold0_int8.tflite
```

The model was trained with the `ai8x` input scale:

```text
raw (N, 300, 3)
-> transpose to (N, 3, 300)
-> map [-1.5, 1.5] to [0, 1]
-> round to ai8x float domain [-1, 127/128]
```

The Keras/TFLite model receives NHWC tensors:

```text
(N, 1, 300, 3)
```

