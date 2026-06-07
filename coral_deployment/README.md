# Coral Dev Board Micro — HAR Deployment README

**Project:** Human Activity Recognition on MAX78000 and Coral

---

## 1. Hardware

| Component | Detail |
|-----------|--------|
| Board | Coral Dev Board Micro |
| Host MCU | NXP i.MX RT1176 — Cortex-M7 @ 800 MHz + Cortex-M4 |
| Accelerator | Google Edge TPU — 4 TOPS (= 2 TMACS), 8 MB on-chip SRAM |
| Flash | 64 MB QSPI |
| SDRAM | 32 MB (used as TFLite-Micro tensor arena) |
| USB | USB-CDC (appears as `/dev/cu.usbmodem*` on macOS) |

---

## 2. Models Deployed

Three student architectures, each distilled from HARNet10 (the SSL pre-trained teacher), evaluated on two datasets.

| Model | Parameters | On-chip program size |
|-------|-----------|---------------------|
| TinyStudent (pad64) | 9,333 (ADL) / 9,762 (WISDM) | ~53 KiB |
| SmallStudent | 74,277 (ADL) / 75,122 (WISDM) | ~87 KiB |
| ResNetStudent | 75,493 (ADL) / 76,338 (WISDM) | ~91 KiB |

**Datasets:**
- **ADL** — 5 activity classes, 7 subjects, LOSO cross-validation (7 folds)
- **WISDM** — 18 activity classes, 46 subjects, group-shuffle 5-fold cross-validation

**Input:** 300-sample × 3-axis window, shape `(1, 1, 300, 3)` int8  
**ADL input scale:** ai8x (`(x + 1.5) / 3.0` clipped and mapped to [-1, 1])  
**WISDM input scale:** raw (`float32` transposed to `(3, 300)`, no rescaling)

---

## 3. Quantization

Post-Training Quantization (PTQ) only — no QAT was performed for Coral.

- Quantizer: TFLite full-integer int8 (`tf.lite.Optimize.DEFAULT`)
- Calibration: 128 random windows drawn from the full dataset
- Input scale after quantization: ADL ≈ 0.0078125 (1/128), WISDM ≈ 0.0156
- Lossless in practice: ADL models trained with ai8x input snapping → float32 and int8 activations are identical on the calibration grid

Compiled to Edge TPU via `edgetpu_compiler` (run inside Docker image `coral-edgetpu-compiler`). A correctly compiled model produces a single `edgetpu-custom-op` — verify before flashing (see §6).

---

## 4. Results

### 4.1 Accuracy (int8 TFLite, averaged over all folds)

| Model | ADL macro-F1 | WISDM macro-F1 |
|-------|-------------|----------------|
| TinyStudent (pad64) | 0.594 ± 0.153 | 0.672 ± 0.045 |
| SmallStudent | 0.729 ± 0.097 | 0.743 ± 0.030 |
| ResNetStudent | 0.704 ± 0.056 | 0.744 ± 0.038 |

Per-fold detail: `reports/distill_*_tflite_eval.csv`  
WISDM per-subject F1 (34/46 subjects): `reports/wisdm_subjectwise_coral_int8.csv`

### 4.2 On-Board Latency (DWT cycle counter, fold-0, single inference)

| Model | Invoke (µs) | Total end-to-end (µs) | Energy / Invoke (mJ) |
|-------|-------------|----------------------|----------------------|
| Tiny (pad64) | ~760 | ~14,840 | ~2.3 |
| Small | ~900 | ~18,000 | ~2.7 |
| ResNet | ~1,254 | ~18,360 | ~3.8 |

"Total" includes flash-read of the sample window (stands in for a live accelerometer capture) — this dominates at ~14–17 ms. Invoke is the EdgeTPU time only.

Energy = 3.0 W × Invoke_ms (assumed 5 V × 0.6 A; not independently measured).

Full per-stage breakdown: `reports/coral_profiling.csv`

### 4.3 Compiled Model File Sizes

| Model | Dataset | .tflite (EdgeTPU, fold 0) |
|-------|---------|--------------------------|
| Tiny (pad64) | ADL | 100 KB |
| Small | ADL | 132 KB |
| ResNet | ADL | 144 KB |
| Tiny (pad64) | WISDM | 100 KB |
| Small | WISDM | 136 KB |
| ResNet | WISDM | 144 KB |

---

## 5. Critical Issue: TinyStudent Minimum Program-Size Hang

### Symptom
TinyStudent compiled to a single `edgetpu-custom-op` (correct op list) but the board **hung silently inside `Invoke()`** and never returned. A hung board locks up USB-CDC; flashtool fails with "Unable to find device in SDP mode". A soft reset does not recover it — you must do a full USB power-cycle, or hold the **User** button, tap **Reset**, then release User.

### Root Cause
The Coral Micro TPU runtime has an undocumented minimum on-chip program size threshold of approximately **30–35 KiB**. Models whose compiled program (reported by `edgetpu_compiler` as "On-chip memory used for caching model parameters") falls below this threshold hang unconditionally, regardless of graph correctness.

Bisection with dummy-weight architectures (`python/build_dummy_arch.py`):

| Variant | On-chip size | Result |
|---------|-------------|--------|
| TinyStudent native (16→32→32→32 ch) | 24 KiB | **HANG** |
| Tiny padded to 32ch all layers | 29 KiB | **HANG** |
| Mid-width 48ch variant | 34.75 KiB | RUN |
| Wide 64ch depth-4 | 41.75 KiB | RUN |
| SmallStudent | 87 KiB | RUN |
| ResNetStudent | 91 KiB | RUN |

Two models with the same 9-op graph structure but different byte sizes differ only in whether they hang → it is program **size**, not depth, width, or op-count.

### Fix: Zero-Channel Padding to 64 Channels

Script: `python/export_tiny_pad64.py`

Every conv layer is padded to 64 output channels. The padded channels have:
- Conv weights = 0
- BN gamma = 0, beta = 0, running_mean = 0, running_var = 1

This means padded channels output exactly 0 everywhere. Downstream weight rows for those channels are also 0, so the final logits are numerically identical to the original unpadded model. The compiled program grows to **53 KiB**, above the threshold, and Invoke returns normally.

Verified: max absolute logit difference between original PyTorch model and padded Keras model < 1e-4 on 32 random calibration windows. On-board predictions are bit-exact vs desktop TFLite.

---

## 6. Pre-Flash Checklist

Before flashing any new model, parse the compiled `.tflite` flatbuffer and confirm:

```python
from tensorflow.lite.python.schema_py_generated import Model
mdl = Model.GetRootAsModel(open("model_edgetpu.tflite", "rb").read(), 0)
sg = mdl.Subgraphs(0)
codes = [(mdl.OperatorCodes(i).BuiltinCode(),
          mdl.OperatorCodes(i).CustomCode().decode()
          if mdl.OperatorCodes(i).CustomCode() else None)
         for i in range(mdl.OperatorCodesLength())]
ops = []
for j in range(sg.OperatorsLength()):
    c = codes[sg.Operators(j).OpcodeIndex()]
    ops.append(f"custom:{c[1]}" if c[1] else f"builtin:{c[0]}")
print(ops)  # must be ['custom:edgetpu-custom-op']
```

If the list contains **any builtin op**, the model will hang. Either restructure the architecture or move unmapped ops off-device.

Also check: `edgetpu_compiler` log "On-chip memory used for caching model parameters" must be **> 35 KiB** (safe margin; confirmed threshold ≈ 30–35 KiB).

---

## 7. Repository Layout

```
coral_deployment/
├── README.md                  ← this file
│
├── python/                     ← host-side Python tooling
│   ├── export_tflite.py        ← main PTQ export: PyTorch checkpoint → int8 TFLite
│   ├── keras_models.py         ← Keras architecture mirrors of PyTorch students
│   ├── export_eval_folds.py    ← cross-fold: export → edgetpu compile → eval
│   ├── export_tiny_pad64.py    ← zero-pad fix for TinyStudent
│   ├── build_dummy_arch.py     ← bisection tool (documents the hang root-cause)
│   ├── eval_tflite.py          ← standalone int8 tflite evaluation
│   ├── serial_har_uart.py      ← host serial harness (sends 'S'/'I', reads RESULT)
│   ├── Dockerfile.edgetpu      ← Docker image with edgetpu_compiler
│   ├── export_eval_folds.sh    ← convenience wrapper for export_eval_folds.py
│   ├── flash_test_fold.sh      ← convenience wrapper for flash + serial test
│   └── README.md
│
├── firmware/                   ← Cortex-M7 firmware (builds against coralmicro SDK)
│   ├── CMakeLists.txt          ← examples-level; add_subdirectory for each target
│   ├── har_uart/               ← shared source (all targets include this)
│   │   ├── har_uart.cc         ← main firmware: DWT profiling, 'S'/'I' commands
│   │   └── CMakeLists.txt      ← base (har_uart target, default small ADL fold0)
│   ├── har_uart_small_adl_kd/
│   ├── har_uart_resnet_adl_kd/
│   ├── har_uart_tiny_pad64_adl_kd/
│   ├── har_uart_small_wisdm_kd/
│   ├── har_uart_resnet_wisdm_kd/
│   └── har_uart_tiny_pad64_wisdm_kd/
│       └── CMakeLists.txt      ← each sets HAR_MODEL_PATH, HAR_SAMPLE_PATH, HAR_NUM_CLASSES
│
├── models/
│   ├── adl_kd/
│   │   ├── small_7fold/        ← small_scratch_fold{0..6}_{int8,int8_edgetpu}.tflite
│   │   ├── resnet_7fold/       ← resnet_scratch_fold{0..6}_{int8,int8_edgetpu}.tflite
│   │   └── tiny_pad64/         ← tiny_pad64_fold0_{int8,int8_edgetpu}.tflite
│   └── wisdm_kd/
│       ├── small_5fold/        ← small_scratch_fold{0..4}_{int8,int8_edgetpu}.tflite
│       ├── resnet_5fold/       ← resnet_scratch_fold{0..4}_{int8,int8_edgetpu}.tflite
│       └── tiny_pad64/         ← tiny_pad64_fold0_{int8,int8_edgetpu}.tflite
│
└── reports/
    ├── coral_profiling.csv                    ← per-stage DWT cycles + µs + energy
    ├── wisdm_subjectwise_coral_int8.csv       ← per-subject F1 (34/46 WISDM subjects)
    ├── distill_small_..._adl_..._tflite_eval.csv
    ├── distill_resnet_..._adl_..._tflite_eval.csv
    ├── distill_tiny_..._adl_..._tflite_eval.csv
    ├── distill_small_..._wisdm_..._tflite_eval.csv
    ├── distill_resnet_..._wisdm_..._tflite_eval.csv
    └── distill_tiny_..._wisdm_..._tflite_eval.csv
```

---

## 8. Build and Flash Instructions

### Prerequisites
- Cloned Coral Micro SDK at `student/coral/coralmicro/` (this folder contains only the firmware sources, not the full SDK)
- `cmake`, `arm-none-eabi-gcc`, `riscv-none-elf-gcc` installed
- Docker running with `coral-edgetpu-compiler` image (for re-exporting models)
- `ssl_env` conda environment with TensorFlow, PyTorch (`/opt/anaconda3/envs/ssl_env/`)

### Build a firmware target
```bash
cd student/coral/coralmicro
# First time or after adding a new target:
cmake . -B build
make -C build har_uart_small_adl_kd -j$(sysctl -n hw.logicalcpu)
```

**Important:** after adding a new `add_subdirectory(...)` to `firmware/CMakeLists.txt`, always run `cmake .` in `build/` before `make` — `make` alone reports "No rule to make target".

### Flash
```bash
cd student/coral/coralmicro
/opt/anaconda3/bin/python scripts/flashtool.py -e har_uart_small_adl_kd
# Wait for board to re-enumerate: ls /dev/cu.usbmodem*
```

### Test on board (send packaged sample, read profiling output)
```bash
cd student/coral
/opt/anaconda3/envs/ssl_env/bin/python serial_har_uart.py \
  --port /dev/cu.usbmodem<NNN> --packaged-sample --timeout-s 30
```
Expected output:
```
RESULT pred=<id> q=<q0,...> scale=<s> zero=<z> us=<invoke_us>
PROFILE capture_cyc=... capture_us=... pre_cyc=... pre_us=... invoke_cyc=... invoke_us=... decode_cyc=... decode_us=... total_cyc=... total_us=...
```

### Re-export and re-compile models (if checkpoints change)
```bash
# ADL small, all 7 folds:
/opt/anaconda3/envs/ssl_env/bin/python student/coral/export_eval_folds.py \
  --model small --cfg-str distill_small_teacherresnetv1_sai8x_trraw_aug_cv-loso_val-m1-fbf2_T2.0_a0.5_seed42_04-06-2026_15-34-46_adl_offline_aug_kd \
  --data-root data/adl_30hz_clean --num-classes 5 --input-scale ai8x \
  --out-dir student/coral/models_adl_kd_7fold

# WISDM tiny (pad64), fold 0 only:
/opt/anaconda3/envs/ssl_env/bin/python student/coral/export_tiny_pad64.py \
  --checkpoint student/checkpoints/<tiny_wisdm_fold0_group0.pt> \
  --data-root data/wisdm_30hz_clean --num-classes 18 --input-scale raw \
  --out-dir student/coral/models_wisdm_kd_tiny_pad64
```

---

## 9. Firmware Protocol

The firmware (`har_uart.cc`) speaks over USB-CDC:

| Command | Description |
|---------|-------------|
| `S` | Run the sample bundled in LittleFS; emits `RESULT` + `PROFILE` lines |
| `I` + `<N bytes raw int8>` | Stream a custom input window (N = input tensor bytes) |

Compile-time defines (set per CMakeLists.txt target):

| Define | Default | Purpose |
|--------|---------|---------|
| `HAR_MODEL_PATH` | `/models/har_small_scratch_fold0_edgetpu.tflite` | Model to load from LittleFS |
| `HAR_SAMPLE_PATH` | `/models/har_tiny_scratch_fold0_sample0_int8.bin` | Packaged sample for 'S' command |
| `HAR_NUM_CLASSES` | `5` | Number of output classes |

The DWT cycle counter (`CoreDebug→DEMCR`, `DWT→CYCCNT`) measures per-stage cycles. Sanity check: `cycles / us ≈ 791 MHz ≈ 800 MHz` (within 1%).

---

## 10. Known Gotchas

1. **`%llu` in printf:** newlib-nano on Coral Micro does not support 64-bit `long long` format specifiers. Always cast timestamps to `unsigned long` and use `%lu`.

2. **Board recovery after hang:** A hung Invoke wedges the board. `flashtool.py` will fail with "Unable to find device in SDP mode". Recovery: unplug USB, replug — or hold the **User** button, tap **Reset**, then release User. A soft reset does NOT recover this.

3. **cmake reconfigure required:** Adding a new `add_subdirectory()` and running `make` without first running `cmake .` produces "No rule to make target". Always `cmake .` first after CMakeLists changes.

4. **WISDM input layout:** WISDM uses `input_scale=raw`. The input tensor shape is `(1, 1, 300, 3)` — do NOT transpose the axes (the `preprocess_raw` function transposes to channel-first for PyTorch but `to_keras_input` then re-transposes for the Keras/TFLite layout). The on-device sample bin must be generated as `round(raw_window / in_scale)` in `(1,1,300,3)` row-major order.

5. **WISDM model naming:** The exported filenames follow the "scratch" naming convention from the original pipeline (e.g. `small_scratch_fold0_int8.tflite`) even though these are KD-trained checkpoints. This is a known misnomer; do not confuse with the actual scratch-trained baselines.
