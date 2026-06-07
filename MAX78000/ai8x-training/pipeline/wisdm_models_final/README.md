# WISDM Final ai8x/MAX78000 Pipeline

This directory ports the WISDM raw-input KD checkpoints to ai8x, runs QAT, emits YAML, quantizes to q8, evaluates, and synthesizes MAX78000 UART projects.

Defaults:

- Folds: `0 1 2 3 4`
- Dataset entries: `wisdm_fold0` ... `wisdm_fold4`
- Classes: 18
- Input range: raw `[-1.5, 1.5]` mapped to ai8x normalized tensors
- Port compensation: `FIRST_CONV_SCALE=1.5`
- Selection: `SELECT_BEST_BY=val_loss`
- Recipes: `RECIPE=qat60` gives 60 epochs at `1e-4`; `RECIPE=minqat` gives 3 epochs at `1e-5`

## Run One Model

From the cloned ai8x-training working root:

```bash
MODEL=tiny RECIPE=qat60 bash pipeline/wisdm_models_final/01_port_qat_generate_yaml.sh
MODEL=tiny RECIPE=qat60 bash pipeline/wisdm_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh
```

The stage scripts infer `TRAIN_ROOT` from the cloned `ai8x-training` working
copy and expect `Training` to be a sibling directory of that working copy.
Override `TRAIN_ROOT`, `SYNTH_ROOT`, or `SRC_CKPT_ROOT` if your local layout
differs.

Stage 1 creates a generated YAML and seeds:

```text
pipeline/wisdm_models_final/yaml_fixed/har-wisdm-final-tiny.yaml
```

Inspect that fixed YAML before stage 2, especially for ResNet. Stage 2 creates recipe-specific deploy YAMLs and artifacts, so `qat60` and `minqat` do not overwrite each other.

## Smoke Test Fold 0

```bash
MODEL=tiny RECIPE=qat60 FOLDS_LIST=0 bash pipeline/wisdm_models_final/01_port_qat_generate_yaml.sh
MODEL=tiny RECIPE=qat60 FOLDS_LIST=0 bash pipeline/wisdm_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh
```

## Conservative 3-Epoch QAT

```bash
MODEL=tiny RECIPE=minqat bash pipeline/wisdm_models_final/01_port_qat_generate_yaml.sh
MODEL=tiny RECIPE=minqat bash pipeline/wisdm_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh
```

Run the same commands with `MODEL=small` and `MODEL=resnet`.

## Compare F1

After stage 2 has produced q8 checkpoints:

```bash
python pipeline/wisdm_models_final/evaluate_fold_f1.py \
  --recipe qat60 \
  --stages float qat q8

python pipeline/wisdm_models_final/evaluate_fold_f1.py \
  --recipe minqat \
  --stages float qat q8
```

Results are written under:

```text
pipeline/wisdm_models_final/results/fold_f1_qat60
pipeline/wisdm_models_final/results/fold_f1_minqat
```

The evaluator writes both held-out-group and subject-wise views:

```text
wisdm_fold_f1_per_fold.csv
wisdm_fold_f1_summary.csv
wisdm_subject_f1_per_subject_fold.csv
wisdm_subject_f1_unique_subject_means.csv
wisdm_subject_f1_summary.csv
```

For UART host-side printing with WISDM class names, use the copied sender with:

```bash
python send_har_tiny_uart_sample.py --label-set wisdm --port /dev/cu.usbmodemXXXX --sample sample_wisdm_fold0.npy
```
