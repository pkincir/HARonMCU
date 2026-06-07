# Final ADL MAX78000 Models

This directory is the source of truth for the final ADL model deployment
artifacts generated from:

```text
./Training/student/checkpoints/distill_pelin_adl
```

The source set contains `tiny`, `small`, and `resnet` checkpoints for LOSO folds
`0..6`. The scripts default to `MODEL=tiny`.

Paths are submission-relative by default. The stage scripts infer
`TRAIN_ROOT` from the cloned `ai8x-training` working copy and expect `Training`
to be a sibling directory of that working copy. Override `TRAIN_ROOT`,
`SYNTH_ROOT`, or `SRC_CKPT_ROOT` if your local layout differs.

## Stage 1: Port, QAT, YAML Candidate

```bash
MODEL=tiny bash pipeline/adl_models_final/01_port_qat_generate_yaml.sh
```

This ports each `.pt` checkpoint into ai8x format, runs warm-start QAT with
`policies/qat_policy_har_warmstart.yaml`, and generates a candidate YAML from
fold 0.

The source checkpoint names contain `sai8x`, so `--first-conv-scale 1.0` is used.

## YAML Gate

The canonical fixed YAML is:

```text
pipeline/adl_models_final/yaml_fixed/har-adl-final-<model>.yaml
```

For these known HAR architectures, stage 1 seeds this from the previous manual
deployment fixes:

```text
har_tiny_scratch_fold0.yaml
har_small_scratch_fold0.yaml
har_resnet_scratch_fold0.yaml
```

Inspect the generated YAML and the fixed YAML before running stage 2.

## Stage 2: Quantize, Evaluate, Synthesize

```bash
MODEL=tiny bash pipeline/adl_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh
```

This creates per-fold YAMLs, quantizes to q8, evaluates with `train.py -8`,
saves KAT samples, runs `ai8xize.py`, and prepares UART-driven demo projects.

Generated projects are written under:

```text
pipeline/adl_models_final/synthed_net/
```

## Useful Overrides

Run only fold 0:

```bash
MODEL=tiny FOLDS_LIST=0 bash pipeline/adl_models_final/01_port_qat_generate_yaml.sh
MODEL=tiny FOLDS_LIST=0 bash pipeline/adl_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh
```

Force retraining:

```bash
MODEL=tiny FORCE_TRAINING=1 bash pipeline/adl_models_final/01_port_qat_generate_yaml.sh
```

Change QAT length:

```bash
MODEL=tiny EPOCHS=20 bash pipeline/adl_models_final/01_port_qat_generate_yaml.sh
```

## Subject-Wise F1 Evaluation

Compare the original PyTorch float32 distillation checkpoints against the final
q8 ai8x checkpoints:

```bash
python pipeline/adl_models_final/evaluate_subject_f1.py --models tiny small resnet
```

This writes:

```text
pipeline/adl_models_final/results/subject_f1/adl_subject_f1_per_fold.csv
pipeline/adl_models_final/results/subject_f1/adl_subject_f1_summary.csv
pipeline/adl_models_final/results/subject_f1/adl_subject_f1_table.md
```

Include Post-QAT checkpoints too:

```bash
python pipeline/adl_models_final/evaluate_subject_f1.py \
  --models tiny small resnet \
  --stages float qat q8
```
