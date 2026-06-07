# Human Activity Recognition on MAX78000 and Coral

Course project for **Machine Learning on Microcontrollers - Spring 2026**.

**Authors:** Pelin Kincir (pkincir@ethz.ch), Berkay Sekeroglu
(bsekeroglu@ethz.ch) - Group 3

**Presented:** 08.06.2026

This repository is the submission package for our project. Paths below are
written relative to the repository root, `.`.

The project trains compact human-activity-recognition (HAR) student networks,
evaluates them against SSL/HARNet-style teachers, and deploys selected models to
MAX78000 and Coral Micro targets.

Our work builds on the paper
[Self-supervised learning for Human Activity Recognition Using 700,000 Person-days of Wearable Data](https://arxiv.org/abs/2206.02909)
and includes/adapts training scripts from
[OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables).
This repository is not the official implementation of that paper.


## Important files of consideration

### Student & teacher models
- `./Training/student/models.py` — the three MAX78000-compatible students (tiny/small/resnet), written to obey the accelerator's conv/pool/residual constraints.
- `./Training/student/teachers.py` — teacher architectures used as distillation sources.
- `./MAX78000/ai8x-training/models/ai85net-har.py` — ai8x (QAT-ready) ports of the students, for MAX78000 quantization & synthesis.
- `./coral_deployment/python/keras_models.py` — Keras re-implementations of the students for the TFLite/Edge-TPU path.

### Data preprocessing (datasets we used)
- `./Training/data_parsing/make_wisdm.py` — WISDM → windowed `X/Y/pid`.
- `./Training/data_parsing/make_ADL.py` — ADL → windowed `X/Y/pid`.

### Training from scratch (baseline)
- `./Training/student/train_from_scratch.py` — student from scratch (LOSO, class-weighted CE); the lower bound KD must beat.
- `./Training/student/train_from_scratch_newval.py` — same, with the updated subject-wise validation split used for the final numbers.

### Knowledge distillation (KD)
- `./Training/student/train_distill.py` — **offline** soft-label KD (teacher logits cached per fold; KD loss with T/α).
- `./Training/student/train_distill_onlineaug.py` — **online** KD ablation (teacher runs on the same augmented batch as the student).

### Teacher (SSL/HARNet reproduction)
- `./Training/student/train_teacher_ssl_mtl.py` — SSL multi-task pretraining for the teacher encoders. (not presented in detail but explored as a future direction)
- `./Training/downstream_teacher_finetune.py` — teacher fine-tune/eval (our reproduced HARNet10 ≈.794/.791).
- `./Training/downstream_task_evaluation.py` — upstream downstream fine-tune/eval path (baseline teacher). (cloned and edited from ssl-wearables github)

### Evaluation (subject-wise F1 tables in the slides)
- `./Training/student/evaluate_wisdm_kd_subjectwise.py` — WISDM KD students, subject-wise macro-F1.
- `./Training/student/evaluate_adl_kd_pretrained_subjectwise.py` — ADL KD students, subject-wise macro-F1.
- `./Training/student/evaluate_teacher_subjectwise.py` — teacher subject-wise macro-F1.
- `./Training/student/plot_distill_curves.py`, `./Training/student/plot_from_scratch_curves.py` — training-curve figures.

### MAX78000 deployment (ai8x: QAT → quantize → synthesize → on-device)
- `./MAX78000/ai8x-training/pipeline/adl_models_final/01_port_qat_generate_yaml.sh` — load distilled checkpoint into ai8x, QAT, generate network YAML.
- `./MAX78000/ai8x-training/pipeline/adl_models_final/02_after_yaml_fix_quantize_eval_synthesize.sh` — int8 quantize + evaluate + synthesize C code.
- `./MAX78000/ai8x-training/pipeline/adl_models_final/common.sh` — shared paths/config.
- `./MAX78000/ai8x-training/pipeline/adl_models_final/yaml_fixed/har-adl-final-{tiny,small,resnet}.yaml` — the hand-fixed network/hardware-mapping YAMLs actually deployed.
- `./MAX78000/ai8x-training/pipeline/adl_models_final/evaluate_subject_f1.py` — subject-wise F1 for the post-QAT MAX78000 models.
- `./demo-max78000/` — self-contained MAX78000 ADL live replay demo: host sender, replay samples, and synthesized minqat tiny/small/resnet projects for folds 0-6.
- `./demo-max78000/README.md` — demo-specific Python dependencies, flashing requirements, and troubleshooting commands.

### Coral deployment (PyTorch → Keras → TFLite-PTQ → Edge-TPU → on-device)
- `./coral_deployment/python/export_tflite.py` — PyTorch students → Keras → int8 TFLite.
- `./coral_deployment/python/export_tiny_pad64.py` — the 64-channel-padded `tiny` variant for the Edge TPU.
- `./coral_deployment/python/Dockerfile.edgetpu` — Edge-TPU compiler environment.
- `./coral_deployment/python/eval_tflite.py` — int8 TFLite accuracy on the held-out fold.
- `./coral_deployment/python/export_eval_folds.py` / `.sh` — export + evaluate all folds.
- `./coral_deployment/firmware/har_uart/har_uart.cc` — Coral Micro firmware: Edge-TPU inference + UART protocol + on-chip cycle timing.
- `./coral_deployment/python/serial_har_uart.py`, `flash_test_fold.sh` — host UART driver + flash/test helper.

### Result artifacts (numbers behind the slides)
- `./Training/reports/run_index.md` — index of experiment runs.
- `./Training/reports/wisdm_teacher_scratch_patience_comparison_table3_style.csv` — Table-3-style teacher reproduction.
- `./coral_deployment/reports/coral_profiling.csv` — Coral latency/energy/MAC-cycle profiling.
- `./coral_deployment/reports/wisdm_subjectwise_coral_int8.csv` + `*_tflite_eval.csv` — Coral int8 accuracy.
- `./Training/student/checkpoints/` — selected student checkpoints (`.pt`) + per-run `*_args.json` / `*_history.csv`.

### Final knowledge-distillation checkpoints
- `./Training/student/checkpoints/kd_final/` — the final float32 KD student weights used for deployment, one `.pt` per (model × fold), grouped by dataset:
  - `wisdm/` — WISDM (subject-wise 5-fold) KD students: tiny / small / resnet (15 `.pt`)
  - `adl/` — ADL (LOSO 7-fold) KD students: tiny / small / resnet (21 `.pt`)

  These are the weights exported to ai8x (MAX78000) and TFLite (Coral) for on-device deployment. Reproducible subject-wise evaluation runs against `./Training/student/checkpoints/` (which carries the matching `*_args.json` fold metadata); to evaluate these weights directly, copy the corresponding `*_args.json` next to each `.pt`.


## MAX78000 ADL Live Replay Demo

The standalone demo is under `./demo-max78000/`. It does not require the old
absolute `pipeline/...` paths: the sender, samples, and synthesized projects are
all referenced relative to `demo-max78000`.

The bundle contains ADL minqat projects for all deployed MAX78000 models:
`tiny`, `small`, and `resnet`, each with folds `0...6`. The fold-button UI lets
you choose a replay sample in the terminal, click a fold button to flash that
fold, and watch the 10 s replay window and live model predictions.

Required local tools for flashing:

- MAX78000 board connected over USB/UART.
- Maxim/Analog Devices MSDK installed locally.
- `MAXIM_PATH` set to the MSDK root.
- GNU Arm Embedded toolchain on `PATH`, including `arm-none-eabi-gcc` and
  `arm-none-eabi-size`.
- OpenOCD on `PATH`.
- `make` on `PATH`.
- Python packages from `demo-max78000/requirements-demo.txt`.

From the submission root, install Python dependencies in your chosen environment:

```bash
python -m pip install -r demo-max78000/requirements-demo.txt
```

If `MAXIM_PATH` is not already exported:

```bash
export MAXIM_PATH=/path/to/MaximSDK
```

Optional flash smoke test for one project:

```bash
cd demo-max78000/synthed_net/har-adl-final-tiny-fold0/har-adl-final-tiny-fold0
make
make flash.openocd
cd ../../../..
```

Run the fold-button replay demo:

```bash
cd demo-max78000
PORT=/dev/cu.usbmodem102 MODEL=tiny ./run_replay_demo.sh
```

Other ADL models use the same command with a different `MODEL`:

```bash
PORT=/dev/cu.usbmodem102 MODEL=small ./run_replay_demo.sh
PORT=/dev/cu.usbmodem102 MODEL=resnet ./run_replay_demo.sh
```

Equivalent direct command, without the helper script:

```bash
cd demo-max78000
python send_har_tiny_uart_sample.py \
  --port /dev/cu.usbmodem102 \
  --label-set adl \
  --replay-live \
  --plot-live \
  --fold-buttons \
  --fold-model tiny \
  --fold-count 7
```

For a hardware-free check of the replay/sample path logic:

```bash
cd demo-max78000
python send_har_tiny_uart_sample.py --replay-live --dry-run --plot-live --fold-buttons
```

## Relation to OxWearables/ssl-wearables

The `./Training` folder is based on the public
[OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)
repository, which accompanies the SSL-HAR paper above.

From that repository, we used the following pieces as the training/evaluation
foundation:

- `./Training/sslearning/`: model, data-loading, transformation, scoring, and
  utility code used by the SSL/HARNet training and fine-tuning pipeline.
- `./Training/conf/`: Hydra configuration files for datasets, models,
  dataloaders, SSL tasks, augmentation, and downstream evaluation.
- `./Training/data_parsing/`: dataset preprocessing scripts and label mappings
  for ADL, WISDM, Capture-24, REALWORLD, Opportunity, PAMAP2, and related
  wearable HAR datasets.
- `./Training/mtl.py`: multi-task SSL pretraining entry point.
- `./Training/train_ae.py` and `./Training/train_simclr.py`: alternative SSL
  pretraining entry points included from the original project.
- `./Training/downstream_task_evaluation.py`: downstream fine-tuning and
  evaluation pipeline used as the baseline teacher/HARNet evaluation path.
- `./Training/model_check_point/mtl_best.mdl`: pretrained SSL checkpoint used
  by the HARNet-style teacher pipeline where applicable.
- `./Training/req.txt` and `./Training/pyproject.toml`: environment/package
  references inherited from the SSL training code.

Our project-specific training additions are mainly under:

- `./Training/student/`: compact MAX78000-compatible student models, from-scratch
  training, knowledge distillation, teacher wrappers, evaluation scripts, and
  plotting utilities.
- `./Training/downstream_teacher_finetune.py`: teacher fine-tuning/evaluation
  extensions used in later experiments.
- `./Training/reports/`, `./Training/outputs/`, and
  `./Training/student/checkpoints/`: result tables, logs, metadata, and selected
  checkpoints used to reproduce reported numbers.

Deployment-specific artifacts are outside the original SSL repository:

- `./MAX78000/`: ai8x/MAX78000 QAT, quantization, YAML, synthesis, and
  on-device artifacts.
- `./coral_deployment/`: Coral/TFLite/EdgeTPU export, evaluation, UART test
  scripts, firmware snippets, compiled models, and profiling outputs.

## Dataset Download And Placement

Datasets are not included in this submission. Please use the official
OxWearables dataset instructions and links:

- Upstream repository:
  [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)
- Processed dataset archive referenced by that README:
  [Zenodo record 6574265](https://zenodo.org/record/6574265#.YovCMi8w1qs)

Place downloaded processed benchmark datasets under:

```text
./Training/data/downstream/<dataset_name>/
  X.npy
  Y.npy
  pid.npy
```

For example, experiments in this submission expect datasets such as:

```text
./Training/data/downstream/adl_30hz_clean/
  X.npy
  Y.npy
  pid.npy

./Training/data/downstream/wisdm_30hz_clean/
  X.npy
  Y.npy
  pid.npy
```

If reproducing SSL pretraining rather than only downstream training/evaluation,
place SSL data using the upstream layout:

```text
./Training/data/ssl/ssl_capture_24/
  data/
    train/
      *.npy
      file_list.csv
    test/
      *.npy
  logs/
    models/
```

The placeholder directories `./Training/data/downstream` and
`./Training/data/ssl` are intentionally empty in this submission.
