# Training

This folder contains the training, fine-tuning, knowledge-distillation, and
evaluation code used for the project **Human Activity Recognition on MAX78000
and Coral**.

It is part of the course-project submission for **Machine Learning on
Microcontrollers - Spring 2026**. Paths below are written relative to the
repository root, `.`.

## Upstream SSL-HAR Foundation

This folder builds on code from
[OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables), the
repository accompanying
[Self-supervised learning for Human Activity Recognition Using 700,000 Person-days of Wearable Data](https://arxiv.org/abs/2206.02909).

This submission is not the official implementation of that paper. We use the
upstream repository as the SSL/HARNet training and evaluation foundation, then
add compact student models, knowledge distillation, and deployment-oriented
experiments for MAX78000 and Coral.

## Upstream Code Used Here

The following parts are inherited from, or closely follow, the OxWearables
repository:

- `./Training/sslearning/`: model definitions, data loading, data
  transformations, metrics, plotting helpers, and training utilities.
- `./Training/conf/`: Hydra configurations for datasets, models, dataloaders,
  SSL tasks, augmentation, and downstream evaluation.
- `./Training/data_parsing/`: preprocessing scripts and label mappings for the
  public wearable HAR datasets.
- `./Training/mtl.py`: multi-task SSL pretraining entry point.
- `./Training/train_ae.py` and `./Training/train_simclr.py`: additional SSL
  training entry points.
- `./Training/downstream_task_evaluation.py`: downstream fine-tuning and
  evaluation pipeline used for HARNet-style teacher experiments.
- `./Training/model_check_point/mtl_best.mdl`: pretrained SSL checkpoint used by
  the HARNet-style teacher pipeline where applicable.
- `./Training/req.txt` and `./Training/pyproject.toml`: environment/package
  references from the training code.

## Project-Specific Additions

Our project-specific code is mainly under:

- `./Training/student/models.py`: compact student architectures used for
  microcontroller deployment experiments.
- `./Training/student/train_from_scratch.py`: from-scratch student training.
- `./Training/student/train_distill.py`: offline knowledge distillation from
  teacher checkpoints/logits into compact students.
- `./Training/student/train_distill_onlineaug.py`: online KD where the teacher
  evaluates the same augmented samples as the student.
- `./Training/student/teachers.py`: teacher model wrappers used by the student
  pipeline.
- `./Training/student/evaluate_*.py`: evaluation scripts for teacher/student
  comparisons.
- `./Training/student/plot_*.py`: training-curve plotting scripts.
- `./Training/downstream_teacher_finetune.py`: teacher fine-tuning/evaluation
  extension used in later experiments.

Generated outputs and result artifacts are kept in:

- `./Training/reports/`: CSV/JSON/Markdown result tables and summaries.
- `./Training/outputs/`: Hydra output folders and run logs.
- `./Training/student/checkpoints/`: selected checkpoints, histories, and
  argument metadata for student experiments.
- `./Training/student/plots/`: generated training/evaluation plots.

## Dataset Placement

Datasets are not included in this submission. Follow the upstream
OxWearables/ssl-wearables dataset instructions and the processed dataset archive
linked from that README:

- [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)
- [Zenodo processed datasets](https://zenodo.org/record/6574265#.YovCMi8w1qs)

Place processed downstream datasets under:

```text
./Training/data/downstream/<dataset_name>/
  X.npy
  Y.npy
  pid.npy
```

Examples used by this project include:

```text
./Training/data/downstream/adl_30hz_clean/
./Training/data/downstream/wisdm_30hz_clean/
```

For SSL pretraining, use the upstream layout:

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

The directories `./Training/data/downstream` and `./Training/data/ssl` are
placeholders for locally downloaded data.

## Typical Entry Points

Run commands should be launched from `./Training` unless stated otherwise.

From-scratch compact student training:

```bash
python -m student.train_from_scratch --model tiny --input-scale ai8x --no-augmentation
```

Knowledge distillation:

```bash
python -m student.train_distill --model tiny --student-input-scale ai8x --teacher-input-scale raw
```

Teacher/downstream evaluation using the upstream-style pipeline:

```bash
python downstream_task_evaluation.py data=custom_10s report_root=PATH2REPORT evaluation.flip_net_path=PATH2WEIGHT data.data_root=PATH2DATA is_dist=True evaluation=all
```

The exact commands used for final runs are documented in the run metadata,
history CSVs, and report files in `./Training/reports`,
`./Training/outputs`, and `./Training/student/checkpoints`.
