# Run Index

All CSV files in this directory, their exact experimental settings, and their mean F1 scores.

**Naming ambiguity:** `distill_{model}_T{T}_a{alpha}_{timestamp}.csv` does NOT encode
augmentation. When two files share the same model/T/alpha, the **older timestamp = WITH
augmentation**, the **newer timestamp = NO augmentation**. This index is the ground truth.

---

## From-scratch baselines

| File | Model | Augmentation | Mean F1 ± SD |
|---|---|---|---|
| `from_scratch_tiny_27-04-2026_20-05-49.csv`   | TinyStudent   | **yes** | 0.628 ± 0.145 |
| `from_scratch_small_27-04-2026_18-33-52.csv`  | SmallStudent  | **yes** | 0.671 ± 0.092 |
| `from_scratch_resnet_27-04-2026_20-45-04.csv` | ResNetStudent | **yes** | 0.711 ± 0.142 |

| `from_scratch_resnet_28-04-2026_14-28-40.csv` | ResNetStudent | **no**  | 0.807 ± 0.097 |
| `from_scratch_small_28-04-2026_15-00-32.csv`  | SmallStudent  | **no**  | 0.788 ± 0.134 |
| `from_scratch_tiny_28-04-2026_15-24-23.csv`   | TinyStudent   | **no**  | 0.831 ± 0.128 — **beats paper (0.829), CE only** |

---

## Distillation — WITH augmentation (first grid, Apr 27–28 early AM)

Student trained on augmented samples; teacher logits cached on original un-augmented samples.
This mismatch caused KD to fail. See student/README.md §6.4.

| File | Model | T | α | Mean F1 ± SD |
|---|---|---|---|---|
| `distill_small_T4.0_a0.5_27-04-2026_23-21-53.csv`  | SmallStudent  | 4.0 | 0.5 | 0.505 ± 0.244 |
| `distill_small_T2.0_a0.3_27-04-2026_23-54-21.csv`  | SmallStudent  | 2.0 | 0.3 | 0.657 ± 0.140 |
| `distill_small_T2.0_a0.5_28-04-2026_00-23-49.csv`  | SmallStudent  | 2.0 | 0.5 | 0.673 ± 0.134 |
| `distill_resnet_T2.0_a0.5_28-04-2026_01-08-44.csv` | ResNetStudent | 2.0 | 0.5 | 0.674 ± 0.167 |
| `distill_resnet_T2.0_a0.3_28-04-2026_01-39-29.csv` | ResNetStudent | 2.0 | 0.3 | 0.671 ± 0.076 |
| `distill_resnet_T4.0_a0.5_28-04-2026_02-06-58.csv` | ResNetStudent | 4.0 | 0.5 | 0.560 ± 0.162 |
| `distill_tiny_T2.0_a0.5_28-04-2026_02-25-51.csv`   | TinyStudent   | 2.0 | 0.5 | 0.581 ± 0.137 |
| `distill_tiny_T2.0_a0.3_28-04-2026_02-59-58.csv`   | TinyStudent   | 2.0 | 0.3 | 0.549 ± 0.144 |
| `distill_tiny_T4.0_a0.5_28-04-2026_03-33-32.csv`   | TinyStudent   | 4.0 | 0.5 | 0.432 ± 0.175 |

---

## Distillation — NO augmentation (second grid, Apr 28 mid-AM)

Student and teacher both see original un-augmented samples. Mismatch eliminated.
Paper beaten: ResNetStudent 0.837 > paper 0.829. See student/README.md §6.5–6.6.

| File | Model | T | α | Mean F1 ± SD | Notes |
|---|---|---|---|---|---|
| `distill_small_T2.0_a0.5_28-04-2026_07-42-50.csv`  | SmallStudent  | 2.0 | 0.5 | 0.817 ± 0.122 | |
| `distill_small_T2.0_a0.3_28-04-2026_08-09-22.csv`  | SmallStudent  | 2.0 | 0.3 | 0.776 ± 0.118 | |
| `distill_small_T4.0_a0.5_28-04-2026_08-38-08.csv`  | SmallStudent  | 4.0 | 0.5 | 0.820 ± 0.125 | best Small |
| `distill_resnet_T4.0_a0.5_28-04-2026_10-11-10.csv` | ResNetStudent | 4.0 | 0.5 | 0.821 ± 0.133 | |
| `distill_resnet_T2.0_a0.5_28-04-2026_10-40-18.csv` | ResNetStudent | 2.0 | 0.5 | 0.795 ± 0.114 | |
| `distill_resnet_T2.0_a0.3_28-04-2026_11-06-34.csv` | ResNetStudent | 2.0 | 0.3 | 0.837 ± 0.125 | **best overall — beats paper** |
| `distill_tiny_T4.0_a0.5_28-04-2026_11-45-41.csv`   | TinyStudent   | 4.0 | 0.5 | 0.786 ± 0.111 | |
| `distill_tiny_T2.0_a0.5_28-04-2026_12-25-24.csv`   | TinyStudent   | 2.0 | 0.5 | 0.819 ± 0.081 | best Tiny — tightest SD in grid |
| `distill_tiny_T2.0_a0.3_28-04-2026_13-03-19.csv`   | TinyStudent   | 2.0 | 0.3 | 0.793 ± 0.117 | |

---

## Distillation — ONLINE consistent augmentation (Apr 30)

Teacher loaded for the entire fold and run on every batch on the *same* augmented sample
the student sees. Tests whether the augmentation/teacher-mismatch was the dominant
KD-with-aug failure mode (it wasn't — only ~25% of the gap recovered). See
student/README.md §6.8. Filename prefix `distillonline_` distinguishes from offline runs.

| File | Model | T | α | Mean F1 ± SD | Notes |
|---|---|---|---|---|---|
| `distillonline_resnet_T2.0_a0.3_30-04-2026_12-54-52.csv` | ResNetStudent | 2.0 | 0.3 | 0.710 ± 0.140 | mirrors best NOAUG (T,α); recovered ~24% of NOAUG gap |
| `distillonline_small_T4.0_a0.5_30-04-2026_13-39-04.csv`  | SmallStudent  | 4.0 | 0.5 | 0.593 ± 0.087 | mirrors best NOAUG (T,α); recovered ~28% of NOAUG gap |
| `distillonline_tiny_T2.0_a0.5_30-04-2026_14-17-47.csv`   | TinyStudent   | 2.0 | 0.5 | 0.577 ± 0.188 | mirrors best NOAUG (T,α); recovered 0% of NOAUG gap |

---

## Multi-seed validation (Apr 30 – May 1)

Three additional seeds (1, 2, 3) for the six best single-seed configurations: from-scratch NOAUG and best-(T,α) KD NOAUG for each of the three architectures. Outputs in `reports/multiseed/seed{1,2,3}/`. See `student/README.md` §6.9 for the full multi-seed analysis.

Best (T, α) per architecture (mirrors §6.6 single-seed): tiny T=2.0 α=0.5, small T=4.0 α=0.5, resnet T=2.0 α=0.3.

### Seed 1 (`reports/multiseed/seed1/`)

| File | Type | Model | Mean F1 ± SD |
|---|---|---|---|
| `from_scratch_tiny_30-04-2026_15-44-49.csv`        | scratch NOAUG | TinyStudent   | 0.759 |
| `from_scratch_small_30-04-2026_16-31-42.csv`       | scratch NOAUG | SmallStudent  | 0.756 |
| `from_scratch_resnet_30-04-2026_17-08-04.csv`      | scratch NOAUG | ResNetStudent | 0.838 |
| `distill_tiny_T2.0_a0.5_30-04-2026_17-46-23.csv`   | KD NOAUG      | TinyStudent   | 0.763 |
| `distill_small_T4.0_a0.5_30-04-2026_18-29-47.csv`  | KD NOAUG      | SmallStudent  | 0.801 |
| `distill_resnet_T2.0_a0.3_30-04-2026_23-42-45.csv` | KD NOAUG      | ResNetStudent | 0.795 |

### Seed 2 (`reports/multiseed/seed2/`)

| File | Type | Model | Mean F1 ± SD |
|---|---|---|---|
| `from_scratch_tiny_01-05-2026_00-21-08.csv`        | scratch NOAUG | TinyStudent   | 0.729 |
| `from_scratch_small_01-05-2026_01-37-06.csv`       | scratch NOAUG | SmallStudent  | 0.776 |
| `from_scratch_resnet_01-05-2026_02-06-19.csv`      | scratch NOAUG | ResNetStudent | 0.828 |
| `distill_tiny_T2.0_a0.5_01-05-2026_02-36-02.csv`   | KD NOAUG      | TinyStudent   | 0.806 |
| `distill_small_T4.0_a0.5_01-05-2026_03-15-16.csv`  | KD NOAUG      | SmallStudent  | 0.866 |
| `distill_resnet_T2.0_a0.3_01-05-2026_03-44-13.csv` | KD NOAUG      | ResNetStudent | 0.817 |

### Seed 3 (`reports/multiseed/seed3/`)

| File | Type | Model | Mean F1 ± SD |
|---|---|---|---|
| `from_scratch_tiny_01-05-2026_04-10-26.csv`        | scratch NOAUG | TinyStudent   | 0.816 |
| `from_scratch_small_01-05-2026_04-50-20.csv`       | scratch NOAUG | SmallStudent  | 0.844 |
| `from_scratch_resnet_01-05-2026_05-18-08.csv`      | scratch NOAUG | ResNetStudent | 0.754 |
| `distill_tiny_T2.0_a0.5_01-05-2026_05-42-04.csv`   | KD NOAUG      | TinyStudent   | 0.818 |
| `distill_small_T4.0_a0.5_01-05-2026_06-17-51.csv`  | KD NOAUG      | SmallStudent  | 0.789 |
| `distill_resnet_T2.0_a0.3_01-05-2026_06-44-40.csv` | KD NOAUG      | ResNetStudent | 0.817 |

### 4-seed aggregate (seeds 42, 1, 2, 3)

| Configuration | 4-seed mean | SD across seeds | Pooled within-fold SD |
|---|---:|---:|---:|
| Tiny scratch NOAUG | 0.784 | 0.048 | 0.135 |
| Small scratch NOAUG | 0.791 | 0.038 | 0.145 |
| ResNet scratch NOAUG | 0.807 | 0.037 | 0.110 |
| Tiny KD NOAUG T=2 α=0.5 | 0.801 | 0.027 | 0.109 |
| **Small KD NOAUG T=4 α=0.5** | **0.819** | 0.034 | 0.124 |
| **ResNet KD NOAUG T=2 α=0.3** | **0.816** | **0.017** | 0.116 |

The seed=42 run is the file in `reports/` with timestamp 28-04-2026 (top-level, NOT in `multiseed/`). All four seeds are aggregated in §6.9 of `student/README.md`.

---

## Planned / in-progress

| Experiment | Command | Status |
|---|---|---|
| from_scratch NOAUG (3 archs) | `python -m student.train_from_scratch --model {tiny,small,resnet} --no-augmentation --patience 15` | ✅ done |
| online consistent-aug KD (3 archs) | `python -m student.train_distill_onlineaug --model {resnet,small,tiny} ...` | ✅ done — see §6.8 |
| Multi-seed validation (3 seeds × 6 configs) | seeds {1,2,3} for both scratch NOAUG and KD NOAUG | ✅ done — see §6.9 |
| TTA eval on chosen ResNet KD NOAUG seed (2 or 3) | post-training eval script | pending — highest priority |
| distill resnet NOAUG T=4 α=0.3 | `python -m student.train_distill --model resnet --T 4.0 --alpha 0.3 --no-augmentation --patience 15` | idle-time only |
| distill tiny NOAUG T=4 α=0.3   | `python -m student.train_distill --model tiny  --T 4.0 --alpha 0.3 --no-augmentation --patience 15` | idle-time only |
| Selective aug grid (jitter / time-warp / magnitude) | requires datautils edit + multi-seed | idle-time only |
