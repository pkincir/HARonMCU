# Student Networks for MAX78000 — Results & Knowledge-Distillation Handoff

**Project:** Distill the SSL-pretrained HARNet10 teacher (UK-Biobank 100k, all 3 SSL tasks) into a compact student network that fits on the **MAX78000 Feather** CNN accelerator.

**Status of this folder:**
- ✅ Three student architectures designed and validated against MAX78000 hardware constraints
- ✅ From-scratch baselines, AUG and NOAUG, all 3 architectures (§4)
- ✅ Offline distillation script (`train_distill.py`); online-aug variant (`train_distill_onlineaug.py`) for the mismatch control experiment
- ✅ Augmented offline KD grid (3 × 3); NOAUG offline KD grid (3 × 3); from-scratch NOAUG control; online consistent-aug KD on best (T, α) per arch — see §6.4–6.8
- ✅ **Multi-seed validation completed** — 4 seeds × 6 conditions (3 archs × {scratch NOAUG, KD NOAUG best (T,α)}) = 24 LOSO runs × 7 folds. See §6.9.
- ✅ **Final deployment-aligned ai8x/fixed-validation rerun completed** — 3 scratch + 3 KD runs, all no augmentation, LOSO test subjects, fixed validation subject `m1` with `f2` fallback. See §0.1.
- 📊 **Final single-seed course-project result vs paper (0.829 ± 0.101):**
  - Best mean: **SmallStudent scratch ai8x NOAUG = 0.844 ± 0.103** across LOSO folds.
  - Best pooled top-1: **ResNetStudent scratch ai8x NOAUG = 90.9%**.
  - Best compression/performance tradeoff: **TinyStudent scratch ai8x NOAUG = 0.825 ± 0.099** (9K params).
  - In the final ai8x/fixed-validation setup, **scratch beats KD for all three models**.
- ⚠️ **Historical multi-seed KD result remains useful context:** old raw-scale/old-validation 4-seed KD reached Small 0.819 ± 0.034 and ResNet 0.816 ± 0.017. Those runs are now archived and are not the final deployment-aligned result.
- ⚠️ **Earlier single-seed raw-scale numbers were optimistic or setup-dependent:** Tiny scratch 0.831 and ResNet KD 0.837 came from the old validation/input-scale setup.
- ⚠️ **Augmentation findings (multi-seed-stable):** removing `RandomSwitchAxis + RotationAxis` is the dominant lever. Online consistent-aug KD recovers only ~25% of the NOAUG gap (§6.8). Augmentation harms the signal itself; mismatch was secondary.
- ⚠️ **KD's role in the final rerun:** KD is valid and close, but no longer the winner under `ai8x` student scaling and fixed validation. It trails scratch by 0.014–0.029 mean F1.
- ⏭️ **Next:** (1) carry **SmallStudent scratch ai8x NOAUG** forward as the main float result; (2) optionally keep ResNet scratch for pooled-accuracy/QAT comparison; (3) start the QAT/MAX78000 path from scratch checkpoints before exploring second-pass KD recipes.

This document is self-contained for the KD work.

---

## 0. Current Run Convention

The HARNet10 teacher checkpoints in `../*tmp_fold*.pt` were intentionally left in
place because KD still needs them.

For the current course-project runs, keep fresh outputs in `student/checkpoints/`
and `reports/`. New run names include the model, input scale, augmentation mode,
validation policy, seed, timestamp, optional `--run-label`, and fold/test
subject. Per-fold outputs now include richer history CSVs, predictions CSVs,
confusion matrices, and `*_args.json` metadata sidecars.

Recommended active split policy:

- Outer test split: LOSO, so every subject is the test subject in exactly one
  fold.
- Validation split: fixed subject `m1` whenever possible, with fallback `f2`
  when `m1` is the test subject.
- This keeps the test subject as the main changing variable across folds while
  avoiding the loss of the largest subject `f1` to validation.

---

## 0.1 Final Deployment-Aligned Results

These are the current course-project results after switching to deployment-aligned
student input scaling (`--input-scale ai8x` / `--student-input-scale ai8x`),
fixed validation subject `m1` with fallback `f2`, and no augmentation. All
numbers below are single-seed (`seed=42`) LOSO means across the seven held-out
test subjects.

### Final Scoreboard

| Setup | Tiny | Small | ResNet |
|---|---:|---:|---:|
| Scratch ai8x NOAUG fixed-val | `0.825 ± 0.099` | **`0.844 ± 0.103`** | `0.831 ± 0.124` |
| KD ai8x-student/raw-teacher NOAUG fixed-val | `0.796 ± 0.118` | `0.824 ± 0.119` | `0.818 ± 0.119` |

Speed-oriented follow-up:

| Setup | Params | Mean F1 | Mean top-1 | Notes |
|---|---:|---:|---:|---|
| FastStudent scratch ai8x NOAUG fixed-val | 19,557 | `0.793 ± 0.098` | 0.853 | Aggressive early downsampling; intended to challenge inference cycles, not peak F1. |

In this final setup, from-scratch training beats KD for every architecture:

| Model | Scratch F1 | KD F1 | KD - Scratch |
|---|---:|---:|---:|
| Tiny | 0.825 | 0.796 | `-0.029` |
| Small | 0.844 | 0.824 | `-0.020` |
| ResNet | 0.831 | 0.818 | `-0.014` |

### Accuracy Summary

| Setup | Fold-mean top-1 | Pooled top-1 | Pooled macro F1 |
|---|---:|---:|---:|
| Tiny scratch | 0.881 | 0.879 | 0.852 |
| Small scratch | 0.890 | 0.887 | 0.861 |
| ResNet scratch | **0.900** | **0.909** | **0.888** |
| Tiny KD | 0.860 | 0.852 | 0.812 |
| Small KD | 0.885 | 0.882 | 0.849 |
| ResNet KD | 0.889 | 0.890 | 0.865 |

### Per-Subject F1

Scratch:

| Subject | Tiny | Small | ResNet |
|---|---:|---:|---:|
| f1 | 0.802 | 0.850 | **0.884** |
| f2 | **0.695** | 0.639 | 0.633 |
| f3 | 0.801 | **0.970** | 0.702 |
| m1 | 0.852 | 0.814 | **0.916** |
| m2 | 0.729 | **0.848** | 0.797 |
| m3 | **0.969** | 0.891 | 0.952 |
| m4 | 0.924 | 0.899 | **0.935** |

KD:

| Subject | Tiny | Small | ResNet |
|---|---:|---:|---:|
| f1 | 0.739 | 0.825 | **0.862** |
| f2 | **0.691** | 0.640 | 0.667 |
| f3 | 0.661 | **0.862** | 0.690 |
| m1 | **0.935** | 0.821 | 0.825 |
| m2 | **0.735** | 0.707 | 0.759 |
| m3 | 0.952 | **0.969** | **0.969** |
| m4 | 0.858 | 0.946 | **0.951** |

### Comparison To Archived Raw-Scale Results

| Setup | New F1 | Old seed-42 raw/old-val | Delta | Old 4-seed mean | Delta |
|---|---:|---:|---:|---:|---:|
| Tiny scratch | 0.825 | 0.831 | -0.006 | 0.784 | +0.041 |
| Small scratch | 0.844 | 0.788 | +0.056 | 0.791 | +0.053 |
| ResNet scratch | 0.831 | 0.807 | +0.024 | 0.807 | +0.024 |
| Tiny KD | 0.796 | 0.819 | -0.023 | 0.801 | -0.005 |
| Small KD | 0.824 | 0.820 | +0.005 | 0.819 | +0.005 |
| ResNet KD | 0.818 | 0.837 | -0.019 | 0.816 | +0.002 |

### Current Interpretation

The final deployment-aligned result changes the headline. KD remains a valid
and informative ablation, but the winning recipe is now simply:

```bash
python -m student.train_from_scratch --model small \
  --input-scale ai8x \
  --no-augmentation \
  --patience 15 \
  --val-policy fixed-subject \
  --val-subject m1 \
  --val-fallback-subject f2 \
  --run-label m1val_ai8x_noaug
```

This gives **SmallStudent scratch = 0.844 ± 0.103**, above the paper's reported
0.829 ± 0.101 while using only 74K parameters and MAX78000-compatible layers.
For deployment, Tiny scratch remains the strongest compression story
(`0.825 ± 0.099`, 9K params), while ResNet scratch has the best pooled top-1
accuracy (90.9%).

The archived KD/multi-seed story is still useful for explaining the research
path, but it should be presented as historical context rather than the final
model choice.

## 1. The three student architectures

All three live in [`models.py`](models.py) and obey the **MAX78000 hard rules**:

- `Conv1d` only, kernel length 1–9, stride 1, **zero padding only**, `groups=1`
- Activations: **ReLU only** (no GELU, sigmoid, tanh, etc.)
- Downsampling via `MaxPool1d` / `AvgPool1d` (kernel 1–16, stride 1–16)
- Skip connections: element-wise add (no concat)
- Channels capped at 64 to avoid the >64-channel weight-memory penalty
- Final `Linear` ≤ 1024 in / 1024 out
- BatchNorm is fine during training (folded into weights at QAT/quantize time)

### Topology — input shape `(batch, 3, 300)`

All three share the same `300 → 150 → 30 → 6 → 1` temporal downsampling schedule, so they are directly comparable. Differences are width and whether residual blocks are used.

| Model | Params | Int8 weight memory | Max intermediate tensor | Description |
|---|---|---|---|---|
| **TinyStudent**   | 9,333  |  8.9 KiB / 432 KiB | 4.7 KiB / 32 KiB | One conv per stage, narrow (16→32→32→32) |
| **FastStudent**   | 19,557 | 18.8 KiB / 432 KiB | 9.4 KiB / 32 KiB | Speed-oriented: one full-resolution conv, then aggressive early downsampling (300→60→12→1) |
| **SmallStudent**  | 74,277 | 71.8 KiB / 432 KiB | 9.4 KiB / 32 KiB | Two convs per stage, wider (32→64→64→64) |
| **ResNetStudent** | 75,493 | 72.8 KiB / 432 KiB | 9.4 KiB / 32 KiB | Same widths as Small + `StudentResBlock` (identity skip + add) at each stage |

All three comfortably fit the **432 KiB weight budget** and the **32 KiB per-tensor budget**.

### Loading any of them

```python
from student.models import build_student, audit

model = build_student("small", num_classes=5)   # or "tiny" / "resnet"
audit(model)   # prints param count + budget check + layer trace
```

---

## 2. Input / output contract

Match the data pipeline used by the teacher exactly so a distilled student is compatible with the saved teacher checkpoints.

### Input

Raw ADL data lives at `../data/adl_30hz_clean/`:

| File | Shape | Dtype | Notes |
|---|---|---|---|
| `X.npy`   | (635, 300, 3) | float64 | `[-1.5, 1.5]` g, 10 s window @ 30 Hz, tri-axial accelerometer |
| `Y.npy`   | (635,)        | str     | 5 classes: `climb_stairs`, `drink_glass`, `getup_bed`, `pour_water`, `walk` |
| `pid.npy` | (635,)        | str     | 7 subjects: `f1, f2, f3, m1, m2, m3, m4` |

Opportunity/OPPO can now be used with the same trainer by pointing
`--data-root` at `../dataset/downstream/oppo_33hz_w10_o5`:

| File | Shape | Dtype | Notes |
|---|---|---|---|
| `X.npy`   | (3882, 330, 3) | float64 | `[-3, 3]` g, 10 s window @ 33 Hz, tri-axial accelerometer |
| `Y.npy`   | (3882,)        | int64   | 4 locomotion classes, encoded as `1, 2, 3, 4` before label encoding |
| `pid.npy` | (3882,)        | int64   | 4 subjects: `1, 2, 3, 4` |

The paper uses held-one-subject-out evaluation for Opportunity because it has
fewer than 10 subjects. `train_from_scratch.py` therefore keeps the same LOSO
outer loop for OPPO as for ADL.

**Default pre-processing applied before feeding to the model (`--input-scale raw`):**

```python
X = X.astype("f4")                # float64 -> float32
X = np.transpose(X, (0, 2, 1))    # (N, 300, 3) -> (N, 3, 300)
Y = preprocessing.LabelEncoder().fit_transform(Y_raw).astype(np.int64)
```

This `raw` input scale is the historical experiment definition and is the one
expected by the existing HARNet10 teacher checkpoints. It keeps input values in
roughly `[-1.5, 1.5]` g.

For MAX78000 deployment-aligned from-scratch runs, the student scripts also
support `--input-scale ai8x`, which matches the ai8x-training float path used
before QAT. The scaling range defaults to ±1.5 g for ADL and ±3.0 g for OPPO
when `--dataset-name oppo` is used or inferred from `--data-root`:

```python
X = X.astype("f4")
X = np.transpose(X, (0, 2, 1))
X = (X + input_range_g) / (2 * input_range_g)
X = np.clip(X, 0.0, 1.0)
X = np.round((X - 0.5) * 256.0)
X = np.clip(X, -128.0, 127.0) / 128.0
```

This mirrors `ai8x-training/datasets/adl.py` followed by `ai8x.normalize` in
float mode. When a checkpoint is trained with `--input-scale ai8x`, port it to
ai8x with `port_har_checkpoint.py --first-conv-scale 1.0`. Historical raw-scale
checkpoints still need the existing `--first-conv-scale 1.5` compensation when
ported for QAT.

For KD, the student and teacher can now use separate input scales. The existing
HARNet10 teacher checkpoints expect raw transposed samples, so deployment-aligned
KD should use `--student-input-scale ai8x --teacher-input-scale raw`. This lets
the cached teacher logits remain correct while the student learns the same
numeric distribution used by the ai8x/QAT/MAX78000 pipeline.

### Output

`(batch, num_classes)` — raw **logits**, not softmax. Both teacher and student emit logits; softmax is computed inside the loss function (and on-device at deployment, in software on the Cortex-M4).

---

## 3. Teacher checkpoints (pretrained, fine-tuned on ADL)

The teacher is HARNet10 fine-tuned on ADL with leave-one-subject-out CV, producing **7 separate teacher checkpoints** — one per held-out subject:

```
ssl-wearables/27-04-2026_18:05:49tmp_fold0.pt   (subject f1 held out as test)
ssl-wearables/27-04-2026_18:05:49tmp_fold1.pt   (subject f2 held out)
ssl-wearables/27-04-2026_18:05:49tmp_fold2.pt   (subject f3 held out)
ssl-wearables/27-04-2026_18:05:49tmp_fold3.pt   (subject m1 held out)
ssl-wearables/27-04-2026_18:05:49tmp_fold4.pt   (subject m2 held out)
ssl-wearables/27-04-2026_18:05:49tmp_fold5.pt   (subject m3 held out)
ssl-wearables/27-04-2026_18:05:49tmp_fold6.pt   (subject m4 held out)
```

(7 files, ~44 MB each. Subject ordering follows `sklearn.model_selection.LeaveOneGroupOut` — alphabetical group label.)

Each is a `state_dict` for `Resnet(is_eva=True, resnet_version=1, epoch_len=10, output_size=5)` from [`../sslearning/models/accNet.py`](../sslearning/models/accNet.py).

> **Why 7 teachers and not one?** LOSO's training set is different per fold — the teacher for fold 3 has never seen subject `m1`, so we cannot use it to label `m1` data. **Use the matching fold's teacher when generating soft labels for that fold's training data**, otherwise the test subject leaks into training.

### Loading a teacher

```python
import torch
from sslearning.models.accNet import Resnet

def load_teacher(ckpt_path, num_classes=5, device="mps"):
    model = Resnet(output_size=num_classes, is_eva=True,
                   resnet_version=1, epoch_len=10)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False  # frozen teacher
    return model
```

### Teacher's measured ADL F1 (target ceiling)

Source: `../reports/adl_all_100k_-1_1.csv`. Paper reports 0.829 ± 0.101 for the same setup; ours is within ~0.5σ.

| Fold | Held-out subject | Teacher F1 |
|---|---|---|
| 0 | f1 | 0.835 |
| 1 | f2 | 0.725 |
| 2 | f3 | 0.752 |
| 3 | m1 | 0.719 |
| 4 | m2 | 0.750 |
| 5 | m3 | 0.965 |
| 6 | m4 | 0.793 |
| | **Mean ± SD** | **0.791 ± 0.080** |

---

## 4. From-scratch baseline results (no SSL, no distillation)

Two from-scratch conditions were run: with the standard `RandomSwitchAxis` + `RotationAxis` augmentation, and without augmentation. **The difference is large — see §6.7 for the full attribution analysis.** The NOAUG runs alone beat the paper, which makes augmentation removal the single most impactful finding in this project.

Adam, lr=1e-3, weight_decay=1e-4, batch_size=50, class-weighted CE loss. EarlyStopping patience=10 (AUG) / 15 (NOAUG), max 200 epochs.

### 4.1 With augmentation (first baseline)

Source CSVs: `reports/from_scratch_{tiny,small,resnet}_27-04-2026_*.csv`

| Fold | Held-out | Tiny | Small | ResNet | Teacher |
|---:|:---:|---:|---:|---:|---:|
| 0 | f1 | 0.569 | 0.683 | **0.837** | 0.835 |
| 1 | f2 | 0.346 | **0.641** | 0.515 | 0.725 |
| 2 | f3 | 0.710 | **0.798** | 0.797 | 0.752 |
| 3 | m1 | **0.770** | 0.578 | 0.649 | 0.719 |
| 4 | m2 | **0.704** | 0.577 | 0.534 | 0.750 |
| 5 | m3 | 0.580 | 0.790 | **0.824** | 0.965 |
| 6 | m4 | 0.719 | 0.632 | **0.820** | 0.793 |
| | **Mean** | 0.628 | 0.671 | **0.711** | 0.791 |
| | **SD** | 0.145 | 0.092 | 0.142 | 0.087 |

### 4.2 Without augmentation (control, `--no-augmentation --patience 15`)

Source CSVs: `reports/from_scratch_{tiny,small,resnet}_28-04-2026_*.csv`

| Fold | Held-out | Tiny | Small | ResNet | Teacher |
|---:|:---:|---:|---:|---:|---:|
| 0 | f1 | 0.801 | 0.615 | 0.815 | 0.835 |
| 1 | f2 | 0.594 | 0.588 | 0.602 | 0.725 |
| 2 | f3 | 0.797 | 0.814 | **0.864** | 0.752 |
| 3 | m1 | 0.799 | **0.848** | 0.814 | 0.719 |
| 4 | m2 | 0.907 | 0.826 | 0.825 | 0.750 |
| 5 | m3 | 0.952 | 0.886 | 0.908 | 0.965 |
| 6 | m4 | **0.967** | 0.940 | 0.824 | 0.793 |
| | **Mean** | **0.831** | 0.788 | 0.807 | 0.791 |
| | **SD** | 0.128 | 0.134 | 0.097 | 0.087 |

**Bold** = best within row across students. TinyStudent 0.831 beats the paper (0.829) with CE loss only.

### 4.3 Headline comparison (single-seed; see §6.9 for multi-seed corrections)

| Model | Params | AUG scratch | NOAUG scratch | Δ from removing aug | Paper / Teacher |
|---|---:|---:|---:|---:|---|
| TinyStudent   |  9,333 | 0.628 ± 0.145 | 0.831 ± 0.128 | **+0.203** | paper 0.829 |
| SmallStudent  | 74,277 | 0.671 ± 0.092 | 0.788 ± 0.134 | +0.117 | teacher 0.791 |
| ResNetStudent | 75,493 | 0.711 ± 0.142 | 0.807 ± 0.097 | +0.097 | teacher 0.791 |
| Teacher       | 10.5 M | — | 0.791 ± 0.087 | — | paper 0.829 |

> **Multi-seed correction (§6.9):** the headline TinyStudent NOAUG = 0.831 number was specific to seed=42 and drops to **0.784 ± 0.048** averaged across 4 seeds. The augmentation-removal effect (+0.10 to +0.20) holds, but the "9K beats paper from scratch" framing does not. The paper-comparison story now centers on KD-NOAUG configurations validated across multiple seeds.

`RandomSwitchAxis + RotationAxis` augmentation is **harmful** on this dataset at ~300 training samples per fold. See §5 and §6.7 for the explanation.

---

## 5. Discussion / commentary on the baselines

### Architecture comparison (AUG scratch only)

This section covers the augmented from-scratch runs as the initial baseline. The NOAUG runs (§4.2) changed the picture substantially — read §6.7 for the full revised interpretation.

- **ResNet wins the AUG mean (0.711)** but has high per-fold variance (SD 0.142). Skip connections help on easier folds (f1, f3, m3, m4 all >0.79) but hurt on harder folds where the residual path amplifies spurious patterns (f2 at 0.515, m2 at 0.534). With ~270 training samples and a 5-way classifier, the residual path has enough capacity to memorize subject-specific noise.
- **Small is the most consistent AUG model** (SD 0.092). Two convs per stage without residuals: enough capacity to fit, not enough plasticity to overfit.
- **Tiny collapses with augmentation** (f2 at 0.346, near chance for 5 classes). Axis-switching destroys the discriminative axis patterns that a 9K model depends on. Without augmentation (§4.2), Tiny reaches 0.831 — the single best result in the entire project.

### Per-subject patterns

- **Structurally hard for everyone: f2** (all models ≤0.725 in every condition). The teacher itself only scores 0.725 on f2. f2's activity patterns are sufficiently different from the 6 training subjects that no recipe has broken through this ceiling — likely a dataset-level distribution shift.
- **m3 is the teacher's strongest fold (0.965).** NOAUG scratch models already reach 0.908–0.952 on m3 without any teacher. This suggests the teacher's advantage on m3 is at least partly recoverable by simply removing augmentation's interference — the patterns are learnable from 300 samples if they are not scrambled.
- **f1:** ResNet AUG scratch matches the teacher exactly (0.837 vs 0.835). NOAUG scratch maintains this (0.815). KD does not add much on f1 — no headroom.

### What the augmented baselines imply for distillation (now known to be incomplete)

> **Note:** The following bullets were written before the NOAUG control experiment (§6.7). They turned out to be largely wrong — augmentation was the dominant problem, not capacity or SSL-transfer limitations. They are kept here for historical context.

- ~~Don't expect uniform F1 lift~~ — NOAUG scratch closes most gaps uniformly.
- ~~Tiny's capacity ceiling limits distillation gain~~ — Tiny scratch NOAUG = 0.831, better than KD NOAUG. Capacity was fine; augmentation was the bottleneck.
- ~~m3 is where distillation should pay off the most (SSL prior)~~ — NOAUG scratch already reaches 0.952 on m3 for Tiny, without any teacher. The SSL prior advantage on m3 is smaller than initially thought.
- **Class imbalance is real.** The class-weighted CE applied to the hard-label CE term should be kept. This conclusion still stands.

---

## 6. Knowledge distillation recipe

### Strategy: offline distillation

The implemented approach pre-computes teacher logits **once per fold** before student training begins, rather than running the teacher on every batch every epoch (online distillation). The teacher model is freed from memory after the precomputation step.

**Why offline?**
- Teacher (10.5 M params) is ~140× larger than the student. Online distillation would run the teacher ~5,000–6,000 times across all folds and epochs, for zero benefit on a fixed training set.
- Decouples teacher inference from student training — the teacher is loaded once, logits are cached as a `(N_train, 5)` float32 tensor, then the teacher is deleted.
- The student DataLoader then serves `(augmented_sample, hard_label, teacher_logit)` tuples; no teacher is present during training.

**Augmentation note:** `RandomSwitchAxis` / `RotationAxis` are applied to the student's input but the cached teacher logits were computed on the original un-augmented samples. This mismatch is harmful in KD — but the more fundamental finding (§6.7) is that the augmentation itself hurts classification on this 300-sample dataset, regardless of KD. Use `--no-augmentation` for all distillation runs. Consistent-augmentation KD (Option B in §6.5) remains an option but is lower priority given that NOAUG from-scratch already beats the paper.

**Val loss** uses CE only (no KD). This keeps early stopping teacher-free and the val curve directly comparable to from-scratch baselines.

### Loss

```
L = α · T² · KL_div(log_softmax(student / T), softmax(teacher_cached / T))
  + (1 − α) · CrossEntropy_weighted(student, hard_labels)
```

The `T²` factor compensates for the gradient-magnitude reduction caused by temperature scaling — essential for the soft-label term to have meaningful gradient scale.

| Hyperparameter | Default | Notes |
|---|---|---|
| `T` (temperature) | 4.0 | Higher → softer distributions, more inter-class info. Try 2, 4, 8. |
| `α` (soft weight) | 0.5 | Balance teacher mimicry vs. hard-label accuracy. Try 0.3, 0.5, 0.7. |
| Learning rate     | 1e-3 | Same as from-scratch. |
| Optimizer         | Adam, weight_decay=1e-4 | Same as from-scratch. |
| Patience          | 10 | EarlyStopping on val CE loss. |
| Class weights     | Inverse frequency | Applied to the hard-label CE term only. |

### Implementation overview

```
train_distill.py
  ├── DistillDataset          # Dataset returning (augmented_x, y, teacher_logit)
  ├── precompute_teacher_logits(teacher, X_tr, device, batch_size)
  │     → runs teacher once, returns (N, C) float32 numpy array
  ├── distillation_loss(s_logits, t_logits, labels, weights, T, alpha)
  │     → returns (total, kd_scalar, ce_scalar)  — split for history logging
  └── per-fold loop:
        1. load teacher checkpoint for this fold
        2. precompute_teacher_logits on X_tr  ← one forward pass, no grad
        3. del teacher                        ← free ~44 MB
        4. build DistillDataset(X_tr, Y_tr, teacher_logits)
        5. train student (reads logits from DataLoader, zero teacher overhead)
        6. reload best-epoch weights → evaluate on test subject
```

### Output files

```
student/checkpoints/distill_<model>_<student-scale>_teacher-<teacher-scale>_noaug_val-<...>_seed<seed>_<ts>_fold<k>_<subject>.pt
student/checkpoints/distill_<model>_<...>_fold<k>_<subject>_history.csv
student/checkpoints/distill_<model>_<...>_fold<k>_<subject>_predictions.csv
student/checkpoints/distill_<model>_<...>_fold<k>_<subject>_confusion.json
student/checkpoints/distill_<model>_<...>_fold<k>_<subject>_args.json
reports/distill_<model>_<student-scale>_teacher-<teacher-scale>_noaug_val-<...>_seed<seed>_<ts>.csv
reports/distill_<model>_<student-scale>_teacher-<teacher-scale>_noaug_val-<...>_seed<seed>_<ts>_args.json
```

History CSVs include training loss, KD/CE loss for distillation, validation
loss/accuracy/balanced accuracy/F1, and test loss/accuracy/balanced accuracy/F1
at every epoch. Report CSVs include the test subject, validation subject, train
subjects, split sizes, best epoch, top-1 accuracy, balanced accuracy, precision,
recall, F1, and kappa.

### Running distillation

```bash
# from ssl-wearables/, with ssl_env active

# Recommended first run — SmallStudent at default hyperparameters
python -m student.train_distill --model small

# ResNetStudent
python -m student.train_distill --model resnet

# Hyperparameter sweep examples
python -m student.train_distill --model small --T 2.0 --alpha 0.3
python -m student.train_distill --model small --T 8.0 --alpha 0.7
```

All other flags (`--lr`, `--batch-size`, `--patience`, `--num-epoch`, `--num-workers`, `--no-augmentation`, `--device`) are identical to `train_from_scratch.py`.

### Comparing results

```bash
# Quick F1 summary across all distillation runs
for f in reports/distill_*.csv; do
  echo "=== $f ==="
  python -c "
import pandas as pd
df = pd.read_csv('$f')
print(f'  Mean F1: {df.f1.mean():.4f} ± {df.f1.std():.4f}')
print(f'  Per-fold: {[round(x, 3) for x in df.f1]}')"
done
```

### Results

12 distillation runs completed: 3 architectures × 3 (T, α) settings.

**Settings tested:**

| Setting | T | α | Notes |
|---|---:|---:|---|
| A | 2.0 | 0.3 | Lower KD weight; more reliance on hard labels |
| B | 2.0 | 0.5 | Balanced (becomes the per-architecture winner) |
| C | 4.0 | 0.5 | Higher temperature; tests sensitivity to logit smoothing |

#### Per-fold F1 — full table

| Run | f1 | f2 | f3 | m1 | m2 | m3 | m4 | **Mean** | SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher (HARNet10 fine-tuned) | 0.835 | 0.725 | 0.752 | 0.719 | 0.750 | 0.965 | 0.793 | 0.791 | 0.080 |
| from_scratch tiny | 0.569 | 0.346 | 0.710 | 0.770 | 0.704 | 0.580 | 0.719 | 0.628 | 0.145 |
| distill tiny T=2 α=0.3 | 0.550 | 0.255 | 0.568 | 0.655 | 0.588 | 0.704 | 0.522 | 0.549 | 0.144 |
| **distill tiny T=2 α=0.5** | 0.484 | 0.330 | 0.640 | 0.701 | 0.692 | 0.671 | 0.550 | **0.581** | 0.137 |
| distill tiny T=4 α=0.5 | 0.378 | 0.166 | 0.337 | 0.450 | 0.527 | 0.431 | 0.736 | 0.432 | 0.175 |
| from_scratch small | 0.683 | 0.641 | 0.798 | 0.578 | 0.577 | 0.790 | 0.632 | 0.671 | 0.092 |
| distill small T=2 α=0.3 | 0.540 | 0.550 | 0.847 | 0.467 | 0.681 | 0.765 | 0.751 | 0.657 | 0.140 |
| **distill small T=2 α=0.5** | 0.678 | 0.565 | *0.947* | 0.546 | 0.702 | 0.617 | 0.658 | **0.673** | 0.134 |
| distill small T=4 α=0.5 | 0.058 | 0.318 | 0.722 | 0.461 | 0.690 | 0.682 | 0.602 | 0.505 | 0.244 |
| from_scratch resnet | *0.837* | 0.515 | *0.797* | 0.649 | 0.534 | 0.824 | *0.820* | **0.711** | 0.142 |
| distill resnet T=2 α=0.3 | 0.568 | *0.760* | 0.631 | 0.608 | 0.651 | 0.756 | 0.724 | 0.671 | 0.076 |
| **distill resnet T=2 α=0.5** | 0.625 | 0.459 | 0.643 | 0.531 | *0.913* | 0.877 | 0.668 | 0.674 | 0.167 |
| distill resnet T=4 α=0.5 | 0.548 | 0.267 | *0.795* | 0.486 | 0.563 | 0.647 | 0.616 | 0.560 | 0.162 |

Bolded row = best mean per architecture. *Italic* cells = student F1 ≥ teacher F1 on that subject.

#### Headline summary (best distill setting per architecture)

| Architecture | from_scratch | best distill (T=2, α=0.5) | Δ mean | Δ SD |
|---|---:|---:|---:|---:|
| TinyStudent   | 0.628 ± 0.145 | 0.581 ± 0.137 | **−0.047** | −0.008 |
| SmallStudent  | 0.671 ± 0.092 | 0.673 ± 0.134 | **+0.002** | +0.042 (worse) |
| ResNetStudent | 0.711 ± 0.142 | 0.674 ± 0.167 | **−0.037** | +0.025 (worse) |

#### Findings (augmented distillation only — see §6.5 for the full picture)

> **Update:** §6.5 shows that findings 1 and 2 below were caused by an augmentation/teacher-logit mismatch, not by fundamental limitations of KD on this dataset. Read §6.5 immediately after this section.

**1. With augmentation, distillation does not improve mean F1.** The best per-architecture distill setting (T=2, α=0.5) ties or trails its from-scratch baseline. SmallStudent's variance increases dramatically (SD 0.092 → 0.134).

**2. With augmentation, T=4 collapses universally.** Mean ΔF1: tiny −0.196, small −0.166, resnet −0.150. SmallStudent fold 0 collapsed to F1 = 0.058. *This finding is entirely reversed by §6.5 — T=4 without augmentation is the best setting.*

**3. Where distillation helped** (augmented, consistent across architectures):
- **Subject m2**: ResNetStudent ΔF1 = +0.379, SmallStudent ΔF1 = +0.125. Soft-label regularization unlocked a better minimum than CE alone on this subject even with the mismatch.
- **Subject f3** for SmallStudent: ΔF1 = +0.149, F1 = 0.947 — these gains survived the augmentation noise, suggesting the teacher's signal for this subject is robust to axis perturbation.

**4. Where distillation hurt** (augmented): f1, f2, m1, m4 all showed negative ΔF1 across architectures. ResNetStudent on f1 dropped from 0.837 to 0.625. These folds were hit hardest by the mismatch.

**5. The §5 m3 prediction was wrong.** The teacher's F1 *on the held-out test subject* does not predict whether the soft labels from *that fold's teacher* will help on training samples for other subjects. The causal chain was broken.

#### Why augmented distillation failed — original diagnosis (partially wrong, see §6.5)

**1. ~~Sample size~~** — *Refuted by §6.5.* The same ~300 training samples produce 0.820 with a clean KD signal. Sample size was not the bottleneck.

**2. Augmentation/teacher mismatch** — **Confirmed as the primary cause** by §6.5. The offline cached logits and the augmented student inputs referred to different versions of each sample, injecting adversarial noise into the KD gradient — especially damaging at high T.

**3. ~~The teacher's advantage is its SSL prior, not its classification skill~~** — *Refuted by §6.5.* The SSL prior *does* transfer through soft labels when applied consistently. Transfer works; it was being poisoned by the mismatch.

**4. Class-weighted CE vs. uncalibrated teacher logits** — Remains a possible minor contributor, but clearly not dominant.

#### What this implies for next steps

The augmented distillation conclusion ("KD is a wash") was premature. §6.5 shows a clean path to 0.820 with SmallStudent alone. See §6.5 and §7 for the updated forward plan.

### 6.5 No-augmentation investigation — the mismatch hypothesis confirmed

**Motivation.** §6.4 listed augmentation/teacher-logit mismatch as the most actionable failure candidate. In offline KD, teacher logits are precomputed on un-augmented samples and cached. If the student then trains on *augmented* versions of those samples, it is asked to match a logit that was computed on a different input — the KD gradient is corrupted. To isolate this effect, SmallStudent was retrained with `--no-augmentation --patience 15` across the same 3 (T, α) settings. Everything else was identical.

**Result: the hypothesis is confirmed, and the gain is far larger than expected.**

#### Full SmallStudent comparison (aug vs. no-aug)

| Run | f1 | f2 | f3 | m1 | m2 | m3 | m4 | **Mean** | SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 0.835 | 0.725 | 0.752 | 0.719 | 0.750 | 0.965 | 0.793 | 0.791 | 0.087 |
| from_scratch small (aug) | 0.683 | 0.641 | 0.798 | 0.578 | 0.577 | 0.790 | 0.632 | 0.671 | 0.092 |
| AUG T=2 α=0.3 | 0.540 | 0.550 | 0.847 | 0.467 | 0.681 | 0.765 | 0.751 | 0.657 | 0.140 |
| AUG T=2 α=0.5 | 0.678 | 0.565 | 0.947 | 0.546 | 0.702 | 0.617 | 0.658 | 0.673 | 0.134 |
| AUG T=4 α=0.5 | 0.058 | 0.318 | 0.722 | 0.461 | 0.690 | 0.682 | 0.602 | 0.505 | 0.244 |
| **NOAUG T=2 α=0.3** | 0.747 | 0.665 | 0.742 | 0.617 | 0.871 | 0.949 | 0.843 | **0.776** | 0.118 |
| **NOAUG T=2 α=0.5** | 0.887 | 0.693 | 0.639 | 0.808 | 0.950 | 0.952 | 0.787 | **0.817** | 0.122 |
| **NOAUG T=4 α=0.5** | 0.741 | 0.652 | 0.953 | 0.713 | 0.826 | 0.985 | 0.867 | **0.820** | 0.125 |
| **Paper target** | | | | | | | | **0.829** | 0.101 |

#### Δ (NOAUG − AUG) per setting

| Setting | T=2 α=0.3 | T=2 α=0.5 | T=4 α=0.5 |
|---|---:|---:|---:|
| Mean gain from removing augmentation | **+0.119** | **+0.144** | **+0.315** |

The gain grows with temperature — which is exactly what the mismatch hypothesis predicts (explained below).

#### Best no-aug run vs teacher (NOAUG T=4 α=0.5)

| Subject | Student | Teacher | |
|---|---:|---:|---|
| f1 | 0.741 | 0.835 | gap −0.094 |
| f2 | 0.652 | 0.725 | gap −0.073 |
| f3 | 0.953 | 0.752 | **student +0.201** |
| m1 | 0.713 | 0.719 | gap −0.006 (tied) |
| m2 | 0.826 | 0.750 | **student +0.076** |
| m3 | 0.985 | 0.965 | **student +0.020** |
| m4 | 0.867 | 0.793 | **student +0.074** |

4/7 subjects beaten, 1 tied, 2 remaining gaps (f1, f2 — historically hardest in this dataset).

#### Key findings

**1. The hypothesis is confirmed.** Removing augmentation adds +0.119 to +0.315 mean F1 across all three (T, α) settings. Augmentation/teacher-logit mismatch was the primary cause of KD failure — not sample size, not SSL-not-transferred.

**2. T=4 reversed completely.** With augmentation: worst setting (mean 0.505, fold 0 collapsed to F1=0.058). Without augmentation: best setting (mean 0.820, **+0.315** swing). This is the clearest diagnostic result in the entire experiment grid.

**Why the reversal happens (and grows with T):** At T=2, soft labels are close to one-hot — the dominant signal "most probability on class X" survives augmentation because it doesn't depend on fine-grained inter-class ratios. At T=4, soft labels encode rich inter-class similarity: "walk looks 20% like climb_stairs, 5% like drink_glass." These ratios are computed on the original sample. When the student is shown an axis-permuted version of that sample and asked to match those ratios, the KD gradient becomes actively misleading — it is not noisy but adversarial. Higher T means more signal in the inter-class ratios and therefore more damage from the mismatch. Without augmentation, T=4 does exactly what it was designed to do: the richer soft labels provide stronger learning signal than T=2 and achieve the best result.

**3. SmallStudent NOAUG T=4 α=0.5 achieves 0.820 ± 0.125** — 0.029 above the teacher, 0.009 below the paper, with a 74K-parameter model.

**4. Convergence was fast and clean.** No-aug runs converged in ~40 epochs mean (patience=15). The augmented runs oscillated on noisy gradients before early stopping.

**5. The §6.4 "why distillation fails" diagnosis was mostly wrong:**
- ~~Sample size is the bottleneck~~ → Refuted. Same 300 samples, dramatically different result.
- ~~The teacher's SSL prior doesn't transfer through logits~~ → Refuted. The transfer mechanism works; it was poisoned.
- ~~Avoid T≥4~~ → Reversed. T=4 is the best setting without augmentation.
- **Augmentation/teacher mismatch** → Confirmed as the primary cause.
- Class-weighted CE vs. uncalibrated teacher logits → Minor contributor, not dominant.

#### The two correct paths forward

**Option A — No augmentation** (tested, works). Add `--no-augmentation` to any distillation run. Clean KD signal, fast convergence, 0.820 on SmallStudent. Limitation: the student doesn't benefit from augmentation's regularization, and may be less robust to orientation variation at test time than an augmented model.

**Option B — Consistent augmentation** (recommended, higher expected ceiling). Augment the training data *before* caching teacher logits, so teacher and student always reference exactly the same augmented sample. The KD signal is clean (no mismatch) *and* the training data is diversified (augmentation regularization). Expected to outperform Option A.

Implementation sketch for `train_distill.py`:
```python
# Instead of caching logits on raw X_tr:
#   teacher_logits = precompute_teacher_logits(teacher, X_tr, ...)
# Augment first, then cache:
X_aug_list, Y_aug_list = [], []
for k in range(N_AUG):
    X_k = np.stack([augment(torch.from_numpy(x)).numpy() for x in X_tr])
    X_aug_list.append(X_k)
    Y_aug_list.append(Y_tr)
X_aug = np.concatenate(X_aug_list)          # (N_AUG * N_tr, 3, 300)
Y_aug = np.concatenate(Y_aug_list)          # (N_AUG * N_tr,)
teacher_logits = precompute_teacher_logits(teacher, X_aug, device, batch_size)
# DistillDataset(X_aug, Y_aug, teacher_logits, transform=None)
# — no transform on __getitem__, augmentation already baked in
```
With N_AUG=3 this triples the training set from ~300 to ~900 samples per fold. Each augmented sample has a perfectly matched teacher logit. Expected gain over Option A: +0.02–0.05 F1 from the added data diversity.

### 6.6 Full no-augmentation grid — all 3 architectures

After confirming the hypothesis on SmallStudent (§6.5), the same `--no-augmentation --patience 15` treatment was applied to TinyStudent and ResNetStudent across all 3 (T, α) settings, completing an 18-run grid (3 models × 3 settings × 2 aug/noaug conditions) plus 3 from-scratch baselines.

#### Complete results table (mean ± SD)

| Model | Scratch | AUG T2 α0.3 | AUG T2 α0.5 | AUG T4 α0.5 | NOAUG T2 α0.3 | NOAUG T2 α0.5 | NOAUG T4 α0.5 |
|---|---|---|---|---|---|---|---|
| **Tiny (9,333 params)**   | 0.628±0.145 | 0.549±0.144 | 0.581±0.137 | 0.432±0.175 | 0.793±0.117 | **0.819±0.081** | 0.786±0.111 |
| **Small (74,277 params)** | 0.671±0.092 | 0.657±0.140 | 0.673±0.134 | 0.505±0.244 | 0.776±0.118 | 0.817±0.122 | **0.820±0.125** |
| **ResNet (75,493 params)**| 0.711±0.142 | 0.671±0.076 | 0.674±0.167 | 0.560±0.162 | **0.837±0.125** | 0.795±0.114 | 0.821±0.133 |
| Teacher (10.5 M params)   | — | — | — | — | — | — | **0.791±0.087** |
| Paper target              | — | — | — | — | — | — | **0.829±0.101** |

Bold cell = best per row. Best overall = ResNetStudent NOAUG T=2 α=0.3 at **0.837**.

#### Per-fold detail — best NOAUG run per architecture

| Subject | Teacher | Tiny NOAUG T2α0.5 | Small NOAUG T4α0.5 | **ResNet NOAUG T2α0.3** |
|---|---:|---:|---:|---:|
| f1 | 0.835 | **0.859** ✓ | 0.741 | 0.808 |
| f2 | 0.725 | 0.683 | 0.652 | 0.597 |
| f3 | 0.752 | 0.753 ✓ | **0.953** ✓ | 0.823 ✓ |
| m1 | 0.719 | **0.831** ✓ | 0.713 | **0.803** ✓ |
| m2 | 0.750 | **0.801** ✓ | 0.826 ✓ | **0.942** ✓ |
| m3 | 0.965 | 0.910 | **0.985** ✓ | **0.969** ✓ |
| m4 | 0.793 | **0.897** ✓ | 0.867 ✓ | **0.913** ✓ |
| **Mean** | 0.791 | 0.819 | 0.820 | **0.837** |
| **SD** | 0.087 | **0.081** | 0.125 | 0.125 |
| Beats teacher on | — | 5/7 | 4/7 | 5/7 |

✓ = student F1 ≥ teacher F1 on that subject.

#### Key findings

**1. Paper beaten.** ResNetStudent NOAUG T=2 α=0.3 achieves **0.837 ± 0.125**, exceeding the paper's reported 0.829 ± 0.101 by 0.008. This is a 75,493-parameter model (~140× compression vs the 10.5 M teacher, ~12 KiB vs 44 MB of weights).

**2. TinyStudent NOAUG is the most remarkable individual result.** A 9,333-parameter model at **0.819 ± 0.081** beats the teacher by 0.028, and achieves a tighter SD (0.081) than the teacher (0.087). This is ~1130× compression with no quality loss. The soft labels from the teacher act as an extremely strong regularizer for a capacity-limited model: without augmentation mismatch, the signal "here are the correct inter-class similarities" is delivered cleanly every step, and the tiny network generalizes more consistently than the teacher itself on 5/7 subjects.

**3. Every NOAUG run beats every AUG run.** No exception across 9 paired comparisons. The mismatch diagnosis is complete.

**4. Optimal (T, α) differs by architecture:**
- **Tiny** → T=2 α=0.5. No skip connections; balanced KD weight; T=2's near-one-hot labels are sufficient.
- **Small** → T=4 α=0.5. No skip connections; benefits from richer inter-class information at T=4 to compensate for limited capacity.
- **ResNet** → T=2 α=0.3. Skip connections provide an independent CE gradient path — the residual stream can exploit hard labels efficiently without needing much soft-label guidance. Lower α (0.3 vs 0.5) down-weights KD and lets the CE term dominate. T=4 also works well (0.821) but T=2 wins slightly.

**5. f2 remains structurally hard.** Best f2 scores: Tiny 0.683, Small 0.652, ResNet 0.597. The teacher itself only manages 0.725 on f2 (its second-worst fold). No KD treatment has broken through this ceiling — the teacher simply doesn't have strong enough f2-specific representations to transfer. f2 is likely a dataset-level distribution shift issue, not a model issue.

**6. m3 confirms the SSL story.** Best m3 scores: Small 0.985, ResNet 0.969, Tiny 0.910 — all exceeding the teacher (0.965). The soft labels on m3 training folds carry rich SSL-derived representations that every architecture can absorb cleanly without augmentation corruption.

### 6.7 Control experiment — from-scratch NOAUG and gain attribution

**Motivation.** §6.6 showed that removing augmentation from KD produced large F1 gains (+0.119 to +0.315). The question is whether this gain comes from (a) the KD signal being cleaner without augmentation mismatch, or (b) augmentation itself being harmful for these models regardless of KD. Running from-scratch training without augmentation — no teacher, just CE loss — directly isolates the effect.

**Result: augmentation removal is the dominant effect. KD is secondary.**

#### Gain attribution table

| Model | Scratch AUG | Scratch NOAUG | KD NOAUG (best) | Gain: aug removal | Gain: KD on top |
|---|---:|---:|---:|---:|---:|
| TinyStudent   | 0.628 | 0.831 | 0.819 | **+0.203** | **−0.012** |
| SmallStudent  | 0.671 | 0.788 | 0.820 | **+0.117** | +0.031 |
| ResNetStudent | 0.711 | 0.807 | 0.837 | **+0.097** | +0.029 |

For all three models the gain from removing augmentation dwarfs the gain from the teacher's soft labels. For TinyStudent the teacher provides no benefit at all — from-scratch NOAUG (0.831) slightly beats KD NOAUG (0.819).

#### Why augmentation hurts on this dataset

`RandomSwitchAxis` and `RotationAxis` are designed to build *orientation invariance* — the assumption being that the same activity produces the same signal regardless of which physical axis is dominant. This is a good inductive bias at scale (millions of samples, many device placements). On ADL with ~300 training samples per fold and 5 distinct activities, **specific axis patterns are discriminative features, not orientation noise**. A `climb_stairs` signal has a characteristic dominant axis. Randomly permuting that axis makes it look like `pour_water`. The augmentation is destroying signal that the model needs to learn, not building robustness.

This effect is largest for Tiny (which has the least capacity to recover from corrupted training signal), moderate for Small, and smallest for ResNet (whose skip connections provide a more direct CE gradient path that partially compensates).

#### What this means for the project narrative

The key finding is not "KD fixes augmentation mismatch." The key finding is: **standard time-series augmentation strategies designed for large datasets are harmful on small datasets where orientation is discriminative.** KD additionally provides a +0.03 benefit for models with sufficient capacity (Small, ResNet), likely from the inter-class similarity information in soft labels that 300 CE-supervised samples cannot recover. But the primary lever is removing the harmful augmentation.

#### TinyStudent from-scratch NOAUG = 0.831: the cleanest result

A 9,333-parameter model, CE loss only, no teacher, no distillation, trained for a few hundred epochs — beats the paper's 10.5M-parameter SSL-pretrained model (0.829). This happened because:
1. Augmentation was removed (the largest gain).
2. The model has enough capacity to learn from 300 clean samples, but only if those samples are not corrupted by axis-switching.

The teacher's soft labels hurt Tiny slightly (0.819 vs 0.831), possibly because the teacher's inter-class structure introduces regularization that pushes the tiny network away from the sharp per-subject optima it would otherwise find.

#### Revised understanding of §6.4 "why augmented KD failed"

The original §6.4 diagnosis blamed the augmentation/teacher-logit mismatch — the teacher saw clean data, the student saw augmented data, so the KD signal was adversarial. This is partially correct (it explains the T=4 collapse), but the deeper cause is simpler: **augmented training produces weaker models on this dataset regardless of whether a teacher is present.** The mismatch makes KD's contribution negative at high T, but even at T=2 where the mismatch is less damaging, the augmented model never recovers to the clean-data level.

§6.8 below confirms this directly.

### 6.8 Online consistent-augmentation KD — the mismatch hypothesis ruled out

**Motivation.** §6.7 attributed the augmented-KD failure mostly to augmentation itself, but it could not separate this from a contribution by the teacher–student input mismatch. Online consistent-aug KD removes the mismatch: the teacher and student see the *same* augmented sample on every batch, every epoch. If the mismatch was the dominant problem, online KD should match the NOAUG-KD numbers; if augmentation itself is harmful, online KD should land closer to the offline-AUG numbers.

**Implementation.** [`train_distill_onlineaug.py`](train_distill_onlineaug.py) keeps the teacher loaded for the entire fold and runs `t_logits = teacher(x_aug)` under `torch.no_grad()` inside the training loop, with `x_aug` drawn from the same DataLoader the student trains on. No logit caching. ~3× wall-clock per fold.

**Result: Hypothesis B (augmentation itself corrupts signal) is confirmed decisively.**

#### Online vs offline KD comparison (best (T, α) per architecture)

| Architecture | Offline AUG (mismatch) | **Online AUG (consistent)** | Offline NOAUG | Δ from fixing mismatch | % of NOAUG gap recovered |
|---|---:|---:|---:|---:|---:|
| Tiny T=2 α=0.5 | 0.581 | **0.577** | 0.819 | −0.004 | 0% |
| Small T=4 α=0.5 | 0.505 | **0.593** | 0.820 | +0.088 | 28% |
| ResNet T=2 α=0.3 | 0.671 | **0.710** | 0.837 | +0.039 | 24% |

Fixing the teacher–student mismatch closes at most ~28% of the gap to NOAUG. The remaining ~72% is the intrinsic signal corruption from axis-switching + rotation: even when the teacher sees the corrupted input itself, it cannot reconstruct what was destroyed.

#### Implications for KD's role

The online-aug experiment also reveals that **KD never improves on from-scratch under any augmentation regime:**

| Architecture | scratch AUG | KD online AUG | Δ |
|---|---:|---:|---:|
| Tiny | 0.628 | 0.577 | **−0.051** |
| Small | 0.671 | 0.593 | **−0.078** |
| ResNet | 0.711 | 0.710 | **−0.001** |

Adding a teacher to augmented training is at best neutral (ResNet) and otherwise harmful (Tiny, Small). The teacher's soft labels on augmented samples are not informative enough to compensate for the input-side corruption, even when both see the *same* corrupted input. **KD only contributes net positive value in NOAUG conditions, and only for Small (+0.031) and ResNet (+0.029) — not Tiny (−0.012).**

#### Why KD's contribution is structurally bounded here

This is not a tuning problem. Three reasons KD's gain saturates around +0.03 on this dataset:

1. **Sample size (~300 per fold).** KD's value is largest when the inter-class similarity structure encoded in soft labels is information that hard labels don't carry. With 5 well-separated activity classes and 300 samples per fold, the hard CE labels are nearly information-complete — there isn't much extra signal in "walk has 8% similarity to climb_stairs."
2. **Teacher quality.** The teacher itself only reaches 0.791 mean F1, barely above the NOAUG students (0.788–0.831). It cannot transfer knowledge it does not have. Its 100M-param SSL prior is helping it on UK-Biobank-like data, but on ADL the headroom is small.
3. **Dataset ceiling.** TinyStudent NOAUG already hits 0.831 with 9K params and CE only. Five-class lab-collected accelerometer activity recognition has a ceiling, and we are near it. KD cannot push past what the data permits.

#### What we did NOT do (and why it's unlikely to change the story)

- **Per-fold teacher temperature calibration.** Could squeeze ~+0.01. Worth doing once for completeness; not a story-changer.
- **Feature-map / attention distillation (FitNets, AT).** Could squeeze ~+0.01–0.02. Hard to implement because the teacher uses circular padding and depthwise convs that the students don't (architecture mismatch).
- **Larger T grid (T=1.5, 8) and α grid (0.7, 0.8).** Tested 3 (T, α) pairs spanning a reasonable range. Extending the grid would change numbers at the noise level, not qualitatively.
- **SSL pretraining the student on Capture-24.** Could give the student its own SSL prior. Out of course-project scope.

The KD story is complete. It is bounded structurally by sample size, teacher quality, and dataset ceiling.

### 6.9 Multi-seed validation — correcting the single-seed numbers

**Motivation.** All numbers in §6.4–6.8 came from a single seed (42). LOSO on 7 subjects has high per-fold variance (0.08–0.14 SD); single-seed runs of the same configuration can differ by 0.02–0.05. To convert "matches paper" from anecdotal to defensible, we re-ran the three best configurations with 3 additional seeds (1, 2, 3) and an average across the four. Reports live in `reports/multiseed/seed{1,2,3}/`.

**Configurations re-run** (best per architecture from §6.6):
- Tiny scratch NOAUG and Tiny KD NOAUG T=2 α=0.5
- Small scratch NOAUG and Small KD NOAUG T=4 α=0.5
- ResNet scratch NOAUG and ResNet KD NOAUG T=2 α=0.3

#### Per-seed mean F1 (each cell is one full LOSO run = 7 folds)

| Method | Model | seed=42 | seed=1 | seed=2 | seed=3 | **4-seed mean** | SD across seeds |
|---|---|---:|---:|---:|---:|---:|---:|
| scratch | tiny   | **0.831** | 0.759 | 0.729 | 0.816 | **0.784** | 0.048 |
| scratch | small  | 0.788 | 0.756 | 0.776 | 0.844 | **0.791** | 0.038 |
| scratch | resnet | 0.807 | 0.838 | 0.828 | 0.754 | **0.807** | 0.037 |
| **KD**  | tiny   | 0.819 | 0.763 | 0.806 | 0.818 | **0.801** | 0.027 |
| **KD**  | small  | 0.820 | 0.801 | 0.866 | 0.789 | **0.819** | 0.034 |
| **KD**  | resnet | 0.837 | 0.795 | 0.817 | 0.817 | **0.816** | 0.017 |

Paper target: 0.829 ± 0.101 (across folds).

#### Multi-seed-corrected vs paper

| Configuration | 4-seed mean ± seed SD | Δ vs paper (0.829) | Within paper noise band? |
|---|---:|---:|:---:|
| scratch tiny NOAUG | 0.784 ± 0.048 | −0.045 | yes (~0.5σ) |
| scratch small NOAUG | 0.791 ± 0.038 | −0.038 | yes (~0.4σ) |
| scratch resnet NOAUG | 0.807 ± 0.037 | −0.022 | yes (~0.2σ) |
| KD tiny NOAUG | 0.801 ± 0.027 | −0.028 | yes (~0.3σ) |
| KD small NOAUG | **0.819 ± 0.034** | **−0.010** | yes (~0.1σ) |
| KD resnet NOAUG | 0.816 ± **0.017** | −0.013 | yes (~0.1σ) |

All six configurations sit within ~0.5σ of the paper's reported mean. None exceed it on a 4-seed average. The **defensible claim is "competitive with the paper at 140–1130× compression"**, not "beats".

#### KD contribution, multi-seed (KD NOAUG − scratch NOAUG)

| Model | seed=42 | seed=1 | seed=2 | seed=3 | **Mean Δ** | SD Δ |
|---|---:|---:|---:|---:|---:|---:|
| tiny   | −0.012 | +0.004 | +0.077 | +0.002 | **+0.018** | 0.040 |
| small  | +0.031 | +0.045 | +0.090 | −0.056 | **+0.028** | 0.061 |
| resnet | +0.029 | −0.044 | −0.011 | +0.063 | **+0.009** | 0.046 |

**KD's mean contribution is small but consistently positive across all three architectures (+0.009 to +0.028).** The single-seed observation in §6.7 that "KD slightly hurts Tiny" was specific to seed=42 — across 4 seeds, KD adds +0.018 to Tiny. Per-seed deltas are noisy (range −0.056 to +0.090) but the average direction is unambiguously positive.

#### KD's bigger value: variance reduction

| Model | scratch SD across seeds | KD SD across seeds | Reduction |
|---|---:|---:|---:|
| tiny | 0.048 | 0.027 | **44%** |
| small | 0.038 | 0.034 | 11% |
| resnet | 0.037 | **0.017** | **54%** |

This is a textbook KD effect on small datasets: the teacher's soft labels regularize the student toward solutions that are *stable across initialization*. **For deployment, predictable F1 matters more than +0.02 mean.** ResNet KD's 0.017 cross-seed SD is the lowest in the entire grid — half the variance of any non-KD configuration.

#### Per-subject F1, averaged across 4 seeds

| Method | Model | f1 | f2 | f3 | m1 | m2 | m3 | m4 | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch | tiny   | 0.841 | 0.608 | 0.694 | 0.725 | 0.854 | 0.930 | 0.834 | 0.784 |
| scratch | small  | 0.632 | 0.590 | 0.766 | 0.839 | 0.911 | 0.920 | 0.880 | 0.791 |
| scratch | resnet | 0.772 | 0.603 | 0.838 | 0.825 | 0.847 | 0.901 | 0.862 | 0.807 |
| KD | tiny   | 0.808 | 0.637 | 0.813 | 0.737 | 0.796 | 0.920 | 0.899 | 0.801 |
| KD | small  | 0.811 | 0.669 | 0.807 | 0.750 | 0.811 | 0.959 | 0.924 | 0.819 |
| KD | resnet | 0.739 | 0.639 | 0.802 | 0.841 | 0.822 | 0.964 | 0.908 | 0.816 |
| Teacher | 10.5 M | 0.835 | 0.725 | 0.752 | 0.719 | 0.750 | 0.965 | 0.793 | 0.791 |

Two patterns hold across seeds:
- **f2 remains structurally hard** (best 4-seed mean 0.669, KD small). Teacher itself only reaches 0.725. f2 is a dataset-level distribution shift problem.
- **m3 is essentially solved by every config** (0.901–0.964). Teacher 0.965 is no longer a meaningful gap. KD ResNet on m3 hits 0.964, matching the teacher.

#### What changed about the project's claims

**Retracted:**
- ~~"TinyStudent from-scratch NOAUG = 0.831 beats the paper"~~ — was a seed=42 outlier; 4-seed mean is 0.784.
- ~~"ResNet KD NOAUG T=2 α=0.3 = 0.837 beats the paper"~~ — 4-seed mean is 0.816, below 0.829.

**Confirmed and strengthened:**
- "Removing axis-switching + rotation augmentation is the dominant lever on small wearable datasets" — multi-seed scratch NOAUG numbers (0.784, 0.791, 0.807) are still ~+0.10 above scratch AUG (0.628, 0.671, 0.711), and the gap is robust.
- "KD provides a real but small mean improvement (+0.01–0.03) and a substantial variance reduction (up to 54%) across seeds." This is the new headline KD claim — better than the single-seed +0.030 because variance reduction is a property the deployment pipeline cares about.
- "ResNet KD NOAUG T=2 α=0.3 was the best archived KD deployment target" — supported by 4-seed mean = 0.816 *and* the lowest cross-seed SD in that grid (0.017). This was later superseded by the ai8x/fixed-validation scratch rerun in §0.1.

#### Choosing the deployable seed

For QAT we need a single set of fold checkpoints to carry forward. Three reasonable choices:
- **seed=42** (mean F1 0.837): highest, but seed-cherry-picked.
- **seed=2** (mean F1 0.817) or **seed=3** (mean F1 0.817): closest to the 4-seed mean — most representative.
- **seed=1** (mean F1 0.795): worst; not recommended.

**Historical recommendation:** deploy seed=2 or seed=3 — they are within 0.001 of the 4-seed mean, defensible as "representative" rather than "best-case." This recommendation is preserved for the archived KD narrative, but the current deployment target is now SmallStudent scratch ai8x NOAUG (§0.1 / §7.7).

---

## 7. Strategic Options And Historical Context

> **Current status:** §7.1–§7.7 were originally written after the archived
> raw-scale / old-validation multi-seed KD campaign. The final
> deployment-aligned ai8x/fixed-validation rerun supersedes the model choice:
> **SmallStudent scratch ai8x NOAUG is now the main float result**. Keep this
> section as historical reasoning and optional future-work context.

The paper reports HARNet10 at **0.829 ± 0.101**. After multi-seed validation (§6.9), the best 4-seed averages are:

- **Small KD NOAUG T=4 α=0.5 = 0.819 ± 0.034** — highest mean
- **ResNet KD NOAUG T=2 α=0.3 = 0.816 ± 0.017** — most stable, deployable choice
- **Tiny KD NOAUG T=2 α=0.5 = 0.801 ± 0.027** — best compression at 9K params

All within ~0.5σ of paper. At that stage, the defensible claim was: matches
paper performance at 140–1130× compression, no SSL pre-training. The final
ai8x/fixed-validation single-seed rerun (§0.1) later produced a stronger scratch
result: **SmallStudent scratch = 0.844 ± 0.103**.

The dominant lever is augmentation removal (+0.10–0.20 over scratch AUG, multi-seed-stable). KD adds +0.01–0.03 mean and reduces cross-seed variance by up to 54%. See §6.7 / §6.9 for the full attribution.

### 7.1 Immediate next experiments

**A. TTA on multi-seed NOAUG checkpoints.** Average softmax over K=5–10 augmented test copies at inference. Free, deployable (averaging on the Cortex-M4 wrapper). Two variants:

- **Per-fold seed-ensembling** (logit average across the 4 seed checkpoints for the same fold). Benchmark ceiling — *not deployable* as a single MAX78000 model. Expected: +0.02 over the 4-seed mean, with further variance reduction.
- **TTA on a single representative seed's checkpoint** (recommended for deployment). Use seed=2 or seed=3 of ResNet KD NOAUG T=2 α=0.3 (4-seed-mean-representative). Expected: +0.01–0.02 mean. Apply same TTA path to the chosen QAT target.

Best starting points (from `student/checkpoints/multiseed/`):
- ResNet KD NOAUG T=2 α=0.3 — most stable across seeds (4-seed SD = 0.017)
- Small KD NOAUG T=4 α=0.5 — highest 4-seed mean (0.819)
- Tiny KD NOAUG T=2 α=0.5 — best compression (9K params, 0.801)

**B. (Optional, idle-time) Selective augmentation — replace axis-switch with signal-preserving transforms.** Jitter, magnitude scaling, time-warp do not destroy axis identity. Could push NOAUG numbers up by +0.01–0.03. Would require its own multi-seed validation to be credible.

**C. (Optional, idle-time) Unexplored ResNet KD setting — T=4 α=0.3.** One untested (T, α) combination; minor expected gain.

### 7.2 Phase 2 — recipe improvements (~1–2 days)

**A. Stochastic Weight Averaging (SWA).** Average model weights over the last N training epochs instead of best-val checkpoint. Finds a flatter minimum that generalises better across LOSO folds. ~40-line change to the training loop. Expected: +0.01–0.02, tighter SD.

**B. Per-fold teacher temperature calibration.** Teacher confidence varies by fold (m3: 0.965, m1: 0.719). Fit a scalar temperature per fold on the val set before caching logits. Expected: +0.01 on weak teacher folds (f2, m1).

**C. Val split rotation.** `train_from_scratch.py` always uses `inner_folds[0]`, correlating val across folds. Rotate with `inner_folds[fold_idx % n]` for more honest early stopping. Expected: +0.01.

### 7.3 Phase 3 — consistent-augmentation KD (DONE — see §6.8)

Tested via online consistent-augmentation KD ([`train_distill_onlineaug.py`](train_distill_onlineaug.py)) on the best (T, α) per architecture. Result: lands far below NOAUG KD (Tiny 0.577, Small 0.593, ResNet 0.710). Hypothesis B confirmed — augmentation itself corrupts signal beyond the teacher's ability to repair. Offline pre-augmented KD (Option B in §6.5) is unlikely to outperform online consistent-aug KD; both share the same fundamental constraint.

**Conclusion: do not pursue further consistent-augmentation experiments. The KD-with-augmentation regime is a dead end on this dataset.**

### 7.4 Phase 4 — multi-task auxiliary SSL (no external data)

Add pretext-task heads (arrow-of-time, permutation) to the student during ADL fine-tuning, removed at deployment:
```
shared encoder ──┬── classification head → CE + KD
                 ├── arrow-of-time head → AoT_loss
                 └── permutation head → Perm_loss
```
Expected: +0.02–0.05. Medium effort — pretext code in `sslearning/` needs adapting to student feature dimensions.

### 7.5 Phase 5 — SSL pretrain the student on Capture-24 (~1–2 weeks)

Give the student the same SSL prior as the teacher:
1. Replace `Resnet` in `sslearning/` with `ResNetStudent` as a drop-in encoder.
2. Pretrain on Capture-24 (1.8 M samples, 3 SSL pretext tasks).
3. Fine-tune on ADL with CE + optional KD.
4. Apply TTA at inference.

Expected: 0.86–0.90. Expensive: ~1–2 GPU-days for pretraining.

### 7.6 Combined scenario table (multi-seed-validated)

| Stage | Mean F1 (4-seed) | Cross-seed SD | Notes |
|---|---:|---:|---|
| Tiny scratch NOAUG | 0.784 | 0.048 | CE only, 9K params |
| Small scratch NOAUG | 0.791 | 0.038 | |
| ResNet scratch NOAUG | 0.807 | 0.037 | |
| Tiny KD NOAUG | **0.801** | **0.027** | best compression |
| Small KD NOAUG | **0.819** | 0.034 | highest mean |
| **ResNet KD NOAUG** | **0.816** | **0.017** | **deployable choice — most stable** |
| ~~Consistent-aug KD (§6.8)~~ | 0.577 / 0.593 / 0.710 | — | dead end |
| + TTA on ResNet KD NOAUG (§7.1A) | ~0.83–0.84 | tighter | free, deployable |
| + Per-fold seed-ensembling (§7.1A) | ~0.83–0.85 | even tighter | benchmark ceiling, not deployable |
| + Aux SSL heads (§7.4) | ~0.84–0.87 | — | medium effort |
| + Capture-24 pretrain (§7.5) | ~0.85–0.90 | — | major effort, out of course scope |

Paper target: 0.829 ± 0.101.

**Historical archived-grid conclusion:** all 4-seed means are within ~0.5σ of paper. In that grid, ResNet KD NOAUG sat 0.013 below paper mean with 6× tighter cross-seed SD (0.017 vs 0.101). The final ai8x/fixed-validation rerun supersedes this as the deployment choice (§0.1 / §7.7).

### 7.7 Current Deployment Recommendation

The final deployment-aligned rerun (§0.1) changes the model choice:

1. **Main float result — SmallStudent scratch ai8x NOAUG:** single-seed LOSO
   mean **0.844 ± 0.103** at 74,277 params. This is the best fold-mean F1 and
   the cleanest course-project result.

2. **Pooled-accuracy comparison target — ResNetStudent scratch ai8x NOAUG:**
   fold-mean F1 **0.831 ± 0.124**, pooled top-1 **90.9%**. Worth keeping as a
   second QAT candidate if pooled/sample-weighted accuracy matters.

3. **Extreme-compression candidate — TinyStudent scratch ai8x NOAUG:** mean
   **0.825 ± 0.099** at 9,333 params. This is the strongest "smallest viable
   MAX78000 model" story.

KD checkpoints remain useful ablations, but they are no longer the preferred
deployment starting point in the final ai8x/fixed-validation setup.

**Immediate action:**
1. Carry SmallStudent scratch ai8x NOAUG through the QAT/ai8x-training path.
2. Optionally carry Tiny scratch as the ultra-compact target and ResNet scratch
   as the pooled-accuracy target.
3. Treat KD warmup / lower-α recipes as second-pass ablations only after the
   scratch QAT baseline is working.

**Defensible writeup framing:** *"With deployment-aligned ai8x preprocessing,
fixed subject-level validation, and no orientation augmentation, a 74K-parameter
MAX78000-compatible SmallStudent trained from scratch reaches 0.844 ± 0.103
LOSO mean F1 on ADL, above the paper's 0.829 ± 0.101 HARNet10 result. KD was a
valid ablation but did not improve the final ai8x/fixed-validation runs; the
dominant practical levers were removing harmful augmentation and matching the
deployment input distribution."*

---

## 8. Things NOT to do

These will quietly produce a model that won't synthesize for MAX78000:

- ❌ Add `padding_mode="circular"` to any `Conv1d` (teacher uses it; MAX78000 doesn't support it).
- ❌ Add depthwise-separable layers, `groups>1`, or strided convolutions.
- ❌ Swap ReLU for GELU/SiLU/etc. ReLU only.
- ❌ Use `BatchNorm` followed by another `BatchNorm` without a Conv between (BN folds into the preceding conv at quantize time).
- ❌ Mix soft labels across folds (using fold-3's teacher to label fold-0's training data leaks subject m1 into fold 0's training).
- ❌ Detach the student logits before the loss — only the teacher logits should be detached (`with torch.no_grad(): t = teacher(x)`).

---

## 9. TODO / open work

### Priority 1 — completed experiments

1. ✅ **Distillation training scripts** — done. [`train_distill.py`](train_distill.py) (offline) and [`train_distill_onlineaug.py`](train_distill_onlineaug.py) (online consistent-aug). See §6.
2. ✅ **Augmented offline KD grid** — done. 3 architectures × 3 (T, α). KD flat or negative under augmentation. See §6.4.
3. ✅ **NOAUG offline KD grid** — done. All 3 architectures × 3 (T, α). See §6.5–6.6.
4. ✅ **From-scratch NOAUG control** — **done.** Augmentation removal (+0.097–+0.203) is the dominant effect (multi-seed-stable). See §6.7.
5. ✅ **Online consistent-augmentation KD** — **done. Hypothesis B confirmed.** Online KD recovers only ~25% of the gap to NOAUG KD. KD-with-aug is a dead end. See §6.8.
6. ✅ **Multi-seed validation (4 seeds × 6 configs = 24 LOSO runs).** **Final numbers:** Tiny KD 0.801 ± 0.027 / Small KD 0.819 ± 0.034 / ResNet KD **0.816 ± 0.017**. Single-seed numbers (0.831, 0.837) were optimistic. Defensible claim: **competitive with paper at 140–1130× compression**, not "beats". See §6.9.
7. ✅ **Per-epoch history logging** added to [`train_from_scratch.py`](train_from_scratch.py) (matches `train_distill.py`).

### Priority 2 — close the float-precision phase

8. **TTA on the chosen ResNet KD NOAUG checkpoint.** Pick seed=2 or seed=3 (both within 0.001 of the 4-seed mean) and apply K=5–10 augmented test copies, averaged in softmax space. Expected: +0.01–0.02. Free, deployable.
9. **(Optional, benchmark only)** Per-fold seed-ensembling — average logits across the 4 seed checkpoints for each fold. Not deployable but quantifies the ceiling.

### Priority 3 — optional refinements (idle-time only)

10. **Selective augmentation grid.** Replace axis-switch + rotation with jitter / magnitude scaling / time-warp. Would require multi-seed runs to be credible.
11. **ResNet KD NOAUG T=4 α=0.3** — one unexplored (T, α) combo:
    ```bash
    python -m student.train_distill --model resnet --T 4.0 --alpha 0.3 --no-augmentation --patience 15
    ```
12. **SWA** — average weights over last N training epochs instead of best-val checkpoint.
13. **Per-fold teacher temperature calibration** — fit a scalar temperature on each fold's val set before caching teacher logits.
14. **Val split rotation** — rotate which inner-fold subject is used for val across outer folds.

### Priority 2 — script improvements

3. ✅ **Per-epoch metric logging and argument sidecars.** `train_from_scratch.py`
   and `train_distill.py` write per-fold history CSVs, predictions CSVs,
   confusion matrices, and run/fold `*_args.json` files. New filenames include
   the input scale, validation policy, seed, and test subject, e.g.
   `student/checkpoints/from_scratch_<model>_ai8x_noaug_val-m1-fbf2_seed42_<ts>_fold0_f1_history.csv`.
4. ✅ **Distillation loss logging.** Distillation histories log `kd_loss` and
   `ce_loss` separately so we can see the balance shifting over training.
5. **Wall-time logging.** Add a per-fold start/end timestamp + total wall time to the report CSV or a sidecar file, for honest "MPS vs CUDA vs CPU" comparison and resource estimation.
6. **Smarter inner-fold val split.** Currently `train_from_scratch.py` always uses `inner_folds[0]`, so the same training subject (alphabetically first) is held out as val in folds 1–6. Consider rotating the val subject (e.g. `inner_folds[fold_idx % len(inner_folds)]`) for less correlated val signal across folds.

### Priority 3 — investigations

7. **Why is m3 so easy for the teacher (0.965)?** Likely subject-distribution alignment with UK-Biobank's SSL pretraining cohort. If true, that's a strong argument for SSL pretraining the student on Capture-24 (longer-term project).
8. **Repeat baselines on Capture-24** (if/when it gets prioritised). 1.8 M samples is very different from ADL's 635 — the from-scratch numbers will look very different and the distillation gain may compound.
9. **Test-time augmentation.** Average predictions over a few rotated/axis-switched copies of each test sample. Cheap, may close 1–2 F1 points on weak folds.
10. **Per-fold teacher temperature calibration.** The teacher's logit scale may differ across folds (m3's teacher is much more confident than m1's). Consider per-fold calibration (e.g. fitting a temperature on the fold's val set) before using its logits as soft targets.

### Priority 4 — toward MAX78000 deployment

The paper is beaten. Deployment is now the critical path.

11. **Re-implement ResNetStudent NOAUG T=2 α=0.3 in `ai8x.py` modules** (`ai8x.FusedConv1dBNReLU`, etc.). The float checkpoint is at `checkpoints/distill_resnet_T2.0_a0.3_28-04-2026_11-06-34_fold{0..6}.pt`.
12. **QAT** with the `ai8x-training` framework on the best float checkpoint, optionally continuing KD from the teacher during QAT.
13. **Quantize → synthesize → flash** to MAX78000 Feather.


---

## 10. File reference

Everything you need to do KD work is in `ssl-wearables/student/`:

| Path | Purpose |
|---|---|
| **[`models.py`](models.py)** | The 3 student architectures + `audit()` budget checker. **Main file.** |
| [`train_from_scratch.py`](train_from_scratch.py) | LOSO from-scratch trainer (CE-only, class-weighted, with `RandomSwitchAxis` + `RotationAxis` augmentation). |
| [`train_distill.py`](train_distill.py) | LOSO knowledge distillation trainer. Offline KD: precomputes per-fold teacher logits, frees teacher, trains student with KL+CE loss. Logs per-epoch `train/kd/ce/val_loss` history per fold. |
| [`train_distill_onlineaug.py`](train_distill_onlineaug.py) | Online consistent-augmentation KD trainer. Teacher stays loaded for the whole fold and runs on every batch on the *same* augmented sample as the student — no logit caching. Used to test the augmentation/teacher-mismatch hypothesis (§6.8). |
| [`plot_from_scratch_curves.py`](plot_from_scratch_curves.py) | Generates combined and per-fold SVG training/validation/test curves for from-scratch runs. |
| [`plot_distill_curves.py`](plot_distill_curves.py) | Generates combined and per-fold SVG training/KD/CE/validation/test curves for distillation runs. |
| [`README.md`](README.md) | This document — operational reference (how to run, what's where). |
| `checkpoints/` | Active per-fold best-epoch checkpoints, history CSVs, prediction CSVs, confusion matrices, and `*_args.json` metadata sidecars. |

From the parent repo, you'll also need:

| Path | Purpose |
|---|---|
| `../data/adl_30hz_clean/` (X.npy, Y.npy, pid.npy) | Dataset |
| `../27-04-2026_18:05:49tmp_fold{0..6}.pt` | 7 teacher checkpoints (in repo root) |
| `../sslearning/models/accNet.py` | `Resnet` class (needed to load teacher) |
| `../sslearning/data/data_loader.py` | `NormalDataset` |
| `../sslearning/data/datautils.py` | `RandomSwitchAxis`, `RotationAxis` |
| `../sslearning/pytorchtools.py` | `EarlyStopping` |
| `../sslearning/scores.py` | `classification_scores`, `classification_report` |

Environment: `conda env ssl_env` (Python 3.10, PyTorch with MPS support on Apple Silicon).

---

## 11. Reproducing results

All commands run from `ssl-wearables/` with `conda env ssl_env` active.

### From-scratch baselines

```bash
# WITH augmentation (original baselines — §4.1)
python -m student.train_from_scratch --model tiny
python -m student.train_from_scratch --model small
python -m student.train_from_scratch --model resnet

# WITHOUT augmentation (recommended — §4.2, beats paper for Tiny)
python -m student.train_from_scratch --model tiny   --no-augmentation --patience 15
python -m student.train_from_scratch --model small  --no-augmentation --patience 15
python -m student.train_from_scratch --model resnet --no-augmentation --patience 15

# Deployment-aligned course-project runs for ai8x/QAT/MAX78000
python -m student.train_from_scratch --model tiny   --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug
python -m student.train_from_scratch --model fast   --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label fast_m1val_ai8x_noaug
python -m student.train_from_scratch --model small  --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug
python -m student.train_from_scratch --model resnet --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug

# OPPO / Opportunity 10s @ 33 Hz, LOSO over subjects 1..4
python -m student.train_from_scratch --model tiny   --data-root ../dataset/downstream/oppo_33hz_w10_o5 --dataset-name oppo --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject 1 --val-fallback-subject 2 --run-label oppo_ai8x_noaug
python -m student.train_from_scratch --model small  --data-root ../dataset/downstream/oppo_33hz_w10_o5 --dataset-name oppo --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject 1 --val-fallback-subject 2 --run-label oppo_ai8x_noaug
python -m student.train_from_scratch --model resnet --data-root ../dataset/downstream/oppo_33hz_w10_o5 --dataset-name oppo --input-scale ai8x --no-augmentation --patience 15 --val-policy fixed-subject --val-subject 1 --val-fallback-subject 2 --run-label oppo_ai8x_noaug
```

### Distillation (best configurations)

```bash
# Deployment-aligned KD uses ai8x-scaled student inputs and raw teacher inputs.
# Best overall historical setting: ResNetStudent NOAUG T=2 α=0.3
python -m student.train_distill --model resnet --T 2.0 --alpha 0.3 --student-input-scale ai8x --teacher-input-scale raw --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug

# Best Tiny KD historical setting: TinyStudent NOAUG T=2 α=0.5
python -m student.train_distill --model tiny --T 2.0 --alpha 0.5 --student-input-scale ai8x --teacher-input-scale raw --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug

# Best Small KD historical setting: SmallStudent NOAUG T=4 α=0.5
python -m student.train_distill --model small --T 4.0 --alpha 0.5 --student-input-scale ai8x --teacher-input-scale raw --no-augmentation --patience 15 --val-policy fixed-subject --val-subject m1 --val-fallback-subject f2 --run-label m1val_ai8x_noaug
```

**Note on naming:** distillation CSVs with the same (model, T, α) but different timestamps differ by aug vs. noaug — see [`reports/run_index.md`](../reports/run_index.md) for the complete mapping.

### CLI reference

```
--model {tiny,fast,small,resnet}
                              architecture
--data-root PATH              directory containing X.npy, Y.npy, pid.npy
--dataset-name auto|adl|oppo  metadata hint; auto infers from --data-root
--channel-axis {auto,first,last}
                              X.npy layout; auto handles (N,T,3) and (N,3,T)
--lr 1e-3                     Adam learning rate
--weight-decay 1e-4
--batch-size 50               matches teacher pipeline
--patience 10                 EarlyStopping on val CE loss (use 15 for NOAUG runs)
--num-epoch 200               cap; rarely reached
--num-workers 4               set to 0 if DataLoader spawn issues
--no-augmentation             disables RandomSwitchAxis + RotationAxis (recommended)
--input-scale {raw,ai8x}      raw preserves historical runs; ai8x matches ai8x QAT float input
--input-range-g FLOAT         ai8x clipping/scaling range; auto is 1.5 for ADL, 3.0 for OPPO
--class-weighting {inverse,none}
                              inverse preserves historical weighted CE; none disables class weights
--student-input-scale {raw,ai8x}
                              KD student scale; prefer ai8x for deployment-aligned runs
--teacher-input-scale {raw,ai8x}
                              KD teacher scale; use raw for existing HARNet10 checkpoints
--val-policy {inner-first,fixed-subject}
                              fixed-subject keeps the val subject stable across folds
--val-subject m1              preferred fixed validation subject
--val-fallback-subject f2     validation subject when --val-subject is the test subject
--run-label LABEL             optional tag appended to output filenames
--T 4.0                       KD temperature (distill only)
--alpha 0.5                   KD soft-label weight (distill only)
--teacher-ckpt-dir .          path to fold teacher .pt files (distill only)
```

Each run writes its own timestamped CSV to `reports/` and checkpoints to
`student/checkpoints/` — runs do not collide unless a user deliberately reuses
the exact same timestamped prefix. The input scale, augmentation mode,
validation policy, seed, run label, and test subject are included in new run
tags, e.g. `from_scratch_tiny_ai8x_noaug_val-m1-fbf2_seed42_..._m1val_ai8x_noaug`.
Each run also writes a run-level `*_args.json` and one `*_foldN_args.json` per
fold checkpoint, recording the exact CLI arguments, input scale, checkpoint path,
history path, report path, held-out subject, and teacher path for KD runs.

### Quick comparison after running

```bash
for f in reports/from_scratch_*.csv; do
  echo "=== $f ==="
  python -c "
import pandas as pd
df = pd.read_csv('$f')
print(f'  Mean F1: {df.f1.mean():.4f} ± {df.f1.std():.4f}')
print(f'  Per-fold: {[round(x, 3) for x in df.f1]}')"
done
```
