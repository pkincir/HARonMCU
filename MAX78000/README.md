# MAX78000

This folder contains the MAX78000 side of **Human Activity Recognition on
MAX78000 and Coral** for the course **Machine Learning on Microcontrollers -
Spring 2026**.

The Analog Devices toolchains are not our code and are not included as full
repositories in this submission. The directories under `./MAX78000/` contain
our project-specific overlay files and result artifacts.

For reproduction, run the following from the submission repository root. Clone
fresh upstream checkouts and then copy our modified files on top of them:

```bash
git clone https://github.com/analogdevicesinc/ai8x-training ai8x-training-work
git clone https://github.com/analogdevicesinc/ai8x-synthesis ai8x-synthesis-work

rsync -a ./MAX78000/ai8x-training/ ai8x-training-work/
```

The upstream versions used for our experiments were:

- `ai8x-training`: `0b59a5efc8b731aa5cdc4e8c130a7b090bde7c1e`
- `ai8x-synthesis`: `6e7a7841a62ca117a6b732199fb77e7b35c7bc59`

## ai8x-training Overlay

The files below should be present in this submission under
`./MAX78000/ai8x-training/`. They replace or extend the corresponding files in
the cloned `ai8x-training` repository.

```text
ai8x.py
parsecmd.py
train.py
requirements-base.txt
requirements-datasets.txt

datasets/adl.py
datasets/wisdm.py

models/ai85net-har.py

policies/qat_policy_har.yaml
policies/qat_policy_har_warmstart.yaml

port_har_checkpoint.py
add_har_resnet_relu_identity_layers.py

har_tiny_scratch_fold0.yaml
har_small_scratch_fold0.yaml
har_resnet_scratch_fold0.yaml

pipeline/adl_models_final/
pipeline/adl_models_final_minqat/
pipeline/wisdm_models_final/
```

The core modified upstream files add the small training features needed by our
pipeline, including selecting the best checkpoint by validation loss/top-1 and
running histogram logging safely on Apple/MPS-backed training.

The custom dataset/model/policy files register the ADL and WISDM HAR datasets,
define the MAX78000-compatible HAR student networks, and configure warm-start
QAT. The checkpoint/YAML helper scripts port the PyTorch student checkpoints
from `./Training` into ai8x checkpoints and repair the residual-network YAML
needed for synthesis.

## Pipeline Folders

`pipeline/adl_models_final/` is the main ADL MAX78000 pipeline. It contains the
porting, QAT, quantization, evaluation, and synthesis scripts, plus the fixed
YAML files and result artifacts used for the final ADL numbers.

`pipeline/adl_models_final_minqat/` contains the shorter/minimal-QAT ADL runs
used for comparison.

`pipeline/wisdm_models_final/` contains the corresponding WISDM MAX78000
pipeline and result artifacts.

## Deferred Demo Files

The live UART/demo application will be added after the demo is fixed. For now,
do not treat the UART demo files as part of the required MAX78000 submission
overlay.

## Do Not Copy

Do not copy the full `ai8x-training` or `ai8x-synthesis` repositories as our
submission content. Clone them from upstream and apply only the submitted
overlay files above. Also leave out `.git/`, `__pycache__/`, `.DS_Store`, raw
datasets, and unrelated experimental files.
