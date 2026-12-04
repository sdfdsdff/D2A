# D2A: Exploring Cross-Domain Transferable Attacks via Decoupling Features

Code release prepared from the authors' experimental project, with the four scripts in `best_result_py` as the primary implementation reference.

**Paper:** Lifeng Huang, Wenyong Feng, Han Wang, Haoxing Liu, Chen Wan, and Qiong Huang. *IEEE Transactions on Circuits and Systems for Video Technology*, 36(10), 2026. DOI: `10.1109/TCSVT.2026.3705137`.

[中文复现指南](README_zh.md) · [Implementation mapping and changes](docs/REPRODUCIBILITY.md) · [Required checkpoints](docs/CHECKPOINTS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Release status

The portable entry points and configuration have passed static and dependency-free checks. **Full GPU training and all published ASR results have not been revalidated.** Model weights are distributed separately in the [D2A Google Drive folder](https://drive.google.com/drive/folders/1HYxVnMnW6gBHiwQw-maDFSB3W9KEfOQ6). Download the CD/FD surrogate and BIA initialization checkpoints before training. See the checkpoint inventory for paths. VGG19 uses the non-fog CD checkpoint and ResNet152 uses the dac152_cc1_8 ImageNet CD checkpoint.

The public entry points cover D2A generator fine-tuning, seven cross-domain targets, and torchvision ImageNet CNN evaluation. CLIP, baselines, ablations, and surrogate-preparation experiments are preserved as reference code under `archive/`; they are not advertised as tested commands.

## Layout

```text
train.py                       Unified four-backbone generator fine-tuning
evaluate.py                    Cross-domain / ImageNet evaluation; JSON metrics
check_assets.py                Dependency-free asset inventory
generator.py                   Copied BIA generator architecture
model_layer/                   Eight copied CD/FD feature wrappers
DAC/model.py                   Copied SCM/CCM definitions
d2a/                           Configuration and target-model loading
configs/                       Paper presets and editable dataset paths
archive/best_result_py/         Four byte-for-byte original result scripts
archive/experiments/            Original baselines, ablations, evaluation scripts
archive/preparation/            Original DAC/DenseNet/Response preparation code
checkpoints/                   Local weights, excluded from Git
docs/                          Mapping, provenance, checks and missing assets
tests/                         CLI, configuration, metric and optional tensor tests
tools/                         Local asset copying and integrity verification
```

## Environment

Use Python 3.11 and an isolated environment. `requirements.txt` is a proposed compatibility baseline, not a recovered or GPU-tested experiment environment.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python check_assets.py
```

For GPU execution, install a torch/torchvision build matching your CUDA driver. Default training device is `cuda:0`; `--device cpu` is available for functional checks. ImageNet backbone constructors may download standard torchvision pretrained weights on first use.

## Prepare data and weights

1. Arrange the **50,000-image ImageNet validation set** in `ImageFolder` form: `data/imagenet/val/<class>/<image>`. This is the generator training source used in the paper.
2. Place the eight CD/FD surrogate checkpoints at the paths in `configs/presets.json`, or pass `--cd-checkpoint` and `--fd-checkpoint` explicitly.
3. Retain the BIA initialization checkpoints in `checkpoints/bia/<backbone>/netG_BIA_0.pth`. Training intentionally requires initialization; it does not silently start from random weights.
4. Copy `configs/paths.example.json` to `configs/paths.local.json` and set dataset and target checkpoint locations for evaluation. Relative paths resolve against this release directory. Coarse datasets use torchvision's standard test split. Fine-grained data uses the copied `test.txt` annotations (one-based labels).

Images and the publisher PDF are not bundled. Checkpoint and dataset payloads are excluded from Git. Dataset classes and checkpoint label order must match; do not reorganize ImageNet validation labels arbitrarily.

## Train

```bash
python train.py --backbone vgg16 --train-dir data/imagenet/val --check-only
python train.py --backbone vgg16 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone vgg19 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone res152 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone dense169 --train-dir data/imagenet/val --num-workers 4
```

Defaults: batch size 8, one epoch, Adam learning rate `2e-4`, betas `(0.5, 0.999)`, epsilon `10/255`, equal cosine-loss weights, seed 0. The input transform is resize 256, center crop 224, then tensor conversion. Use `--num-workers 0` on Windows if worker processes are problematic.

| Backbone | CD feature index | FD feature index | Paper layer names |
|---|---:|---:|---|
| VGG16 | 26 | 16 | MaxPool.4 / MaxPool.3 |
| VGG19 | 30 | 27 | MaxPool.4 / MaxPool.4 |
| ResNet152 | 9 | 14 | layer2.block3 / layer2.block8 |
| DenseNet169 | 4 | 10 | DenseBlock1 / DenseBlock4 |

Each run saves `run.json`, `train.jsonl`, checkpoints at original zero-based batch indices 3000 and 6000 (when reached), and a separately named final checkpoint. Existing run folders are not overwritten. `--max-batches 1 --output-dir outputs/smoke` is a smoke test, not a reproduction run.

## Evaluate

```bash
python evaluate.py --checkpoint outputs/vgg16/netG_epoch0_batch6000.pth --paths configs/paths.local.json --output outputs/vgg16_eval.json
python evaluate.py --checkpoint outputs/vgg16/netG_epoch0_batch6000.pth --domains imagenet --paths configs/paths.local.json --output outputs/vgg16_imagenet.json
```

Select the actual checkpoint intentionally. With 50,000 images and batch size 8, the original scripts last save at batch index 6000 and then continue training without saving the end state. The added `netG_epoch0_final.pth` therefore differs from the original last saved artifact. A smaller dataset may never reach batch 6000.

Evaluation reports clean accuracy, adversarial accuracy, ASR over all samples (`100 - adversarial accuracy`, matching the arithmetic in `eval_ASR.py`), and conditional ASR over originally correct predictions. It reports both target-macro and domain-macro AASR; the three DCL backbones must not silently receive the same weighting as one domain. SVHN retains the original checkpoint-specific label mapping `(label - 1) % 10`.

## Citation

```bibtex
@article{huang2026d2a,
  title={Exploring Cross-Domain Transferable Attacks via Decoupling Features},
  author={Huang, Lifeng and Feng, Wenyong and Wang, Han and Liu, Haoxing and Wan, Chen and Huang, Qiong},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  volume={36}, number={10}, year={2026},
  doi={10.1109/TCSVT.2026.3705137}
}
```

## Attribution

The original Alibaba-AAIG MIT license is retained unchanged. The project builds on BIA, DCL, and the content/style-control implementation supplied in the source tree. Consult `THIRD_PARTY_NOTICES.md` before redistribution. No new author copyright owner or third-party license has been invented.
