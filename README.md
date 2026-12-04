# D2A: Exploring Cross-Domain Transferable Attacks via Decoupling Features

**Paper:** Lifeng Huang, Wenyong Feng, Han Wang, Haoxing Liu, Chen Wan, and Qiong Huang. *IEEE Transactions on Circuits and Systems for Video Technology*, 36(10), 2026. DOI: `10.1109/TCSVT.2026.3705137`.

## Model weights

Download the D2A model weights from [Google Drive](https://drive.google.com/drive/folders/1HYxVnMnW6gBHiwQw-maDFSB3W9KEfOQ6) and place them under this repository's `checkpoints/` directory:

- `surrogates/*.pth` → `checkpoints/surrogates/`
- `generators/<backbone>/*.pth` → `checkpoints/generators/<backbone>/`

For BIA pretrained generator weights, refer to the [BIA paper's source repository](https://github.com/Alibaba-AAIG/Beyond-ImageNet-Attack). Place them at `checkpoints/bia/<backbone>/netG_BIA_0.pth` before training.

## Dataset

For dataset downloads, refer to the [BIA paper's source repository](https://github.com/Alibaba-AAIG/Beyond-ImageNet-Attack).

Arrange the **50,000-image ImageNet validation set** as `data/imagenet/val/<class>/<image>` for generator training. For evaluation, copy `configs/paths.example.json` to `configs/paths.local.json` and set the dataset and target checkpoint paths.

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

## Train

Before training, download the CD and FD model weights and place them in `checkpoints/surrogates/`.

```bash
python train.py --backbone vgg16 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone vgg19 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone res152 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone dense169 --train-dir data/imagenet/val --num-workers 4
```

## Evaluate

```bash
python evaluate.py --checkpoint outputs/vgg16/netG_epoch0_batch6000.pth --paths configs/paths.local.json --output outputs/vgg16_eval.json
python evaluate.py --checkpoint outputs/vgg16/netG_epoch0_batch6000.pth --domains imagenet --paths configs/paths.local.json --output outputs/vgg16_imagenet.json
```

Evaluation reports clean accuracy, adversarial accuracy, and ASR over all samples (`100 - adversarial accuracy`).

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
