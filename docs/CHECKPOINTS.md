# Required checkpoints

Checkpoint payloads are excluded from Git. Download the weights from the [D2A Google Drive folder](https://drive.google.com/drive/folders/1HYxVnMnW6gBHiwQw-maDFSB3W9KEfOQ6) and place them at the release paths below. The four BIA checkpoints are generator initializations, **not D2A result checkpoints**.

| Preset | Release path | Original checkpoint identity |
|---|---|---|
| VGG16 CD | checkpoints/surrogates/vgg16_cd.pth | DAC/logs/vgg16_ccnorm/ImageNet/checkpoints/best.pth |
| VGG16 FD | checkpoints/surrogates/vgg16_fd.pth | model/VGG16_finetune/FineVGG16_shot_noise_val_1000.pth |
| VGG19 CD | checkpoints/surrogates/vgg19_cd.pth | DAC/logs/vgg19_sc/ImageNet/checkpoints/best.pth |
| VGG19 FD | checkpoints/surrogates/vgg19_fd.pth | model/Vgg19_finetune/FineVgg19_shot_noise.pth |
| Res152 CD | checkpoints/surrogates/res152_cd.pth | DAC/logs/dac152_cc1_8/ImageNet/checkpoints/best.pth |
| Res152 FD | checkpoints/surrogates/res152_fd.pth | model/Res152_finetune/FineRes152_shot_noise_val_1000.pth |
| Dense169 CD | checkpoints/surrogates/dense169_cd.pth | DAC/logs/densenet169_ccnorm_new/checkpoints/best.pth |
| Dense169 FD | checkpoints/surrogates/dense169_fd.pth | model/DenseNet169_Finetune/FineDensenet169_shot_noise.pth |

`checkpoint_inventory.json` records the exact original torch.load paths parsed from the eight source wrappers. These are historical source locations, not portable default paths or public download links.

## Evaluation weights

- Coarse domains: place state dictionaries named `cifar10.pth`, `cifar100.pth`, `stl10.pth`, and `svhn.pth` under the configured `target_weights` directory. The original source comes from pytorch-playground/BIA; architecture and class ordering must match. The original model URLs are retained in copied model files for provenance, but their availability has not been checked.
- Fine-grained domains: nine `.pth` target weights are present in the original `DCL_finegrained/model` directory. Use `python tools/copy_local_assets.py --source ..` to copy them into `checkpoints/targets/dcl`. No target weight is treated as a trained D2A generator.
- ImageNet CNNs: standard torchvision `IMAGENET1K_V1` weights, fetched by torchvision if not cached.
- Pretrained D2A generator weights are in the Drive folder under `generators/`. The four `best_result_py` files are training code, not serialized results.

Use the exact trained CD/FD state dictionaries for full comparisons. This release does not replace missing trained weights with random parameters or substitute BIA results for D2A.
