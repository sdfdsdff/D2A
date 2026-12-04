# Paper-to-code mapping and release changes

## Primary source of truth

The user's four `best_result_py` scripts are preserved byte-for-byte in `archive/best_result_py/`. The new `train.py` consolidates their default active training paths. Non-default RN/DA experiments are not exposed as switches because several old branches reference variables that do not exist in the default ensemble path.

| Preset | Original file | Active CD wrapper | Active FD wrapper |
|---|---|---|---|
| vgg16 | train_vgg16_scnorm.py | vgg16_all_layer_scnorm | Vgg16_all_layer_shot_noise_Finetune |
| vgg19 | train_vgg19_scnorm_last.py | vgg19_all_layer_scnorm_fog | vgg19_all_layer_shot_noise |
| res152 | train_res152_DAC(block3+block8)_last.py | Res152_all_layer_cc1_direct | Res152_all_layer_shot_noise_Finetune |
| dense169 | train_dense169_1.py | DenseNet169_CCM_conv1 | Dense169_all_layer_shot_noise |

Model order, layer indices, generator architecture, projection, ImageNet normalization, Adam hyperparameters and equal-weight cosine objectives follow the active source paths. All four active loops train on clean source data; additional synthetic datasets are constructed in some original scripts but their loaders are not iterated by the generator training loop.

## Deliberate engineering changes

1. Copied surrogate constructors now require `checkpoint` and deserialize on CPU. Architecture/state-key names and forward methods were retained.
2. The unified training CLI imports model code after parsing and checking paths. It has a main guard for Windows and explicit worker/device options.
3. Unused surrogate instances and unused synthetic data loaders were removed. Surrogate parameters are frozen; gradients through the adversarial input remain enabled. Clean feature evaluation runs without gradient tracking.
4. Losses are the sum of two flattened-feature cosine similarities. Original all-ones attention multiplications are omitted because they are identities.
5. Each original save step is named separately; an end-of-epoch checkpoint and structured logs are added. Runs refuse to overwrite an existing run directory.
6. DCL target loading removes `module.` only when present and checks state keys strictly. The old loader silently discarded nonmatching keys and retained random parameters; the portable loader fails instead.
7. Coarse target loading now respects local checkpoint paths. It no longer ignores those paths and always downloads. Provide state-dict checkpoints; old pickled full-model artifacts require separate conversion in their original trusted environment.
8. DCL paths are configured through JSON. The annotation format and DCL prediction aggregation are retained. The original SVHN label mapping is retained deliberately.
9. Current-Python/Pillow compatibility adjustments are confined to copied transform helpers. Unsupported historical scripts remain in the archive.

Removing unused initializations changes random number consumption and can change shuffled sample order. No bitwise equivalence or numerical ASR match is claimed. The optional tensor test needs PyTorch and must be run in the actual training environment.

## DenseNet CD implementation

The DenseNet CD wrapper now uses the author-specified `model_layer/DenseNet169/Dense169_CCM_conv1.py`. It traverses torchvision `_DenseBlock` modules directly and replaces their `_DenseLayer` children with `DenseLayerWithCCNorm_new`, using the `densenet169_ccnorm_new` checkpoint. The release wrapper only makes the checkpoint an explicit argument and loads it on CPU before device placement.

## Scope limits

- Surrogate training recipes were found as experimental preparation scripts, not as a complete validated four-backbone pipeline with exact checkpoints and environment versions. They are archived as references, not substituted with invented hyperparameters.
- CLIP and other baseline/ablation scripts are archived; they retain historical dependencies and machine-specific paths.
- The selected CNN ImageNet evaluation is a new portable consolidation. Its 299-pixel Inception preprocessing must be checked against the exact experiment used for a published table.
- The provided PDF was read to verify title, authors, DOI, source data, hyperparameters and layer choices. Publisher PDF and full text are not redistributed.
- No paper result table was synthesized from code or presented as a measured result.

## Validation performed

Dependency-free unit tests cover metric denominators, zero-denominator behavior, CLI help, missing-file failure, path resolution and all eight wrapper constructors. Syntax and SHA-256 provenance are checked by `tools/verify_release.py`. The current bundled Python runtime lacks torch/torchvision; tensor checks are skipped and full experiments are pending. `validation_report.json` is the machine-readable check record.
