# D2A 开源与复现说明

本目录根据论文 **Exploring Cross-Domain Transferable Attacks via Decoupling Features** 整理。以你指定的 `best_result_py` 四个文件为主实验依据。所有原文件都通过复制引入，新入口与适配修改仅发生在本目录。

## 当前交付内容

- `archive/best_result_py/`：四份原始结果脚本逐字节保留，方便追溯。
- `train.py`：统一的 VGG16 / VGG19 / ResNet152 / DenseNet169 生成器微调入口。
- `evaluate.py`：七个跨域目标，以及 ImageNet 上七种 torchvision CNN 的评测入口，输出 JSON。
- `model_layer/`、`DAC/model.py`、`generator.py`：从原项目复制的模型和模块。
- `configs/`：论文层索引、权重和数据路径配置。
- `archive/experiments/`、`archive/preparation/`：保留原有消融、基线、CLIP、模型准备等实验脚本，用作参考，未宣称它们已经移植可运行。
- 四个 BIA 初始化生成器权重已复制到 `checkpoints/bia/`；权重和数据由 `.gitignore` 排除，不会被普通 `git add .` 加入。
- 中英文文档、引用信息、原上游许可证、来源 SHA-256 清单、检查工具和测试。

**完整 GPU 训练与论文所有 ASR 数值尚未重新验证。** 模型权重单独放在 [D2A Google Drive 文件夹](https://drive.google.com/drive/folders/1HYxVnMnW6gBHiwQw-maDFSB3W9KEfOQ6)，不提交到 Git。运行前按 [权重说明](docs/CHECKPOINTS.md) 将权重放到对应位置。

## 使用顺序

1. 进入本目录，使用 Python 3.11 建立独立环境，安装 `requirements.txt`。该文件是待验证的兼容环境建议，不能视为论文原环境。
2. 将 ImageNet **验证集**按 `ImageFolder` 类别目录组织，共 50,000 张图。生成器训练使用验证集，不是完整 ImageNet 训练集。
3. 从上述网盘下载八个 CD/FD 权重及 BIA 初始化权重，执行 `python check_assets.py` 检查。缺失文件时返回非零状态是预期行为。
4. 运行训练入口，或先用 `--check-only` 检查路径。运行命令示例：

```bash
python train.py --backbone vgg16 --train-dir data/imagenet/val --check-only
python train.py --backbone vgg16 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone vgg19 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone res152 --train-dir data/imagenet/val --num-workers 4
python train.py --backbone dense169 --train-dir data/imagenet/val --num-workers 4
```

Windows 可保留默认 `--num-workers 0`。设备默认 `cuda:0`，可用 `--device cuda:1` 指定；所有自定义权重先加载到 CPU，再迁移到指定设备。输入图像调整至 256 后中心裁剪为 224；默认 batch size 8、epoch 1、学习率 0.0002、epsilon 10/255、两个损失权重各 1。

5. 复制配置 `configs/paths.example.json` 为 `configs/paths.local.json`，填写目标数据和权重路径。相对路径均以本目录为基准。运行：

```bash
python evaluate.py --checkpoint outputs/vgg16/netG_epoch0_batch6000.pth --paths configs/paths.local.json --output outputs/vgg16_eval.json
```

原项目的九个 DCL 目标权重可以使用下面的工具复制过来；工具不会移动、修改或删除来源文件，也不会覆盖内容不同的目标文件：

```bash
python tools/copy_local_assets.py --source ..
```

## 与结果可比性有关的细节

- 训练需要 BIA 初始化权重，不能用随机初始化替代后仍称为同一复现设置。
- 根据作者最终确认，VGG19 CD 使用非 `fog` 版本，ResNet152 CD 使用 `dac152_cc1_8/ImageNet` 权重；DenseNet169 CD 已改用作者指定的正确实现 `model_layer/DenseNet169/Dense169_CCM_conv1.py`，对应 `densenet169_ccnorm_new` 权重。部分旧输出文件名含有 `fog`，不能据此选错权重。
- 原脚本在从 0 开始的第 3000、6000 个 batch 保存，同一个 epoch 内会覆盖同名权重。整理版保留这两个节点并分别命名，额外保存 `final`。最后一个 batch 的权重与旧脚本最后保存的权重不是同一训练状态。
- 新入口移除了没有参与损失的模型初始化和数据加载，冻结代理模型参数以减少显存；这些工程整理可能改变随机数消耗与数值细节，**不能承诺逐位复现**。原脚本保留在归档中。
- 原 `eval.py` 多处打印的是准确率；`eval_ASR.py` 以错误分类计数。整理版明确区分全部样本 ASR 和原本分类正确样本上的 ASR，不混用分母。
- DenseNet169 CD 已替换为作者指定的正确包装器，见 [复现差异说明](docs/REPRODUCIBILITY.md)。

## 检查与发布

```bash
python -m unittest discover -s tests -v
python tools/verify_release.py --source-root ..
```

`docs/source_manifest.json` 记录复制来源和原文件 SHA-256；`docs/validation_report.json` 记录检查结果与新目录中已修改的副本。原始文件的哈希应全部保持一致。

仓库以本目录为根目录，模型权重下载地址见上文。当前保留的 `LICENSE` 是原 Alibaba-AAIG MIT 文本，不冒用你的姓名改写上游版权。上游授权范围见 `THIRD_PARTY_NOTICES.md`。
