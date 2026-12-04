#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
可视化 7 张图（单通道版）：
1) 原图
2) Pretrain-16 的指定通道
3) Pretrain-23 的指定通道
4) FD-16 的指定通道
5) FD-23 的指定通道
6) CD-26 的指定通道
7) CD-18 的指定通道

输出：
- 每一张为“单个通道”的伪彩色热力图（jet），尺寸统一为 224×224
- 文件保存到 ./vis_output 对应子目录，文件名会带上通道编号后缀 _ch{idx}.png
"""

import os
import random
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt

from torchvision import transforms, datasets
from PIL import Image

# 这些导入保留以兼容你的工程结构（有的未直接使用）
from model_layer import Res152_all_layer  # 未使用，保留
from model_layer.DAC_model_all_layer import vgg16_all_layer_scnorm, Res152_all_layer_DAC_cc1
from model_layer.shot_noise import Vgg16_all_layer_shot_noise_Finetune, Res152_all_layer_shot_noise_Finetune

# =============== 运行设备与默认参数 ===============
GPU_ID = 2
DEVICE = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")

# 默认可视化的通道（可用 --ch 覆盖）
CHANNEL_IDX = 15

# 统一上采样到的分辨率
UPSAMPLE_TO = 224
# =========================================


# ---------------- 工具函数 ----------------
def colorize_one_channel(fmap_1hw, up_to=224):
    """
    单通道特征图 -> 归一化 -> 上采样 -> 伪彩色
    返回 uint8 RGB[h,w,3]
    """
    import matplotlib.cm as cm
    t = fmap_1hw.unsqueeze(0).unsqueeze(0)              # [1,1,H,W]
    t = F.interpolate(t, size=(up_to, up_to), mode="bilinear", align_corners=False)[0, 0]
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)      # 0~1
    hm = t.detach().cpu().numpy().astype(np.float32)    # [H,W]
    rgb = cm.get_cmap("jet")(hm)[..., :3]               # 0~1
    return (rgb * 255).astype(np.uint8)                 # uint8


def vis_one_channel(img_tensor,
                    raw_uint8,
                    models,
                    layers_idx,
                    save_paths,
                    model1,
                    layer_idx_1_extra,
                    cname,
                    layer_idx_fd_extra,
                    layer_idx_cd_extra,
                    channel_idx=0,
                    up_to=224):
    """
    仅可视化每个指定层的“同一个通道 channel_idx”
    展示 7 张：
      Original / Pretrain-16 / Pretrain-23 / FD-16 / FD-23 / CD-26 / CD-18
    """
    plt.figure(figsize=(21, 4))  # 1 行 7 列

    # 1. 原图
    ax = plt.subplot(1, 7, 1)
    ax.imshow(raw_uint8)
    ax.set_title("Original")
    ax.axis("off")

    pos_map = {"Pretrain-16": 2, "Pretrain-23": 3, "FD-16": 4, "FD-23": 5, "CD-26": 6, "CD-18": 7}
    name_alias = {"Pretrain": "Pretrain-16", "FD-Model": "FD-16", "CD-Model": "CD-26"}

    # 2/4/6. 三个主视图：Pretrain-16 / FD-16 / CD-26
    for idx_m, (name, model) in enumerate(models):
        idx_layer = layers_idx[idx_m]
        model = model.to(DEVICE).eval()
        with torch.no_grad():
            layers_list = model(img_tensor.to(DEVICE))     # 期望返回各层特征列表
        fmap = layers_list[idx_layer][0]                    # [C,H,W]
        ch = int(np.clip(channel_idx, 0, fmap.shape[0]-1)) # 防越界
        rgb = colorize_one_channel(fmap[ch], up_to=up_to)

        ax = plt.subplot(1, 7, pos_map[name_alias[name]])
        ax.imshow(rgb)
        ax.set_title(f"{name_alias[name]} L{idx_layer} C{ch}")
        ax.axis("off")

        # 保存
        os.makedirs(os.path.dirname(save_paths[idx_m]), exist_ok=True)
        out_path = save_paths[idx_m].replace(".png", f"_ch{ch}.png")
        cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # 3. Pretrain-23
    with torch.no_grad():
        fmap23 = model1.to(DEVICE).eval()(img_tensor.to(DEVICE))[layer_idx_1_extra][0]
    ch = int(np.clip(channel_idx, 0, fmap23.shape[0]-1))
    rgb23 = colorize_one_channel(fmap23[ch], up_to=up_to)
    ax = plt.subplot(1, 7, pos_map["Pretrain-23"])
    ax.imshow(rgb23)
    ax.set_title(f"Pretrain-23 L{layer_idx_1_extra} C{ch}")
    ax.axis("off")
    out_dir_23 = os.path.join("./vis_output_1", "pretrained_channel_23")
    os.makedirs(out_dir_23, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir_23, f"Pretrain23_{cname}_ch{ch}.png"),
                cv2.cvtColor(rgb23, cv2.COLOR_RGB2BGR))

    # 5. FD-23
    fd_model = dict(models)["FD-Model"].to(DEVICE).eval()
    with torch.no_grad():
        fd_fmap23 = fd_model(img_tensor.to(DEVICE))[layer_idx_fd_extra][0]
    ch = int(np.clip(channel_idx, 0, fd_fmap23.shape[0]-1))
    fd_rgb23 = colorize_one_channel(fd_fmap23[ch], up_to=up_to)
    ax = plt.subplot(1, 7, pos_map["FD-23"])
    ax.imshow(fd_rgb23)
    ax.set_title(f"FD-23 L{layer_idx_fd_extra} C{ch}")
    ax.axis("off")
    out_fd23 = os.path.join("./vis_output_1", "FD_Model_channel_23")
    os.makedirs(out_fd23, exist_ok=True)
    cv2.imwrite(os.path.join(out_fd23, f"FD23_{cname}_ch{ch}.png"),
                cv2.cvtColor(fd_rgb23, cv2.COLOR_RGB2BGR))

    # 7. CD-18
    cd_model = dict(models)["CD-Model"].to(DEVICE).eval()
    with torch.no_grad():
        cd_fmap18 = cd_model(img_tensor.to(DEVICE))[layer_idx_cd_extra][0]
    ch = int(np.clip(channel_idx, 0, cd_fmap18.shape[0]-1))
    cd_rgb18 = colorize_one_channel(cd_fmap18[ch], up_to=up_to)
    ax = plt.subplot(1, 7, pos_map["CD-18"])
    ax.imshow(cd_rgb18)
    ax.set_title(f"CD-18 L{layer_idx_cd_extra} C{ch}")
    ax.axis("off")
    out_cd18 = os.path.join("./vis_output_1", "CD_Model_channel_18")
    os.makedirs(out_cd18, exist_ok=True)
    cv2.imwrite(os.path.join(out_cd18, f"CD18_{cname}_ch{ch}.png"),
                cv2.cvtColor(cd_rgb18, cv2.COLOR_RGB2BGR))

    plt.tight_layout()
    plt.show()
    plt.close()


# ---------------- 主程序 ----------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir",
                        default="/nfs/BIA/vis_output/final/",
                        type=str,
                        help="ImageNet val 根目录")
    parser.add_argument("--num_classes",
                        default=3,
                        type=int,
                        help="随机抽取的类别数")
    parser.add_argument("--ch",
                        default=CHANNEL_IDX,
                        type=int,
                        help="可视化的通道编号，从 0 开始")
    return parser.parse_args()


def main():
    args = parse_args()

    # 你的 VGG16 包装模型（按你的工程：前向返回每层特征列表）
    from model_layer import Vgg16_all_layer
    model1 = Vgg16_all_layer.Vgg16().to(DEVICE)                           # 预训练
    model20 = Vgg16_all_layer_shot_noise_Finetune.Vgg16().to(DEVICE)      # FD
    model21 = vgg16_all_layer_scnorm.Vgg16().to(DEVICE)                    # CD

    # 展示层索引
    layer_idx_pretrain_16 = 16   # 预训练 16
    layer_idx_fd_16 = 16         # FD 16
    layer_idx_cd_26 = 9         # CD 26
    layer_idx_pretrain_23 = 9   # 预训练 23（额外）

    # 新增的两个索引
    layer_idx_fd_23 = 9         # FD 23（新增）
    layer_idx_cd_18 = 18         # CD 18（新增）

    models = [("Pretrain", model1), ("FD-Model", model20), ("CD-Model", model21)]
    layers_idx = [layer_idx_pretrain_16, layer_idx_fd_16, layer_idx_cd_26]

    # 预处理
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ImageNet val 数据
    ds = datasets.ImageFolder(args.val_dir, transform=tfm)

    # 随机若干类别，每类随机 1 张
    classes = ds.classes
    if len(classes) == 0:
        raise RuntimeError(f"未在 {args.val_dir} 下找到类别文件夹")
    num_c = min(args.num_classes, len(classes))
    selected_classes = random.sample(classes, num_c)

    # 类别 -> 样本下标列表
    label_to_indices = {}
    for idx, (_, label) in enumerate(ds.samples):
        label_to_indices.setdefault(label, []).append(idx)

    for cname in selected_classes:
        label = ds.class_to_idx[cname]
        idx_list = label_to_indices.get(label, [])
        if not idx_list:
            continue
        i = random.choice(idx_list)

        # 前向输入
        img_t, _ = ds[i]
        img_t = img_t.unsqueeze(0)  # [1,3,224,224]

        # 原图（保持颜色）
        img_path = ds.samples[i][0]
        img_pil = Image.open(img_path).convert("RGB")
        raw_u8 = np.array(img_pil)

        # 原图单独保存
        original_folder = os.path.join("./vis_output_1", "Original_channel")
        os.makedirs(original_folder, exist_ok=True)
        original_path = os.path.join(original_folder, f"Original_{cname}.png")
        img_pil.save(original_path)

        # 三个“主视图”的保存路径（各一张单通道伪彩色图）
        save_paths = [
            os.path.join("./vis_output_1", "Pretrain_channel",  f"Pretrain_{cname}.png"),   # 预训练 idx=16
            os.path.join("./vis_output_1", "FD_Model_channel",  f"FD_Model_{cname}.png"),   # FD idx=16
            os.path.join("./vis_output_1", "CD_Model_channel",  f"CD_Model_{cname}.png"),   # CD idx=26
        ]

        # 展示 + 保存，同时额外保存 Pretrain-23、FD-23、CD-18
        vis_one_channel(
            img_t, raw_u8,
            models=models,
            layers_idx=layers_idx,
            save_paths=save_paths,
            model1=model1,
            layer_idx_1_extra=layer_idx_pretrain_23,
            cname=cname,
            layer_idx_fd_extra=layer_idx_fd_23,
            layer_idx_cd_extra=layer_idx_cd_18,
            channel_idx=args.ch,
            up_to=UPSAMPLE_TO
        )

    print("[done] 可视化保存在 ./vis_output_1 的各子目录中")


if __name__ == "__main__":
    main()
