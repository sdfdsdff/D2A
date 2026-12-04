#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
可视化 7 张图：
1) 原图
2) Pretrain-16
3) Pretrain-23
4) FD-16
5) FD-23
6) CD-26
7) CD-18
并把各自的 4×4 通道热力图网格保存到 ./vis_output 对应子目录
"""

import os
import random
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

# =============== 运行设备设置 ===============
GPU_ID = 2  # 使用 2 号 GPU（从 0 开始计数）
DEVICE = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
# =========================================


# ---------------- 工具函数 ----------------
def _norm_up_1ch(fmap_1hw, up_to=224):
    """单通道特征图插值为 up_to×up_to 并归一化到 0~1，返回 numpy.float32"""
    t = fmap_1hw.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    t = F.interpolate(t, size=(up_to, up_to), mode="bilinear", align_corners=False)[0, 0]
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return t.detach().cpu().numpy().astype(np.float32)


def first16_heatmaps(fmap_chw, up_to=224):
    """从 [C,H,W] 取前 16 个通道，转为 16 张归一化后的单通道图，不足以 0 填充"""
    C = fmap_chw.shape[0]
    num = min(16, C)
    outs = []
    for ci in range(num):
        outs.append(_norm_up_1ch(fmap_chw[ci], up_to=up_to))
    for _ in range(16 - num):
        outs.append(np.zeros((up_to, up_to), dtype=np.float32))
    return outs  # len=16


def tile16_to_rgb(heatmaps_16, pad=2):
    """把 16 张单通道热力图按 4×4 排列并着色为 RGB，返回 uint8[h,w,3]"""
    import matplotlib.cm as cm
    cmap = cm.get_cmap('jet')

    H, W = heatmaps_16[0].shape
    grid_h = 4 * H + pad * 3
    grid_w = 4 * W + pad * 3
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.float32)

    for idx, hm in enumerate(heatmaps_16):
        r = idx // 4
        c = idx % 4
        y = r * (H + pad)
        x = c * (W + pad)
        rgb = cmap(hm)[..., :3].astype(np.float32)  # [H,W,3], 0~1
        grid[y:y+H, x:x+W, :] = rgb

    return (grid * 255).astype(np.uint8)  # RGB uint8


def vis_one(img_tensor, raw_uint8, models, layers_idx, save_paths,
            model1, layer_idx_1_extra, cname,
            layer_idx_fd_extra, layer_idx_cd_extra):
    """
    展示 7 张：
      1) Original
      2) Pretrain-16（保存到 Pretrain_channel）
      3) Pretrain-23（保存到 pretrained_channel_23）
      4) FD-16（保存到 FD_Model_channel）
      5) FD-23（保存到 FD_Model_channel_23）
      6) CD-26（保存到 CD_Model_channel）
      7) CD-18（保存到 CD_Model_channel_18）
    """
    plt.figure(figsize=(31, 5))  # 1 行 7 列

    # 1. 原图
    ax = plt.subplot(1, 7, 1)
    ax.imshow(raw_uint8)
    ax.set_title("Original")
    ax.axis("off")

    # 名称 -> 子图列位置
    pos_map = {
        "Pretrain-16": 2,
        "Pretrain-23": 3,
        "FD-16": 4,
        "FD-23": 5,
        "CD-26": 6,
        "CD-18": 7,
    }

    # 2/4/6. 批量做 3 个主视图（Pretrain-16 / FD-16 / CD-26）
    # models: [("Pretrain", model1), ("FD-Model", model20), ("CD-Model", model21)]
    # layers_idx: [16, 16, 26] 依次对应上面的三个模型
    name_alias = {"Pretrain": "Pretrain-16", "FD-Model": "FD-16", "CD-Model": "CD-26"}

    for idx_m, (name, model) in enumerate(models):
        idx_layer = layers_idx[idx_m]
        model = model.to(DEVICE).eval()
        x = img_tensor.clone().to(DEVICE)

        with torch.no_grad():
            layers_list = model(x)  # 期望返回各层特征列表

        fmap = layers_list[idx_layer][0]  # [C,H,W]
        heatmaps = first16_heatmaps(fmap, up_to=224)
        grid_img = tile16_to_rgb(heatmaps, pad=2)

        # 显示
        title = f"{name_alias[name]} (idx={idx_layer})"
        ax = plt.subplot(1, 7, pos_map[name_alias[name]])
        ax.imshow(grid_img)
        ax.set_title(title)
        ax.axis("off")

        # 保存（三个主视图的 4×4 合成图）
        os.makedirs(os.path.dirname(save_paths[idx_m]), exist_ok=True)
        cv2.imwrite(save_paths[idx_m], cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR))

    # 3. Pretrain-23（展示 + 单独保存）
    with torch.no_grad():
        layers_list_23 = model1.to(DEVICE).eval()(img_tensor.to(DEVICE))
    fmap23 = layers_list_23[layer_idx_1_extra][0]
    grid23 = tile16_to_rgb(first16_heatmaps(fmap23, up_to=224), pad=2)

    ax = plt.subplot(1, 7, pos_map["Pretrain-23"])
    ax.imshow(grid23)
    ax.set_title(f"Pretrain-23 (idx={layer_idx_1_extra})")
    ax.axis("off")

    out_dir_23 = os.path.join("./vis_output_1", "pretrained_channel_23")
    os.makedirs(out_dir_23, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir_23, f"Pretrain23_{cname}.png"),
                cv2.cvtColor(grid23, cv2.COLOR_RGB2BGR))

    # 5. FD-23（展示 + 保存）
    fd_model = dict(models)["FD-Model"].to(DEVICE).eval()
    with torch.no_grad():
        fd_layers = fd_model(img_tensor.to(DEVICE))
    fd_fmap23 = fd_layers[layer_idx_fd_extra][0]
    fd_grid23 = tile16_to_rgb(first16_heatmaps(fd_fmap23, up_to=224), pad=2)

    ax = plt.subplot(1, 7, pos_map["FD-23"])
    ax.imshow(fd_grid23)
    ax.set_title(f"FD-23 (idx={layer_idx_fd_extra})")
    ax.axis("off")

    out_fd23 = os.path.join("./vis_output_1", "FD_Model_channel_23")
    os.makedirs(out_fd23, exist_ok=True)
    cv2.imwrite(os.path.join(out_fd23, f"FD23_{cname}.png"),
                cv2.cvtColor(fd_grid23, cv2.COLOR_RGB2BGR))

    # 7. CD-18（展示 + 保存）
    cd_model = dict(models)["CD-Model"].to(DEVICE).eval()
    with torch.no_grad():
        cd_layers = cd_model(img_tensor.to(DEVICE))
    cd_fmap18 = cd_layers[layer_idx_cd_extra][0]
    cd_grid18 = tile16_to_rgb(first16_heatmaps(cd_fmap18, up_to=224), pad=2)

    ax = plt.subplot(1, 7, pos_map["CD-18"])
    ax.imshow(cd_grid18)
    ax.set_title(f"CD-18 (idx={layer_idx_cd_extra})")
    ax.axis("off")

    out_cd18 = os.path.join("./vis_output_1", "CD_Model_channel_18")
    os.makedirs(out_cd18, exist_ok=True)
    cv2.imwrite(os.path.join(out_cd18, f"CD18_{cname}.png"),
                cv2.cvtColor(cd_grid18, cv2.COLOR_RGB2BGR))

    plt.tight_layout()
    plt.show()
    plt.close()


# ---------------- 主程序 ----------------
def main():
    # 你的 VGG16 包装模型
    from model_layer import Vgg16_all_layer

    # 加载三个模型（按你工程的调用方式：前向返回每层特征列表）
    model1 = Vgg16_all_layer.Vgg16().to(DEVICE)  # 预训练
    model20 = Vgg16_all_layer_shot_noise_Finetune.Vgg16().to(DEVICE)  # FD
    model21 = vgg16_all_layer_scnorm.Vgg16().to(DEVICE)  # CD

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

    # ImageNet val 根目录（按你的路径）
    val_dir = "/nfs/BIA/vis_output/final/"
    ds = datasets.ImageFolder(val_dir, transform=tfm)

    # 随机 50 个类别，每类随机 1 张
    classes = ds.classes
    selected_classes = random.sample(classes, 3)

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

        # 三个“主视图”的保存路径（各一张 4×4 网格）
        save_paths = [
            os.path.join("./vis_output_1", "Pretrain_channel",  f"Pretrain_{cname}.png"),   # 预训练 idx=16
            os.path.join("./vis_output_1", "FD_Model_channel",  f"FD_Model_{cname}.png"),   # FD idx=16
            os.path.join("./vis_output_1", "CD_Model_channel",  f"CD_Model_{cname}.png"),   # CD idx=26
        ]

        # 展示 + 保存，同时额外保存 Pretrain-23、FD-23、CD-18
        vis_one(
            img_t, raw_u8,
            models=models,
            layers_idx=layers_idx,
            save_paths=save_paths,
            model1=model1,
            layer_idx_1_extra=layer_idx_pretrain_23,
            cname=cname,
            layer_idx_fd_extra=layer_idx_fd_23,
            layer_idx_cd_extra=layer_idx_cd_18
        )

    print("[done] 可视化保存在 ./vis_output_1 的各子目录中")


if __name__ == "__main__":
    main()
