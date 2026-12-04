import os

import cv2
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib

from model_layer import Res152_all_layer
from model_layer.DAC_model_all_layer import vgg16_all_layer_scnorm, Res152_all_layer_DAC_cc1
from model_layer.shot_noise import Vgg16_all_layer_shot_noise_Finetune, Res152_all_layer_shot_noise_Finetune

# matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import transforms, datasets
from pathlib import Path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- 工具函数 ----------------

def fmap_avg(fmap_chw, up_to=224):
    """
    对每个通道的特征图进行平均，返回 [H, W] 的特征图
    fmap_chw: [C, H, W]，每个通道的特征图
    """
    # 对每个通道进行平均
    avg_map = fmap_chw.mean(dim=0, keepdim=False)  # [H, W]
    avg_map = F.interpolate(avg_map.unsqueeze(0).unsqueeze(0), size=(up_to, up_to), mode="bilinear", align_corners=False)[0, 0]
    avg_map = (avg_map - avg_map.min()) / (avg_map.max() - avg_map.min() + 1e-8)
    return avg_map.detach().cpu().numpy()


def vis_one(img_tensor, raw_uint8, models, layers_idx, save_paths):
    """
    models: [("name", model), ...]
    layers_idx: 每个模型对应的目标层索引 list
    save_paths: 每个模型可视化保存路径的列表
    """
    rows, cols = 2, len(models)  # 1 row for original image, 1 row for feature maps
    plt.figure(figsize=(15, 8))  # Adjust size for 5 subplots

    # 原图显示
    ax = plt.subplot(rows, cols, 1)
    ax.imshow(raw_uint8)  # 原始图像
    ax.set_title(f"Original Image")
    ax.axis("off")

    for c, (name, model) in enumerate(models):
        idx = layers_idx[c]
        # 确保模型在设备上
        model = model.to(DEVICE)  # 确保每个模型都在同一设备上
        x = img_tensor.clone().to(DEVICE).requires_grad_(True)  # 确保输入也在同一设备上
        layers_list = model(x)

        # 特征图：获取指定层的特征图并计算每个通道的平均值
        fmap = layers_list[idx][0]  # 获取该层的特征图 [C,H,W]
        fmap_avg_map = fmap_avg(fmap, up_to=224)

        # 显示特征图
        ax = plt.subplot(rows, cols, 2 + c)
        ax.imshow(fmap_avg_map, cmap="jet")
        ax.set_title(f"{name} fmap avg (idx={idx})")
        ax.axis("off")

        # 保存单个可视化图像
        os.makedirs(os.path.dirname(save_paths[c]), exist_ok=True)
        plt.imsave(save_paths[c], fmap_avg_map, cmap="jet")

    plt.tight_layout()

    # 显示图像
    plt.show()  # 显示图像


    plt.close()


# ---------------- 主程序 ----------------
def main():
    # 设置模型加载
    from model_layer import Vgg16_all_layer

    # 加载模型
    model1 = Vgg16_all_layer.Vgg16().to(DEVICE)  # 预训练模型
    model20 = Vgg16_all_layer_shot_noise_Finetune.Vgg16().to(DEVICE)  # FD-Model
    model21 = vgg16_all_layer_scnorm.Vgg16().to(DEVICE)  # CD-Model

    # 设置要可视化的层索引
    layer_idx_1 = 23  # 预训练模型的第 16 层（ReLU3_3）
    layer_idx_20 = 16  # FD-Model的第 16 层（ReLU3_3）
    layer_idx_21 = 26  # CD-Model的第 26 层（ReLU5_2）

    # 组合成一个列表
    models = [("Pretrain", model1), ("FD-Model", model20), ("CD-Model", model21)]
    layers_idx = [layer_idx_1, layer_idx_20, layer_idx_21]

    # 数据预处理
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    tfm_raw = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    val_dir = "/nfs/BIA/vis_output/Original/2"
    ds = datasets.ImageFolder(val_dir, transform=tfm)
    ds_raw = datasets.ImageFolder(val_dir, transform=tfm_raw)

    # 选择图片进行可视化
    limit = 50  # 可选：限制可视化的图片数量
    for i in range(min(limit, len(ds))):
        img_t, _ = ds[i]  # 标准化后的图片
        img_t = img_t.unsqueeze(0)
        raw_u8 = (ds_raw[i][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # 原图

        # 为每个模型生成单独的保存路径，并保存图像
        original_folder = os.path.join("./vis_output", "Original")
        os.makedirs(original_folder, exist_ok=True)
        original_path = os.path.join(original_folder, f"Original_sample_{i:03d}.png")
        cv2.imwrite(original_path, raw_u8)  # 保存原图

        # 为每个模型生成可视化保存路径
        save_paths = [
            os.path.join("./vis_output", "Pretrain_2_23", f"Pretrain_sample_{i:03d}.png"),
            os.path.join("./vis_output", "FD_Model", f"FD_Model_sample_{i:03d}.png"),
            os.path.join("./vis_output", "CD_Model", f"CD_Model_sample_{i:03d}.png")
        ]

        # 调用 vis_one 进行可视化并保存
        vis_one(img_t, raw_u8, models, layers_idx, save_paths)

    print(f"[done] 可视化保存在 './vis_output' 文件夹")

if __name__ == "__main__":
    main()
