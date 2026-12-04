import os
import random
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
from collections import defaultdict

# ====== 你的6个模型 ======
from model_layer import Dense169_all_layer
from model_layer.shot_noise import Dense169_all_layer_shot_noise, Dense169_all_layer_fog, Dense169_all_layer_glass_blur
from model_layer.Response.Dense169 import FDModel_PGD, FDModel_low_light


def denormalize(img_tensor, mean, std):
    """
    img_tensor: [3,H,W] (normalized)
    return: [3,H,W] in [0,1]
    """
    x = img_tensor.clone()
    for c in range(3):
        x[c] = x[c] * std[c] + mean[c]
    return x.clamp(0.0, 1.0)


def feature_to_heatmap(feat_1chw: torch.Tensor) -> np.ndarray:
    """
    feat_1chw: [1,C,H,W]
    return: heatmap [H,W], uint8, range [0,255]
    """
    # 1) 通道聚合，得到每个空间位置的响应强度
    fmap = feat_1chw[0]                          # [C,H,W]
    attn = fmap.abs().mean(dim=0)                # [H,W]，也可试 .max(dim=0)[0]
    
    # 2) 归一化到 [0,255]
    attn = attn - attn.min()
    attn = attn / (attn.max() + 1e-8)
    heat = (attn.detach().cpu().numpy() * 255).astype(np.uint8)
    return heat


def save_heatmap_only(heat_u8: np.ndarray, save_path: str):
    """
    保存纯热力图（彩色）
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)  # BGR
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(5, 5))
    plt.imshow(color)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_overlay(heat_u8: np.ndarray, origin_3hw: torch.Tensor, save_path: str, alpha: float = 0.45):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = (origin_3hw.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)  # RGB
    h, w = img.shape[:2]
    heat_resized = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_color = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 1 - alpha, heat_color, alpha, 0)

    plt.figure(figsize=(5, 5))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_origin(origin_3hw: torch.Tensor, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = origin_3hw.permute(1, 2, 0).cpu().numpy()
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def pick_indices_by_class(dataset, num_classes=5, num_per_class=10, seed=0):
    """
    从ImageFolder中按类别抽样：
    - 随机选 num_classes 个类别
    - 每个类别选 num_per_class 张
    """
    random.seed(seed)

    class_to_indices = defaultdict(list)
    for idx, target in enumerate(dataset.targets):
        class_to_indices[int(target)].append(idx)

    all_classes = list(class_to_indices.keys())
    chosen_classes = random.sample(all_classes, k=num_classes)

    selected = []
    for c in chosen_classes:
        indices = class_to_indices[c]
        if len(indices) < num_per_class:
            picked = indices
        else:
            picked = random.sample(indices, k=num_per_class)
        selected.extend([(c, i) for i in picked])

    return chosen_classes, selected


def build_models(device):
    models_dict = {
        "model_source": Dense169_all_layer.Dense169().to(device).eval(),
        "model_shot_noise": Dense169_all_layer_shot_noise.Dense169().to(device).eval(),
        "model_pgd": FDModel_PGD.Dense169().to(device).eval(),
        "model_low_light": FDModel_low_light.Dense169().to(device).eval(),
        "model_fog": Dense169_all_layer_fog.Dense169().to(device).eval(),
        "model_glass_blur": Dense169_all_layer_glass_blur.Dense169().to(device).eval(),
    }

    for name in models_dict.keys():
        print(f"[Loaded] {name}")

    return models_dict


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ===== 改成你的ImageNet路径（val或train根目录）=====
    img_path = "/data/PUBLIC/dataset/imagenet 2012/val"

    # 总保存目录
    save_root = "./dense169_6models_visualization_10class"
    os.makedirs(save_root, exist_ok=True)

    # ImageNet normalize
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    dataset = datasets.ImageFolder(root=img_path, transform=transform)
    models_dict = build_models(device)

    # 你想看的层索引（Dense169_all_layer类forward返回layers列表的索引）
    target_layer_indices = [0, 4, 6, 8, 10]

    # 随机抽样：5个类别，每类10张，共约50张
    chosen_classes, selected = pick_indices_by_class(
        dataset, num_classes=10, num_per_class=5, seed=0
    )
    print(f"Chosen classes: {chosen_classes}")

    with torch.no_grad():
        for i, (cls_id, data_idx) in enumerate(selected):
            x, y = dataset[data_idx]
            x = x.unsqueeze(0).to(device)  # [1,3,224,224]
            cls_id = int(y)

            # 先把原图（反归一化）准备好，6个模型都复用同一张
            x_denorm = denormalize(x[0].cpu(), mean, std)

            for model_name, model in models_dict.items():
                # 每个模型单独目录
                # 路径结构：save_root/model_name/sample_xxxxx_class_xxx/
                sample_dir = os.path.join(
                    save_root,
                    model_name,
                    f"sample_{i:05d}_class_{cls_id}"
                )
                os.makedirs(sample_dir, exist_ok=True)

                # 1) 保存原图
                save_origin(x_denorm, os.path.join(sample_dir, "origin.png"))

                # 前向得到特征列表
                layers = model(x)  # list，每个元素 [1,C,H,W]

                # 2) 每层保存热力图 + 叠加图
                for idx in target_layer_indices:
                    if idx < len(layers):
                        heat = feature_to_heatmap(layers[idx])  # [H,W], uint8

                        # 纯热力图
                        save_heatmap_only(
                            heat,
                            os.path.join(sample_dir, f"layer_{idx}_heatmap.png")
                        )

                        # 原图叠加热力图（推荐看这个）
                        save_overlay(
                            heat,
                            x_denorm,
                            os.path.join(sample_dir, f"layer_{idx}_overlay.png"),
                            alpha=0.45
                        )

            if i % 10 == 0:
                print(f"Processed {i}/{len(selected)}")

    print(f"Done. All results saved to: {save_root}")


if __name__ == "__main__":
    main()