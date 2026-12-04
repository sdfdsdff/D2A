import os, glob

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet152_Weights
from transformers import CLIPModel, CLIPTokenizer
import os
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# -------------------------
# 1) Dataset: 读取 batch_*.pt
# -------------------------
class ImageNetValUAPDataset(Dataset):
    """
    从 ImageNet val 原图读取 clean image，并加上同一个 universal perturbation delta。

    clean image: [3,H,W] in [0,1]
    delta:       [3,H,W] or [1,3,H,W]
    adv:         clamp(clean + delta, 0, 1)
    """
    def __init__(
        self,
        val_root: str,
        delta_path: str,
        image_size: int = 224,
    ):
        super().__init__()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),   # [0,1]
        ])

        self.dataset = ImageFolder(
            root=val_root,
            transform=self.transform
        )

        assert len(self.dataset) > 0, f"No images found in {val_root}"
        assert os.path.isfile(delta_path), f"delta.pth not found: {delta_path}"

        delta_obj = torch.load(delta_path, map_location="cpu")

        # 兼容不同保存格式
        if isinstance(delta_obj, dict):
            if "delta" in delta_obj:
                delta = delta_obj["delta"]
            elif "perturbation" in delta_obj:
                delta = delta_obj["perturbation"]
            elif "uap" in delta_obj:
                delta = delta_obj["uap"]
            else:
                raise KeyError(
                    f"Unknown delta dict keys: {list(delta_obj.keys())}. "
                    "Please check the saved delta.pth format."
                )
        else:
            delta = delta_obj

        delta = delta.detach().float().cpu()

        # 兼容 [1,3,H,W]
        if delta.dim() == 4:
            assert delta.size(0) == 1, f"Unsupported delta shape: {delta.shape}"
            delta = delta.squeeze(0)

        assert delta.dim() == 3 and delta.size(0) == 3, f"Unsupported delta shape: {delta.shape}"

        # 如果 delta 尺寸不是 image_size，则插值到 clean image 尺寸
        if delta.shape[-2:] != (image_size, image_size):
            delta = F.interpolate(
                delta.unsqueeze(0),
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False
            ).squeeze(0)

        self.delta = delta

        print(f"[Dataset] ImageNet val root: {val_root}")
        print(f"[Dataset] Total images: {len(self.dataset)}")
        print(f"[Dataset] Loaded delta from: {delta_path}")
        print(f"[Dataset] delta shape: {tuple(self.delta.shape)}")
        print(f"[Dataset] delta range: [{self.delta.min().item():.6f}, {self.delta.max().item():.6f}]")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]          # x: [3,224,224], in [0,1]
        adv = torch.clamp(x + self.delta, 0.0, 1.0)
        return adv, y


# -------------------------
# 2) CLIP zero-shot ImageNet wrapper
#    - 输入: x in [0,1]
#    - 内部: resize(若需要) + normalize + get_image_features + zero-shot logits
# -------------------------
class CLIPZeroShotImageNet(nn.Module):
    def __init__(self, clip_path: str, device: str = "cuda"):
        super().__init__()
        self.device = device

        # CLIP 标准归一化参数（HF/OpenAI CLIP 常用）
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1,3,1,1))

        # 离线加载
        try:
            self.clip = CLIPModel.from_pretrained(
                clip_path, local_files_only=True, use_safetensors=True
            ).to(device).eval()
        except Exception:
            # 有些本地权重可能不是 safetensors
            self.clip = CLIPModel.from_pretrained(
                clip_path, local_files_only=True, use_safetensors=False
            ).to(device).eval()

        tokenizer = CLIPTokenizer.from_pretrained(clip_path, local_files_only=True)

        # 图像输入尺寸（224 或 336）
        self.image_size = int(self.clip.vision_model.config.image_size)

        # ImageNet 1000 类名（torchvision 标准顺序）
        categories = ResNet152_Weights.IMAGENET1K_V2.meta["categories"]
        prompts = [f"a photo of a {c}" for c in categories]
        text_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)

        with torch.no_grad():
            text_features = self.clip.get_text_features(**text_inputs)  # [1000, D]
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.register_buffer("text_features", text_features)

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """
        x01: [B,3,H,W] in [0,1]
        """
        # resize 到 CLIP 需要的输入尺寸
        if x01.shape[-1] != self.image_size or x01.shape[-2] != self.image_size:
            x01 = F.interpolate(x01, size=(self.image_size, self.image_size),
                                mode="bilinear", align_corners=False)

        # normalize
        x = (x01 - self.mean) / self.std

        img_features = self.clip.get_image_features(pixel_values=x)  # [B, D]
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        logit_scale = self.clip.logit_scale.exp()
        logits = logit_scale * (img_features @ self.text_features.t())  # [B,1000]
        return logits

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from torchvision.models import ResNet152_Weights

class OpenCLIPRN50ZeroShotImageNet_Offline(nn.Module):
    """
    离线加载 timm/resnet50_clip.openai 的 open_clip RN50 权重（safetensors）
    不访问 HuggingFace
    """
    def __init__(self, ckpt_path: str, device: str = "cuda", use_logit_scale: bool = True):
        super().__init__()
        self.device = device
        self.use_logit_scale = use_logit_scale

        # 1) 建 RN50 模型结构（不带 pretrained，避免联网）
        model = open_clip.create_model("RN50", pretrained=None)
        model = model.to(device).eval()

        # 2) 从本地 safetensors 权重加载
        # ckpt_path 指向 open_clip_model.safetensors
        assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
        open_clip.load_checkpoint(model, ckpt_path)

        self.model = model
        self.tokenizer = open_clip.get_tokenizer("RN50")

        # RN50 输入尺寸通常 224
        img_size = getattr(self.model.visual, "image_size", 224)
        if isinstance(img_size, (tuple, list)):
            img_size = img_size[0]
        self.image_size = int(img_size)

        # CLIP normalize
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1,3,1,1))

        # ImageNet 1000 prompts
        categories = ResNet152_Weights.IMAGENET1K_V2.meta["categories"]
        prompts = [f"a photo of a {c}" for c in categories]

        with torch.no_grad():
            text_tokens = self.tokenizer(prompts).to(device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.register_buffer("text_features", text_features)

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        # resize
        if x01.shape[-1] != self.image_size or x01.shape[-2] != self.image_size:
            x01 = F.interpolate(x01, size=(self.image_size, self.image_size),
                                mode="bilinear", align_corners=False)

        # normalize
        x = (x01 - self.mean) / self.std

        img_features = self.model.encode_image(x)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        logits = img_features @ self.text_features.t()
        if self.use_logit_scale and hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp()
        return logits

class CLIPRN101ZeroShotImageNetOffline(nn.Module):
    """
    CLIP-ResNet101 (RN101) 离线 zero-shot ImageNet 1000 类
    - 图像: encode_image -> L2 norm
    - 文本: 1000 prompts -> encode_text -> L2 norm
    - logits: cosine similarity (可选乘 logit_scale)
    """
    def __init__(self, ckpt_path: str, device: str = "cuda", use_logit_scale: bool = True):
        super().__init__()
        self.device = device
        self.use_logit_scale = use_logit_scale

        # 1) 建 RN101 结构（不带 pretrained，避免联网）
        model = open_clip.create_model("RN101", pretrained=None)
        model = model.to(device).eval()

        # 2) 从本地 safetensors 权重加载
        assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
        info = open_clip.load_checkpoint(model, ckpt_path)
        print("[RN101] load_checkpoint info:", info)

        # 统计一下参数绝对值均值（随机初始化 vs 预训练差别非常明显）
        with torch.no_grad():
            s = 0.0
            n = 0
            for p in model.parameters():
                if p is None:
                    continue
                s += p.abs().mean().item()
                n += 1
            print(f"[RN101] mean(|param|) over {n} tensors = {s / n:.6f}")
        print("[RN50x4] logit_scale(raw):", float(model.logit_scale.data))

        self.model = model
        self.tokenizer = open_clip.get_tokenizer("RN101")

        # RN101 输入尺寸通常 224
        img_size = getattr(self.model.visual, "image_size", 224)
        if isinstance(img_size, (tuple, list)):
            img_size = img_size[0]
        self.image_size = int(img_size)

        # CLIP normalize
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        # ImageNet 1000 prompts
        categories = ResNet152_Weights.IMAGENET1K_V2.meta["categories"]
        prompts = [f"a photo of a {c}" for c in categories]

        with torch.no_grad():
            text_tokens = self.tokenizer(prompts).to(device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.register_buffer("text_features", text_features)

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        # resize
        if x01.shape[-1] != self.image_size or x01.shape[-2] != self.image_size:
            x01 = F.interpolate(
                x01, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False
            )

        # normalize
        x = (x01 - self.mean) / self.std

        img_features = self.model.encode_image(x)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        logits = img_features @ self.text_features.t()
        if self.use_logit_scale and hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp()
        return logits
class CLIPRN50x4ZeroShotImageNetOffline(nn.Module):
    """
    CLIP-ResNet50x4 (RN50x4) 离线 zero-shot ImageNet 1000 类
    对应 timm/resnet50x4_clip.openai 的 open_clip_model.safetensors
    """
    def __init__(self, ckpt_path: str, device: str = "cuda", use_logit_scale: bool = True):
        super().__init__()
        self.device = device
        self.use_logit_scale = use_logit_scale

        # 1) 建 RN50x4 结构（pretrained=None，避免联网）
        model = open_clip.create_model("RN50x4", pretrained=None)
        model = model.to(device).eval()

        # 2) 从本地 safetensors 加载权重
        assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
        open_clip.load_checkpoint(model, ckpt_path)

        self.model = model
        self.tokenizer = open_clip.get_tokenizer("RN50x4")

        # RN50x4 输入尺寸：通常 288（以模型实际为准）
        img_size = getattr(self.model.visual, "image_size", 224)
        if isinstance(img_size, (tuple, list)):
            img_size = img_size[0]
        self.image_size = int(img_size)

        # CLIP normalize
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        # ImageNet 1000 prompts（torchvision 标准顺序）
        categories = ResNet152_Weights.IMAGENET1K_V2.meta["categories"]
        prompts = [f"a photo of a {c}" for c in categories]

        with torch.no_grad():
            text_tokens = self.tokenizer(prompts).to(device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.register_buffer("text_features", text_features)

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        # resize 到模型要求尺寸（RN50x4 通常 288）
        if x01.shape[-1] != self.image_size or x01.shape[-2] != self.image_size:
            x01 = F.interpolate(
                x01, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False
            )

        x = (x01 - self.mean) / self.std

        img_features = self.model.encode_image(x)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        logits = img_features @ self.text_features.t()
        if self.use_logit_scale and hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp()
        return logits


# -------------------------
# 3) 评测函数
# -------------------------
@torch.no_grad()
def eval_adv_only(loader, models: dict, device="cuda"):
    """
    只评测对抗样本上的:
    - adv_error = P(argmax != y)  (你原代码里 acc_xxx 的定义)
    - adv_acc   = P(argmax == y)
    """
    total = 0
    wrong = {k: 0 for k in models.keys()}
    correct = {k: 0 for k in models.keys()}

    for adv, y in loader:
        adv = adv.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        total += y.numel()
        for name, m in models.items():
            pred = torch.argmax(m(adv), dim=1)
            correct[name] += int((pred == y).sum().item())
            wrong[name]   += int((pred != y).sum().item())

    # 打印结果
    print(f"Total samples: {total}")
    for name in models.keys():
        adv_acc = correct[name] / total
        adv_err = wrong[name] / total
        print(f"[{name}]  adv_acc={adv_acc:.4f}   adv_error(attack_success)={adv_err:.4f}")


def main():
    # 你的对抗样本保存目录（按你生成阶段的 save_root）
    # save_root = f"/nfs/BIA/baseline/{args.model}/baseline_{args.attack}"
    val_root = "/nfs/dataset/ImageNet/val/"
    delta_path = "/nfs/XTransfer/xtransfer/xtransfer/experiments/untargeted/in1k/densenet_imagenet_single/l_inf_pgd_10_torchvision_densenet169_val/checkpoints/delta.pth"

    dataset = ImageNetValUAPDataset(
        val_root=val_root,
        delta_path=delta_path,
        image_size=224,
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    device = "cuda:2" if torch.cuda.is_available() else "cpu"

    # 4个 CLIP 模型（按你说的 imagenet_CLIP 里的四个）
    clip_paths = {
        # "CLIP-B/32 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_base_patch32",
        # "CLIP-B/16 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_base_patch16",
        # "CLIP-L/14 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_large_patch14",
        # "CLIP-B/32 (LAION2B)": "/nfs/BIA/hf_clip/CLIP_ViT_B_32_laion2B_s34B_b79K",
        # "CLIP_ViT_L_14_laion2B_s32B_b82K": "/nfs/BIA/hf_clip/CLIP_ViT_L_14_laion2B_s32B_b82K",
        # "CLIP-ViT-H-14-laion2B-s32B-b79K": "/nfs/BIA/hf_clip/CLIP-ViT-H-14-laion2B-s32B-b79K",
        # 如果你也想测 336：取消注释即可（会自动 resize 到 336）
        # "CLIP-L/14@336 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_large_patch14_336",
    }

    models = {}
    # for name, path in clip_paths.items():
    #     m = CLIPZeroShotImageNet(path, device=device)
    #     m = m.to(device)  # 关键：把 mean/std/text_features 都搬到 GPU
    #     models[name] = m

    # 加入 RN50（open_clip）
    rn50_ckpt = "/nfs/BIA/hf_clip/resnet50_clip_openai/open_clip_model.safetensors"
    models["CLIP_RN50_openai_offline"] = OpenCLIPRN50ZeroShotImageNet_Offline(
        ckpt_path=rn50_ckpt, device=device, use_logit_scale=True
    ).to(device)
    rn101_ckpt = "/nfs/BIA/hf_clip/resnet101_clip_openai/open_clip_model.safetensors"  # <- RN101 对应权重
    models["CLIP_RN101_openai_offline"] = CLIPRN101ZeroShotImageNetOffline(rn101_ckpt, device=device, use_logit_scale=True).to(device)
    # rn50_4_ckpt = "/nfs/BIA/hf_clip/resnet50x4_clip_openai/open_clip_model.safetensors"
    # models["CLIP_RN50x4_openai_offline"] = CLIPRN50x4ZeroShotImageNetOffline(rn50_4_ckpt, device=device,
    #                                                                          use_logit_scale=True).to(device).eval()
    # rn50_4_ckpt = "/nfs/BIA/hf_clip/resnet50x4_clip_openai/open_clip_model.safetensors"
    # models["CLIP_RN50x4_openai_offline"] = {
    #     "CLIP_RN101_openai_offline": CLIPRN50x4ZeroShotImageNetOffline(
    #         rn50_4_ckpt, device=device, use_logit_scale=True
    #     ).to(device).eval()
    # }

    eval_adv_only(loader, models, device=device)


if __name__ == "__main__":
    # 你如果需要固定 GPU，可用 CUDA_VISIBLE_DEVICES 在外面控制
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    main()
