import os, glob

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet152_Weights
from transformers import CLIPModel, CLIPTokenizer
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# -------------------------
# 1) Dataset: 读取 batch_*.pt
# -------------------------
class AdvPTDataset(Dataset):
    """
    你的 pt 是 torch.save({"adv": adv_cpu, "label": label_cpu}, "batch_xxxxxx.pt")
    adv: [B,3,H,W] in [0,1]
    label: [B]
    这里把所有 batch 展平成逐样本访问，避免一次性加载全部到内存
    """
    def __init__(self, pt_dir: str):
        self.pt_files = sorted(glob.glob(os.path.join(pt_dir, "batch_*.pt")))
        assert len(self.pt_files) > 0, f"No batch_*.pt found in {pt_dir}"

        # 预扫描每个 pt 里面的 batch size，用于 index 映射
        self.batch_sizes = []
        for f in self.pt_files:
            obj = torch.load(f, map_location="cpu")
            self.batch_sizes.append(int(obj["label"].numel()))

        self.cum = []
        s = 0
        for bs in self.batch_sizes:
            s += bs
            self.cum.append(s)

    def __len__(self):
        return self.cum[-1]

    def _locate(self, idx: int):
        # 返回 idx 属于哪个 pt 文件，以及在该文件内的 offset
        # cum: [b0_end, b1_end, ...]
        lo, hi = 0, len(self.cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cum[mid]:
                hi = mid
            else:
                lo = mid + 1
        file_i = lo
        prev_end = 0 if file_i == 0 else self.cum[file_i - 1]
        offset = idx - prev_end
        return file_i, offset

    def __getitem__(self, idx):
        file_i, offset = self._locate(idx)
        obj = torch.load(self.pt_files[file_i], map_location="cpu", weights_only=True)
        adv = obj["adv"][offset]      # [3,H,W]
        label = obj["label"][offset]  # scalar
        return adv, label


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
        open_clip.load_checkpoint(model, ckpt_path)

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
        info = open_clip.load_checkpoint(model, ckpt_path)
        print("[RN50x4] load_checkpoint info:", info)

        # 统计一下参数绝对值均值（随机初始化 vs 预训练差别非常明显）
        with torch.no_grad():
            s = 0.0
            n = 0
            for p in model.parameters():
                if p is None:
                    continue
                s += p.abs().mean().item()
                n += 1
            print(f"[RN50x4] mean(|param|) over {n} tensors = {s / n:.6f}")

        print("[RN50x4] logit_scale(raw):", float(model.logit_scale.data))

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


def list_subdirs(parent_dir: str):
    subdirs = [d for d in glob.glob(os.path.join(parent_dir, "*")) if os.path.isdir(d)]
    subdirs = sorted(subdirs)
    assert len(subdirs) > 0, f"No subdirs found in {parent_dir}"
    return subdirs
# -------------------------
# 3) 评测函数
# -------------------------
@torch.no_grad()
def eval_adv_only(loader, models: dict, device="cuda", exp_name: str = ""):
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

    print(f"\n[EXP={exp_name}] Total samples: {total}")
    results = {}
    for name in models.keys():
        adv_acc = correct[name] / total
        adv_err = wrong[name] / total
        results[name] = (adv_acc, adv_err)

        # 每一行都带子目录名，方便你复制到表格里
        print(f"{exp_name}\t{name}\tadv_acc={adv_acc:.4f}\tadv_error={adv_err:.4f}")

    return results



def main():
    # 父目录：里面有 8 个子目录，每个子目录都有 batch_*.pt
    parent_root = "/nfs/BIA/baseline/vgg16/"  # <<< 改成你的父目录
    subdirs = list_subdirs(parent_root)

    device = "cuda:3" if torch.cuda.is_available() else "cpu"

    # 只加载一次模型（很重要：不要每个子目录都重新算 text_features）
    rn50_4_ckpt = "/nfs/BIA/hf_clip/resnet50x4_clip_openai/open_clip_model.safetensors"
    models = {
        "CLIP_RN50x4_openai_offline": CLIPRN50x4ZeroShotImageNetOffline(
            rn50_4_ckpt, device=device, use_logit_scale=True
        ).to(device).eval()
    }

    # 汇总结果
    all_results = {}

    for save_root in subdirs:
        # 只评测包含 batch_*.pt 的目录；没有就跳过
        pt_files = glob.glob(os.path.join(save_root, "batch_*.pt"))
        if len(pt_files) == 0:
            print(f"\n[Skip] {save_root} (no batch_*.pt)")
            continue

        print("\n" + "=" * 30 + f" {os.path.basename(save_root)} " + "=" * 30)

        dataset = AdvPTDataset(save_root)
        loader = DataLoader(dataset, batch_size=64, shuffle=False,
                            num_workers=8, pin_memory=True)

        exp_name = os.path.basename(save_root.rstrip("/"))
        results = eval_adv_only(loader, models, device=device, exp_name=exp_name)
        all_results[os.path.basename(save_root)] = results

    # 最后打印一个总表
    print("\n" + "#" * 10 + " SUMMARY " + "#" * 10)
    for subdir_name, res in all_results.items():
        for model_name, (adv_acc, adv_err) in res.items():
            print(f"{subdir_name}\t{model_name}\tadv_acc={adv_acc:.4f}\tadv_err={adv_err:.4f}")

    # 4个 CLIP 模型（按你说的 imagenet_CLIP 里的四个）
    # clip_paths = {
    #     # "CLIP-B/32 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_base_patch32",
    #     # "CLIP-B/16 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_base_patch16",
    #     # "CLIP-L/14 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_large_patch14",
    #     # "CLIP-B/32 (LAION2B)": "/nfs/BIA/hf_clip/CLIP_ViT_B_32_laion2B_s34B_b79K",
    #     # "CLIP_ViT_L_14_laion2B_s32B_b82K": "/nfs/BIA/hf_clip/CLIP_ViT_L_14_laion2B_s32B_b82K",
    #     # "CLIP-ViT-H-14-laion2B-s32B-b79K": "/nfs/BIA/hf_clip/CLIP-ViT-H-14-laion2B-s32B-b79K",
    #     # 如果你也想测 336：取消注释即可（会自动 resize 到 336）
    #     # "CLIP-L/14@336 (OpenAI)": "/nfs/BIA/hf_clip/clip_vit_large_patch14_336",
    # }

    # models = {}
    # for name, path in clip_paths.items():
    #     m = CLIPZeroShotImageNet(path, device=device)
    #     m = m.to(device)  # 关键：把 mean/std/text_features 都搬到 GPU
    #     models[name] = m

    # 加入 RN50（open_clip）
    # rn50_ckpt = "/nfs/BIA/hf_clip/resnet50_clip_openai/open_clip_model.safetensors"
    # models["CLIP_RN50_openai_offline"] = OpenCLIPRN50ZeroShotImageNet_Offline(
    #     ckpt_path=rn50_ckpt, device=device, use_logit_scale=True
    # ).to(device)
    # rn101_ckpt = "/nfs/BIA/hf_clip/resnet101_clip_openai/open_clip_model.safetensors"  # <- RN101 对应权重
    # models["CLIP_RN101_openai_offline"] = CLIPRN101ZeroShotImageNetOffline(rn101_ckpt, device=device, use_logit_scale=True).to(device)
    #
    # eval_adv_only(loader, models, device=device)


if __name__ == "__main__":
    # 你如果需要固定 GPU，可用 CUDA_VISIBLE_DEVICES 在外面控制
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    main()
