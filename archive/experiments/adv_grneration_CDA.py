import timm
from torchvision.models import ResNet152_Weights
from torchvision.utils import save_image

from DCL_finegrained import model
import ssl

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import Variable
import torchvision
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from TransferAttack import transferattack
from loader_checkpoint_CDA import load_gan_CDA
from loader_checkpoint_CLIP_facl import load_gan_clip_facl
from model_layer import Res152_all_layer, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, \
    Res152_all_layer_wheat_300
from utee import selector
from tqdm import tqdm
from utee.Normalize import Normalize
from loader_checkpoint_1 import *
import warnings
import torch.nn.functional as F
from CDTA.utils.pretrained_models import *
from CDTA.utils.encoder import *
from CDTA.utils.cdta import *
from CDTA.utils.val_dataloader import *
import TransferAttack.transferattack
from TransferAttack.transferattack.utils import *
from transformers import CLIPModel, CLIPTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "6,3,7,2"
# 强制 transformers/huggingface 只读本地，不发任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--epochs', type=int, default=0, help='Which Saving Instance to Evaluate')
parser.add_argument('--model_type', type=str, default='vgg16_facl',
                    help='Model against GAN is trained: vgg16, vgg19, res152, dense169, vgg16_style_500, ensemble_vgg16, ensemble_res152,vgg16_val,ensemble_dense169,ensemble_vgg19')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
parser.add_argument('--pretrained',
                    default='./CDTA/pretrained/surrogate/resnet50-0676ba61.pth',
                    type=str)
parser.add_argument('--model', default='densenet169', type=str, help='the source surrogate model')
parser.add_argument('--attack', default='CDA', type=str, help='the attack algorithm', choices=TransferAttack.transferattack.attack_zoo.keys())
parser.add_argument('--targeted', action='store_true', help='targeted attack')
args = parser.parse_args()
print(args)

class CLIPZeroShotImageNet(nn.Module):
    """
    预训练 CLIP（本地离线加载） + ImageNet 1000 类 zero-shot prompts
    输入: x_normed（已做CLIP mean/std归一化），shape [B,3,224,224]
    输出: logits [B,1000]
    """
    def __init__(self, clip_path: str, device: str = "cuda"):
        super().__init__()
        self.device = device

        # 关键：本地离线加载
        self.clip = CLIPModel.from_pretrained(clip_path, local_files_only=True, use_safetensors=True).to(device).eval()
        tokenizer = CLIPTokenizer.from_pretrained(clip_path, local_files_only=True)

        # ImageNet 1000 类名称（torchvision标准顺序）
        categories = ResNet152_Weights.IMAGENET1K_V2.meta["categories"]
        prompts = [f"a photo of a {c}" for c in categories]

        text_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)

        with torch.no_grad():
            text_features = self.clip.get_text_features(**text_inputs)  # [1000, D]
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.register_buffer("text_features", text_features)

    @torch.no_grad()
    def forward(self, x_normed: torch.Tensor) -> torch.Tensor:
        img_features = self.clip.get_image_features(pixel_values=x_normed)  # [B, D]
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        logit_scale = self.clip.logit_scale.exp()
        logits = logit_scale * (img_features @ self.text_features.t())  # [B,1000]
        return logits



# pdb.set_trace()
if args.RN and args.DA:
    save_checkpoint_suffix = 'BIA+RN+DA'
elif args.RN:
    save_checkpoint_suffix = 'BIA+RN'
elif args.DA:
    save_checkpoint_suffix = 'BIA+DA'
else:
    save_checkpoint_suffix = 'BIA'

# Normalize (0-1)
eps = 10.0 / 255

for domain in ['cifar10', 'cifar100', 'stl10', 'svhn', 'dcl_cub', 'dcl_car', 'dcl_air', 'imagenet', 'imagenet_CLIP', 'imagenet_CLIP_large_336', 'imagenet_incv3'][8:9]:
    print('=' * 30, '{}'.format(domain), '=' * 30)

    if domain == 'imagenet':
        ds_fetcher, is_imagenet = selector.select(domain)
    elif domain == "imagenet_CLIP":
        ds_fetcher, is_imagenet = selector.select("imagenet")
    elif domain == "imagenet_CLIP_large_336":
        ds_fetcher, is_imagenet = selector.select("imagenet")
    elif domain[:3] == 'dcl':
        model_res50, model_senet, model_seres101, ds_fetcher, is_imagenet = selector.select(domain)
        acc_res50, clean_res50, acc_senet, clean_senet, acc_seres101, clean_seres101 = 0, 0, 0, 0, 0, 0
    else:
        model_raw, ds_fetcher, is_imagenet = selector.select(domain)

    if domain[-5:] == 'incv3':
        ds_val = ds_fetcher(batch_size=32, input_size=299, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))
    elif domain in ["imagenet_CLIP_large_336"]:  # 你给 336 模型的 domain 名
        ds_val = ds_fetcher(batch_size=32, input_size=336, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, input_size=336, train=False, val=True))
    else:
        ds_val = ds_fetcher(batch_size=32, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))

    print('data length: ', data_length)

    netG = load_gan_CDA(args, domain)  # 加载模型
    netG = netG.cuda()  # 将模型移动到 GPU 0
    netG = netG.eval()  # 设置为评估模式

    alpha = 2.0 / 255  # 每次迭代的步长
    num_steps = 20  # 迭代次数

    for i, data_val in tqdm(enumerate(ds_val)):
        img, label = data_val

        img = Variable(torch.FloatTensor(img)).cuda()
        label = Variable(torch.from_numpy(np.array(label)).long().cuda())

        adv = netG(img)
        adv = torch.min(torch.max(adv, img - eps), img + eps)
        adv = torch.clamp(adv, 0.0, 1.0)

        # ====== 保存 adv（新增）======
        save_root = f"/nfs/BIA/baseline/{args.model}/baseline_{args.attack}"
        os.makedirs(save_root, exist_ok=True)

        # i 是 batch index；adv shape: [B,3,H,W]
        adv_cpu = adv.detach().cpu()
        label_cpu = label.detach().cpu()

        # 1) 保存图片：逐张保存，文件名包含 batch 与样本序号
        B = adv_cpu.size(0)
        for b in range(B):
            save_path = os.path.join(save_root, f"adv_{i:06d}_{b:03d}_y{int(label_cpu[b])}.png")
            save_image(adv_cpu[b], save_path)

        # 2) 同时保存张量（可选，但强烈建议）：包含 adv 与 label
        torch.save(
            {"adv": adv_cpu, "label": label_cpu},
            os.path.join(save_root, f"batch_{i:06d}.pt")
        )
        # ====== 保存结束 ======

