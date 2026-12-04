from torchvision.models import ResNet152_Weights
from transformers import CLIPModel, CLIPTokenizer

from CDTA.utils.encoder_res152 import AttackEncoder_res152
from CDTA.utils.encoder_vgg16 import AttackEncoder_vgg16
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
import timm
from torchvision.utils import save_image

os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--epochs', type=int, default=0, help='Which Saving Instance to Evaluate')
parser.add_argument('--model_type', type=str, default='ensemble_vgg16_val',
                    help='Model against GAN is trained: vgg16, vgg19, res152, dense169, vgg16_style_500, ensemble_vgg16, ensemble_res152,vgg16_val')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
parser.add_argument('--pretrained',
                    default='./CDTA/pretrained/surrogate/checkpoint_0049_res152.pth.tar',
                    type=str)
parser.add_argument('--model', default='densenet169', type=str, help='the source surrogate model')
parser.add_argument('--attack', default='gra', type=str, help='the attack algorithm', choices=TransferAttack.transferattack.attack_zoo.keys())
parser.add_argument('--targeted', action='store_true', help='targeted attack')
args = parser.parse_args()
print(args)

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
    # print('=' * 30, '{}'.format(domain), '=' * 30)
    # if domain[:3] == 'dcl':
    #     batch_size = 6
    #     if domain == 'dcl_cub':
    #         numcls = 200
    #     elif domain == 'dcl_car':
    #         numcls = 196
    #     elif domain == 'dcl_air':
    #         numcls = 100
    # elif domain == 'imagenet_incv3':
    #     batch_size = 16
    # elif domain == 'imagenet':
    #     batch_size = 32
    #     mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    #     model_vgg16 = nn.Sequential(Normalize(mean, std), torchvision.models.vgg16(pretrained=True)).cuda().eval()
    #     model_vgg19 = nn.Sequential(Normalize(mean, std), torchvision.models.vgg19(pretrained=True)).cuda().eval()
    #     model_res50 = nn.Sequential(Normalize(mean, std), torchvision.models.resnet50(pretrained=True)).cuda().eval()
    #     model_res152 = nn.Sequential(Normalize(mean, std), torchvision.models.resnet152(pretrained=True)).cuda().eval()
    #     model_dense121 = nn.Sequential(Normalize(mean, std),
    #                                    torchvision.models.densenet121(pretrained=True)).cuda().eval()
    #     model_dense169 = nn.Sequential(Normalize(mean, std),
    #                                    torchvision.models.densenet169(pretrained=True)).cuda().eval()
    #     model_incv3 = nn.Sequential(Normalize(mean, std),
    #                                 torchvision.models.inception_v3(pretrained=True)).cuda().eval()
    #     model_vit_B = nn.Sequential(Normalize(mean, std),
    #                                 torchvision.models.vit_b_16(pretrained=True)).cuda().eval()
    #     model_vit_B_32 = nn.Sequential(Normalize(mean, std),
    #                                    torchvision.models.vit_b_32(pretrained=True)).cuda().eval()
    # elif domain == 'imagenet_CLIP':
    #     batch_size = 32
    #     # CLIP 标准归一化参数（HF/OpenAI CLIP 常用这组）
    #     mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
    #
    #     # 你离线下载好的目录（改成你自己的实际路径）
    #     # clip_path = "/nfs/BIA/hf_clip/clip_vit_base_patch32"  # <-- 改这里
    #     # clip_path_large = "/nfs/BIA/hf_clip/clip_vit_large_patch14"  # <-- 改这里
    #     #
    #     # # 用你的 Normalize 包一层，保持代码风格一致
    #     # clip_core = CLIPZeroShotImageNet(clip_path=clip_path, device="cuda")
    #     # model_clip = nn.Sequential(Normalize(mean, std), clip_core).cuda().eval()
    #     #
    #     # clip_core_large = CLIPZeroShotImageNet(clip_path=clip_path_large, device="cuda")
    #     # model_clip_large = nn.Sequential(Normalize(mean, std), clip_core_large).cuda().eval()
    #
    #     clip_path_laion2B = "/nfs/BIA/hf_clip/CLIP_ViT_B_32_laion2B_s34B_b79K"  # <-- 改这里
    #     clip_path_patch16 = "/nfs/BIA/hf_clip/clip_vit_base_patch16"  # <-- 改这里
    #
    #     # 用你的 Normalize 包一层，保持代码风格一致
    #     clip_core = CLIPZeroShotImageNet(clip_path=clip_path_laion2B, device="cuda")
    #     model_clip = nn.Sequential(Normalize(mean, std), clip_core).cuda().eval()
    #
    #     clip_core_patch16 = CLIPZeroShotImageNet(clip_path=clip_path_patch16, device="cuda")
    #     model_clip_patch16 = nn.Sequential(Normalize(mean, std), clip_core_patch16).cuda().eval()
    # elif domain == 'imagenet_CLIP_large_336':
    #     batch_size = 32
    #     # CLIP 标准归一化参数（HF/OpenAI CLIP 常用这组）
    #     mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
    #
    #     clip_path_large_336 = "/nfs/BIA/hf_clip/clip_vit_large_patch14_336"  # <-- 改这里
    #     clip_core_large_336 = CLIPZeroShotImageNet(clip_path=clip_path_large_336, device="cuda")
    #     model_clip_large_336 = nn.Sequential(Normalize(mean, std), clip_core_large_336).cuda().eval()
    # else:
    #     batch_size = 128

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

    alpha = 2.0 / 255  # 每次迭代的步长
    num_steps = 20  # 迭代次数

    for i, data_val in tqdm(enumerate(ds_val)):
        img, label = data_val

        img = Variable(torch.FloatTensor(img)).cuda()
        label = Variable(torch.from_numpy(np.array(label)).long().cuda())
        attacker = transferattack.load_attack_class(args.attack)(model_name=args.model, targeted=args.targeted)
        perturbations = attacker(img, label)
        adv = img + perturbations.cuda()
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


