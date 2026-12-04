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


os.environ["CUDA_VISIBLE_DEVICES"] = "7,2,0,3,4,6,1,5"
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--epochs', type=int, default=0, help='Which Saving Instance to Evaluate')
parser.add_argument('--model_type', type=str, default='ensemble_vgg16_val',
                    help='Model against GAN is trained: vgg16, vgg19, res152, dense169, vgg16_style_500, ensemble_vgg16, ensemble_res152,vgg16_val,ensemble_dense169,ensemble_vgg19')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
parser.add_argument('--pretrained',
                    default='./CDTA/pretrained/surrogate/resnet50-0676ba61.pth',
                    type=str)
parser.add_argument('--model', default='resnet18', type=str, help='the source surrogate model')
parser.add_argument('--attack', default='rap', type=str, help='the attack algorithm', choices=TransferAttack.transferattack.attack_zoo.keys())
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

# netG = load_gan(args, domain)
# netG = nn.DataParallel(netG).cuda().eval()
netG = GeneratorResnet()
netG.load_state_dict(
torch.load('saved_models/{}/netG_{}_{}_vgg16_scnorm_maxpool4+vgg16_shot_noise_maxpool3.pth'.format(args.model_type,save_checkpoint_suffix,args.epochs),weights_only=True))
netG = netG.cuda()  # 将模型移动到 GPU 0
netG = netG.eval()  # 设置为评估模式


# 修改图像加载函数以保留原始尺寸信息
def load_image(image_path):
    original_image = Image.open(image_path).convert('RGB')
    original_size = original_image.size  # 保存原始尺寸 (W, H)

    # 预处理（保持模型需要的输入尺寸）
    preprocess = transforms.Compose([
        transforms.Resize((375, 500)),  # 模型输入尺寸
        transforms.ToTensor(),
    ])
    img_tensor = preprocess(original_image).unsqueeze(0)
    return img_tensor.cuda(), original_size  # 返回张量和原始尺寸


# 加载图像（同时获取原始尺寸）
image_path = "/nfs/generative/000694.jpg"
img, original_size = load_image(image_path)  # 修改为接收两个返回值

# 生成对抗样本
adv = netG(img)

# 修复尺寸不匹配问题 ------------------------------------------------------
# 方案1：用插值对齐模型输出尺寸（确保后续操作）
adv = F.interpolate(adv, size=img.shape[2:], mode='bilinear', align_corners=False)

# 方案2：若需要保留完整对抗扰动，改用裁剪（根据实际情况选择）
# adv = adv[:, :, :375, :]  # 直接裁剪高度维度

# 限制对抗样本在 [img-eps, img+eps] 范围内
adv = torch.min(torch.max(adv, img - eps), img + eps)
adv = torch.clamp(adv, 0.0, 1.0)

# 保存处理 ---------------------------------------------------------------
save_dir = "/nfs/generative"
os.makedirs(save_dir, exist_ok=True)

# 保存预处理后的输入图像（模型输入尺寸）
save_image(img.squeeze(0).detach().cpu(),
           os.path.join(save_dir, "preprocessed_input_2.png"),
           normalize=True,
           value_range=(0, 1))

# 将对抗样本调整回原始尺寸后保存 ----------------------------------------------
# 逆变换处理（双线性插值保持图像质量）
adv_original_size = F.interpolate(
    adv,
    size=original_size[::-1],  # 输入尺寸应为 (H, W)
    mode='bilinear',
    align_corners=False
)

# 保存原始尺寸对抗样本
save_image(adv_original_size.squeeze(0).detach().cpu(),
           os.path.join(save_dir, "adv_original_size_2.png"),
           normalize=True,
           value_range=(0, 1))

print("保存成功！对抗样本原始尺寸:", original_size)
