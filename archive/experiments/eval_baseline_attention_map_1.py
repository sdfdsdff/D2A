import timm
from torchvision.models import ResNet152_Weights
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
from loader_checkpoint_BIA import load_gan_BIA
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
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


os.environ["CUDA_VISIBLE_DEVICES"] = "1,4,6,7,3,2"
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--epochs', type=int, default=0, help='Which Saving Instance to Evaluate')
parser.add_argument('--model_type', type=str, default='vgg16',
                    help='Model against GAN is trained: vgg16, vgg19, res152, dense169, vgg16_style_500, ensemble_vgg16, ensemble_res152,vgg16_val')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
parser.add_argument('--pretrained',
                    default='./CDTA/pretrained/surrogate/resnet50-0676ba61.pth',
                    type=str)
parser.add_argument('--model', default='resnet152', type=str, help='the source surrogate model')
parser.add_argument('--attack', default='dim', type=str, help='the attack algorithm', choices=TransferAttack.transferattack.attack_zoo.keys())
parser.add_argument('--targeted', action='store_true', help='targeted attack')
args = parser.parse_args()
print(args)


def find_last_conv(model):
    last_conv = None
    # 递归遍历所有模块（包括嵌套的Sequential）
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
            print(f"发现卷积层: {name} → {module}")
    return last_conv
def get_target_layer(model, dataset):
    """根据数据集类型选择Grad-CAM目标层"""
    if dataset in ['cifar10', 'cifar100']:
        # CIFAR系列选择最后一个卷积块中的最后一个卷积层
        return model.features[-4]  # 对应cfg最后 (8*n_channel, 0) 的卷积层
    elif dataset == 'stl10':
        # STL-10结构的最后一个有效卷积层
        return model.features[-5]  # 对应cfg最后 (8*n_channel, 0) 的卷积层
    elif dataset == 'svhn':
        # SVHN的最后一个卷积层（包含Dropout的特殊处理）
        return model.features[27]
    elif dataset == 'dcl_cub':
        # DCL使用的ResNet50结构
        # print(model.model)
        return model.model[7][-1].conv3
    elif dataset == 'dcl_air':
        # DCL使用的ResNet50结构
        return model.model[7][-1].conv3
    elif dataset == 'dcl_car':
        # DCL使用的ResNet50结构
        return model.model[7][-1].conv3
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def load_model(dataset_name, device):
    if dataset_name == 'cifar10':
        model, ds_fetcher, is_imagenet = selector.select("cifar10")
    elif dataset_name == 'cifar100':
        model, ds_fetcher, is_imagenet = selector.select("cifar100")
    elif dataset_name == 'stl10':
        model, ds_fetcher, is_imagenet = selector.select("stl10")
    elif dataset_name == 'svhn':
        model, ds_fetcher, is_imagenet = selector.select("svhn")
    elif dataset_name == 'dcl_car':
        model, model_senet, model_seres101, ds_fetcher, is_imagenet = selector.select("dcl_car")
    elif dataset_name == 'dcl_air':
        model, model_senet, model_seres101, ds_fetcher, is_imagenet = selector.select("dcl_air")
    elif dataset_name == 'dcl_cub':
        model, model_senet, model_seres101, ds_fetcher, is_imagenet = selector.select("dcl_cub")
    else:
        raise ValueError("Unsupported dataset")
    # print(model)
    # 初始化CAM
    model = model[1]
    print(model)
    target_layer = get_target_layer(model, dataset_name)
    # 验证是否为 Conv2d 层
    print(type(target_layer))
    # if not isinstance(target_layer, nn.Conv2d):
    #     raise ValueError("目标层不是卷积层（Conv2d）")
    cam = GradCAM(model=model, target_layers=[target_layer])
    return model,cam


def visualize_attention(cam, input_tensor, denorm_img, save_path):
    """统一可视化处理"""
    # 获取注意力图
    # print(input_tensor.shape)
    # input_tensor = input_tensor.unsqueeze(0).cuda()  # 添加 batch 维度 → [1, 3, 448, 448]
    grayscale_cam = cam(input_tensor=input_tensor)

    # 反归一化处理
    rgb_img = denorm_img.squeeze().permute(1, 2, 0).detach().cpu().numpy()
    rgb_img = np.clip(rgb_img, 0, 1)  # 确保在[0,1]范围

    # 生成可视化
    visualization = show_cam_on_image(rgb_img, grayscale_cam[0], use_rgb=True)

    # 保存结果
    plt.figure(figsize=(8, 8))
    plt.imshow(visualization)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()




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

for domain in ['cifar10', 'cifar100', 'stl10', 'svhn', 'dcl_cub', 'dcl_car', 'dcl_air', 'imagenet', 'imagenet_incv3'][4:7]:
    print('=' * 30, '{}'.format(domain), '=' * 30)
    model,cam = load_model(domain, 'cuda')
    if domain[:3] == 'dcl':
        batch_size = 6
        if domain == 'dcl_cub':
            numcls = 200
        elif domain == 'dcl_car':
            numcls = 196
        elif domain == 'dcl_air':
            numcls = 100
    elif domain == 'imagenet_incv3':
        batch_size = 16
    elif domain == 'imagenet':
        batch_size = 32
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        model_vgg16 = nn.Sequential(Normalize(mean, std), torchvision.models.vgg16(pretrained=True)).cuda().eval()
        model_vgg19 = nn.Sequential(Normalize(mean, std), torchvision.models.vgg19(pretrained=True)).cuda().eval()
        model_res50 = nn.Sequential(Normalize(mean, std), torchvision.models.resnet50(pretrained=True)).cuda().eval()
        model_res152 = nn.Sequential(Normalize(mean, std), torchvision.models.resnet152(pretrained=True)).cuda().eval()
        model_dense121 = nn.Sequential(Normalize(mean, std),
                                       torchvision.models.densenet121(pretrained=True)).cuda().eval()
        model_dense169 = nn.Sequential(Normalize(mean, std),
                                       torchvision.models.densenet169(pretrained=True)).cuda().eval()
        model_incv3 = nn.Sequential(Normalize(mean, std),
                                   torchvision.models.inception_v3(pretrained=True)).cuda().eval()
        model_vit_B = nn.Sequential(Normalize(mean, std),
                                       torchvision.models.vit_b_16(pretrained=True)).cuda().eval()
        model_vit_B_32 = nn.Sequential(Normalize(mean, std),
                                       torchvision.models.vit_b_32(pretrained=True)).cuda().eval()
        # model_pit_b_224 = nn.Sequential(Normalize(mean, std),
        #                                timm.create_model('pit_b_224', pretrained=True)).cuda().eval()
    else:
        batch_size = 128

    if domain == 'imagenet':
        ds_fetcher, is_imagenet = selector.select(domain)
    elif domain[:3] == 'dcl':
        model_res50, model_senet, model_seres101, ds_fetcher, is_imagenet = selector.select(domain)
        acc_res50, clean_res50, acc_senet, clean_senet, acc_seres101, clean_seres101 = 0, 0, 0, 0, 0, 0
    else:
        model_raw, ds_fetcher, is_imagenet = selector.select(domain)

    if domain[-5:] == 'incv3':
        ds_val = ds_fetcher(batch_size=batch_size, input_size=299, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))
    else:
        ds_val = ds_fetcher(batch_size=batch_size, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))

    print('data length: ', data_length)
    clean_vgg16, clean_vgg19, clean_res50, clean_res152, clean_dense121, clean_dense169, clean_incv3, clean_vit_B, clean_vit_B_32, clean_pit_b_224 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    acc_vgg16, acc_vgg19, acc_res50, acc_res152, acc_dense121, acc_dense169, acc_incv3, acc_vit_B, acc_vit_B_32, acc_pit_b_224 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    clean, accuracy = 0, 0

    # netG = load_gan(args, domain)
    # netG = nn.DataParallel(netG).cuda().eval()
    # netG = load_gan_BIA(args, domain)  # 加载模型
    # netG = netG.cuda()  # 将模型移动到 GPU 0
    # netG = netG.eval()  # 设置为评估模式

    alpha = 2.0 / 255  # 每次迭代的步长
    num_steps = 20  # 迭代次数

    for i, data_val in tqdm(enumerate(ds_val)):
        img, label = data_val

        img = Variable(torch.FloatTensor(img)).cuda()
        label = Variable(torch.from_numpy(np.array(label)).long().cuda())

        # adv = netG(img)
        attacker = transferattack.load_attack_class(args.attack)(model_name=args.model, targeted=args.targeted)
        perturbations = attacker(img, label)
        adv = img + perturbations.cuda()
        adv = torch.min(torch.max(adv, img - eps), img + eps)
        adv = torch.clamp(adv, 0.0, 1.0)

        # 创建保存目录
        save_dir = f"/nfs/dataset/DIM_Res152/{domain}/attention_maps"
        os.makedirs(save_dir, exist_ok=True)
        if i < 24:
            # 逐个样本处理
            for sample_idx in range(6):
                # 原始样本
                visualize_attention(
                    cam=cam,
                    input_tensor=img[sample_idx].unsqueeze(0),
                    denorm_img=img[sample_idx],
                    save_path=f"{save_dir}/{domain}_batch{i}_sample{sample_idx}_clean.png"
                )

                # 对抗样本
                visualize_attention(
                    cam=cam,
                    input_tensor=adv[sample_idx].unsqueeze(0),
                    denorm_img=adv[sample_idx],
                    save_path=f"{save_dir}/{domain}_batch{i}_sample{sample_idx}_adv.png"
                )
                img_cpu = img[sample_idx].cpu().permute(1, 2, 0).numpy()
                plt.figure(figsize=(8, 8))
                plt.imshow(img_cpu)
                plt.axis('off')
                plt.savefig(f"{save_dir}/{domain}_batch{i}_sample{sample_idx}_origin.png", bbox_inches='tight')
                plt.close()
        else:
            break




