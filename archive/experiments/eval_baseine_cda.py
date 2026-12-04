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
from loader_checkpoint_CDA import load_gan_CDA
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


os.environ["CUDA_VISIBLE_DEVICES"] = "5,2,7,1,3"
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
                    default='./CDTA/pretrained/surrogate/checkpoint_0049_res152.pth.tar',
                    type=str)
parser.add_argument('--model', default='resnet152', type=str, help='the source surrogate model')
parser.add_argument('--attack', default='cdtp', type=str, help='the attack algorithm', choices=TransferAttack.transferattack.attack_zoo.keys())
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

for domain in ['cifar10', 'cifar100', 'stl10', 'svhn', 'dcl_cub', 'dcl_car', 'dcl_air', 'imagenet', 'imagenet_CLIP', 'imagenet_CLIP_large_336', 'imagenet_incv3'][9:10]:
    print('=' * 30, '{}'.format(domain), '=' * 30)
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
    elif domain == 'imagenet_CLIP':
        batch_size = 32
        # CLIP 标准归一化参数（HF/OpenAI CLIP 常用这组）
        mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]

        # 你离线下载好的目录（改成你自己的实际路径）
        # clip_path = "/nfs/BIA/hf_clip/clip_vit_base_patch32"  # <-- 改这里
        # clip_path_large = "/nfs/BIA/hf_clip/clip_vit_large_patch14"  # <-- 改这里
        #
        # # 用你的 Normalize 包一层，保持代码风格一致
        # clip_core = CLIPZeroShotImageNet(clip_path=clip_path, device="cuda")
        # model_clip = nn.Sequential(Normalize(mean, std), clip_core).cuda().eval()
        #
        # clip_core_large = CLIPZeroShotImageNet(clip_path=clip_path_large, device="cuda")
        # model_clip_large = nn.Sequential(Normalize(mean, std), clip_core_large).cuda().eval()

        clip_path_laion2B = "/nfs/BIA/hf_clip/CLIP_ViT_B_32_laion2B_s34B_b79K"  # <-- 改这里
        clip_path_patch16 = "/nfs/BIA/hf_clip/clip_vit_base_patch16"  # <-- 改这里

        # 用你的 Normalize 包一层，保持代码风格一致
        clip_core = CLIPZeroShotImageNet(clip_path=clip_path_laion2B, device="cuda")
        model_clip = nn.Sequential(Normalize(mean, std), clip_core).cuda().eval()

        clip_core_patch16 = CLIPZeroShotImageNet(clip_path=clip_path_patch16, device="cuda")
        model_clip_patch16 = nn.Sequential(Normalize(mean, std), clip_core_patch16).cuda().eval()
    elif domain == 'imagenet_CLIP_large_336':
        batch_size = 16
        # CLIP 标准归一化参数（HF/OpenAI CLIP 常用这组）
        mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]

        clip_path_large_336 = "/nfs/BIA/hf_clip/clip_vit_large_patch14_336"  # <-- 改这里
        clip_core_large_336 = CLIPZeroShotImageNet(clip_path=clip_path_large_336, device="cuda")
        model_clip_large_336 = nn.Sequential(Normalize(mean, std), clip_core_large_336).cuda().eval()
    else:
        batch_size = 128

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
        ds_val = ds_fetcher(batch_size=batch_size, input_size=299, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))
    elif domain in ["imagenet_CLIP_large_336"]:  # 你给 336 模型的 domain 名
        ds_val = ds_fetcher(batch_size=batch_size, input_size=336, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, input_size=336, train=False, val=True))
    else:
        ds_val = ds_fetcher(batch_size=batch_size, train=False, val=True)
        data_length = len(ds_fetcher(batch_size=1, train=False, val=True))

    print('data length: ', data_length)
    clean_vgg16, clean_vgg19, clean_res50, clean_res152, clean_dense121, clean_dense169, clean_incv3, clean_vit_B, clean_vit_B_32, clean_pit_b_224 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    acc_vgg16, acc_vgg19, acc_res50, acc_res152, acc_dense121, acc_dense169, acc_incv3, acc_vit_B, acc_vit_B_32, acc_pit_b_224 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    clean, accuracy = 0, 0
    clean_clip, acc_clip = 0, 0
    clean_clip_patch16, acc_clip_patch16 = 0, 0
    clean_clip_large_336, acc_clip_large_336 = 0, 0

    # netG = load_gan(args, domain)
    # netG = nn.DataParallel(netG).cuda().eval()
    netG = load_gan_CDA(args, domain)  # 加载模型
    netG = netG.cuda()  # 将模型移动到 GPU 0
    netG = netG.eval()  # 设置为评估模式

    alpha = 2.0 / 255  # 每次迭代的步长
    num_steps = 20  # 迭代次数

    for i, data_val in tqdm(enumerate(ds_val)):
        img, label = data_val

        img = Variable(torch.FloatTensor(img)).cuda()
        label = Variable(torch.from_numpy(np.array(label)).long().cuda())
        # attacker = transferattack.load_attack_class(args.attack)(model_name=args.model, targeted=args.targeted)
        # perturbations = attacker(img, label)
        # adv = img + perturbations.cuda()
        adv = netG(img)

        # enc = AttackEncoder_res152(args.pretrained)
        # enc.eval()
        # enc = enc.cuda()

        # adversary = CDTAttack(
        #     enc,
        #     eps=0.06274509803921569,
            # eps=0.03921568627451,
            # nb_iter=30,
            # alpha=0.01568627450980392
        # )
        # adv = adversary.perturb(img)
        adv = torch.min(torch.max(adv, img - eps), img + eps)
        adv = torch.clamp(adv, 0.0, 1.0)

        with torch.no_grad():
            if domain == 'imagenet':
                clean_vgg16 += torch.sum(torch.argmax(model_vgg16(img), dim=1) == label.cuda())
                acc_vgg16 += torch.sum(torch.argmax(model_vgg16(adv), dim=1) != label.cuda())

                clean_vgg19 += torch.sum(torch.argmax(model_vgg19(img), dim=1) == label.cuda())
                acc_vgg19 += torch.sum(torch.argmax(model_vgg19(adv), dim=1) != label.cuda())

                clean_res50 += torch.sum(torch.argmax(model_res50(img), dim=1) == label.cuda())
                acc_res50 += torch.sum(torch.argmax(model_res50(adv), dim=1) != label.cuda())

                clean_res152 += torch.sum(torch.argmax(model_res152(img), dim=1) == label.cuda())
                acc_res152 += torch.sum(torch.argmax(model_res152(adv), dim=1) != label.cuda())

                clean_dense121 += torch.sum(torch.argmax(model_dense121(img), dim=1) == label.cuda())
                acc_dense121 += torch.sum(torch.argmax(model_dense121(adv), dim=1) != label.cuda())

                clean_dense169 += torch.sum(torch.argmax(model_dense169(img), dim=1) == label.cuda())
                acc_dense169 += torch.sum(torch.argmax(model_dense169(adv), dim=1) != label.cuda())

                clean_incv3 += torch.sum(torch.argmax(model_incv3(img), dim=1) == label.cuda())
                acc_incv3 += torch.sum(torch.argmax(model_incv3(adv), dim=1) != label.cuda())

                clean_vit_B += torch.sum(torch.argmax(model_vit_B(img), dim=1) == label.cuda())
                acc_vit_B += torch.sum(torch.argmax(model_vit_B(adv), dim=1) != label.cuda())

                clean_vit_B_32 += torch.sum(torch.argmax(model_vit_B_32(img), dim=1) == label.cuda())
                acc_vit_B_32 += torch.sum(torch.argmax(model_vit_B_32(adv), dim=1) != label.cuda())
            elif domain == 'imagenet_CLIP':
                clean_clip += torch.sum(torch.argmax(model_clip(img), dim=1) == label.cuda())
                acc_clip += torch.sum(torch.argmax(model_clip(adv), dim=1) != label.cuda())

                clean_clip_patch16 += torch.sum(torch.argmax(model_clip_patch16(img), dim=1) == label.cuda())
                acc_clip_patch16 += torch.sum(torch.argmax(model_clip_patch16(adv), dim=1) != label.cuda())
            elif domain == 'imagenet_CLIP_large_336':
                clean_clip_large_336 += torch.sum(torch.argmax(model_clip_large_336(img), dim=1) == label.cuda())
                acc_clip_large_336 += torch.sum(torch.argmax(model_clip_large_336(adv), dim=1) != label.cuda())
            elif domain[:3] != 'dcl':
                clean += torch.sum(torch.argmax(model_raw(img), dim=1) == label.cuda())
                accuracy += torch.sum(torch.argmax(model_raw(adv), dim=1) != label.cuda())
            else:
                outputs = model_res50(adv)
                outputs_clean = model_res50(img)
                outputs_pred = outputs[0] + outputs[1][:, 0:numcls] + outputs[1][:, numcls:2 * numcls]
                outputs_pred_clean = outputs_clean[0] + outputs_clean[1][:, 0:numcls] + outputs_clean[1][:,numcls:2 * numcls]
                acc_res50 += torch.sum(torch.argmax(outputs_pred, dim=1) != label.cuda())
                clean_res50 += torch.sum(torch.argmax(outputs_pred_clean, dim=1) == label.cuda())

                outputs2 = model_senet(adv)
                outputs_clean2 = model_senet(img)
                outputs_pred2 = outputs2[0] + outputs2[1][:, 0:numcls] + outputs2[1][:, numcls:2 * numcls]
                outputs_pred_clean2 = outputs_clean2[0] + outputs_clean2[1][:, 0:numcls] + outputs_clean2[1][:,numcls:2 * numcls]
                acc_senet += torch.sum(torch.argmax(outputs_pred2, dim=1) != label.cuda())
                clean_senet += torch.sum(torch.argmax(outputs_pred_clean2, dim=1) == label.cuda())

                outputs3 = model_seres101(adv)
                outputs_clean3 = model_seres101(img)
                outputs_pred3 = outputs3[0] + outputs3[1][:, 0:numcls] + outputs3[1][:, numcls:2 * numcls]
                outputs_pred_clean3 = outputs_clean3[0] + outputs_clean3[1][:, 0:numcls] + outputs_clean3[1][:,numcls:2 * numcls]
                acc_seres101 += torch.sum(torch.argmax(outputs_pred3, dim=1) != label.cuda())
                clean_seres101 += torch.sum(torch.argmax(outputs_pred_clean3, dim=1) == label.cuda())

    if domain == 'imagenet':
        print('----------------vgg16----------------')
        print(acc_vgg16 / data_length)
        print(clean_vgg16 / data_length)
        print('----------------vgg19----------------')
        print(acc_vgg19 / data_length)
        print(clean_vgg19 / data_length)
        print('----------------res50----------------')
        print(acc_res50 / data_length)
        print(clean_res50 / data_length)
        print('----------------res152----------------')
        print(acc_res152 / data_length)
        print(clean_res152 / data_length)
        print('----------------dense121----------------')
        print(acc_dense121 / data_length)
        print(clean_dense121 / data_length)
        print('----------------dense169----------------')
        print(acc_dense169 / data_length)
        print(clean_dense169 / data_length)
        print('----------------incv3----------------')
        print(acc_incv3 / data_length)
        print(clean_incv3 / data_length)
        print('----------------vit_B----------------')
        print(acc_vit_B / data_length)
        print(clean_vit_B / data_length)
        print('----------------vit_B_32----------------')
        print(acc_vit_B_32 / data_length)
        print(clean_vit_B_32 / data_length)
        print('----------------pit_b_224----------------')
        print(acc_pit_b_224 / data_length)
        print(clean_pit_b_224 / data_length)
    elif domain == 'imagenet_CLIP':
        print('----------------CLIP-lation2B (zero-shot ImageNet)----------------')
        print(acc_clip / data_length)  # 攻击后预测 != GT 的比例（你当前acc定义是“被攻击成功比例”）
        print(clean_clip / data_length)  # 干净准确率
        print('----------------CLIP-patch16 (zero-shot ImageNet)----------------')
        print(acc_clip_patch16 / data_length)  # 攻击后预测 != GT 的比例（你当前acc定义是“被攻击成功比例”）
        print(clean_clip_patch16 / data_length)  # 干净准确率
    elif domain == 'imagenet_CLIP_large_336':
        print('----------------CLIP-large-336 (zero-shot ImageNet)----------------')
        print(acc_clip_large_336 / data_length)  # 攻击后预测 != GT 的比例（你当前acc定义是“被攻击成功比例”）
        print(clean_clip_large_336 / data_length)  # 干净准确率
    elif domain[:3] == 'dcl':
        print('----------------backbone:res50----------------')
        print(acc_res50 / data_length)
        print(clean_res50 / data_length)
        print('----------------backbone:se-net----------------')
        print(acc_senet / data_length)
        print(clean_senet / data_length)
        print('----------------backbone:se-res101----------------')
        print(acc_seres101 / data_length)
        print(clean_seres101 / data_length)

    else:
        print(accuracy / data_length)
        print(clean / data_length)


