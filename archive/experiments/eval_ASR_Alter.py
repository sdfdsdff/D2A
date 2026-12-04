from torchvision.models import ResNet152_Weights, VGG16_Weights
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

from model_layer import Res152_all_layer, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, \
    Res152_all_layer_wheat_300
from utee import selector
from tqdm import tqdm
from utee.Normalize import Normalize
from loader_checkpoint_1 import *
import warnings
import torch.nn.functional as F

os.environ["CUDA_VISIBLE_DEVICES"] = "0,4,2,5,1,6"

ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--train_dir_1', default='/nfs/dataset/imagenet_snow/', help='the path for imagenet training data')
parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_gaussian/', help='the path for imagenet training data')
parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_contrast/', help='the path for imagenet training data')

parser.add_argument('--epochs', type=int, default=0, help='Which Saving Instance to Evaluate')
parser.add_argument('--model_type', type=str, default='ensemble_vgg16_val',
                    help='Model against GAN is trained: vgg16, vgg19, res152, dense169, vgg16_style_500, ensemble_vgg16, ensemble_res152,vgg16_val')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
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
netG = GeneratorResnet()
netG.load_state_dict(torch.load('saved_models/{}/netG_{}_{}_vgg16+transferable+gaussian.pth'.format(args.model_type, save_checkpoint_suffix, args.epochs)))
netG = nn.DataParallel(netG).cuda().eval()
# netG = load_gan(args, domain)  # 加载模型
# netG = netG.cuda()  # 将模型移动到 GPU 0
# netG = netG.eval()  # 设置为评估模式
model_snow = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
model_snow.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_snow_val_1000.pth', map_location='cuda:0'))
model_gaussian = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
model_gaussian.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_gaussian_val_1000.pth', map_location='cuda:0'))
model_contrast = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
model_contrast.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_contrast_val_1000.pth', map_location='cuda:0'))

data_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                # transform.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
# 数据集合并
train_dir_1 = args.train_dir_1
train_dir_2 = args.train_dir_2
train_dir_3 = args.train_dir_3
train_set_1 = datasets.ImageFolder(train_dir_1, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
train_loader_1 = torch.utils.data.DataLoader(train_set_1, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
train_loader_2 = torch.utils.data.DataLoader(train_set_2, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
train_loader_3 = torch.utils.data.DataLoader(train_set_3, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
train_size_1 = len(train_set_1)
train_size_2 = len(train_set_2)
train_size_3 = len(train_set_3)
print('Training data size:', train_size_1)
print('Training data size:', train_size_2)
print('Training data size:', train_size_3)

for domain in ['snow', 'gaussian', 'contrast'][0:3]:
    print('=' * 30, '{}'.format(domain), '=' * 30)
    if domain == 'snow':
        model = model_snow
        model.cuda()
        model.eval()
        ds_val = train_loader_1
    elif domain == 'gaussian':
        model = model_gaussian
        model.cuda()
        model.eval()
        ds_val = train_loader_2
    elif domain == 'contrast':
        model = model_contrast
        model.cuda()
        model.eval()
        ds_val = train_loader_3

    print('data length: ', train_size_1)
    clean_snow, clean_gaussian, clean_contrast = 0, 0, 0
    acc_snow, acc_gaussian, acc_contrast = 0, 0, 0
    clean, accuracy = 0, 0

    for i, data_val in tqdm(enumerate(ds_val)):
        img, label = data_val

        img = Variable(torch.FloatTensor(img)).cuda()
        label = Variable(torch.from_numpy(np.array(label)).long().cuda())

        adv = netG(img)
        adv = torch.min(torch.max(adv, img - eps), img + eps)
        adv = torch.clamp(adv, 0.0, 1.0)

        with torch.no_grad():
            clean += torch.sum(torch.argmax(model(img), dim=1) == label.cuda())
            accuracy += torch.sum(torch.argmax(model(adv), dim=1) != label.cuda())
    data_length = train_size_1
    print(accuracy / data_length)
    print(clean / data_length)