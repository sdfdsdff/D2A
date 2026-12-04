import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
from model_layer import Vgg16_all_layer, Vgg19_all_layer, Res152_all_layer, Dense169_all_layer, Vgg16_all_layer_500, \
    Vgg16_all_layer_style_olive_1000, Vgg16_all_layer_style_okeffe_1000, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, Res152_all_layer_wheat_300, \
    Vgg16_all_layer_style_okeffe_val, Vgg16_all_layer_style_olive_val, Vgg16_all_layer_style_wheat_val
from model_layer.shot_noise import Vgg16_all_layer_style_wheat_1000
import random
from generator import GeneratorResnet
import os
import torch.nn.functional as F
# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--train_dir_1', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_to_okeffe_val_label/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_to_olive_val_label/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_4', default='/nfs/dataset/imagenet_to_wheat_val_label/', help='the path for imagenet training data')
parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_snow/', help='the path for imagenet training data')
parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_gaussian/', help='the path for imagenet training data')
parser.add_argument('--train_dir_4', default='/nfs/dataset/imagenet_contrast/', help='the path for imagenet training data')
parser.add_argument('--batch_size', type=int, default=8, help='Number of trainig samples/batch')
parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
parser.add_argument('--lr', type=float, default=0.0002, help='Initial learning rate for adam')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--model_type', type=str, default='ensemble_vgg16_val',
                    help='Model against GAN is trained: vgg16, vgg19 res152, dense169,ensemble_vgg16,vgg16_style_500,ensemble_res152,ensemble_vgg16_val')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
args = parser.parse_args()
print(args)
# Normalize (0-1)
eps = args.eps/255.0

def diverse_input(x, probability=0.5, resize_range=(224, 256), padding_value=0):
    """
    对输入样本应用随机填充和缩放
    Args:
        x: 输入样本 (B, C, H, W)
        probability: 应用多样性变换的概率
        resize_range: 随机缩放的范围
        padding_value: 填充值（默认为0）

    Returns:
        转换后的样本
    """
    if torch.rand(1).item() > probability:
        return x  # 以一定概率返回原始输入

    # 随机缩放
    resize_size = torch.randint(low=resize_range[0], high=resize_range[1], size=(1,)).item()
    transform = transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.Pad((0, 0, 224 - resize_size, 224 - resize_size), fill=padding_value)  # 保证最终输出大小一致
    ])
    return transform(x)
def RDI(x_adv):
    x_di = x_adv
    di_pad_amount = 256 - 224
    di_pad_value = 0
    ori_size = x_di.shape[-1]
    rnd = int(torch.rand(1) * di_pad_amount) + ori_size
    x_di = transforms.Resize((rnd, rnd), interpolation=InterpolationMode.NEAREST)(x_di)
    pad_max = ori_size + di_pad_amount - rnd
    pad_left = int(torch.rand(1) * pad_max)
    pad_right = pad_max - pad_left
    pad_top = int(torch.rand(1) * pad_max)
    pad_bottom = pad_max - pad_top
    x_di = F.pad(x_di, (pad_left, pad_right, pad_top, pad_bottom), 'constant', di_pad_value)
    x_di = transforms.Resize((ori_size, ori_size), interpolation=InterpolationMode.NEAREST)(x_di)
    return x_di

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(0)

device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
# print(device)

def default_normalize(t):
    t[:, 0, :, :] = (t[:, 0, :, :] - 0.485) / 0.229
    t[:, 1, :, :] = (t[:, 1, :, :] - 0.456) / 0.224
    t[:, 2, :, :] = (t[:, 2, :, :] - 0.406) / 0.225

    return t

def normalize(t, mean, std):
    t[:, 0, :, :] = (t[:, 0, :, :] - mean) / std
    t[:, 1, :, :] = (t[:, 1, :, :] - mean) / std
    t[:, 2, :, :] = (t[:, 2, :, :] - mean) / std

    return t
# 原标签合成域vgg16集成模型
def load_ensemble_models():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_1000.Vgg16()
    model3 = Vgg16_all_layer_style_olive_1000.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_1000.Vgg16()
    return [model1,model2, model3, model4]
# 伪标签合成域vgg16集成模型
def Vgg16_val_ensemble():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_val.Vgg16()
    model3 = Vgg16_all_layer_style_olive_val.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_val.Vgg16()
    return [model1, model2, model3, model4]
# 原标签合成域res152集成模型
def Res152_ensemble_models():
    model1 = Res152_all_layer_wheat_300.Resnet152()
    model2 = Res152_all_layer_olive_300.Resnet152()
    model3 = Res152_all_layer_okeffe_300.Resnet152()
    model4 = Res152_all_layer.Resnet152()
    return [model1, model2, model3, model4]


# GPU
# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

####################
# Model
####################

if args.model_type == 'vgg16':
    model = Vgg16_all_layer.Vgg16()
    layer_idx = 16  # Maxpooling.3
elif args.model_type == 'vgg19':
    model = Vgg19_all_layer.Vgg19()
    layer_idx = 18  # Maxpooling.3
elif args.model_type == 'res152':
    model = Res152_all_layer.Resnet152()
    layer_idx = 5   # Conv3_8
elif args.model_type == 'dense169':
    model = Dense169_all_layer.Dense169()
    layer_idx = 6  # Denseblock.2
elif args.model_type == 'ensemble_vgg16':
    model = load_ensemble_models()
    layer_idx = 16  # Maxpooling.3 for VGG16
elif args.model_type == 'ensemble_vgg16_val':
    model = Vgg16_val_ensemble()
    # layer_idx_1 = 4  # 底层
    # layer_idx = 16  # 中层
    layer_idx_1 = 16
    layer_idx_2 = 30
elif args.model_type == 'vgg16_style_500':
    model = Vgg16_all_layer_500.Vgg16()
    layer_idx = 16
elif args.model_type == 'ensemble_res152':
    model = Res152_ensemble_models()
    layer_idx = 5
else:
    raise Exception('Please check the model_type')


if args.RN and args.DA:
    save_checkpoint_suffix = 'BIA+RN+DA'
elif args.RN:
    save_checkpoint_suffix = 'BIA+RN'
elif args.DA:
    save_checkpoint_suffix = 'BIA+DA'
else:
    save_checkpoint_suffix = 'BIA'

# 集成模型遍历
for sub_model in model:
    sub_model = sub_model.to(device)
    sub_model.eval()
# model.to(device)
# model.eval()

# Input dimensions
scale_size = 256
img_size = 224

# Generator
netG = GeneratorResnet().to(device)
netG.load_state_dict(torch.load('/nfs/BIA/saved_models/vgg16/netG_BIA_0.pth'))

# Optimizer
optimG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))

# Training Data
data_transform = transforms.Compose([
    transforms.Resize(scale_size),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
])


# train_dir = args.train_dir
# train_set = datasets.ImageFolder(train_dir, data_transform)
# train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# train_size = len(train_set)
# print('Training data size:', train_size)

# 数据集合并
train_dir_1 = args.train_dir_1
train_dir_2 = args.train_dir_2
train_dir_3 = args.train_dir_3
train_dir_4 = args.train_dir_4
train_set = datasets.ImageFolder(train_dir_1, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
train_set_4 = datasets.ImageFolder(train_dir_4, data_transform)
# train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
combined_dataset = torch.utils.data.ConcatDataset([train_set, train_set_2, train_set_3, train_set_4])
train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
train_size = len(train_set) + len(train_set_2) + len(train_set_3) + len(train_set_4)
# train_size = len(train_set)
print('Training data size:', train_size)

# Loss
criterion = nn.CrossEntropyLoss()

# Training
for epoch in range(args.epochs):
    running_loss = 0
    with tqdm(total=len(train_loader), desc='Training', leave=True) as pbar:
        for i, (img, _) in enumerate(train_loader):
            img = img.to(device)
            # 数据增强
            # img = diverse_input(img, probability=0.5)
            # img = RDI(img)
            netG.train()
            optimG.zero_grad()
            # 清理不需要的变量
            # if i > 0:
            #     del adv, img_out_slice, adv_out_slice
            #     torch.cuda.empty_cache()
            adv = netG(img)
            # RDI数据增强
            # adv = RDI(adv)
            # Projection
            adv = torch.min(torch.max(adv, img - eps), img + eps)
            adv = torch.clamp(adv, 0.0, 1.0)

            # Saving adversarial examples
            flag = False
            if i <= 1000:
                if i % 100 == 0:
                    flag = True
            else:
                if i % 2000 == 0:
                    flag = True
            if flag:
                plt.subplot(121)
                plt.imshow(img[0,...].permute(1,2,0).detach().cpu())
                plt.axis('off')
                plt.subplot(122)
                plt.imshow(adv[0,...].permute(1,2,0).detach().cpu())
                plt.axis('off')
                save_path = 'output/{}'.format(args.model_type)
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                plt.savefig(os.path.join(save_path, '{}.png'.format(i)), bbox_inches='tight')

            if args.model_type == 'ensemble_vgg16' and args.RN==True:
                mean = np.random.normal(0.50, 0.08)
                std = np.random.normal(0.75, 0.08)
                # 假设 models 是一个包含多个模型的列表
                adv_outputs = []
                img_outputs = []
                for model_one in model:
                    # 对抗样本处理,BIA
                    # adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # adv_outputs.append(adv_out_slice_one)
                    # 对抗样本处理,BIA+RN
                    adv_out_slice_one = model_one(normalize(adv.clone(), mean, std))[layer_idx]
                    adv_outputs.append(adv_out_slice_one)
                    # 原始图像处理,BIA
                    # img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    # img_outputs.append(img_out_slice_one)
                    # 原始图像处理,BIA+RN
                    img_out_slice_one = model_one(normalize(img.clone(), mean, std))[layer_idx]
                    img_outputs.append(img_out_slice_one)
                # 获得集成输出
                adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
                # print(adv.clone().shape)
                # adv_out_slice = ensemble_prediction(model, adv.clone(), layer_idx)
                # img_out_slice = ensemble_prediction(model, img.clone(), layer_idx)
            elif args.model_type == 'ensemble_vgg16':
                # 假设 models 是一个包含多个模型的列表
                adv_outputs = []
                img_outputs = []
                for model_one in model:
                    # 对抗样本处理,BIA
                    adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    adv_outputs.append(adv_out_slice_one)
                    # 原始图像处理,BIA
                    img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    img_outputs.append(img_out_slice_one)
                # 获得集成输出
                adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
            elif args.model_type == 'ensemble_vgg16_val':
                # 假设 models 是一个包含多个模型的列表
                # adv_outputs = []
                # img_outputs = []
                adv_outputs_1 = []
                img_outputs_1 = []
                adv_outputs_2 = []
                img_outputs_2 = []
                for model_one in model:
                    # 对抗样本处理,BIA
                    # adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # adv_outputs.append(adv_out_slice_one)
                    # 攻击多层
                    adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx_1]
                    adv_outputs_1.append(adv_out_slice_one)
                    adv_out_slice_two = model_one(default_normalize(adv.clone()))[layer_idx_2]
                    adv_outputs_2.append(adv_out_slice_two)
                    # 原始图像处理,BIA
                    # img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    # img_outputs.append(img_out_slice_one)
                    # 攻击多层
                    img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx_1]
                    img_outputs_1.append(img_out_slice_one)
                    img_out_slice_two = model_one(default_normalize(img.clone()))[layer_idx_2]
                    img_outputs_2.append(img_out_slice_two)
                # 获得集成输出
                # adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                # img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
                adv_out_slice_1 = torch.mean(torch.stack(adv_outputs_1), dim=0)
                img_out_slice_1 = torch.mean(torch.stack(img_outputs_1), dim=0)
                adv_out_slice_2 = torch.mean(torch.stack(adv_outputs_2), dim=0)
                img_out_slice_2 = torch.mean(torch.stack(img_outputs_2), dim=0)
            elif args.model_type == 'ensemble_res152':
                # 假设 models 是一个包含多个模型的列表
                # weights = [0.3, 0.3, 0.3, 0.1]
                adv_outputs = []
                img_outputs = []
                for j, model_one in enumerate(model):
                    # weight = weights[j]
                    # 对抗样本处理,BIA
                    # adv_out_slice_one = weight * model_one(default_normalize(adv.clone()))[layer_idx]
                    adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    adv_outputs.append(adv_out_slice_one)
                    # 对抗样本处理,BIA+RN
                    # adv_out_slice_one = model_one(normalize(adv.clone(), mean, std))[layer_idx]
                    # adv_outputs.append(adv_out_slice_one)
                    # 原始图像处理,BIA
                    # img_out_slice_one = weight * model_one(default_normalize(img.clone()))[layer_idx]
                    img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    img_outputs.append(img_out_slice_one)
                    # 原始图像处理,BIA+RN
                    # img_out_slice_one = model_one(normalize(img.clone(), mean, std))[layer_idx]
                    # img_outputs.append(img_out_slice_one)
                # 获得集成输出
                # adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
                # img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
                adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
            else:
                if args.RN:
                    mean = np.random.normal(0.50, 0.08)
                    std = np.random.normal(0.75, 0.08)
                    adv_out_slice = model(normalize(adv.clone(), mean, std))[layer_idx]
                    img_out_slice = model(normalize(img.clone(), mean, std))[layer_idx]
                else:
                    adv_out_slice = model(default_normalize(adv.clone()))[layer_idx]
                    img_out_slice = model(default_normalize(img.clone()))[layer_idx]
            # if args.RN:
            #     mean = np.random.normal(0.50, 0.08)
            #     std = np.random.normal(0.75, 0.08)
            #     adv_out_slice = model(normalize(adv.clone(), mean, std))[layer_idx]
            #     img_out_slice = model(normalize(img.clone(), mean, std))[layer_idx]
            # else:
            #     adv_out_slice = model(default_normalize(adv.clone()))[layer_idx]
            #     img_out_slice = model(default_normalize(img.clone()))[layer_idx]

            if args.DA:
                attention = abs(torch.mean(img_out_slice, dim=1, keepdim=True)).detach()
                attention.to(device)
            else:
                # attention = torch.ones(adv_out_slice.shape).cuda(2)
                attention_1 = torch.ones(adv_out_slice_1.shape).to(device)
                attention_2 = torch.ones(adv_out_slice_2.shape).to(device)

            loss = torch.cosine_similarity((adv_out_slice_1*attention_1).reshape(adv_out_slice_1.shape[0], -1),(img_out_slice_1*attention_1).reshape(img_out_slice_1.shape[0], -1)).mean() +\
                   torch.cosine_similarity((adv_out_slice_2*attention_2).reshape(adv_out_slice_2.shape[0], -1),(img_out_slice_2*attention_2).reshape(img_out_slice_2.shape[0], -1)).mean()
            # loss = torch.cosine_similarity((adv_out_slice*attention).reshape(adv_out_slice.shape[0], -1),(img_out_slice*attention).reshape(img_out_slice.shape[0], -1)).mean()
            loss.backward()
            optimG.step()

            if i % 1000 == 0:
                print('Epoch: {0} \t Batch: {1} \t loss: {2:.5f}'.format(epoch, i, running_loss / 100))
                running_loss = 0
            running_loss += abs(loss.item())

            # One epoch
            if i % 3000 == 0 and i > 0:
                save_checkpoint_dir = '/nfs/BIA/saved_models/{}'.format(args.model_type)
                if not os.path.exists(save_checkpoint_dir):
                    os.makedirs(save_checkpoint_dir)
                save_path = os.path.join(save_checkpoint_dir, 'netG_{}_{}_vgg16+snow+gaussian+contrast+AttackTwoLayer(mid+high)+ConcatDataset.pth'.format(save_checkpoint_suffix,epoch))
                # save_path = os.path.join(save_checkpoint_dir,'netG_{}_9_resnet152+style+vallabel+lr(--).pth'.format(save_checkpoint_suffix))
                torch.save(netG.state_dict(), save_path)
            pbar.update(1)

