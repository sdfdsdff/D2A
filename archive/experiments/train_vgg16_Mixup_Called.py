import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import VGG16_Weights
from tqdm import tqdm
from model_layer import Vgg16_all_layer, Vgg19_all_layer,Res152_all_layer, Dense169_all_layer,Vgg16_all_layer_500,Vgg16_all_layer_style_olive_1000,Vgg16_all_layer_style_okeffe_1000, \
    Res152_all_layer_okeffe_300,Res152_all_layer_olive_300,Res152_all_layer_wheat_300,Vgg16_all_layer_val_1,Vgg16_all_layer_val_2, Vgg16_all_layer_style_okeffe_val,\
    Vgg16_all_layer_style_olive_val,Vgg16_all_layer_style_wheat_val
from model_layer.shot_noise import Vgg16_all_layer_style_wheat_1000
import random
from generator import GeneratorResnet
import os

# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
# parser.add_argument('--train_dir', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
# parser.add_argument('--train_dir', default='/nfs/dataset/imagenet_to_okeffe_val_label/', help='the path for imagenet training data')  # 风格图片微调
# parser.add_argument('--train_dir_1', default='/data/PUBLIC/dataset/imagenet 2012/val 0-500/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_2', default='/data/PUBLIC/dataset/imagenet 2012/val 500-1000/', help='the path for imagenet training data')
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
                    help='Model against GAN is trained: vgg16, vgg19 res152, dense169,ensemble_vgg16,vgg16_style_500,ensemble_res152,vgg16_val, ensemble_vgg16_val')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
args = parser.parse_args()
print(args)
# Normalize (0-1)
eps = args.eps/255.0
def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(0)

device = torch.device('cuda:5' if torch.cuda.is_available() else 'cpu')
# print(device)

def mixup_data(x_a, x_b, y_a, y_b, alpha=1.0):
    """
    对两批来自不同数据集的样本进行Mixup操作。

    Args:
        x_a (Tensor): 数据集A中的图像，形状为 (batch_size, channels, height, width)
        x_b (Tensor): 数据集B中的图像，形状为 (batch_size, channels, height, width)
        y_a (Tensor): 数据集A中的标签，形状为 (batch_size, num_classes)
        y_b (Tensor): 数据集B中的标签，形状为 (batch_size, num_classes)
        alpha (float): Beta分布的超参数，用于控制Mixup强度。

    Returns:
        mixed_x (Tensor): 混合后的图像，形状为 (batch_size, channels, height, width)
        mixed_y (Tensor): 混合后的标签，形状为 (batch_size, num_classes)
        lambda_ (float): 用于混合的系数
    """
    lambda_ = np.random.beta(alpha, alpha)

    # 图像加权组合
    mixed_x = lambda_ * x_a + (1 - lambda_) * x_b

    # 标签加权组合
    mixed_y = lambda_ * y_a + (1 - lambda_) * y_b

    return mixed_x, mixed_y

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
def load_ensemble_models():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_1000.Vgg16()
    model3 = Vgg16_all_layer_style_olive_1000.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_1000.Vgg16()
    return [model1, model2, model3, model4]

class FinetuneVgg16(torch.nn.Module):
    def __init__(self):
        super(FinetuneVgg16, self).__init__()
        self.vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1).eval()
        self.vgg.classifier[6] = nn.Linear(self.vgg.classifier[6].in_features, 1000)
        self.features = list(self.vgg.features)
        self.model = torch.nn.ModuleList(self.features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.model):
            x = model_(x)
            layers.append(x.clone())

        x = self.vgg.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.vgg.classifier(x)
        layers.append(x.clone())
        return layers

# 原标签合成域vgg16集成模型
# def Vgg16_val_ensemble():
#     model1 = Vgg16_all_layer.Vgg16()
#     model1 = model1.cuda(7)
#     model1.eval()
#     # 加载微调后的模型2，3，4
#     model2 = FinetuneVgg16().cuda(7)  # 注意：需要初始化一个模型实例
#     model2.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_DA_snow_val_1000.pth', map_location='cuda:7'), strict=False)
#     model2.eval()
#     model3 = FinetuneVgg16().cuda(7)  # 同上
#     model3.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_DA_gaussian_val_1000.pth', map_location='cuda:7'), strict=False)
#     model3.eval()
#     model4 = FinetuneVgg16().cuda(7)  # 同上
#     model4.load_state_dict(torch.load('/nfs/test/model/VGG16_finetune/FineVGG16_DA_contrast_val_1000.pth', map_location='cuda:7'), strict=False)
#     model4.eval()
#     # model2 = Vgg16_all_layer_style_okeffe_val.Vgg16()
#     # model3 = Vgg16_all_layer_style_olive_val.Vgg16()
#     # model4 = Vgg16_all_layer_style_wheat_val.Vgg16()
#     return [model1, model2, model3, model4]
def Vgg16_val_ensemble():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_val.Vgg16()
    model3 = Vgg16_all_layer_style_olive_val.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_val.Vgg16()
    return [model1, model2, model3, model4]
def Res152_ensemble_models():
    model1 = Res152_all_layer_wheat_300.Resnet152()
    model2 = Res152_all_layer_olive_300.Resnet152()
    model3 = Res152_all_layer_okeffe_300.Resnet152()
    model4 = Res152_all_layer.Resnet152()
    return [model1, model2, model3, model4]

def vgg16_ensemble_val():
    model1 = Vgg16_all_layer_val_1.Vgg16()
    model2 = Vgg16_all_layer_val_2.Vgg16()
    # model3 = Vgg16_all_layer.Vgg16()
    return [model1, model2]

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
elif args.model_type == 'vgg16_style_500':
    model = Vgg16_all_layer_500.Vgg16()
    layer_idx = 16
elif args.model_type == 'ensemble_res152':
    model = Res152_ensemble_models()
    layer_idx = 5
elif args.model_type == 'vgg16_val':
    model = vgg16_ensemble_val()
    layer_idx = 16
elif args.model_type == 'ensemble_vgg16_val':
    model = Vgg16_val_ensemble()
    layer_idx = 16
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


train_dir_1 = args.train_dir_1
train_dir_2 = args.train_dir_2
train_dir_3 = args.train_dir_3
train_dir_4 = args.train_dir_4
train_set_1 = datasets.ImageFolder(train_dir_1, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
train_set_4 = datasets.ImageFolder(train_dir_4, data_transform)

# 设置相同的随机种子
seed = 42
sampler1 = RandomSampler(train_set_1, generator=torch.Generator().manual_seed(seed))
sampler2 = RandomSampler(train_set_2, generator=torch.Generator().manual_seed(seed))
sampler3 = RandomSampler(train_set_3, generator=torch.Generator().manual_seed(seed))
sampler4 = RandomSampler(train_set_4, generator=torch.Generator().manual_seed(seed))


train_loader_1 = DataLoader(train_set_1, sampler=sampler1, batch_size=args.batch_size, pin_memory=True)
train_loader_2 = DataLoader(train_set_2, sampler=sampler2, batch_size=args.batch_size,  pin_memory=True)
train_loader_3 = DataLoader(train_set_3, sampler=sampler3, batch_size=args.batch_size,  pin_memory=True)
train_loader_4 = DataLoader(train_set_4, sampler=sampler4, batch_size=args.batch_size,  pin_memory=True)


train_size_1 = len(train_set_1)
train_size_2 = len(train_set_2)
train_size_3 = len(train_set_3)
train_size_4 = len(train_set_4)

print('Training data_1 size:', train_size_1)
print('Training data_2 size:', train_size_2)
print('Training data_3 size:', train_size_3)
print('Training data_4 size:', train_size_4)

# Loss
criterion = nn.CrossEntropyLoss()
steps_per_epoch = len(train_loader_1) + len(train_loader_2) + len(train_loader_3)   # 每个epoch的最大步骤数，取决于哪个loader较小
# steps_per_epoch = len(train_loader_1) + len(train_loader_2) # 每个epoch的最大步骤数，取决于哪个loader较小

# Training
for epoch in range(args.epochs):
    model_one = []
    running_loss = 0
    # 使用TQDM显示训练进度
    pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}/{args.epochs}")
    # with tqdm(total=len(train_loader), desc='Training', leave=True) as pbar:
    train_loader_source_snow_iter = iter(train_loader_1)
    train_loader_2_iter = iter(train_loader_2)
    train_loader_source_gaussian_iter = iter(train_loader_1)
    train_loader_3_iter = iter(train_loader_3)
    train_loader_source_contrast_iter = iter(train_loader_1)
    train_loader_4_iter = iter(train_loader_4)
    for step in pbar:
        model_one.clear()
        if step % 3 == 0:  # 偶数step使用第一个数据集
            try:
                img_source, _source = next(train_loader_source_snow_iter)  # 获取train_loader_1中的一个batch
                img_snow, _snow = next(train_loader_2_iter)
                img, _ = mixup_data(img_source, img_snow, _source, _snow, alpha=1.0)
                model_one.append(model[0])  # 使用第一和第二模型
                model_one.append(model[1])
            except StopIteration:
                # 如果train_loader_1遍历完了，重置迭代器
                train_loader_source_snow_iter = iter(train_loader_1)
                train_loader_2_iter = iter(train_loader_2)
                img_source, _source = next(train_loader_source_snow_iter)
                img_snow, _snow = next(train_loader_2_iter)
                img, _ = mixup_data(img_source, img_snow, _source, _snow, alpha=1.0)
        elif step % 3 == 1:  # 奇数step使用第二个数据集
            try:
                img_source, _source = next(train_loader_source_gaussian_iter)  # 获取train_loader_1中的一个batch
                img_gaussian, _gaussian = next(train_loader_3_iter)
                img, _ = mixup_data(img_source, img_gaussian, _source, _gaussian, alpha=1.0)
                model_one.append(model[0])  # 使用第一和第三模型
                model_one.append(model[2])
            except StopIteration:
                # 如果train_loader_2遍历完了，重置迭代器
                train_loader_source_gaussian_iter = iter(train_loader_1)
                train_loader_3_iter = iter(train_loader_3)
                img_source, _source = next(train_loader_source_gaussian_iter)
                img_gaussian, _gaussian = next(train_loader_3_iter)
                img, _ = mixup_data(img_source, img_gaussian, _source, _gaussian, alpha=1.0)
        else:  # 偶数step使用第三个数据集
            try:
                img_source, _source = next(train_loader_source_contrast_iter)  # 获取train_loader_1中的一个batch
                img_contrast, _contrast = next(train_loader_4_iter)
                img, _ = mixup_data(img_source, img_contrast, _source, _contrast, alpha=1.0)
                model_one .append(model[0])  # 使用第一和第四模型
                model_one.append(model[3])
            except StopIteration:
                # 如果train_loader_3遍历完了，重置迭代器
                train_loader_source_contrast_iter = iter(train_loader_1)
                train_loader_4_iter = iter(train_loader_4)
                img_source, _source = next(train_loader_source_contrast_iter)
                img_contrast, _contrast = next(train_loader_4_iter)
                img, _ = mixup_data(img_source, img_contrast, _source, _contrast, alpha=1.0)
        # else:
        #     try:
        #         img, _ = next(train_loader_4_iter)  # 获取train_loader_4中的一个batch
        #         model_one = model[3]  # 使用第四个模型
        #     except StopIteration:
        #         # 如果train_loader_4遍历完了，重置迭代器
        #         train_loader_4_iter = iter(train_loader_4)
        #         img, _ = next(train_loader_4_iter)
        img = img.to(device)
        netG.train()
        optimG.zero_grad()
        # # 清理不需要的变量
        # if step > 0:
        #     del adv, img_out_slice, adv_out_slice
        #     torch.cuda.empty_cache()
        adv = netG(img)

        # Projection
        adv = torch.min(torch.max(adv, img - eps), img + eps)
        adv = torch.clamp(adv, 0.0, 1.0)

        # Saving adversarial examples
        flag = False
        if step <= 1000:
            if step % 100 == 0:
                flag = True
        else:
            if step % 2000 == 0:
                flag = True
        if flag:
            plt.subplot(121)
            plt.imshow(img[0,...].permute(1, 2, 0).detach().cpu())
            plt.axis('off')
            plt.subplot(122)
            plt.imshow(adv[0,...].permute(1, 2, 0).detach().cpu())
            plt.axis('off')
            save_path = 'output/{}'.format(args.model_type)
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            plt.savefig(os.path.join(save_path, '{}.png'.format(step)), bbox_inches='tight')

        if args.model_type == 'ensemble_vgg16' and args.RN == True:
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
            adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
            img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
            # adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
            # print(adv.clone().shape)
            # adv_out_slice = ensemble_prediction(model, adv.clone(), layer_idx)
            # img_out_slice = ensemble_prediction(model, img.clone(), layer_idx)
        elif args.model_type == 'ensemble_vgg16':
            # 假设 models 是一个包含多个模型的列表
            # weights = [0.7, 0.1, 0.1, 0.1]
            adv_outputs = []
            img_outputs = []
            for j, model_one in enumerate(model):
                # 对抗样本处理,BIA
                # weight = weights[j]
                # adv_out_slice_one = weight * model_one(default_normalize(adv.clone()))[layer_idx]
                adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                adv_outputs.append(adv_out_slice_one)
                # 原始图像处理,BIA
                # img_out_slice_one = weight * model_one(default_normalize(img.clone()))[layer_idx]
                img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                img_outputs.append(img_out_slice_one)
            # 获得集成输出
            # adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
            adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
        elif args.model_type == 'ensemble_vgg16_val':
            adv_outputs = []
            img_outputs = []
            for mixup_model in model_one:
                adv_out_slice_one = mixup_model(default_normalize(adv.clone()))[layer_idx]
                adv_outputs.append(adv_out_slice_one)
                img_out_slice_one = mixup_model(default_normalize(img.clone()))[layer_idx]
                img_outputs.append(img_out_slice_one)
            adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
            # 假设 models 是一个包含多个模型的列表
            # weights = [0.7, 0.1, 0.1, 0.1]
            # adv_outputs = []
            # img_outputs = []
            # for j, model_one in enumerate(model):
                # 对抗样本处理,BIA
                # weight = weights[j]
                # adv_out_slice_one = weight * model_one(default_normalize(adv.clone()))[layer_idx]
                # adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                # adv_outputs.append(adv_out_slice_one)
                # 原始图像处理,BIA
                # img_out_slice_one = weight * model_one(default_normalize(img.clone()))[layer_idx]
                # img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                # img_outputs.append(img_out_slice_one)
            # 获得集成输出
            # adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
            # adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
        elif args.model_type == 'ensemble_res152':
            # 假设 models 是一个包含多个模型的列表
            adv_outputs = []
            img_outputs = []
            for model_one in model:
                # 对抗样本处理,BIA
                adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                adv_outputs.append(adv_out_slice_one)
                # 对抗样本处理,BIA+RN
                # adv_out_slice_one = model_one(normalize(adv.clone(), mean, std))[layer_idx]
                # adv_outputs.append(adv_out_slice_one)
                # 原始图像处理,BIA
                img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                img_outputs.append(img_out_slice_one)
                # 原始图像处理,BIA+RN
                # img_out_slice_one = model_one(normalize(img.clone(), mean, std))[layer_idx]
                # img_outputs.append(img_out_slice_one)
            # 获得集成输出
            adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
        elif args.model_type == 'vgg16_val':
            adv_out_slice = model_one(default_normalize(adv.clone()))[layer_idx]
            img_out_slice = model_one(default_normalize(img.clone()))[layer_idx]
            # 假设 models 是一个包含多个模型的列表
            # weights = [0.7, 0.1, 0.1, 0.1]
            # adv_outputs = []
            # img_outputs = []
            # for j, model_one in enumerate(model):
            #     # 对抗样本处理,BIA
            #     # weight = weights[j]
            #     # adv_out_slice_one = weight * model_one(default_normalize(adv.clone()))[layer_idx]
            #     adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
            #     adv_outputs.append(adv_out_slice_one)
            #     # 原始图像处理,BIA
            #     # img_out_slice_one = weight * model_one(default_normalize(img.clone()))[layer_idx]
            #     img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
            #     img_outputs.append(img_out_slice_one)
            # 获得集成输出
            # adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
            # adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            # img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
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
            attention = torch.ones(adv_out_slice.shape).to(device)

        loss = torch.cosine_similarity((adv_out_slice*attention).reshape(adv_out_slice.shape[0], -1),
                            (img_out_slice*attention).reshape(img_out_slice.shape[0], -1)).mean()
        loss.backward()
        optimG.step()

        if step % 1000 == 0:
            print('Epoch: {0} \t Batch: {1} \t loss: {2:.5f}'.format(epoch, step, running_loss / 100))
            running_loss = 0
        running_loss += abs(loss.item())

        # One epoch
        if step % 3000 == 0 and step > 0:
            save_checkpoint_dir = '/nfs/BIA/saved_models/{}'.format(args.model_type)
            if not os.path.exists(save_checkpoint_dir):
                os.makedirs(save_checkpoint_dir)
            save_path = os.path.join(save_checkpoint_dir, 'netG_{}_{}_vgg16+transferable_Called_sameMixup.pth'.format(save_checkpoint_suffix,epoch))
            # save_path = os.path.join(save_checkpoint_dir,'netG_{}_9_vgg16+style+vallable+lr(-).pth'.format(save_checkpoint_suffix))
            torch.save(netG.state_dict(), save_path)
        pbar.update(1)

