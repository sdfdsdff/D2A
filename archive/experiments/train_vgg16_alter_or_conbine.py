import argparse
import numpy as np
import matplotlib.pyplot as plt
import torchvision
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.models import VGG16_Weights
from tqdm import tqdm
from model_layer import Vgg16_all_layer, Vgg19_all_layer, Res152_all_layer, Dense169_all_layer, Vgg16_all_layer_500, \
    Vgg16_all_layer_style_olive_1000, Vgg16_all_layer_style_okeffe_1000, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, Res152_all_layer_wheat_300, Vgg16_all_layer_val_1, \
    Vgg16_all_layer_val_2, Vgg16_all_layer_style_okeffe_val, Vgg16_all_layer_style_olive_val, \
    Vgg16_all_layer_style_wheat_val
from model_layer.shot_noise import Vgg16_all_layer_style_wheat_1000
import random
from generator import GeneratorResnet
import os

# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
# parser.add_argument('--train_dir', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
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
                    help='Model against GAN is trained: vgg16, vgg19 res152, dense169,ensemble_vgg16,vgg16_style_500,ensemble_res152, vgg16_val')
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

device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')
# print(device)

def default_normalize(t):
    t[:, 0, :, :] = (t[:, 0, :, :] - 0.485) / 0.229
    t[:, 1, :, :] = (t[:, 1, :, :] - 0.456) / 0.224
    t[:, 2, :, :] = (t[:, 2, :, :] - 0.406) / 0.225

    return t
# mu_tgt = [0.485, 0.456, 0.406]
# sigma_tgt = [0.229, 0.224, 0.225]
# def normalize(t, mean, std):
#     t[:, 0, :, :] = mu_tgt[0] * ((t[:, 0, :, :] - mean) / std) + sigma_tgt[0]
#     t[:, 1, :, :] = mu_tgt[1] * (t[:, 1, :, :] - mean) / std + sigma_tgt[1]
#     t[:, 2, :, :] = mu_tgt[2] *(t[:, 2, :, :] - mean) / std + sigma_tgt[2]
#
#     return t
def normalize(t, mean, std):
    t[:, 0, :, :] = ((t[:, 0, :, :] - mean) / std)
    t[:, 1, :, :] = (t[:, 1, :, :] - mean) / std
    t[:, 2, :, :] = (t[:, 2, :, :] - mean) / std

    return t
def load_ensemble_models():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_1000.Vgg16()
    model3 = Vgg16_all_layer_style_olive_1000.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_1000.Vgg16()
    return [model1,model2, model3, model4]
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
    return [model1,model2,model3,model4]

def vgg16_ensemble_val():
    model1 = Vgg16_all_layer_val_1.Vgg16()
    model2 = Vgg16_all_layer_val_2.Vgg16()
    model3 = Vgg16_all_layer.Vgg16()
    return [model1, model2, model3]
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
    # model = Vgg16_val_ensemble()
    model = Vgg16_all_layer.Vgg16()
    layer_idx = 16  # Maxpooling.3 for VGG16
elif args.model_type == 'vgg16_style_500':
    model = Vgg16_all_layer_500.Vgg16()
    layer_idx = 16
elif args.model_type == 'vgg16_val':
    model = vgg16_ensemble_val()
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
# for sub_model in model:
#     sub_model = sub_model.to(device)
#     sub_model.eval()
model.to(device)
model.eval()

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
# train_dir = args.train_dir
train_dir_1 = args.train_dir_1
train_dir_2 = args.train_dir_2
train_dir_3 = args.train_dir_3
train_dir_4 = args.train_dir_4
# train_set = datasets.ImageFolder(train_dir, data_transform)
train_set_1 = datasets.ImageFolder(train_dir_1, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
train_set_4 = datasets.ImageFolder(train_dir_4, data_transform)
# train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# combined_dataset = torch.utils.data.ConcatDataset([train_set_1, train_set_2, train_set_3, train_set_4])
# train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# train_size = len(train_set_1) + len(train_set_2) + len(train_set_3) + len(train_set_4)
# print('Training data size:', train_size)
train_loader_1 = torch.utils.data.DataLoader(train_set_1, batch_size=args.batch_size, shuffle=True, num_workers=4)
train_loader_2 = torch.utils.data.DataLoader(train_set_2, batch_size=args.batch_size, shuffle=True, num_workers=4)
train_loader_3 = torch.utils.data.DataLoader(train_set_3, batch_size=args.batch_size, shuffle=True, num_workers=4)
train_loader_4 = torch.utils.data.DataLoader(train_set_4, batch_size=args.batch_size, shuffle=True, num_workers=4)
train_size_1 = len(train_set_1)
train_size_2 = len(train_set_2)
train_size_3 = len(train_set_3)
train_size_4 = len(train_set_4)
print('Training data size:', train_size_1)
print('Training data size:', train_size_2)
print('Training data size:', train_size_3)
print('Training data size:', train_size_4)

# Loss
criterion = nn.CrossEntropyLoss()
steps_per_epoch = len(train_loader_1) + len(train_loader_2) + len(train_loader_3)# 每个epoch的最大步骤数，取决于哪个loader较小
class DomainClassifier(nn.Module):
    def __init__(self, in_features):
        super(DomainClassifier, self).__init__()
        self.fc = nn.Linear(in_features, 2)  # 二分类：源领域（0）或目标领域（1）

    def forward(self, x):
        return self.fc(x)

# 创建领域分类器并转移到GPU
domain_classifier = DomainClassifier(25088).to(device)  # VGG16的全连接层输出是4096维，移到GPU
# Training
for epoch in range(args.epochs):
    # loss = torch.tensor(0.0, requires_grad=True).to(device)
    loss_subset = []
    running_loss = 0
    # 使用TQDM显示训练进度
    pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}/{args.epochs}")
    # 交替训练
    # train_loader_1_iter = iter(train_loader_1)
    train_loader_2_iter = iter(train_loader_2)
    train_loader_3_iter = iter(train_loader_3)
    train_loader_4_iter = iter(train_loader_4)
    # with tqdm(total=len(train_loader), desc='Training', leave=True) as pbar:
    #     for i, (img, _) in enumerate(train_loader):
    # 交替训练代码
    for step in pbar:
        # step += 1
        # if step % 4 == 0:  # 偶数step使用第一个数据集
        #     try:
        #         img, _ = next(train_loader_1_iter)  # 获取train_loader_1中的一个batch
        #         mean = np.random.normal(0.50, 0.08)
        #         std = np.random.normal(0.75, 0.08)
        #         # model_one = model[0]  # 使用第一个模型
        #     except StopIteration:
        #         # 如果train_loader_1遍历完了，重置迭代器
        #         train_loader_1_iter = iter(train_loader_1)
        #         img, _ = next(train_loader_1_iter)
        if step % 3 == 0:  # 奇数step使用第二个数据集
            try:
                img, _ = next(train_loader_2_iter)  # 获取train_loader_2中的一个batch
                mean = np.random.normal(0.50, 0.08)
                std = np.random.normal(0.50, 0.08)
                # model_one = model[1]  # 使用第二个模型
            except StopIteration:
                # 如果train_loader_2遍历完了，重置迭代器
                train_loader_2_iter = iter(train_loader_2)
                img, _ = next(train_loader_2_iter)
        elif step % 3 == 1:  # 偶数step使用第三个数据集
            try:
                img, _ = next(train_loader_3_iter)  # 获取train_loader_3中的一个batch
                mean = np.random.normal(0.25, 0.08)
                std = np.random.normal(0.50, 0.08)
                # model_one = model[2]  # 使用第三个模型
            except StopIteration:
                # 如果train_loader_3遍历完了，重置迭代器
                train_loader_3_iter = iter(train_loader_3)
                img, _ = next(train_loader_3_iter)
        else:
            try:
                img, _ = next(train_loader_4_iter)  # 获取train_loader_4中的一个batch
                mean = np.random.normal(0.75, 0.08)
                std = np.random.normal(0.75, 0.08)
                # model_one = model[3]  # 使用第四个模型
            except StopIteration:
                # 如果train_loader_4遍历完了，重置迭代器
                train_loader_4_iter = iter(train_loader_4)
                img, _ = next(train_loader_4_iter)
        img = img.to(device)
        netG.train()
        optimG.zero_grad()
        adv = netG(img)

        # 生成域标签（0:源领域, 1:目标领域）
        domain_labels = torch.ones(img.size(0)).long().to(device)  # 假设训练数据来自目标领域

        # 领域分类器（解耦学习部分）
        model_vgg16 = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        model_vgg16.to(device)
        model_vgg16.eval()
        features = model_vgg16.features(img)
        features = features.view(features.size(0), -1)  # 展平特征
        domain_preds = domain_classifier(features)
        domain_loss_value = nn.CrossEntropyLoss()(domain_preds, domain_labels)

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
            plt.imshow(img[0,...].permute(1,2,0).detach().cpu())
            plt.axis('off')
            plt.subplot(122)
            plt.imshow(adv[0,...].permute(1,2,0).detach().cpu())
            plt.axis('off')
            save_path = 'output/{}'.format(args.model_type)
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            plt.savefig(os.path.join(save_path, '{}.png'.format(step)), bbox_inches='tight')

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
        elif args.model_type == 'ensemble_vgg16_val' and args.RN == True:
            # print("ensemble_vgg16_val+RN")
            # mean = np.random.normal(0.50, 0.08)
            # std = np.random.normal(0.75, 0.08)
            # 假设 models 是一个包含多个模型的列表
            adv_outputs = []
            img_outputs = []
            for model_one in model:
                model_one.eval()
                # 对抗样本处理,BIA+RN
                adv_out_slice_one = model_one(normalize(adv.clone(), mean, std))[layer_idx]
                adv_outputs.append(adv_out_slice_one)
                # 原始图像处理,BIA+RN
                img_out_slice_one = model_one(normalize(img.clone(), mean, std))[layer_idx]
                img_outputs.append(img_out_slice_one)
            # 获得集成输出
            adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
        elif args.model_type == 'ensemble_vgg16_val':
            # print("Not RN")
            # print("ensemble_vgg16_val+RN")
            # mean = np.random.normal(0.50, 0.08)
            # std = np.random.normal(0.75, 0.08)
            # 假设 models 是一个包含多个模型的列表
            adv_out_slice = model(default_normalize(adv.clone()))[layer_idx]
            img_out_slice = model(default_normalize(img.clone()))[layer_idx]
            # adv_outputs = []
            # img_outputs = []
            # # 修改后
            # with torch.no_grad():
            #     for model_one in model:
            #         # 对抗样本处理,BIA+RN
            #         adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
            #         adv_outputs.append(adv_out_slice_one)
            #         # 原始图像处理,BIA+RN
            #         img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
            #         img_outputs.append(img_out_slice_one)
            #     # 获得集成输出
            #     adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)     # 可能这里出问题
            #     img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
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
        elif args.model_type == 'vgg16_val':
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
            attention = torch.ones(adv_out_slice.shape).to(device)

        loss = torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1),(img_out_slice * attention).reshape(img_out_slice.shape[0], -1)).mean() + \
               domain_loss_value
        loss.backward()
        optimG.step()
        # if step % 4 == 0:
        #     loss_sub = torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1),(img_out_slice * attention).reshape(img_out_slice.shape[0], -1)).mean()
        #     loss = torch.tensor(loss_sub + 0.4 * loss_subset[0] + 0.8 * loss_subset[1] + 0.8 * loss_subset[2], requires_grad=True)
        #     # print("loss:{}".format(loss.item()))
        #     loss.backward()
        #     optimG.step()
        #     loss = torch.tensor(0.0, requires_grad=True).to(device)
        #     loss_subset = []
        # else:
        #     loss_sub = torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1), (img_out_slice * attention).reshape(img_out_slice.shape[0], -1)).mean()
        #     loss_subset.append(loss_sub)
        # if step % 4 == 0:
        #     loss += torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1), (img_out_slice * attention).reshape(img_out_slice.shape[0], -1)).mean()
        #     loss.backward()
        #     optimG.step()
        #     loss = torch.tensor(0.0, requires_grad=True).to(device)
        # elif step % 4 == 1:
        #     loss += 0.8 * torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1), (img_out_slice * attention).reshape(img_out_slice.shape[0],-1)).mean()
        # elif step % 4 == 2:
        #     loss += 0.8 * torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1), (img_out_slice * attention).reshape(img_out_slice.shape[0],-1)).mean()
        # else:
        #     loss += 0.5 * torch.cosine_similarity((adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1), (img_out_slice * attention).reshape(img_out_slice.shape[0],-1)).mean()
        if step % 1000 == 0:
            print('Epoch: {0} \t Batch: {1} \t loss: {2:.5f}'.format(epoch, step, running_loss / 100))
            running_loss = 0
        running_loss += abs(loss.item())
        torch.cuda.empty_cache()

        # One epoch
        if step % 3000 == 0 and step > 0:
            save_checkpoint_dir = '/nfs/BIA/saved_models/{}'.format(args.model_type)
            if not os.path.exists(save_checkpoint_dir):
                os.makedirs(save_checkpoint_dir)
            save_path = os.path.join(save_checkpoint_dir, 'netG_{}_{}_vgg16+transferable.pth'.format(save_checkpoint_suffix,epoch))
            # save_path = os.path.join(save_checkpoint_dir,'netG_{}_9_resnet152+style+vallabel+lr(--).pth'.format(save_checkpoint_suffix))
            torch.save(netG.state_dict(), save_path)
        pbar.update(1)

