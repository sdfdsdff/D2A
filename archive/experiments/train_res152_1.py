import argparse

import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import ResNet152_Weights
from tqdm import tqdm

from model_layer import Vgg16_all_layer, Vgg19_all_layer, Res152_all_layer, Dense169_all_layer, Vgg16_all_layer_500, \
    Vgg16_all_layer_style_olive_1000, Vgg16_all_layer_style_okeffe_1000, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, Res152_all_layer_wheat_300, Res152_all_layer_gaussian_blur, \
    Res152_all_layer_frost, Res152_all_layer_impulse_noise, Res152_all_layer_glass_blur, Res152_all_layer_fog, \
    Res152_all_layer_shot_noise, Res152_all_layer_snow_Finetune, Res152_all_layer_gaussian_Finetune, \
    Res152_all_layer_contrast_Finetune, Res152_all_layer_contrast_1_Finetune, Res152_all_layer_gaussian_blur_Finetune, \
    Res152_all_layer_frost_Finetune, Res152_all_layer_impulse_noise_Finetune, Res152_all_layer_glass_blur_Finetune, \
    Res152_all_layer_fog_Finetune
from model_layer.shot_noise import Res152_all_layer_shot_noise_Finetune, Vgg16_all_layer_style_wheat_1000
import random
from generator import GeneratorResnet
from CDTA.utils.val_dataloader import *
from TransferAttack.transferattack.utils import *
from omniglue.src import omniglue
import torch.nn.functional as F
# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--train_dir_1', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_all_corruptions/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_to_olive_val_label/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_4', default='/nfs/dataset/imagenet_to_wheat_val_label/', help='the path for imagenet training data')
# parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_snow/', help='the path for imagenet training data')
parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_gaussian/', help='the path for imagenet training data')
parser.add_argument('--train_dir_4', default='/nfs/dataset/imagenet_contrast/', help='the path for imagenet training data')
parser.add_argument('--batch_size', type=int, default=8, help='Number of trainig samples/batch')
parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
parser.add_argument('--lr', type=float, default=0.0002, help='Initial learning rate for adam')
parser.add_argument('--eps', type=int, default=10, help='Perturbation Budget')
parser.add_argument('--model_type', type=str, default='ensemble_res152',
                    help='Model against GAN is trained: vgg16, vgg19 res152, dense169,ensemble_vgg16,vgg16_style_500,ensemble_res152')
parser.add_argument('--RN', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Random Normalization module in training phase')
parser.add_argument('--DA', type=lambda x: (str(x).lower() == 'true'), default=False,
                    help='If true, activating the Domain-agnostic Attention module in training phase')
parser.add_argument('--pretrained',
                    default='./CDTA/pretrained/surrogate/simsiam_bs256_100ep_cst.tar',
                    type=str)
args = parser.parse_args()
print(args)
# Normalize (0-1)
eps = args.eps/255.0
def _l2normalize(v, eps=1e-10):
    return v / (torch.norm(v,dim=2,keepdim=True) + eps)
def power_iteration(A, iter=10):
    u = torch.FloatTensor(1, A.size(1)).normal_(0, 1).view(1,1,A.size(1)).repeat(A.size(0),1,1).to(A)
    v = torch.FloatTensor(A.size(2),1).normal_(0, 1).view(1,A.size(2),1).repeat(A.size(0),1,1).to(A)
    for _ in range(iter):
      v = _l2normalize(u.bmm(A)).transpose(1,2)
      u = _l2normalize(A.bmm(v).transpose(1,2))
    sigma = u.bmm(A).bmm(v)
    sub = sigma * u.transpose(1,2).bmm(v.transpose(1,2))
    return sub
def entropy(p):
    """
    计算熵 H(P)
    参数:
        p: 概率分布 (numpy 数组), 确保 sum(p) = 1
    返回:
        熵的值
    """
    # 避免 log(0) 导致计算错误
    p = p[p > 0]  # 避免 log(0)
    return -torch.sum(p * torch.log2(p))
def wasserstein_distance_torch(u, v):
    """
    PyTorch 实现的 Wasserstein 距离
    参数:
        u: PyTorch Tensor，第一个分布
        v: PyTorch Tensor，第二个分布
    返回:
        Wasserstein 距离 (torch.Tensor)
    """
    u_sort, _ = torch.sort(u.reshape(-1))
    v_sort, _ = torch.sort(v.reshape(-1))
    return torch.sum(torch.abs(u_sort - v_sort))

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
def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(0)

device = torch.device('cuda:5' if torch.cuda.is_available() else 'cpu')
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
def load_ensemble_models():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_1000.Vgg16()
    model3 = Vgg16_all_layer_style_olive_1000.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_1000.Vgg16()
    return [model1,model2, model3, model4]

class FinetuneResnet152(torch.nn.Module):
    def __init__(self):
        super(FinetuneResnet152, self).__init__()
        self.model = models.resnet152(weights=ResNet152_Weights.IMAGENET1K_V2).eval()  # 加载预训练的ResNet152模型
        features = list(self.model.children())  # 获取模型的各个层
        self.features = torch.nn.ModuleList(features)  # 使用ModuleList存储各层
        self.internal = [ii for ii in range(9)]  # 前9层（不包括fc层）

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.features):
            if ii in self.internal:
                x = model_(x)  # 逐层计算特征
                layers.append(x.clone())  # 存储每层的输出

        # 获取分类部分的输出（最终分类结果）
        x = torch.flatten(x, 1)  # 展平为 (batch_size, num_features)
        x = self.model.fc(x)  # 最后的全连接层输出分类结果
        return layers  # 返回分类结果
# def Res152_ensemble_models():
#     model1 = Res152_all_layer.Resnet152()
#     model1.to(device)
#     model1.eval()
#     model2 = FinetuneResnet152()
#     model2.load_state_dict(torch.load('/nfs/test/model/Res152_finetune/FineRes152_DA_snow_val_1000.pth'), strict=False)
#     model2.to(device)
#     model2.eval()
#     model3 = FinetuneResnet152()
#     model3.load_state_dict(torch.load('/nfs/test/model/Res152_finetune/FineRes152_DA_gaussian_val_1000.pth'), strict=False)
#     model3.to(device)
#     model3.eval()
#     model4 = FinetuneResnet152()
#     model4.load_state_dict(torch.load('/nfs/test/model/Res152_finetune/FineRes152_DA_contrast_val_1000.pth'), strict=False)
#     model4.to(device)
#     model4.to(device)
#     return [model1, model2, model3, model4]
def Res152_ensemble_models():
    model1 = Res152_all_layer.Resnet152()
    model2 = Res152_all_layer_okeffe_300.Resnet152()
    model3 = Res152_all_layer_olive_300.Resnet152()
    model4 = Res152_all_layer_wheat_300.Resnet152()
    model5 = Res152_all_layer_gaussian_blur.Resnet152()
    model6 = Res152_all_layer_frost.Resnet152()
    model7 = Res152_all_layer_impulse_noise.Resnet152()
    model8 = Res152_all_layer_glass_blur.Resnet152()
    model9 = Res152_all_layer_fog.Resnet152()
    model10 = Res152_all_layer_shot_noise.Resnet152()
    model11 = Res152_all_layer_snow_Finetune.Resnet152()
    model12 = Res152_all_layer_gaussian_Finetune.Resnet152()
    model13 = Res152_all_layer_contrast_Finetune.Resnet152()
    model14 = Res152_all_layer_contrast_1_Finetune.Resnet152()
    model15 = Res152_all_layer_gaussian_blur_Finetune.Resnet152()
    model16 = Res152_all_layer_frost_Finetune.Resnet152()
    model17 = Res152_all_layer_impulse_noise_Finetune.Resnet152()
    model18 = Res152_all_layer_glass_blur_Finetune.Resnet152()
    model19 = Res152_all_layer_fog_Finetune.Resnet152()
    model20 = Res152_all_layer_shot_noise_Finetune.Resnet152()
    # model21 = Res152_all_layer_CDTA.Resnet152()
    # model22 = Res152_all_layer_CDTA_shotnoise.Resnet152()
    return [model1,model20]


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
    # layer_idx_2 = 3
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
netG.load_state_dict(torch.load('/nfs/BIA/saved_models/res152/netG_BIA_0.pth', map_location='cuda:2', weights_only=True))

# Optimizer
optimG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))

# Training Data
data_transform = transforms.Compose([
    transforms.Resize(scale_size),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
])


def _tensor_to_np(x):
    """将[-1,1]范围的Tensor转为[0,255]的numpy数组"""
    return (x.permute(0, 2, 3, 1).cpu().numpy().clip(-1, 1) * 127.5 + 127.5).astype(np.uint8)

dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)
dino.load_state_dict(torch.load("/nfs/BIA/omniglue/models/dinov2_vitb14_pretrain.pth", map_location='cuda:2', weights_only=True))
dino.to(device)
dino.eval()


def _extract_features(x, keypoints):
    """在关键点位置提取DINO特征"""
    B, C, H, W = x.shape

    # 强制转换关键点类型为float32
    keypoints = keypoints.to(torch.float32) if keypoints.dtype == torch.float64 else keypoints

    # 调整输入尺寸并标准化
    x_resized = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
    x_normalized = (x_resized - 0.45) / 0.27  # DINOv2标准化参数

    # 提取空间特征
    with torch.no_grad():
        features = dino.forward_features(x_normalized.to(device))
        patch_tokens = features['x_norm_patchtokens']  # (B, num_patches, dim)

    # 动态计算特征图尺寸
    num_patches = patch_tokens.shape[1]
    feat_size = int(num_patches ** 0.5)
    assert feat_size * feat_size == num_patches, "非方形特征图"

    # 转换为特征图格式 (B, dim, feat_size, feat_size)
    features = patch_tokens.permute(0, 2, 1).reshape(B, -1, feat_size, feat_size)

    # 转换关键点到特征图坐标系（显式使用float32）
    scale_factor = torch.tensor([224 / W, 224 / H],
                                device=x.device,
                                dtype=torch.float32)  # 显式指定类型
    keypoints_scaled = keypoints * scale_factor.to(device)
    grid = (keypoints_scaled / feat_size) * 2 - 1  # 归一化到[-1,1]

    # 调整维度匹配grid_sample要求
    if grid.dim() == 2:
        grid = grid.unsqueeze(0)  # 添加batch维度
    grid = grid.unsqueeze(2)  # (B, N, 1, 2)

    # 特征采样（确保输入与grid类型一致）
    sampled = F.grid_sample(
        features.to(grid.dtype),  # 保证类型一致
        grid,
        mode='bilinear',
        align_corners=False,
        padding_mode='border'
    )  # (B, dim, N, 1)

    return sampled.squeeze(-1)  # (B, dim, N)


# train_dir = args.train_dir
# train_set = datasets.ImageFolder(train_dir, data_transform)
# train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# train_size = len(train_set)
# print('Training data size:', train_size)

# 数据集合并
train_dir = args.train_dir_1
train_dir_2 = args.train_dir_2
# train_dir_3 = args.train_dir_3
# train_dir_4 = args.train_dir_4
train_set = datasets.ImageFolder(train_dir, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
# train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
# train_set_4 = datasets.ImageFolder(train_dir_4, data_transform)
train_loader_source = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
train_loader_target = torch.utils.data.DataLoader(train_set_2, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# combined_dataset = torch.utils.data.ConcatDataset([train_set_1, train_set_2, train_set_3, train_set_4])
# train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# train_size = len(train_set_1) + len(train_set_2) + len(train_set_3) + len(train_set_4)
train_size = len(train_set)
print('Training data size:', train_size)

# Loss
criterion = nn.CrossEntropyLoss()
# class AnotherClass():
#     def __init__(self):
#         # 创建 RAP 类的实例
#         self.rap_instance = RAP(model_name='resnet18')
#     def some_method(self, data, label):
#         # 调用 get_n_rap 方法
#         n_rap = torch.zeros_like(data)
#         n_rap = self.rap_instance.get_n_rap(data, label)
#         # 使用 n_rap 进行其他操作
#         # print(n_rap)
#         return n_rap
#     def init_delta(self, data, **kwargs):
#         delta = torch.zeros_like(data).to(device)
#         delta.normal_(-16, 16)
#         d_flat = delta.view(delta.size(0), -1)
#         n = d_flat.norm(p=2, dim=-1).view(delta.size(0), 1, 1, 1)
#         r = torch.zeros_like(data).uniform_(0,1).to(device)
#         delta *= r/n*16
#         delta = clamp(delta, img_min-data, img_max-data)
#         delta.requires_grad = True
#         return delta
# Training
og = omniglue.OmniGlue(
  og_export='/nfs/BIA/omniglue/models/og_export',
  sp_export='/nfs/BIA/omniglue/models/sp_v6',
  dino_export='/nfs/BIA/omniglue/models/dinov2_vitb14_pretrain.pth',
)
for epoch in range(args.epochs):
    # if epoch == 0:
    #     model_subset = [model[0], model[1], model[2], model[3]]
    # elif epoch == 1:
    #     model_subset = [model[0], model[4], model[5], model[6]]
    # else:
    #     model_subset = [model[0], model[7], model[8], model[9]]
    running_loss = 0
    i = 0
    with tqdm(total=len(train_loader_source), desc='Training', leave=True) as pbar:
        for (img, _),(img_target, _target) in zip(train_loader_source, train_loader_target):
            img = img.to(device)
            _ = _.to(device)
            # img = diverse_input(img, probability=0.5)
            netG.train()
            optimG.zero_grad()
            # 清理不需要的变量
            # if i > 0:
            #     del adv, img_out_slice, adv_out_slice
            #     torch.cuda.empty_cache()
            # enc = AttackEncoder(args.pretrained)
            # enc.eval()
            # enc = enc.to(device)
            #
            # adversary = CDTAttack(
            #     enc,
            #     eps=0.06274509803921569,
            #     nb_iter=30,
            #     alpha=0.01568627450980392
            # )
            # adv = adversary.perturb(img)
            # n_rap = torch.zeros_like(img).to(device)
            # another_instance = AnotherClass()
            # delta = another_instance.init_delta(img)
            # n_rap = another_instance.some_method(img+delta, _)
            # 处理 n_rap 为 None 的情况
            # print(n_rap)
            adv = netG(img)
            # OmniGlue跨域结构匹配损失
            with torch.no_grad():
                # 转换Tensor到numpy格式
                x_src_np = _tensor_to_np(adv)
                x_tgt_np = _tensor_to_np(img_target)

                # 获取源域与目标域的匹配点
                matches_kp0, matches_kp1, confs = [], [], []
                for b in range(adv.shape[0]):
                    mkp0, mkp1, mconf = og.FindMatches(x_src_np[b], x_tgt_np[b])
                    matches_kp0.append(torch.tensor(mkp0, device=device))
                    matches_kp1.append(torch.tensor(mkp1, device=device))
                    confs.append(torch.tensor(mconf, device=device))

            # 计算特征匹配损失
            loss_match = 0
            for b in range(adv.shape[0]):
                if len(matches_kp0[b]) < 1: continue  # 无匹配时跳过

                # 提取对抗样本和目标域在匹配点的特征
                # print(adv[b].shape)
                feat_adv = _extract_features(adv[b].unsqueeze(0), matches_kp0[b])  # (1,384,N)
                feat_tgt = _extract_features(img_target[b].unsqueeze(0), matches_kp1[b])  # (1,384,N)

                # 加权特征相似性损失（使用匹配置信度）
                sim = F.cosine_similarity(feat_adv, feat_tgt, dim=1)  # (1,N)
                loss_match += (1 - sim).mean()  # 最大化特征相似性
            # adv_1 = netG(adv)

            # Projection
            adv = torch.min(torch.max(adv, img - eps), img + eps)
            adv = torch.clamp(adv, 0.0, 1.0)
            # adv_1 = torch.min(torch.max(adv_1, adv - eps), adv + eps)
            # adv_1 = torch.clamp(adv_1, 0.0, 1.0)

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
            elif args.model_type == 'ensemble_res152':
                # print('Ensemble Res152')
                # 假设 models 是一个包含多个模型的列表
                # weights = [0.3, 0.3, 0.3, 0.1]
                adv_outputs = []
                img_outputs = []
                loss_sum = []
                bn_sum = []
                # adv_1_outputs = []
                # img_1_outputs = []
                for j, model_one in enumerate(model):
                    # weight = weights[j]
                    # 对抗样本处理,BIA
                    # adv_out_slice_one = weight * model_one(default_normalize(adv.clone()))[layer_idx]
                    adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # loss_deconf = 0.1 * model_one(default_normalize(adv.clone()))[layer_idx].var(dim=0).sum()
                    # loss_sum.append(loss_deconf)
                    # attention = torch.ones(adv_out_slice_one.shape).to(device)
                    # B, C, H, W = adv_out_slice_one.size()
                    # feat = adv_out_slice_one.view(B, C, H * W)
                    # adv_out_slice_one = power_iteration(feat, iter=20)
                    adv_outputs.append(adv_out_slice_one)
                    # adv_1_out_slice_one = model_one(default_normalize(adv_1.clone()))[layer_idx]
                    # adv_1_outputs.append(adv_1_out_slice_one)
                    # 对抗样本处理,BIA+RN
                    # adv_out_slice_one = model_one(normalize(adv.clone(), mean, std))[layer_idx]
                    # adv_outputs.append(adv_out_slice_one)
                    # 原始图像处理,BIA
                    # img_out_slice_one = weight * model_one(default_normalize(img.clone()))[layer_idx]
                    img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    # B, C, H, W = img_out_slice_one.size()
                    # feat = img_out_slice_one.view(B, C, H * W)
                    # img_out_slice_one = power_iteration(feat, iter=20)
                    img_outputs.append(img_out_slice_one)
                    # img_1_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # img_1_outputs.append(img_1_out_slice_one)
                    # 原始图像处理,BIA+RN
                    # img_out_slice_one = model_one(normalize(img.clone(), mean, std))[layer_idx]
                    # img_outputs.append(img_out_slice_one)
                    # loss_one = torch.cosine_similarity((adv_out_slice_one * attention).reshape(adv_out_slice_one.shape[0], -1),(img_out_slice_one * attention).reshape(img_out_slice_one.shape[0],-1)).mean()
                    # loss_sum.append(loss_one)
                # 获得集成输出
                # adv_out_slice = torch.sum(torch.stack(adv_outputs), dim=0)
                # img_out_slice = torch.sum(torch.stack(img_outputs), dim=0)
                # loss_mean = torch.mean(torch.stack(loss_sum), dim=0)
                adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                # loss_deconf_mean = torch.mean(torch.stack(loss_sum), dim=0)
                # adv_bn = torch.mean(torch.stack(bn_sum), dim=0)
                # scnorm = DAC.model.SCNorm(512)
                # pcnorm = DAC.model.pcnorm(adv_out_slice, adv_bn)
                # ccnorm_weight = nn.Parameter(torch.ones(2))  # 可学习权重（如需要）
                # adv_out_slice = scnorm(adv_out_slice)
                # print(adv_out_slice.shape)
                img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
                # img_out_slice = scnorm(img_out_slice)
                # adv_1_out_slice = torch.mean(torch.stack(adv_1_outputs), dim=0)
                # img_1_out_slice = torch.mean(torch.stack(img_1_outputs), dim=0)
                # 假设 models 是一个包含多个模型的列表
                # adv_outputs_1 = []
                # img_outputs_1 = []
                # adv_outputs_2 = []
                # img_outputs_2 = []
                # for model_one in model:
                #     # 对抗样本处理,BIA
                #     # 攻击多层
                #     adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx_1]
                #     adv_outputs_1.append(adv_out_slice_one)
                #     adv_out_slice_two = model_one(default_normalize(adv.clone()))[layer_idx_2]
                #     adv_outputs_2.append(adv_out_slice_two)
                #     # 原始图像处理,BIA
                #     # 攻击多层
                #     img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx_1]
                #     img_outputs_1.append(img_out_slice_one)
                #     img_out_slice_two = model_one(default_normalize(img.clone()))[layer_idx_2]
                #     img_outputs_2.append(img_out_slice_two)
                # # 获得集成输出
                # adv_out_slice_1 = torch.mean(torch.stack(adv_outputs_1), dim=0)
                # img_out_slice_1 = torch.mean(torch.stack(img_outputs_1), dim=0)
                # adv_out_slice_2 = torch.mean(torch.stack(adv_outputs_2), dim=0)
                # img_out_slice_2 = torch.mean(torch.stack(img_outputs_2), dim=0)
                # img_logits = []
                # adv_logits = []
                # for model_logit_one in model_logit:
                #     model_logit_one.to(device)
                #     model_logit_one.eval()
                #     img_logit_one = model_logit_one(default_normalize(img.clone()))
                #     img_logits.append(img_logit_one)
                #     adv_logit_one = model_logit_one(default_normalize(adv.clone()))
                #     adv_logits.append(adv_logit_one)
                # img_logit = torch.mean(torch.stack(img_logits), dim=0)
                # adv_logit = torch.mean(torch.stack(adv_logits), dim=0)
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
                # attention_1 = torch.ones(adv_1_out_slice.shape).to(device)
                # attention_1 = torch.ones(adv_out_slice_1.shape).cuda(1)
                # attention_2 = torch.ones(adv_out_slice_2.shape).cuda(1)

            # loss = torch.cosine_similarity((adv_out_slice_1*attention_1).reshape(adv_out_slice_1.shape[0], -1),(img_out_slice_1*attention_1).reshape(img_out_slice_1.shape[0], -1)).mean() +\
            #        torch.cosine_similarity((adv_out_slice_2*attention_2).reshape(adv_out_slice_2.shape[0], -1),(img_out_slice_2*attention_2).reshape(img_out_slice_2.shape[0], -1)).mean()
            loss = torch.cosine_similarity((adv_out_slice*attention).reshape(adv_out_slice.shape[0], -1),(img_out_slice*attention).reshape(img_out_slice.shape[0], -1)).mean() - 0.1 * loss_match
                   # torch.cosine_similarity((adv_1_out_slice*attention_1).reshape(adv_1_out_slice.shape[0], -1),(img_out_slice*attention).reshape(img_out_slice.shape[0], -1)).mean()
            # loss = loss_mean
            # 定义张量
            # adv_out = (adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1)
            # img_out = (img_out_slice * attention).reshape(img_out_slice.shape[0], -1)
            # 将输入数据扁平化
            # adv_out_flat = adv_out.reshape(-1)
            # img_out_flat = img_out.reshape(-1)
            # loss = 10 * entropy(adv_logit) + 0.3 * wasserstein_distance_torch(adv_out_slice, img_out_slice)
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
                save_path = os.path.join(save_checkpoint_dir, 'netG_{}_{}_res152+shot_noise+match_loss(min,0.1,all_corruptions).pth'.format(save_checkpoint_suffix,epoch))
                # save_path = os.path.join(save_checkpoint_dir,'netG_{}_9_res152+val+snow+gaussian+contrast+10epochs.pth'.format(save_checkpoint_suffix))
                torch.save(netG.state_dict(), save_path)
            i = i + 1
            pbar.update(1)

