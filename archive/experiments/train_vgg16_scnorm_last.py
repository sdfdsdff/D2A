import argparse
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import VGG16_Weights
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
from model_layer import Vgg16_all_layer, Vgg19_all_layer, Res152_all_layer, Dense169_all_layer, Vgg16_all_layer_500, \
    Vgg16_all_layer_style_olive_1000, Vgg16_all_layer_style_okeffe_1000, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, Res152_all_layer_wheat_300
from model_layer.shot_noise import Vgg16_all_layer_shot_noise_Finetune, Vgg16_all_layer_style_wheat_1000
import random
from generator import GeneratorResnet
import torch.nn.functional as F
from CDTA.utils.cdta import *
from CDTA.utils.val_dataloader import *

from model_layer.DAC_model_all_layer import vgg16_all_layer_scnorm, vgg16_all_layer_shot_noise_scnorm

# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--train_dir_1', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_to_okeffe_val_label/', help='the path for imagenet training data')
parser.add_argument('--train_dir_3', default='/nfs/dataset/imagenet_to_olive_val_label/', help='the path for imagenet training data')
parser.add_argument('--train_dir_4', default='/nfs/dataset/imagenet_to_wheat_val_label/', help='the path for imagenet training data')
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

def _kl_div(logit1, logit2):
    return F.kl_div(F.log_softmax(logit1, dim=1), F.softmax(logit2, dim=1), reduction='batchmean')


# def _jensen_shannon_div(logit1, logit2, T=1.):
#     prob1 = F.softmax(logit1/T, dim=1)
#     prob2 = F.softmax(logit2/T, dim=1)
#     mean_prob = 0.5 * (prob1 + prob2)
#
#     logsoftmax = torch.log(mean_prob.clamp(min=1e-8))
#     jsd = F.kl_div(logsoftmax, prob1, reduction='batchmean')
#     jsd += F.kl_div(logsoftmax, prob2, reduction='batchmean')
#     return jsd * 0.5
def _jensen_shannon_div(layer_output1, layer_output2, T=1.):
    # 展平空间维度并转化为概率分布
    layer_output1 = layer_output1.view(layer_output1.size(0), -1)  # 展平 (batch_size, features)
    layer_output2 = layer_output2.view(layer_output2.size(0), -1)

    # 转换为概率分布（通过 Softmax 归一化）
    prob1 = F.softmax(layer_output1 / T, dim=1)
    prob2 = F.softmax(layer_output2 / T, dim=1)

    # 平均分布
    mean_prob = 0.5 * (prob1 + prob2)

    # 计算 JSD
    logsoftmax = torch.log(mean_prob.clamp(min=1e-8))
    jsd = F.kl_div(logsoftmax, prob1, reduction='batchmean')
    jsd += F.kl_div(logsoftmax, prob2, reduction='batchmean')
    return jsd * 0.5

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(0)

device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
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
# 伪标签合成域vgg16集成模型
def load_ensemble_models():
    model1 = Vgg16_all_layer.Vgg16()
    model2 = Vgg16_all_layer_style_okeffe_1000.Vgg16()
    model3 = Vgg16_all_layer_style_olive_1000.Vgg16()
    model4 = Vgg16_all_layer_style_wheat_1000.Vgg16()
    model45 = vgg16_all_layer_scnorm.Vgg16()
    return [model1,model2, model3, model4]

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

# finetunemodel = FinetuneVgg16()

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
    # model1 = Vgg16_all_layer.Vgg16()
    # model2 = Vgg16_all_layer_style_okeffe_val.Vgg16()
    # model3 = Vgg16_all_layer_style_olive_val.Vgg16()
    # model4 = Vgg16_all_layer_style_wheat_val.Vgg16()
    # model5 = Vgg16_all_layer_gaussian_blur.Vgg16()
    # model6 = Vgg16_all_layer_frost.Vgg16()
    # model7 = Vgg16_all_layer_impulse_noise.Vgg16()
    # model8 = Vgg16_all_layer_glass_blur.Vgg16()
    # model9 = Vgg16_all_layer_fog.Vgg16()
    # model10 = Vgg16_all_layer_shot_noise.Vgg16()
    # model11 = Vgg16_all_layer_snow_Finetune.Vgg16()
    # model12 = Vgg16_all_layer_gaussian_Finetune.Vgg16()
    # model13 = Vgg16_all_layer_contrast_Finetune.Vgg16()
    # model14 = Vgg16_all_layer_contrast_1_Finetune.Vgg16()
    # model15 = Vgg16_all_layer_gaussian_blur_Finetune.Vgg16()
    # model16 = Vgg16_all_layer_frost_Finetune.Vgg16()
    # model17 = Vgg16_all_layer_impulse_noise_Finetune.Vgg16()
    # model18 = Vgg16_all_layer_glass_blur_Finetune.Vgg16()
    # model19 = Vgg16_all_layer_fog_Finetune.Vgg16()
    model20 = Vgg16_all_layer_shot_noise_Finetune.Vgg16()
    model21 = vgg16_all_layer_scnorm.Vgg16()
    model22 = vgg16_all_layer_shot_noise_scnorm.Vgg16()
    return [model21, model20]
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
    # model = Vgg16_all_layer.Vgg16()
    model = vgg16_all_layer_scnorm.Vgg16()
    # layer_idx = 16  # Maxpooling.3
    layer_idx = 18  # Maxpooling.3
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
    # layer_idx_1 = 18  # scnorm_maxpool.3
    # layer_idx_1 = 10  # scnorm_maxpool.2
    layer_idx_1 = 26  # scnorm_maxpool.4
    # layer_idx_1 = 27  # scnorm_maxpool.4_Scnorm()
    # layer_idx_1 = 34  # scnorm_maxpool.5
    # layer_idx_2 = 16  # shot_noise_maxpool.3
    layer_idx_2 = 23  # shot_noise_maxpool.4
    # layer_idx_2 = 9  # shot_noise_maxpool.2
    # layer_idx_3 = 10
    # layer_idx_4 = 9
    # layer_idx_2 = 30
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
netG.load_state_dict(torch.load('/nfs/BIA/saved_models/vgg16/netG_BIA_0.pth',weights_only=True, map_location='cuda:3'))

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
# train_dir_2 = args.train_dir_2
# train_dir_3 = args.train_dir_3
# train_dir_4 = args.train_dir_4
train_set = datasets.ImageFolder(train_dir_1, data_transform)
# train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
# train_set_3 = datasets.ImageFolder(train_dir_3, data_transform)
# train_set_4 = datasets.ImageFolder(train_dir_4, data_transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# combined_dataset = torch.utils.data.ConcatDataset([train_set_1, train_set_2, train_set_3, train_set_4])
# train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
# train_size = len(train_set_1) + len(train_set_2) + len(train_set_3) + len(train_set_4)
train_size = len(train_set)
print('Training data size:', train_size)

# Loss
criterion = nn.CrossEntropyLoss()

# Training
for epoch in range(args.epochs):
    # model_subset = []
    # if epoch == 0:
    #     model_subset = [model[0], model[1], model[2], model[3]]
    # elif epoch == 1:
    #     model_subset = [model[0], model[4], model[5], model[6]]
    # else:
    #     model_subset = [model[0], model[7], model[8], model[9]]
    running_loss = 0
    with tqdm(total=len(train_loader), desc='Training', leave=True) as pbar:
        for i, (img, _) in enumerate(train_loader):
            img = img.to(device)
            # img_aug = RDI(img)
            netG.train()
            optimG.zero_grad()
            # 清理不需要的变量
            # if i > 0:
            #     del adv, img_out_slice, adv_out_slice
            #     torch.cuda.empty_cache()
            adv = netG(img)
            # adv_1 = netG(adv)
            # adv_aug = netG(img_aug)
            # prog_rand_conv = ProgRandConvBlock(in_channels=img.shape[1], out_channels=3, kernel_size=3, l_max=50, device=device, batch_size=img.shape[0], sigma_d=0.5, input_dim=img.shape[-1])
            # augmented_x = prog_rand_conv(img)
            # augmented_adv = prog_rand_conv(adv)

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
            elif args.model_type == 'ensemble_vgg16_val':
                # print("1")
                # print('ensemble_vgg16_val')
                # 假设 models 是一个包含多个模型的列表
                # adv_outputs = []
                # img_outputs = []
                adv_outputs = []
                adv_outputs.clear()
                img_outputs = []
                img_outputs.clear()
                adv_outputs_maxpool_2 = []
                adv_outputs_maxpool_2.clear()
                img_outputs_maxpool_2 = []
                img_outputs_maxpool_2.clear()
                loss_sum = []
                layer_index = [layer_idx_1, layer_idx_2]
                # layer_index_mapool_2 = [layer_idx_3, layer_idx_4]
                mean = np.random.normal(0.50, 0.08)
                std = np.random.normal(0.75, 0.08)
                # adv_logits = []
                # adv_1_outputs = []
                # img_1_outputs = []
                # adv_aug_outputs = []
                # img_aug_outputs = []
                # logits_adv = []
                # logits_adv_aug = []
                for j, model_one in enumerate(model):
                    # 对抗样本处理,BIA
                    # adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # adv_outputs.append(adv_out_slice_one)
                    # 攻击多层
                    adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_index[j]]
                    # adv_out_slice_maxpool_2_one = model_one(default_normalize(adv.clone()))[layer_index_mapool_2[j]]
                    # B, C, H, W = adv_out_slice_one.size()
                    # feat = adv_out_slice_one.view(B, C, H * W)
                    # adv_out_slice_one = power_iteration(feat, iter=20)
                    adv_outputs.append(adv_out_slice_one)
                    # adv_outputs_maxpool_2.append(adv_out_slice_maxpool_2_one)
                    # adv_logit_one = model_one(default_normalize(adv.clone()))[-1]
                    # adv_out_slice_one = F.softmax(adv_out_slice_one, dim=1)
                    # adv_logits.append(adv_logit_one)
                    # adv_1_out_slice_one = model_one(default_normalize(adv_1.clone()))[layer_idx]
                    # adv_1_outputs.append(adv_1_out_slice_one)
                    # adv_out_slice_two = model_one(default_normalize(adv_aug.clone()))[layer_idx]
                    # adv_aug_outputs.append(adv_out_slice_two)
                    # 原始图像处理,BIA
                    # img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                    # img_outputs.append(img_out_slice_one)
                    # 攻击多层
                    img_out_slice_one = model_one(default_normalize(img.clone()))[layer_index[j]]
                    # img_out_slice_maxpool_2_one = model_one(default_normalize(img.clone()))[layer_index_mapool_2[j]]
                    # B, C, H, W = img_out_slice_one.size()
                    # feat = img_out_slice_one.view(B, C, H * W)
                    # img_out_slice_one = power_iteration(feat, iter=20)
                    img_outputs.append(img_out_slice_one)
                    # img_outputs_maxpool_2.append(img_out_slice_maxpool_2_one)
                    # img_1_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                    # img_1_outputs.append(img_1_out_slice_one)
                    # img_out_slice_two = model_one(default_normalize(img_aug.clone()))[layer_idx]
                    # img_aug_outputs.append(img_out_slice_two)
                    # model_one.eval()
                    # with torch.no_grad():
                    #     logit_adv = model_one(default_normalize(adv.clone()))[-1]
                    #     logits_adv.append(logit_adv)
                    #
                    #     logit_adv_aug = model_one(default_normalize(adv_aug.clone()))[-1]
                    #     logits_adv_aug.append(logit_adv_aug)

                # 获得集成输出
                # adv_out_slice_maxpool_2 = torch.mean(torch.stack(adv_outputs_maxpool_2), dim=0)
                # img_out_slice_maxpool_2 = torch.mean(torch.stack(img_outputs_maxpool_2), dim=0)
                # adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
                # img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
                # adv_logit = torch.mean(torch.stack(adv_logits), dim=0)
                # adv_1_out_slice = torch.mean(torch.stack(adv_1_outputs), dim=0)
                # img_1_out_slice = torch.mean(torch.stack(img_1_outputs), dim=0)
                # adv_out_slice_aug = torch.mean(torch.stack(adv_aug_outputs), dim=0)
                # img_out_slice_aug = torch.mean(torch.stack(img_aug_outputs), dim=0)
                # logit_adv = torch.mean(torch.stack(logits_adv), dim=0)
                # logit_adv_aug = torch.mean(torch.stack(logits_adv_aug), dim=0)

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
                    # print("1")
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
                attention = torch.ones(adv_outputs[0].shape).to(device)
                attention_1 = torch.ones(adv_outputs[1].shape).to(device)
                # attention_2 = torch.ones(adv_out_slice_maxpool_2.shape).to(device)
                # attention_1 = torch.ones(adv_out_slice.shape).cuda(7)
                # attention_2 = torch.ones(adv_out_slice_aug.shape).cuda(7)

            # loss = torch.cosine_similarity((adv_out_slice_1*attention_1).reshape(adv_out_slice_1.shape[0], -1),(img_out_slice_1*attention_1).reshape(img_out_slice_1.shape[0], -1)).mean() +\
            #        torch.cosine_similarity((adv_out_slice_2*attention_2).reshape(adv_out_slice_2.shape[0], -1),(img_out_slice_2*attention_2).reshape(img_out_slice_2.shape[0], -1)).mean()
            loss = torch.cosine_similarity((adv_outputs[0]*attention).reshape(adv_outputs[0].shape[0], -1),(img_outputs[0]*attention).reshape(img_outputs[0].shape[0], -1)).mean() \
                   + torch.cosine_similarity((adv_outputs[1]*attention_1).reshape(adv_outputs[1].shape[0], -1),(img_outputs[1]*attention_1).reshape(img_outputs[1].shape[0], -1)).mean() \
                   # + torch.cosine_similarity((adv_out_slice_maxpool_2*attention_2).reshape(adv_out_slice_maxpool_2.shape[0], -1),(img_out_slice_maxpool_2*attention_2).reshape(img_out_slice_maxpool_2.shape[0], -1)).mean()
            # loss = loss_mean
            # loss = torch.cosine_similarity((adv_out_slice*attention_1).reshape(adv_out_slice.shape[0], -1),(img_out_slice*attention_1).reshape(img_out_slice.shape[0], -1)).mean() +\
            #        torch.cosine_similarity((adv_out_slice_aug*attention_2).reshape(adv_out_slice_aug.shape[0], -1),(img_out_slice_aug*attention_2).reshape(img_out_slice_aug.shape[0], -1)).mean() -\
            #        _jensen_shannon_div(adv_out_slice, adv_out_slice_aug, T=1.)
            # 定义张量
            # adv_out = (adv_out_slice * attention).reshape(adv_out_slice.shape[0], -1)
            # img_out = (img_out_slice * attention).reshape(img_out_slice.shape[0], -1)
            # 将输入数据扁平化
            # adv_out_flat = adv_out.reshape(-1)
            # img_out_flat = img_out.reshape(-1)
            # loss = -(10 * entropy(adv_logit) + 0.3 * wasserstein_distance_torch(adv_out_slice, img_out_slice))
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
                save_path = os.path.join(save_checkpoint_dir, 'netG_{}_{}_vgg16_scnorm_26(maxpool.4)+shot_noise_16(maxpool.4).pth'.format(save_checkpoint_suffix,epoch))
                # save_path = os.path.join(save_checkpoint_dir,'netG_{}_9_resnet152+style+vallabel+lr(--).pth'.format(save_checkpoint_suffix))
                torch.save(netG.state_dict(), save_path)
            pbar.update(1)

