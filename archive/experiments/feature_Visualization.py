import argparse
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from model_layer import Vgg16_all_layer, Vgg19_all_layer, Res152_all_layer, Dense169_all_layer, Vgg16_all_layer_500, \
    Vgg16_all_layer_style_olive_1000, Vgg16_all_layer_style_okeffe_1000, Res152_all_layer_okeffe_300, Res152_all_layer_olive_300, Res152_all_layer_wheat_300, Res152_all_layer_gaussian_blur, \
    Res152_all_layer_frost, Res152_all_layer_CDTA_shotnoise, Res152_all_layer_fog_Finetune, Res152_all_layer_glass_blur_Finetune, Res152_all_layer_impulse_noise_Finetune, \
    Res152_all_layer_frost_Finetune, Res152_all_layer_gaussian_blur_Finetune, Res152_all_layer_contrast_1_Finetune, \
    Res152_all_layer_contrast_Finetune, Res152_all_layer_gaussian_Finetune, Res152_all_layer_snow_Finetune, \
    Res152_all_layer_shot_noise, Res152_all_layer_fog, Res152_all_layer_glass_blur, Res152_all_layer_impulse_noise
from model_layer.shot_noise import Res152_all_layer_shot_noise_Finetune, Vgg16_all_layer_style_wheat_1000
from model_layer.DAC_model_all_layer import Res152_all_layer_DAC_dac, Res152_all_layer_shot_noise_DAC_dac, \
    Res152_all_layer_shot_noise_DAC_cc1, Res152_all_layer_DAC_cc1, Res152_all_layer_shot_noise_DAC_pc1, \
    Res152_all_layer_DAC_pc1
import random
from generator import GeneratorResnet
from CDTA.utils.val_dataloader import *
from TransferAttack.transferattack.utils import *

# os.environ['CUDA_VISIBLE_DEVICES'] = '2'

parser = argparse.ArgumentParser(description='Transfer towards Black-box Domain')
parser.add_argument('--train_dir_1', default='/data/PUBLIC/dataset/imagenet 2012/val/', help='the path for imagenet training data')
parser.add_argument('--train_dir_2', default='/nfs/dataset/imagenet_shot_noise/', help='the path for imagenet training data')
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
parser.add_argument("--rho", type=float, default=0.5, help="Tuning factor")
parser.add_argument("--image_width", type=int, default=224, help="Width of each input images.")
parser.add_argument("--image_height", type=int, default=224, help="Height of each input images.")
parser.add_argument("--sigma", type=float, default=16.0, help="Std of random noise")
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

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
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
    model22 = Res152_all_layer_CDTA_shotnoise.Resnet152()
    model23 = Res152_all_layer_DAC_cc1.Resnet152()
    model24 = Res152_all_layer_shot_noise_DAC_cc1.Resnet152()
    model25 = Res152_all_layer_DAC_dac.Resnet152()
    model26 = Res152_all_layer_shot_noise_DAC_dac.Resnet152()
    model27 = Res152_all_layer_DAC_pc1.Resnet152()
    model28 = Res152_all_layer_shot_noise_DAC_pc1.Resnet152()
    return [model25, model26]
def Res152_ensemble_models_source():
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
    model22 = Res152_all_layer_CDTA_shotnoise.Resnet152()
    model23 = Res152_all_layer_DAC_cc1.Resnet152()
    model24 = Res152_all_layer_shot_noise_DAC_cc1.Resnet152()
    model25 = Res152_all_layer_DAC_dac.Resnet152()
    model26 = Res152_all_layer_shot_noise_DAC_dac.Resnet152()
    model27 = Res152_all_layer_DAC_pc1.Resnet152()
    model28 = Res152_all_layer_shot_noise_DAC_pc1.Resnet152()
    return [model1, model20]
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
    model = Res152_all_layer_DAC_pc1.Resnet152()
    # model = Res152_all_layer.Resnet152()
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
    model_source = Res152_ensemble_models_source()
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
for sub_model,sub_model_source in zip(model,model_source):
    sub_model = sub_model.to(device)
    sub_model.eval()
    sub_model_source = sub_model_source.to(device)
    sub_model_source.eval()
# model.to(device)
# model.eval()

# Input dimensions
scale_size = 256
img_size = 224

# Generator
netG = GeneratorResnet().to(device)
netG.load_state_dict(torch.load('/nfs/BIA/saved_models/res152/netG_BIA_0.pth', weights_only=True))

# Optimizer
optimG = optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))

# Training Data
data_transform = transforms.Compose([
    transforms.Resize(scale_size),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
])

# 数据集合并
train_dir = args.train_dir_1
train_dir_2 = args.train_dir_2
train_set = datasets.ImageFolder(train_dir, data_transform)
train_set_2 = datasets.ImageFolder(train_dir_2, data_transform)
train_loader_source = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
train_loader_target = torch.utils.data.DataLoader(train_set_2, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
train_size = len(train_set)
print('Training data size:', train_size)

# Loss
criterion = nn.CrossEntropyLoss()
# Training
for epoch in range(args.epochs):
    running_loss = 0
    image_width = args.image_width
    sigma = args.sigma
    rho = args.rho
    with tqdm(total=len(train_loader_source), desc='Training', leave=True) as pbar:
        for i, (img, _) in enumerate(train_loader_source):
            img = img.to(device)
            _ = _.to(device)

            netG.train()
            optimG.zero_grad()
            adv = netG(img)
            # Projection
            adv = torch.min(torch.max(adv, img - eps), img + eps)
            adv = torch.clamp(adv, 0.0, 1.0)
            # Saving adversarial examples
            adv_outputs = []
            img_outputs = []
            adv_outputs_source = []
            img_outputs_source = []
            loss_sum = []
            bn_sum = []
            for model_one,model_source_one in zip(model,model_source):
                adv_out_slice_one = model_one(default_normalize(adv.clone()))[layer_idx]
                adv_out_slice_source_one = model_source_one(default_normalize(adv.clone()))[layer_idx]
                adv_outputs.append(adv_out_slice_one)
                adv_outputs_source.append(adv_out_slice_source_one)
                # 原始图像处理,BIA
                img_out_slice_one = model_one(default_normalize(img.clone()))[layer_idx]
                img_out_slice_source_one = model_source_one(default_normalize(img.clone()))[layer_idx]
                img_outputs.append(img_out_slice_one)
                img_outputs_source.append(img_out_slice_source_one)
            # 获得集成输出
            adv_out_slice = torch.mean(torch.stack(adv_outputs), dim=0)
            adv_out_slice_source = torch.mean(torch.stack(adv_outputs_source), dim=0)
            img_out_slice = torch.mean(torch.stack(img_outputs), dim=0)
            img_out_slice_source = torch.mean(torch.stack(img_outputs_source), dim=0)
            adv_out_slice_fine = adv_out_slice - adv_out_slice_source
            img_out_slice_fine = img_out_slice - img_out_slice_source
            if args.DA:
                attention = abs(torch.mean(img_out_slice, dim=1, keepdim=True)).detach()
                attention.to(device)
            else:
                attention = torch.ones(adv_out_slice.shape).to(device)
                attention_fine = torch.ones(adv_out_slice_fine.shape).to(device)

            loss = 1.15 * torch.cosine_similarity((adv_out_slice*attention).reshape(adv_out_slice.shape[0], -1),(img_out_slice*attention).reshape(img_out_slice.shape[0], -1)).mean() \
                   + 0.75 * torch.cosine_similarity((adv_out_slice_fine*attention_fine).reshape(adv_out_slice_fine.shape[0], -1),(img_out_slice_fine*attention_fine).reshape(img_out_slice_fine.shape[0], -1)).mean()
            # 定义张量
            loss.backward()
            optimG.step()
