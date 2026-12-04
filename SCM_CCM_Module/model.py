import torch.nn as nn
from torchvision import models
from torch.utils.model_zoo import load_url as load_state_dict_from_url
import copy
import torch
import math
import torch.nn.functional as F


class SCM(nn.Module):
    def __init__(self, channels, channel_first=True):
        super().__init__()
        self.channels = channels
        self.channel_first = channel_first
        if channel_first:
            self.weight = nn.Parameter(torch.ones(channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(channels, 1, 1))
            self.h = nn.Parameter(torch.zeros(2, 1, 1))
        else:
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.h = nn.Parameter(torch.zeros(2))
        self.T = 0.1

    def forward(self, x):
        weight = F.softmax(self.h/self.T, dim=0)
        
        if not self.channel_first:
            x = x.permute(0, 3, 1, 2)
        norm = F.instance_norm(x)
        phase, amp_ori = decompose(x, 'all')
        norm_phase, norm_amp = decompose(norm, 'all')
        amp = norm_amp * weight[0] + amp_ori * weight[1]
        x = compose(phase, amp)
        if not self.channel_first:
            x = x.permute(0, 2, 3, 1)
            
        return x * self.weight + self.bias

def CCM(residual, bn, weight):
    norm = F.batch_norm(
        residual, bn.running_mean, bn.running_var,
        None, None, bn.training, bn.momentum, bn.eps)
    mean = torch.mean(residual, dim=(0, 2, 3), keepdim=True) if bn.training else bn.running_mean.reshape(-1, 1, 1)

    weight = F.softmax(weight/1e-6, dim=0)
    biased_residual = residual - mean * weight[0]
    phase, _ = decompose(biased_residual, 'phase')
    _, norm_amp = decompose(norm, 'amp')

    residual = compose(
        phase,
        norm_amp
    )
    
    residual = residual * bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)
    return residual


def replace_denormals(x, threshold=1e-5):
    y = x.clone()
    y[(x < threshold) & (x > -1.0 * threshold)] = threshold
    return y


def decompose(x, mode='all'):
    fft_im = torch.view_as_real(torch.fft.fft2(x, norm='backward'))
    if mode == 'all' or mode == 'amp':
        fft_amp = fft_im.pow(2).sum(dim=-1, keepdim=False)
        fft_amp = torch.sqrt(replace_denormals(fft_amp))
    else:
        fft_amp = None

    if mode == 'all' or mode == 'phase':
        fft_pha = torch.atan2(fft_im[..., 1], replace_denormals(fft_im[..., 0]))
    else:
        fft_pha = None
    return fft_pha, fft_amp


def compose(phase, amp):
    x = torch.stack([torch.cos(phase) * amp, torch.sin(phase) * amp], dim=-1) 
    x = x / math.sqrt(x.shape[2] * x.shape[3])
    x = torch.view_as_complex(x)
    return torch.fft.irfft2(x, s=x.shape[2:], norm='ortho')


class BottleneckCCM(nn.Module):
    expansion = 4

    def __init__(self, 
        inplanes,
        planes,
        stride = 1,
        downsample = None,
        groups = 1,
        base_width = 64,
        dilation = 1,
        norm_layer = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.weight = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        # feature_source = out
        # out = self.bn1(out)
        if self.downsample is not None:
            out = CCM(out, self.bn1, self.weight)
            # feature_cc1 = out
        else:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        # out = CCM(out, self.bn2, self.weight)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        # out = CCM(out, self.bn3, self.weights3)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class SCM_CCM_ResNet(models.ResNet):
    """ResNets without fully connected layer"""

    def __init__(self, *args, **kwargs):
        super(SCM_CCM_ResNet, self).__init__(*args, **kwargs)
        self._out_features = self.fc.in_features
        self.resnorm = False
        self.norms = nn.ModuleList([
            SCM(c) for c in [256, 512, 1024]])
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.norms[0](x)
        x = self.layer2(x)
        x = self.norms[1](x)
        x = self.layer3(x)
        x = self.norms[2](x)
        x = self.layer4(x)
        return x

    @property
    def out_features(self) -> int:
        """The dimension of output features"""
        return self._out_features

    def copy_head(self) -> nn.Module:
        """Copy the origin fully connected layer"""
        return copy.deepcopy(self.fc)

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-b627a593.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-0676ba61.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-63fe2227.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-394f9c45.pth',
    'resnext50_32x4d': 'https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth',
    'resnext101_32x8d': 'https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth',
    'wide_resnet50_2': 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth',
    'wide_resnet101_2': 'https://download.pytorch.org/models/wide_resnet101_2-32ee1156.pth',
}
def _build_scm_ccm_resnet(arch, block, layers, pretrained, progress, **kwargs):
    model = SCM_CCM_ResNet(block, layers, **kwargs)
    if pretrained:
        model_dict = model.state_dict()
        pretrained_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        # remove keys from pretrained dict that doesn't appear in model dict
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

        model.load_state_dict(pretrained_dict, strict=False)
    return model


def SCM_CCM_ResNet152(pretrained=True, progress=True, **kwargs):
    r"""ResNet-50 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _build_scm_ccm_resnet('resnet152', BottleneckCCM, [3, 8, 36, 3], pretrained, progress,
                   **kwargs)
class Classifier(nn.Module):

    def __init__(self, backbone: nn.Module, num_classes: int):
        super(Classifier, self).__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.pool_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            nn.Flatten()
        )
        self.head = nn.Linear(2048, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        f = self.pool_layer(f)
        predictions = self.head(f)

        return predictions

