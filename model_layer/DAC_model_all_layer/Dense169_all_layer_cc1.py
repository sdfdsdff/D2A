# Copied from the original project; checkpoint path/device made configurable.
""" Adapted VGG pytorch model that used as surrogate. """
import torchvision
import torchvision.models as models
import torch
from torch import nn
from torchvision.models import vgg16
from torchvision.models.densenet import _DenseLayer
from DAC.model import SCNorm, ccnorm

class DenseLayerWithCCNorm(nn.Module):

    def __init__(self, num_input_features, growth_rate, bn_size):
        super().__init__()
        self.add_module('norm1', nn.BatchNorm2d(num_input_features))
        self.add_module('relu1', nn.ReLU(inplace=True))
        self.add_module('conv1', nn.Conv2d(num_input_features, bn_size * growth_rate, kernel_size=1, stride=1, bias=False))
        self.add_module('norm2', nn.BatchNorm2d(bn_size * growth_rate))
        self.add_module('relu2', nn.ReLU(inplace=True))
        self.add_module('conv2', nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False))
        self.weight = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        out = self.norm1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        out = ccnorm(out, self.norm2, self.weight)
        return torch.cat([x, out], 1)

def densenet169_with_ccnorm(pretrained=True, **kwargs):
    model = torchvision.models.densenet169(pretrained=True)
    for block in model.features:
        if isinstance(block, nn.modules.container.Sequential):
            for i, layer in enumerate(block):
                if isinstance(layer, _DenseLayer):
                    new_layer = DenseLayerWithCCNorm(num_input_features=layer.norm1.num_features, growth_rate=32, bn_size=4)
                    new_layer.load_state_dict(layer.state_dict(), strict=False)
                    block[i] = new_layer
    return model

class Dense169(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Dense169, self).__init__()
        self.dense169 = densenet169_with_ccnorm().eval()
        self.dense169.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        features = list(self.dense169.features)
        self.features = torch.nn.ModuleList(features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.features):
            x = model_(x)
            layers.append(x.clone())
        return layers
