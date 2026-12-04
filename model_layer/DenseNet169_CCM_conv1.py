# Correct DenseNet169 CD wrapper supplied by the author.
""" Adapted VGG pytorch model that used as surrogate. """
import torchvision
import torchvision.models as models
import torch
from torch import nn
from torchvision.models.densenet import _DenseLayer, _DenseBlock
from DAC.model import SCNorm, ccnorm

class DenseLayerWithCCNorm_new(nn.Module):

    def __init__(self, original_layer):
        super().__init__()
        self.norm1 = original_layer.norm1
        self.conv1 = original_layer.conv1
        self.norm2 = original_layer.norm2
        self.conv2 = original_layer.conv2
        self.ccnorm_weight = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        if isinstance(x, list):
            concated = torch.cat(x, dim=1)
        else:
            concated = x
        out = self.norm1(concated)
        out = torch.relu(out)
        out = self.conv1(out)
        out = ccnorm(out, self.norm2, self.ccnorm_weight)
        out = torch.relu(out)
        out = self.conv2(out)
        return out

def densenet169_with_ccnorm_new(pretrained=True):
    model = torchvision.models.densenet169(pretrained=pretrained)
    for name, module in model.features.named_children():
        if isinstance(module, _DenseBlock):
            for layer_name, layer in module.named_children():
                if isinstance(layer, _DenseLayer):
                    new_layer = DenseLayerWithCCNorm_new(layer)
                    new_layer.load_state_dict(layer.state_dict(), strict=False)
                    setattr(module, layer_name, new_layer)
    return model

class Dense169(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Dense169, self).__init__()
        self.dense169 = densenet169_with_ccnorm_new().eval()
        self.dense169.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        features = list(self.dense169.features)
        self.features = torch.nn.ModuleList(features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.features):
            x = model_(x)
            layers.append(x.clone())
        return layers
