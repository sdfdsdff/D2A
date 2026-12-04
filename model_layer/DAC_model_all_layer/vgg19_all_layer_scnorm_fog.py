# Copied from the original project; checkpoint path/device made configurable.
import torch
from torch import nn
from torchvision.models import vgg19
from DAC.model import SCNorm

def vgg19_sc(pretrained=False):
    model = vgg19(pretrained=pretrained)
    features = model.features
    channels = [64, 128, 256, 512, 512]
    new_features = []
    pool_idx = 0
    for layer in features:
        new_features.append(layer)
        if isinstance(layer, nn.MaxPool2d):
            new_features.append(SCNorm(channels[pool_idx], channel_first=True))
            pool_idx += 1
    model.features = nn.Sequential(*new_features)
    return model

class VGG19_SC(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()
        self.vgg = vgg19_sc(pretrained=True)
        self.classifier = nn.Sequential(nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(), nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(), nn.Linear(4096, num_classes))

    def forward(self, x):
        x = self.vgg.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class Vgg19(torch.nn.Module):

    def __init__(self, checkpoint):
        super(Vgg19, self).__init__()
        self.vgg19 = VGG19_SC().eval()
        self.vgg19.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        self.features = list(self.vgg19.vgg.features)
        self.model = torch.nn.ModuleList(self.features)

    def forward(self, x):
        layers = []
        for ii, model_ in enumerate(self.model):
            x = model_(x)
            layers.append(x.clone())
        return layers
